// fisheye_pieces.cu - the four fisheye images -> the network's RGBA sphere pieces, on the GPU.
//
//   fp_blur   Gaussian blur (5 x 5, sigma 0.7, separable, BORDER_REFLECT_101) of n interleaved 8-bit 3-channel images, rounded to uint8 and
//             written as 4-byte pixels (B, G, R, 0) (cv::GaussianBlur(img, (0, 0), 0.7) up to rare 1-level differences: OpenCV blurs 8-bit
//             images in fixed point)
//   fp_remap  per piece pixel: bilinear sample of the blurred image at the table position with OpenCV's fixed-point scheme (positions rounded
//             to 1/32 px, integer weights summing to 2^15), channels swapped BGR -> RGB (or kept), alpha = 255 where the lens table says ok;
//             pixels that are not ok are 0 in all four channels (= cv::remap(INTER_LINEAR) + cvtColor + mask on the CPU)
//   (round 27 candidate, design_r27/pkg/pkg27: the SAME bits, faster on the Orin: the blur reads each source row once per block with
//   32-bit loads into shared memory and converts each byte to float once (sm_87 converts 16 values per clock per SM, the release kernel
//   converted every byte 5 times), rounds with clamp + magic-number add (rint(clamp(a)) == clamp(rint(a)), x + 1.5 * 2^23 rounds to
//   nearest even like rintf); blocks whose taps would leave the image keep the per-byte reflect-101 path. The remap reads its four
//   OpenCV weights from a 1024-entry table built once by fp_set_blur instead of recomputing them per pixel. Checked bit-exact against
//   the release kernels: design_r27/orin/fp_bench27.cu.)
//   fp_make_table  the float maps + ok mask -> the compact table the remap reads: pixel offset of the top-left neighbour (int32, -1 = not
//             ok) and the 1/32-px fractions fx | fy << 5 (uint16); built once at setup
#include <cuda_runtime.h>
#include <stdint.h>

#include "depth_estimation_ros2/fisheye_pieces.h"

namespace {

constexpr int R = 2;          // blur radius (5 taps)
constexpr int BT = 128, RY = 32;  // blur: 128 columns per block, 32 rows per block (round 27: was 64 rows per thread)

__constant__ float c_k[2 * R + 1];

__device__ __forceinline__ int reflect101(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i); }

// Reads through the read-only cache, so the source may be mapped host memory.
struct BlurBox {      // per camera: the image part the resampling reads (inclusive pixel ranges); outside it nothing is computed
  int x0[4], x1[4], y0[4], y1[4];
};

__device__ __forceinline__ uint32_t round_u8(float a) {          // == clamp(rintf(a), 0, 255) for every finite a
  return __float_as_uint(fminf(fmaxf(a, 0.f), 255.f) + 12582912.f) - 0x4B400000u;
}

// One block = BT output columns x RY rows of one camera; one thread per column keeps the last five horizontal sums in registers.
// Interior blocks: each source row segment (columns x0 - R .. x0 + BT - 1 + R) is read once with 32-bit loads (rows are 4-byte aligned:
// 3 W % 4 == 0 and the images are 4-byte aligned) and kept as floats in shared memory (double buffered: one barrier per row).
__global__ void __launch_bounds__(BT) blur_kernel(const uint8_t* __restrict__ src, uchar4* __restrict__ dst, int H, int W, BlurBox box) {
  constexpr int NF = 3 * (BT + 2 * R);
  __shared__ float sm[2][NF];
  const int k = blockIdx.z;
  const int bx0 = box.x0[k] + blockIdx.x * BT, y0 = box.y0[k] + blockIdx.y * RY;
  if (bx0 > box.x1[k] || y0 > box.y1[k]) return;                  // uniform per block
  const int x = bx0 + threadIdx.x;
  const bool act = x <= box.x1[k];
  const int xa1 = min(bx0 + BT - 1, box.x1[k]), ylast = min(y0 + RY - 1, box.y1[k]);
  const bool interior = bx0 - R >= 0 && xa1 + R < W && y0 - R >= 0 && ylast + R < H && (3 * W) % 4 == 0 &&
                        (reinterpret_cast<uintptr_t>(src) & 3) == 0;
  const uint8_t* s = src + k * static_cast<size_t>(H) * W * 3;
  uchar4* d = dst + k * static_cast<size_t>(H) * W;
  float h[2 * R + 1][3];
  if (!interior) {                                                 // border block: the release per-byte path (reflect 101)
    if (!act) return;
    int xs[2 * R + 1];
#pragma unroll
    for (int t = 0; t <= 2 * R; ++t) xs[t] = reflect101(x - R + t, W) * 3;
    auto hrow = [&](int y, float* o) {
      const uint8_t* r = s + static_cast<size_t>(reflect101(y, H)) * W * 3;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
      for (int t = 0; t <= 2 * R; ++t) {
        const uint8_t* p = r + xs[t];
        a0 = fmaf(c_k[t], static_cast<float>(__ldg(p)), a0);
        a1 = fmaf(c_k[t], static_cast<float>(__ldg(p + 1)), a1);
        a2 = fmaf(c_k[t], static_cast<float>(__ldg(p + 2)), a2);
      }
      o[0] = a0; o[1] = a1; o[2] = a2;
    };
#pragma unroll
    for (int t = 0; t < 2 * R; ++t) hrow(y0 - R + t, h[t]);
    for (int y = y0; y <= ylast; ++y) {
      hrow(y + R, h[2 * R]);
      uint32_t v[3];
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        float a = 0.f;
#pragma unroll
        for (int t = 0; t <= 2 * R; ++t) a = fmaf(c_k[t], h[t][c], a);
        v[c] = round_u8(a);
      }
      d[static_cast<size_t>(y) * W + x] = make_uchar4(v[0], v[1], v[2], 0);
#pragma unroll
      for (int t = 0; t < 2 * R; ++t) {
        h[t][0] = h[t + 1][0]; h[t][1] = h[t + 1][1]; h[t][2] = h[t + 1][2];
      }
    }
    return;
  }
  const int b0 = 3 * (bx0 - R), b1 = min(3 * (bx0 + BT + R), 3 * W);
  const int wb0 = b0 & ~3, nw = ((b1 + 3) & ~3) / 4 - wb0 / 4, sh = b0 - wb0;
  const uint32_t* rows32 = reinterpret_cast<const uint32_t*>(s);
  const int rw = 3 * W / 4;
  auto load = [&](int y, int buf) {
    if (static_cast<int>(threadIdx.x) < nw) {
      const uint32_t w = __ldg(rows32 + static_cast<size_t>(y) * rw + wb0 / 4 + threadIdx.x);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = 4 * static_cast<int>(threadIdx.x) + i - sh;
        if (j >= 0 && j < NF) sm[buf][j] = static_cast<float>((w >> (8 * i)) & 255u);
      }
    }
  };
  auto hrow = [&](int buf, float* o) {
    const float* r = sm[buf] + 3 * threadIdx.x;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
    for (int t = 0; t <= 2 * R; ++t) {
      a0 = fmaf(c_k[t], r[3 * t], a0);
      a1 = fmaf(c_k[t], r[3 * t + 1], a1);
      a2 = fmaf(c_k[t], r[3 * t + 2], a2);
    }
    o[0] = a0; o[1] = a1; o[2] = a2;
  };
  int buf = 0;
#pragma unroll
  for (int t = 0; t < 2 * R; ++t) {
    load(y0 - R + t, buf);
    __syncthreads();
    hrow(buf, h[t]);
    buf ^= 1;
  }
  for (int y = y0; y <= ylast; ++y) {
    load(y + R, buf);
    __syncthreads();
    hrow(buf, h[2 * R]);
    buf ^= 1;
    if (act) {
      uint32_t v[3];
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        float a = 0.f;
#pragma unroll
        for (int t = 0; t <= 2 * R; ++t) a = fmaf(c_k[t], h[t][c], a);
        v[c] = round_u8(a);
      }
      d[static_cast<size_t>(y) * W + x] = make_uchar4(v[0], v[1], v[2], 0);
    }
#pragma unroll
    for (int t = 0; t < 2 * R; ++t) {
      h[t][0] = h[t + 1][0]; h[t][1] = h[t + 1][1]; h[t][2] = h[t + 1][2];
    }
  }
}

__global__ void table_kernel(const float* __restrict__ mx, const float* __restrict__ my, const uint8_t* __restrict__ ok, int n, int W, int H,
                             int32_t* __restrict__ off, uint16_t* __restrict__ frac) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int ix = __float2int_rn(mx[i] * 32.f), iy = __float2int_rn(my[i] * 32.f);   // cvRound: half to even
  const int sx = ix >> 5, sy = iy >> 5;
  // ok pixels are at least 2 px inside the image (lens table rule), so all four neighbours exist
  const bool valid = ok[i] && sx >= 0 && sy >= 0 && sx + 1 < W && sy + 1 < H;
  off[i] = valid ? sy * W + sx : -1;
  frac[i] = static_cast<uint16_t>((ix & 31) | ((iy & 31) << 5));
}

// OpenCV's bilinear table (initInterTab2D, INTER_TAB_SIZE 32, INTER_REMAP_COEF_BITS 15): weights of (fx, fy) in 1/32, rounded, then
// corrected to sum to exactly 2^15; round 27: the 1024 weight sets are built once (wtab_kernel, from fp_set_blur) and looked up
__device__ int4 g_wtab[1024];

__global__ void wtab_kernel() {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= 1024) return;
  const int fx = f & 31, fy = f >> 5;
  const float ax = fx / 32.f, ay = fy / 32.f;
  const float wf[4] = {(1.f - ay) * (1.f - ax), (1.f - ay) * ax, ay * (1.f - ax), ay * ax};
  int w[4], sum = 0, lo = 0, hi = 0;
  for (int t = 0; t < 4; ++t) {
    w[t] = __float2int_rn(wf[t] * 32768.f);
    sum += w[t];
    if (w[t] < w[lo]) lo = t;
    else if (w[t] > w[hi]) hi = t;
  }
  if (sum < 32768) w[hi] += 32768 - sum;      // as initInterTab2D: a missing unit goes to the largest weight,
  else if (sum > 32768) w[lo] -= sum - 32768;  // an excess one comes off the smallest
  g_wtab[f] = make_int4(w[0], w[1], w[2], w[3]);
}

__global__ void remap_kernel(const uchar4* __restrict__ blurred, int H, int W, const int32_t* __restrict__ off, const uint16_t* __restrict__ frac,
                             int np, int swap_rb, uchar4* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
  if (i >= np) return;
  const size_t j = static_cast<size_t>(k) * np + i;
  const int o = __ldg(off + j);
  if (o < 0) {
    out[j] = make_uchar4(0, 0, 0, 0);
    return;
  }
  const int4 w = g_wtab[__ldg(frac + j)];
  const uchar4* b = blurred + static_cast<size_t>(k) * H * W + o;
  const uchar4 p00 = __ldg(b), p01 = __ldg(b + 1), p10 = __ldg(b + W), p11 = __ldg(b + W + 1);
  const int v0 = min(max((p00.x * w.x + p01.x * w.y + p10.x * w.z + p11.x * w.w + (1 << 14)) >> 15, 0), 255);
  const int v1 = min(max((p00.y * w.x + p01.y * w.y + p10.y * w.z + p11.y * w.w + (1 << 14)) >> 15, 0), 255);
  const int v2 = min(max((p00.z * w.x + p01.z * w.y + p10.z * w.z + p11.z * w.w + (1 << 14)) >> 15, 0), 255);
  out[j] = swap_rb ? make_uchar4(v2, v1, v0, 255) : make_uchar4(v0, v1, v2, 255);
}

}  // namespace

extern "C" {

int fp_set_blur(double sigma) {
  // cv::getGaussianKernel(5, sigma): exp(-x^2 / (2 sigma^2)) normalised to sum 1
  float k[2 * R + 1];
  double s = 0, t[2 * R + 1];
  for (int i = -R; i <= R; ++i) {
    t[i + R] = exp(-(i * i) / (2.0 * sigma * sigma));
    s += t[i + R];
  }
  for (int i = 0; i <= 2 * R; ++i) k[i] = static_cast<float>(t[i] / s);
  if (cudaMemcpyToSymbol(c_k, k, sizeof k) != cudaSuccess) return -1;
  wtab_kernel<<<4, 256>>>();                                       // round 27: the remap's weight table (once)
  return cudaDeviceSynchronize() == cudaSuccess ? 0 : -1;
}

int fp_blur_box(const void* src, void* dst4, int n, int H, int W, const int* box_xxyy, void* stream) {
  if (H < 3 || W < 3 || n < 1 || n > 4) return -1;
  BlurBox b;
  int bw = 1, bh = 1;
  for (int k = 0; k < 4; ++k) {
    const bool use = k < n;
    b.x0[k] = use ? (box_xxyy ? box_xxyy[4 * k] : 0) : 0;
    b.x1[k] = use ? (box_xxyy ? box_xxyy[4 * k + 1] : W - 1) : -1;
    b.y0[k] = use ? (box_xxyy ? box_xxyy[4 * k + 2] : 0) : 0;
    b.y1[k] = use ? (box_xxyy ? box_xxyy[4 * k + 3] : H - 1) : -1;
    if (use) {
      if (b.x0[k] < 0 || b.y0[k] < 0 || b.x1[k] >= W || b.y1[k] >= H || b.x1[k] < b.x0[k] || b.y1[k] < b.y0[k]) return -1;
      bw = b.x1[k] - b.x0[k] + 1 > bw ? b.x1[k] - b.x0[k] + 1 : bw;
      bh = b.y1[k] - b.y0[k] + 1 > bh ? b.y1[k] - b.y0[k] + 1 : bh;
    }
  }
  dim3 blk(BT), grd((bw + BT - 1) / BT, (bh + RY - 1) / RY, n);
  blur_kernel<<<grd, blk, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const uint8_t*>(src), static_cast<uchar4*>(dst4), H, W, b);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int fp_blur(const void* src, void* dst4, int n, int H, int W, void* stream) { return fp_blur_box(src, dst4, n, H, W, nullptr, stream); }

int fp_make_table(const float* map_x, const float* map_y, const uint8_t* ok, int n, int H, int W, void* off, void* frac) {
  table_kernel<<<(n + 255) / 256, 256>>>(map_x, map_y, ok, n, W, H, static_cast<int32_t*>(off), static_cast<uint16_t*>(frac));
  return cudaDeviceSynchronize() == cudaSuccess ? 0 : -1;
}

int fp_remap(const void* blurred4, int n, int H, int W, const void* off, const void* frac, int np, int swap_rb, void* pieces, void* stream) {
  dim3 blk(256), grd((np + 255) / 256, n);
  remap_kernel<<<grd, blk, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const uchar4*>(blurred4), H, W, static_cast<const int32_t*>(off),
                                                                   static_cast<const uint16_t*>(frac), np, swap_rb, static_cast<uchar4*>(pieces));
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

const char* fp_last_error(void) { return cudaGetErrorString(cudaGetLastError()); }

}  // extern "C"
