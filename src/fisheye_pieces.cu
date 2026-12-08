// fisheye_pieces.cu - the four fisheye images -> the network's RGBA sphere pieces, on the GPU.
//
//   fp_blur   Gaussian blur (5 x 5, sigma 0.7, separable, BORDER_REFLECT_101) of n interleaved 8-bit 3-channel images, rounded to uint8 and
//             written as 4-byte pixels (B, G, R, 0) (cv::GaussianBlur(img, (0, 0), 0.7) up to rare 1-level differences: OpenCV blurs 8-bit
//             images in fixed point)
//   fp_remap  per piece pixel: bilinear sample of the blurred image at the table position with OpenCV's fixed-point scheme (positions rounded
//             to 1/32 px, integer weights summing to 2^15), channels swapped BGR -> RGB (or kept), alpha = 255 where the lens table says ok;
//             pixels that are not ok are 0 in all four channels (= cv::remap(INTER_LINEAR) + cvtColor + mask on the CPU)
//   fp_make_table  the float maps + ok mask -> the compact table the remap reads: pixel offset of the top-left neighbour (int32, -1 = not
//             ok) and the 1/32-px fractions fx | fy << 5 (uint16); built once at setup
#include <cuda_runtime.h>
#include <stdint.h>

#include "depth_estimation_ros2/fisheye_pieces.h"

namespace {

constexpr int R = 2;          // blur radius (5 taps)
constexpr int BT = 128, RY = 64;  // blur: 128 columns per block, 64 rows per thread

__constant__ float c_k[2 * R + 1];

__device__ __forceinline__ int reflect101(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i); }

// One thread per column strip of RY output rows: the horizontal pass of each source row once, the last five kept in registers for the
// vertical pass (no shared memory, no barriers). Reads through the read-only cache, so the source may be mapped host memory.
struct BlurBox {      // per camera: the image part the resampling reads (inclusive pixel ranges); outside it nothing is computed
  int x0[4], x1[4], y0[4], y1[4];
};

__global__ void __launch_bounds__(BT) blur_kernel(const uint8_t* __restrict__ src, uchar4* __restrict__ dst, int H, int W, BlurBox box) {
  const int k = blockIdx.z;
  const int x = box.x0[k] + blockIdx.x * BT + threadIdx.x, y0 = box.y0[k] + blockIdx.y * RY;
  if (x > box.x1[k] || y0 > box.y1[k]) return;
  const uint8_t* s = src + k * static_cast<size_t>(H) * W * 3;
  int xs[2 * R + 1];
#pragma unroll
  for (int t = 0; t <= 2 * R; ++t) xs[t] = reflect101(x - R + t, W) * 3;
  float h[2 * R + 1][3];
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
  uchar4* d = dst + k * static_cast<size_t>(H) * W;
#pragma unroll 4
  for (int r = 0; r < RY; ++r) {
    const int y = y0 + r;
    if (y > box.y1[k]) break;
    hrow(y + R, h[2 * R]);
    uint8_t v[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float a = 0.f;
#pragma unroll
      for (int t = 0; t <= 2 * R; ++t) a = fmaf(c_k[t], h[t][c], a);
      v[c] = static_cast<uint8_t>(fminf(fmaxf(rintf(a), 0.f), 255.f));
    }
    d[static_cast<size_t>(y) * W + x] = make_uchar4(v[0], v[1], v[2], 0);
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
// corrected to sum to exactly 2^15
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
  const int f = __ldg(frac + j), fx = f & 31, fy = f >> 5;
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
  const uchar4* b = blurred + static_cast<size_t>(k) * H * W + o;
  const uchar4 p00 = __ldg(b), p01 = __ldg(b + 1), p10 = __ldg(b + W), p11 = __ldg(b + W + 1);
  const int v0 = min(max((p00.x * w[0] + p01.x * w[1] + p10.x * w[2] + p11.x * w[3] + (1 << 14)) >> 15, 0), 255);
  const int v1 = min(max((p00.y * w[0] + p01.y * w[1] + p10.y * w[2] + p11.y * w[3] + (1 << 14)) >> 15, 0), 255);
  const int v2 = min(max((p00.z * w[0] + p01.z * w[1] + p10.z * w[2] + p11.z * w[3] + (1 << 14)) >> 15, 0), 255);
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
  return cudaMemcpyToSymbol(c_k, k, sizeof k) == cudaSuccess ? 0 : -1;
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
