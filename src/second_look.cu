// See include/depth_estimation_ros2/second_look.h.
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#include <cstdio>

#include "depth_estimation_ros2/second_look.h"

namespace {
char g_err[256] = "";
int Fail(const char* m) { snprintf(g_err, sizeof g_err, "%s", m); return -1; }
int Status(const char* w) {
  const cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return 0;
  snprintf(g_err, sizeof g_err, "%s: %s", w, cudaGetErrorString(e));
  return -1;
}

constexpr int kCX = 256, kW = 256;                       // columns of a picture in cells (2 native columns each) = columns of the grid behind the head
// ncy = its rows in cells (4 rows each; 112): the picture has 4 ncy rows, the grid 2 ncy, the look covers 2 ncy rows of the picture = ncy of the grid
constexpr int kEdge = 8;                                 // rows of the look that are not used at an inner border
constexpr int kStep = 8, kMaxRows = 512;                 // the places: every 8th row; the most rows of the grid that sl_choose takes

// ------------------------------------------------------------------------------------------------------ the pictures --
// One thread per cell: 4 enlarged rows from 6 native ones, which lie in two cells above each other. Bicubic (a = -.75) at a quarter and three
// quarters between two rows: weights in 1/256, exact in integers.
__global__ void sl_image_kernel(uint4* lr, const int* __restrict__ place, int pairs, int ncy) {
  const int cx = blockIdx.x * blockDim.x + threadIdx.x, cy = blockIdx.y * blockDim.y + threadIdx.y, side = blockIdx.z;
  const size_t cells = static_cast<size_t>(ncy) * kCX;
  const uint4* img = lr + 2 * cells * (place[0] + side * pairs);
  const int first = place[1] + 2 * cy - 2, c0 = first >> 2;
  uint32_t w[2][6];                                                         // [cell][2 colour + upper / lower two rows]: row, column = bytes 2 row + column
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint4* p = img + 2 * (static_cast<size_t>(min(max(c0 + j, 0), ncy - 1)) * kCX + cx);
    const uint4 a = p[0], b = p[1];
    w[j][0] = a.x; w[j][1] = a.y; w[j][2] = a.z; w[j][3] = a.w; w[j][4] = b.x; w[j][5] = b.y;
  }
  uint32_t row[6][3];                                                       // two pixels of a native row (the picture's edge rows repeated)
#pragma unroll
  for (int t = 0; t < 6; ++t) {
    const int r = min(max(first + t, 0), 4 * ncy - 1);
    const bool second = (r >> 2) != c0, low = (r & 2) != 0;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const uint32_t x = second ? (low ? w[1][2 * c + 1] : w[1][2 * c]) : (low ? w[0][2 * c + 1] : w[0][2 * c]);
      row[t][c] = ((x ^ 0x80808080u) >> (16 * (r & 1))) & 0xffffu;
    }
  }
  uint32_t o[6] = {0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int t = (i >> 1) + (i & 1), wa = (i & 1) ? -27 : -9, wb = (i & 1) ? 225 : 67, wc = (i & 1) ? 67 : 225, wd = (i & 1) ? -9 : -27;
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        auto px = [&](int q) { return static_cast<int>((row[q][c] >> (8 * k)) & 255u); };
        const int v = min(max((wa * px(t) + wb * px(t + 1) + wc * px(t + 2) + wd * px(t + 3) + 128) >> 8, 0), 255);
        o[2 * c + (i >> 1)] |= static_cast<uint32_t>(v) << (16 * (i & 1) + 8 * k);
      }
  }
  uint4* out = lr + 2 * (cells * (pairs - 1 + side * pairs) + static_cast<size_t>(cy) * kCX + cx);
  out[0] = make_uint4(o[0] ^ 0x80808080u, o[1] ^ 0x80808080u, o[2] ^ 0x80808080u, o[3] ^ 0x80808080u);
  out[1] = make_uint4(o[4] ^ 0x80808080u, o[5] ^ 0x80808080u, 0u, 0u);
}

// ------------------------------------------------------------------------------------------------------ thin near things --
// Blocks of 32 x 16 pixels with 8 pixels around them in shared memory: least of 9 x 9, then largest of 9 x 9 of that (outside the picture: ignored)
constexpr int kR = 4, kBX = 32, kBY = 16, kSX = kBX + 4 * kR, kSY = kBY + 4 * kR, kT = kBX * kBY;
template <bool LEAST>
__device__ __forceinline__ float pass(const float (&s)[kSY][kSX], int y, int x, bool along) {
  float m = LEAST ? FLT_MAX : -FLT_MAX;
  const int at = along ? x : y, end = along ? kSX - 1 : kSY - 1;
  for (int k = max(at - kR, 0); k <= min(at + kR, end); ++k) {
    const float v = along ? s[y][k] : s[k][x];
    m = LEAST ? fminf(m, v) : fmaxf(m, v);
  }
  return m;
}
__global__ void __launch_bounds__(kT) sl_thin_kernel(const float* __restrict__ disp, const uint8_t* __restrict__ vl, int h, float d_min, float d_full, float* __restrict__ rows) {
  __shared__ float a[kSY][kSX], b[kSY][kSX];
  const int tid = threadIdx.x, x0 = blockIdx.x * kBX - 2 * kR, y0 = blockIdx.y * kBY - 2 * kR;
  const size_t pair = static_cast<size_t>(blockIdx.z) * h * kW;
  const float* D = disp + pair;
  auto inside = [&](int y, int x) { return y + y0 >= 0 && y + y0 < h && x + x0 >= 0 && x + x0 < kW; };
  for (int i = tid; i < kSX * kSY; i += kT) { const int y = i / kSX, x = i % kSX; a[y][x] = inside(y, x) ? D[(y + y0) * kW + x + x0] : FLT_MAX; }
  __syncthreads();
  for (int i = tid; i < kSX * kSY; i += kT) { const int y = i / kSX, x = i % kSX; b[y][x] = pass<true>(a, y, x, true); }
  __syncthreads();
  for (int i = tid; i < kSX * kSY; i += kT) { const int y = i / kSX, x = i % kSX; a[y][x] = inside(y, x) ? pass<true>(b, y, x, false) : -FLT_MAX; }
  __syncthreads();
  for (int i = tid; i < kSX * kSY; i += kT) { const int y = i / kSX, x = i % kSX; b[y][x] = pass<false>(a, y, x, true); }
  __syncthreads();
  const int y = tid / kBX, x = tid % kBX, gy = blockIdx.y * kBY + y, gx = blockIdx.x * kBX + x;
  const size_t at = static_cast<size_t>(gy) * kW + gx;
  const float open = pass<false>(b, y + 2 * kR, x + 2 * kR, false), d = D[at];
  const bool thin = d - open > fmaxf(.75f, .15f * open) && d >= d_min && vl[pair + at] && gx >= 4 && gx >= d + 1.5f;
  __syncthreads();
  a[y][x] = thin ? fminf(fmaxf(d / d_full, .25f), 1.f) : 0.f;
  __syncthreads();
  if (tid < kBY) {
    float s = 0.f;
    for (int k = 0; k < kBX; ++k) s += a[tid][k];
    rows[(blockIdx.z * h + blockIdx.y * kBY + tid) * (kW / kBX) + blockIdx.x] = s;
  }
}

// ---------------------------------------------------------------------------------------------------------- the merge --
__global__ void sl_merge_kernel(float* disp, float* occ, float* conf, const int* __restrict__ place, int pairs, int h, float tmin, float tkeep, float dmax) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = i / kW, x = i - r * kW, y0 = place[1];
  if (i >= h / 2 * kW || !place[2]) return;
  const size_t at = static_cast<size_t>(place[0] * h + y0 / 2 + r) * kW + x, look = static_cast<size_t>((pairs - 1) * h + 2 * r) * kW + x;
  if ((2 * r < kEdge && y0 > 0) || (2 * r >= h - kEdge && y0 < h)) return;
  size_t best = 0;
  float d = 0.f;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const size_t o = look + e * kW;
    const float v = disp[o];
    if (occ[o] * conf[o] >= tmin && v > d && x >= v) { d = v; best = o; }
  }
  if (d <= 0.f || d > dmax) return;
  // The first look keeps a trusted reading unless the look finds something in front of it, nearer by a factor of 1.3 (less than that is the same
  // surface read too near, a ghost), and an uncertain one that is more than 10 % nearer: the cloud rule makes a point of it, which must not be lost.
  const float t = occ[at] * conf[at];
  if (t >= tmin ? d <= 1.3f * disp[at] : t >= tkeep && d < 0.9f * disp[at]) return;
  disp[at] = d; occ[at] = occ[best]; conf[at] = conf[best];
}
}  // namespace

extern "C" {

const char* sl_last_error(void) { return g_err; }

int sl_image(void* lr, const void* place, int pairs, int ncy, void* stream) {
  if (!lr || !place || pairs < 2 || ncy < 8 || ncy % 8 != 0) return Fail("sl_image: invalid argument");
  sl_image_kernel<<<dim3(kCX / 32, ncy / 8, 2), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(static_cast<uint4*>(lr), static_cast<const int*>(place), pairs, ncy);
  return Status("sl_image_kernel");
}
int sl_thin(const void* disp, const void* vl, int ncy, float d_min, float d_full, void* rows, void* stream) {
  if (!disp || !vl || !rows || ncy < 8 || ncy % 8 != 0) return Fail("sl_thin: invalid argument");
  sl_thin_kernel<<<dim3(kW / kBX, 2 * ncy / kBY, 4), kT, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const float*>(disp), static_cast<const uint8_t*>(vl), 2 * ncy, d_min, d_full, static_cast<float*>(rows));
  return Status("sl_thin_kernel");
}
int sl_merge(void* disp, void* occ, void* conf, const void* place, int pairs, int ncy, float trust_min, float trust_keep, float d_max, void* stream) {
  if (!disp || !occ || !conf || !place || pairs < 2 || ncy < 8) return Fail("sl_merge: invalid argument");
  sl_merge_kernel<<<(ncy * kW + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<float*>(disp), static_cast<float*>(occ), static_cast<float*>(conf), static_cast<const int*>(place),
                                                                                   pairs, 2 * ncy, trust_min, trust_keep, d_max);
  return Status("sl_merge_kernel");
}

void sl_choose(const float* rows, int ncy, int* place) {
  const int h = 2 * ncy <= kMaxRows ? 2 * ncy : kMaxRows;
  float best = 0.f;
  for (int p = 0; p < 4; ++p) {
    float sum[kMaxRows + 1] = {0.f};
    for (int y = 0; y < h; ++y) {
      float s = 0.f;
      for (int k = 0; k < kW / kBX; ++k) s += rows[(p * h + y) * (kW / kBX) + k];
      sum[y + 1] = sum[y] + s;
    }
    for (int y = 0; y <= h; y += kStep) {                                    // grid rows y / 2 .. y / 2 + ncy - 1; 4 at an inner border do not count
      const int lo = y > 0 ? y / 2 + 4 : 0, hi = y < h ? (y + h) / 2 - 4 : h;
      const float s = sum[hi] - sum[lo];
      if (s > best) { best = s; place[0] = p; place[1] = y; }
    }
  }
  place[2] = best >= 2.f;                                                    // (else the place of the last set stays, and its readings are not used)
}

}  // extern "C"
