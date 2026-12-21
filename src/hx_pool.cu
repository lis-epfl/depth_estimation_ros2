// Round 36: see hx_pool.h.
#include <cuda_runtime.h>

#include <cstdio>

#include "hx_pool.h"

namespace {
char g_err[200] = "";

__global__ void hx_pool_kernel(int n, int H, int W, int Wx, float rpxr, float rpxrx, float tmin, const float* __restrict__ dx, const float* __restrict__ ox,
                               const float* __restrict__ cx, float* __restrict__ d, float* __restrict__ o, float* __restrict__ c, unsigned char* __restrict__ vl) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, p = blockIdx.z;
  if (x >= W || y >= H || p >= n) return;
  const float ratio = rpxrx / rpxr;                                             // fine columns per column
  const float xc = (x - 0.5f * (W - 1)) * ratio + 0.5f * (Wx - 1);              // the pixel's centre, in fine columns
  const int j0 = (int)ceilf(xc - 0.5f * ratio - 1e-4f), j1 = (int)ceilf(xc + 0.5f * ratio - 1e-4f) - 1;
  const size_t at = ((size_t)p * H + y) * W + x, rowx = ((size_t)p * H + y) * Wx;
  float best = -1.f, bd = 0.f, bo = 0.f, bc = 0.f;
  for (int j = max(j0, 0); j <= min(j1, Wx - 1); ++j) {
    const float dj = dx[rowx + j], oj = ox[rowx + j], cj = cx[rowx + j], t = oj * cj;
    const float key = t >= tmin ? 1000.f + dj : t;
    if (key > best) { best = key; bd = dj; bo = oj; bc = cj; }
  }
  if (best < 0.f) {                                                             // outside the fine-column grid
    d[at] = 0.f; o[at] = 0.f; c[at] = 0.f; vl[at] = 0;
    return;
  }
  d[at] = bd / ratio; o[at] = bo; c[at] = bc;
}
}  // namespace

extern "C" {
const char* hx_pool_error() { return g_err; }

int hx_pool(int n, int H, int W, int Wx, float rpxr, float rpxrx, float trust_min, const float* dx, const float* ox, const float* cx, float* d, float* o,
            float* c, unsigned char* vl, void* stream) {
  const dim3 blk(32, 8), grd((W + 31) / 32, (H + 7) / 8, n);
  hx_pool_kernel<<<grd, blk, 0, (cudaStream_t)stream>>>(n, H, W, Wx, rpxr, rpxrx, trust_min, dx, ox, cx, d, o, c, vl);
  const cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return 0;
  snprintf(g_err, sizeof g_err, "hx_pool: %s", cudaGetErrorString(e));
  return -1;
}
}
