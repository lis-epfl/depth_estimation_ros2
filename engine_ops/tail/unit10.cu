// Launches of the 1 x 1 branch of the refiner's residual blocks (tail_skip_branch.cuh), levels 0 (ROWS0 x 128) and 1 (ROWS1 x 64) of the U-Net
#include "tail_skip_branch.cuh"
#include "tail.h"
using namespace sa;
constexpr int JK = 32 * SG_W; constexpr size_t SK = static_cast<size_t>(ST_SHARED_GROUPS(SB::WC + SG_W, SB::END) + 4) * 512;
namespace {
template <int D> __global__ void k_zero_(int* p) { if (!threadIdx.x) *p = 0; }
template <int D> __global__ void k_max_(const half2* x, int* mx, int n) {             // n = number of pairs
  half2 m = h2(0u); for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) m = __hmax2(m, __habs2(x[i]));
  float v = fmaxf(__low2float(m), __high2float(m)); UNROLL for (int k = 16; k; k >>= 1) v = fmaxf(v, sx(v, k)); if (!(threadIdx.x & 31)) atomicMax(mx, __float_as_int(v));
}
template <int H, int W> int init_() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SK)); };
  lim(k_skip<I8C32, false, H, W>); lim(k_skip<I8C32, true, H, W>); lim(k_skip<F16HWC, false, H, W>); lim(k_skip<F16HWC, true, H, W>); return static_cast<int>(e);
}
template <int H, int W> int run_(const void* x, const void* y, void* o, void* op, int f, float sx, float sy, float so, float sp, const uint4* w, char* p, int N, int sms, cudaStream_t st) {
  const size_t n = static_cast<size_t>(N) * H * W; const char *q = static_cast<const char*>(x), *yc = static_cast<const char*>(y); char *oc = static_cast<char*>(o), *pc = static_cast<char*>(op); int* mx = nullptr;
  if (f == F16HWC) { mx = reinterpret_cast<int*>(p + 128 * n); k_zero_<0><<<1, 32, 0, st>>>(mx); k_max_<0><<<256, 256, 0, st>>>(static_cast<const half2*>(x), mx, static_cast<int>(64 * n)); k_skip_q<H, W><<<static_cast<unsigned>(n / 32), 128, 0, st>>>(x, mx, p); q = p; }
  if (f == I8C32) { if (op) k_skip<I8C32, true, H, W><<<sms, JK, SK, st>>>(q, sx, mx, yc, sy, oc, pc, so, sp, w, N); else k_skip<I8C32, false, H, W><<<sms, JK, SK, st>>>(q, sx, mx, yc, sy, oc, pc, so, sp, w, N); }
  else { if (op) k_skip<F16HWC, true, H, W><<<sms, JK, SK, st>>>(q, sx, mx, yc, sy, oc, pc, so, sp, w, N); else k_skip<F16HWC, false, H, W><<<sms, JK, SK, st>>>(q, sx, mx, yc, sy, oc, pc, so, sp, w, N); }
  return static_cast<int>(cudaGetLastError());
}
}  // namespace
int st_skip_init() { const int e = init_<ROWS0, 128>(); return e ? e : init_<ROWS1, 64>(); }
int st_skip_weight_bytes() { return SB::END * 512; }
size_t st_skip_workspace_bytes(int N, int H) { return static_cast<size_t>(N) * H * (H == ROWS0 ? 128 : 64) * 128 + 512; }
extern "C" int st_skip(const void* x, const void* y, void* o, void* op, int f, float sx, float sy, float so, float sp, const void* wt, void* ws, int N, int H, int sms, cudaStream_t st) {
  return H == ROWS0 ? run_<ROWS0, 128>(x, y, o, op, f, sx, sy, so, sp, static_cast<const uint4*>(wt), static_cast<char*>(ws), N, sms, st) : run_<ROWS1, 64>(x, y, o, op, f, sx, sy, so, sp, static_cast<const uint4*>(wt), static_cast<char*>(ws), N, sms, st);
}
