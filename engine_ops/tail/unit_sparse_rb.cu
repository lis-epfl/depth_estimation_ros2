// Launches of the residual blocks with 64 channels for 2:4 sparse 3 x 3 weights (tail_pyramid_block_sparse.cuh): node of kind 10 whose weight stream has the size of the sparse form
#include "tail_pyramid_block_sparse.cuh"
#include "tail.h"
using namespace sa;
constexpr int JB = 32 * SG_W;
constexpr size_t SJ0 = static_cast<size_t>(ST_SHARED_GROUPS(RBS::WC + SG_W, RBS::END)) * 512, SJ1 = SJ0 + 512;
namespace {
template <int H, int W> int init_() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
  lim(k_rbs0<H, W>, SJ0); lim(k_rbs1<I8C32, 0, H, W>, SJ1); lim(k_rbs1<I8C32, I8C32, H, W>, SJ1); lim(k_rbs1<I8C32, F16HWC, H, W>, SJ1); lim(k_rbs1<F16HWC, 0, H, W>, SJ1); lim(k_rbs1<F16HWC, I8C32, H, W>, SJ1); lim(k_rbs1<F16HWC, F16HWC, H, W>, SJ1); return static_cast<int>(e);
}
template <int H, int W> int run_(const void* x, void* y, void* yp, int fx, int fy, int fp, float s, float so, float sp, const uint4* w, char* p, int N, int sms, cudaStream_t st) {
  const size_t n = static_cast<size_t>(N) * H * W; char *a = p, *b = a + 64 * n; const char* q = static_cast<const char*>(x); int* mx = nullptr;
  if (fx == F16HWC) {
    char* c = b + 64 * n; mx = reinterpret_cast<int*>(c + 64 * n); k_rb_zero<0><<<1, 32, 0, st>>>(mx); k_rb_max<0><<<256, 256, 0, st>>>(static_cast<const half2*>(x), mx, static_cast<int>(32 * n)); k_rb_q<H, W><<<static_cast<unsigned>(n / 32), 128, 0, st>>>(x, mx, c); q = c;
  }
  k_rbs0<H, W><<<sms, JB, SJ0, st>>>(q, s, mx, a, b, w, N); w += RBS::END * 32; char *o = static_cast<char*>(y), *op = static_cast<char*>(yp);
#define GO(FO, FP) k_rbs1<FO, FP, H, W><<<sms, JB, SJ1, st>>>(a, b, o, op, so, sp, w, N)
  if (fy == I8C32) { if (!op) GO(I8C32, 0); else if (fp == I8C32) GO(I8C32, I8C32); else GO(I8C32, F16HWC); } else { if (!op) GO(F16HWC, 0); else if (fp == I8C32) GO(F16HWC, I8C32); else GO(F16HWC, F16HWC); }
#undef GO
  return static_cast<int>(cudaGetLastError());
}
}  // namespace
int st_rb_sparse_init() { const int e = init_<ROWS0, 128>(); return e ? e : init_<ROWS1, 64>(); }
extern "C" int st_rb_sparse_weight_bytes() { return 2 * RBS::END * 512; }
extern "C" int st_rb_sparse(const void* x, void* y, void* yp, int fx, int fy, int fp, float s, float so, float sp, const void* wt, void* ws, int N, int H, int sms, cudaStream_t st) {
  return H == ROWS0 ? run_<ROWS0, 128>(x, y, yp, fx, fy, fp, s, so, sp, static_cast<const uint4*>(wt), static_cast<char*>(ws), N, sms, st) : run_<ROWS1, 64>(x, y, yp, fx, fy, fp, s, so, sp, static_cast<const uint4*>(wt), static_cast<char*>(ws), N, sms, st);
}
