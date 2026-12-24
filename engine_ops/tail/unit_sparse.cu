// Launches of the recurrent unit with 2:4 sparse weights (tail_recurrent_unit_sparse.cuh): node of kind 5 with the attribute hs = 1; features in int8 C/32 only
#include "tail_recurrent_unit_sparse.cuh"
#include "tail.h"
using namespace sa;
constexpr size_t SR_ = static_cast<size_t>(ST_SHARED_GROUPS(2 * GSL::WH + GS_W, GSL::END)) * 512, SZQ = static_cast<size_t>(ST_SHARED_GROUPS(2 * GSL::WH + GS_W, 2 * GSL::END)) * 512; constexpr int HWS = ROWS0 * 128;
int st_gru_sparse_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
  lim(k_gru_s<0, I8C32, ROWS0, 128>, SR_); lim(k_gru_s<1, I8C32, ROWS0, 128>, SZQ); lim(k_gru_s<2, I8C32, ROWS0, 128>, SR_); lim(k_gru_s<3, I8C32, ROWS0, 128>, SZQ); lim(k_gru_s<3, F16HWC, ROWS0, 128>, SZQ);
  return static_cast<int>(e);
}
int st_gru_sparse_weight_bytes() { return GSL::ALL * 512; }
extern "C" int st_gru_sparse(const void* h, const void* x, void* out, int fx, int fo, float sx, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  if (fx != I8C32) return -1;
  const size_t B = static_cast<size_t>(N) * HWS * 128; char *rh = static_cast<char*>(ws), *h1 = rh + B, *o = static_cast<char*>(out); const char *hc = static_cast<const char*>(h), *xc = static_cast<const char*>(x); const uint4* w = static_cast<const uint4*>(wt); constexpr int b = 32 * GS_W;
  k_gru_s<0, I8C32, ROWS0, 128><<<sms, b, SR_, st>>>(hc, xc, nullptr, rh, sx, 1.f, w, N); k_gru_s<1, I8C32, ROWS0, 128><<<sms, b, SZQ, st>>>(hc, xc, rh, h1, sx, 1.f, w, N); k_gru_s<2, I8C32, ROWS0, 128><<<sms, b, SR_, st>>>(h1, xc, nullptr, rh, sx, 1.f, w, N);
  if (fo == I8C32) k_gru_s<3, I8C32, ROWS0, 128><<<sms, b, SZQ, st>>>(h1, xc, rh, o, sx, so, w, N); else k_gru_s<3, F16HWC, ROWS0, 128><<<sms, b, SZQ, st>>>(h1, xc, rh, o, sx, so, w, N);
  return static_cast<int>(cudaGetLastError());
}
