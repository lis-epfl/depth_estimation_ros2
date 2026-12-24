// Launches of the recurrent unit (tail_recurrent_unit.cuh) and of the residual blocks (tail_residual_block.cuh)
#include "tail_residual_block.cuh"
#include "tail.h"
using namespace sa;
constexpr size_t SH_G = static_cast<size_t>(ST_SHARED_GROUPS(GL::WH + SG_W, GL::END)) * 512, SH_S = static_cast<size_t>(ST_SHARED_GROUPS(SL::WC + SG_W, SL::END)) * 512; constexpr int HW0 = ROWS0 * 128, BT = 32 * SG_W;
int st_gru_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
#define L_(PC) lim(k_gru<0, PC, I8C32, ROWS0, 128>, SH_G); lim(k_gru<1, PC, I8C32, ROWS0, 128>, SH_G); lim(k_gru<2, PC, I8C32, ROWS0, 128>, SH_G); lim(k_gru<3, PC, F16HWC, ROWS0, 128>, SH_G); lim(k_gru<3, PC, I8C32, ROWS0, 128>, SH_G);
  L_(true) L_(false)
  lim(k_gru1<0, I8C32, ROWS0, 128>, SH_G); lim(k_gru1<1, I8C32, ROWS0, 128>, SH_G); lim(k_gru1<2, I8C32, ROWS0, 128>, SH_G); lim(k_gru1<3, I8C32, ROWS0, 128>, SH_G); lim(k_gru1<3, F16HWC, ROWS0, 128>, SH_G);
#undef L_
  lim(k_res<0, I8C32, 1, ROWS0, 128>, SH_S); lim(k_res<0, I8C32, 2, ROWS0, 128>, SH_S); lim(k_res<1, F16HWC, 1, ROWS0, 128>, SH_S); lim(k_res<1, I8C32, 1, ROWS0, 128>, SH_S); lim(k_res<1, Q8S, 1, ROWS0, 128>, SH_S);
  return static_cast<int>(e);
}
int st_gru_weight_bytes(int kind) { return (kind == ST_RES ? SL::ALL : GL::ALL) * 512; }
size_t st_gru_workspace_bytes(int kind, int N) { return static_cast<size_t>(N) * HW0 * (kind == ST_RES ? 3 * 132 : 4 * 128 + 4); }
static const float* steps_of(const void* q, int N) { return reinterpret_cast<const float*>(static_cast<const char*>(q) + static_cast<size_t>(N) * HW0 * 128); }          // of a Q8S tensor
template <bool PC> static int go(const char* h, const char* x, const float* sx, float xs, char* z, char* rh, char* h1, char* out, int fo, float so, const uint4* w, int N, int sms, cudaStream_t st) {
  const int nb = sms & ~1, b = BT;                          // even number of blocks: half of them z, half r h
  k_gru<0, PC, I8C32, ROWS0, 128><<<nb, b, SH_G, st>>>(h, x, sx, xs, h, nullptr, z, rh, 1.f, w, N); k_gru<1, PC, I8C32, ROWS0, 128><<<nb, b, SH_G, st>>>(rh, x, sx, xs, h, z, h1, nullptr, 1.f, w, N);
  k_gru<2, PC, I8C32, ROWS0, 128><<<nb, b, SH_G, st>>>(h1, x, sx, xs, h1, nullptr, z, rh, 1.f, w, N);
  if (fo == I8C32) k_gru<3, PC, I8C32, ROWS0, 128><<<nb, b, SH_G, st>>>(rh, x, sx, xs, h1, z, out, nullptr, so, w, N); else k_gru<3, PC, F16HWC, ROWS0, 128><<<nb, b, SH_G, st>>>(rh, x, sx, xs, h1, z, out, nullptr, so, w, N);
  return static_cast<int>(cudaGetLastError());
}
extern "C" int st_gru(const void* h, const void* x, void* out, int fx, int fo, float sx, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const size_t B = static_cast<size_t>(N) * HW0 * 128; char* p = static_cast<char*>(ws); char *z = p, *rh = p + B, *h1 = p + 2 * B, *xq = p + 3 * B; float* sp = reinterpret_cast<float*>(p + 4 * B);
  const char *hc = static_cast<const char*>(h), *xc = static_cast<const char*>(x); const uint4* w = static_cast<const uint4*>(wt); char* o = static_cast<char*>(out);
  if (fx == I8C32) {                                          // one step for all cells of x: everything in integer sums
    const int nb = sms & ~1;
    k_gru1<0, I8C32, ROWS0, 128><<<nb, BT, SH_G, st>>>(hc, xc, sx, hc, nullptr, z, rh, 1.f, w, N); k_gru1<1, I8C32, ROWS0, 128><<<nb, BT, SH_G, st>>>(rh, xc, sx, hc, z, h1, nullptr, 1.f, w, N);
    k_gru1<2, I8C32, ROWS0, 128><<<nb, BT, SH_G, st>>>(h1, xc, sx, h1, nullptr, z, rh, 1.f, w, N);
    if (fo == I8C32) k_gru1<3, I8C32, ROWS0, 128><<<nb, BT, SH_G, st>>>(rh, xc, sx, h1, z, o, nullptr, so, w, N); else k_gru1<3, F16HWC, ROWS0, 128><<<nb, BT, SH_G, st>>>(rh, xc, sx, h1, z, o, nullptr, so, w, N);
    return static_cast<int>(cudaGetLastError());
  }
  if (fx == Q8S) return go<true>(hc, xc, steps_of(x, N), 1.f, z, rh, h1, o, fo, so, w, N, sms, st);
  k_gru_x<ROWS0, 128><<<N * HW0 / 64, 128, 0, st>>>(x, xq, sp); return go<true>(hc, xq, sp, 1.f, z, rh, h1, o, fo, so, w, N, sms, st);
}
extern "C" int st_res(const void* x, void* out, int fx, int fo, float sx, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const size_t B = static_cast<size_t>(N) * HW0 * 128, n = static_cast<size_t>(N) * HW0; char* p = static_cast<char*>(ws); char *q = p, *h1 = p + B, *h2 = p + 2 * B; float *s = reinterpret_cast<float*>(p + 3 * B), *s1 = s + n, *s2 = s1 + n;
  const uint4* w = static_cast<const uint4*>(wt); const char* a = q; const float* sa_ = s; char* o = static_cast<char*>(out); float* so_ = const_cast<float*>(steps_of(out, N));
  if (fx == F16HWC) k_gru_x<ROWS0, 128><<<N * HW0 / 64, 128, 0, st>>>(x, q, s); else { a = static_cast<const char*>(x); if (fx == Q8S || fx == Q8S2) sa_ = steps_of(x, N); else k_steps<0><<<static_cast<int>(n / 256), 256, 0, st>>>(s, sx, static_cast<int>(n)); }
  if (fx == Q8S2) k_res<0, I8C32, 2, ROWS0, 128><<<sms, BT, SH_S, st>>>(a, sa_, a, sa_, h1, s1, h2, s2, 1.f, w, N); else k_res<0, I8C32, 1, ROWS0, 128><<<sms, BT, SH_S, st>>>(a, sa_, a, sa_, h1, s1, h2, s2, 1.f, w, N);
  if (fo == F16HWC) k_res<1, F16HWC, 1, ROWS0, 128><<<sms, BT, SH_S, st>>>(h1, s1, h2, s2, o, nullptr, nullptr, nullptr, 1.f, w, N); else if (fo == Q8S) k_res<1, Q8S, 1, ROWS0, 128><<<sms, BT, SH_S, st>>>(h1, s1, h2, s2, o, so_, nullptr, nullptr, 1.f, w, N);
  else k_res<1, I8C32, 1, ROWS0, 128><<<sms, BT, SH_S, st>>>(h1, s1, h2, s2, o, nullptr, nullptr, nullptr, so, w, N);
  return static_cast<int>(cudaGetLastError());
}
