// Launches of the refiner's input side with its two 3 x 3 layers (tail_refiner_input8.cuh)
#include "tail_refiner_input8.cuh"
#include "tail.h"
using namespace sa;
constexpr int CH = ROWS0, CW = 128, CHW = CH * CW, G_DC = G_DH, G_RIN = G_DC + CL<3, 12>::END, G_C2 = G_RIN + RL::END, G_ALL = G_C2 + 2 * CL<8, 8>::END, CB_ = 32 * SG_W;
constexpr size_t SH_D = static_cast<size_t>(ST_SHARED_GROUPS((CL<3, 12>::WC + SG_W), (CL<3, 12>::END))) * 512, SH_C = static_cast<size_t>(ST_SHARED_GROUPS((CL<8, 8>::WC + SG_W), (CL<8, 8>::END))) * 512, SH_I = static_cast<size_t>(ST_SHARED_GROUPS((RL::C1 + SR_W), RL::END)) * 512;
int st_cat_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
  lim(k_dc<CH, CW>, SH_D); lim(k_rin<Q8S, CH, CW>, SH_I); lim(k_rin<I8C32, CH, CW>, SH_I); lim(k_rin<F16HWC, CH, CW>, SH_I); lim(k_c2<Q8S, CH, CW>, SH_C); return static_cast<int>(e);
}
int st_cat_weight_bytes(int plain) { return (plain ? G_C2 : G_ALL) * 512; }
size_t st_cat_workspace_bytes(int N) { return static_cast<size_t>(N) * ((CHW + CW) * 100 + CHW * (100 + 260)); }
extern "C" int st_cat(const void* f, const void* c1, const void* c2, const void* lg0, const void* lg1, const void* disp, void* out, void* state, int ff, float sf, const float* sfp, int fo, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const size_t n = static_cast<size_t>(N) * CHW, n1 = static_cast<size_t>(N) * (CHW + CW); char* p = static_cast<char*>(ws); char *h = p, *d = h + 96 * n1, *c = d + 96 * n; float *sh_ = reinterpret_cast<float*>(c + 256 * n), *sd = sh_ + n1, *sc = sd + n;
  const half *a = static_cast<const half*>(c1), *b = static_cast<const half*>(c2), *l0 = static_cast<const half*>(lg0), *l1 = static_cast<const half*>(lg1); const uint4* w = static_cast<const uint4*>(wt); char* o = static_cast<char*>(out);
  k_dh<CH, CW><<<sms, 256, 0, st>>>(static_cast<const half*>(disp), h, sh_, w, N);
  k_dc<CH, CW><<<sms, CB_, SH_D, st>>>(h, sh_, d, sd, w + G_DC * 32, N);
  if (fo == I8C32 || fo == F16HWC) {              // the 3 x 3 layer behind the concatenation belongs to the engine
    if (fo == I8C32) k_rin<I8C32, CH, CW><<<sms, 32 * SR_W, SH_I, st>>>(f, a, b, l0, l1, d, sd, o, nullptr, static_cast<char*>(state), ff, sf, sfp, so, w + G_RIN * 32, N);
    else k_rin<F16HWC, CH, CW><<<sms, 32 * SR_W, SH_I, st>>>(f, a, b, l0, l1, d, sd, o, nullptr, static_cast<char*>(state), ff, sf, sfp, 1.f, w + G_RIN * 32, N);
    return static_cast<int>(cudaGetLastError());
  }
  k_rin<Q8S, CH, CW><<<sms, 32 * SR_W, SH_I, st>>>(f, a, b, l0, l1, d, sd, c, sc, static_cast<char*>(state), ff, sf, sfp, 1.f, w + G_RIN * 32, N);
  k_c2<Q8S, CH, CW><<<sms & ~1, CB_, SH_C, st>>>(c, sc, o, reinterpret_cast<float*>(o + 128 * n), w + G_C2 * 32, N);
  return static_cast<int>(cudaGetLastError());
}
