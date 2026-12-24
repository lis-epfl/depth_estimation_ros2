// Launches of the verification stage and the up-sampling head (tail_verification.cuh)
#include "tail_verification.cuh"
#include "tail.h"
using namespace sa;
constexpr int VH = ROWS0, VW = 128, VHW = VH * VW, VB = 32 * SG_W, G_A = S0::END, G_B = G_A + CL<2, 8>::END, G_S = G_B + CL<2, 8>::END, G_U = G_S + S2::END, G_VALL = G_U + S3::ALL;
constexpr size_t SV0 = static_cast<size_t>(ST_SHARED_GROUPS(S0::WX + SG_W, S0::END)) * 512, SV1 = static_cast<size_t>(ST_SHARED_GROUPS((CL<2, 8>::WC + SG_W), (CL<2, 8>::END))) * 512, SV2 = static_cast<size_t>(ST_SHARED_GROUPS(S2::WC + SG_W, S2::END)) * 512, SV3 = static_cast<size_t>(ST_SHARED_GROUPS(S3::WC + SG_W, S3::END)) * 512;
int st_head_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
  lim(k_st0<I8C32, VH, VW>, SV0); lim(k_st0<F16HWC, VH, VW>, SV0); lim(k_st1<false, VH, VW>, SV1); lim(k_st1<true, VH, VW>, SV1); lim(k_st2<VH, VW>, SV2); lim(k_st3<VH, VW>, SV3); return static_cast<int>(e);
}
int st_head_weight_bytes() { return G_VALL * 512; }
size_t st_head_workspace_bytes(int N) { return static_cast<size_t>(N) * VHW * (3 * 68 + 132); }
extern "C" int st_head(const void* look, const void* state, const void* guide, void* o4, void* logits, int fx, int fs, int fg, float sx, float ss, float sg, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const size_t n = static_cast<size_t>(N) * VHW; char* p = static_cast<char*>(ws); auto f = [&](char* q, int c) { return reinterpret_cast<float*>(q + c * n); }; const uint4* w = static_cast<const uint4*>(wt);
  char *a = p, *h = a + 68 * n, *r = h + 68 * n, *s2 = r + 68 * n; 
  if (fx == I8C32) k_st0<I8C32, VH, VW><<<sms, VB, SV0, st>>>(look, sx, state, fs, ss, a, f(a, 64), w, N); else k_st0<F16HWC, VH, VW><<<sms, VB, SV0, st>>>(look, 1.f / 127.f, state, fs, ss, a, f(a, 64), w, N);
  k_st1<false, VH, VW><<<sms, VB, SV1, st>>>(a, f(a, 64), nullptr, nullptr, h, f(h, 64), w + G_A * 32, N);
  k_st1<true, VH, VW><<<sms, VB, SV1, st>>>(h, f(h, 64), a, f(a, 64), r, f(r, 64), w + G_B * 32, N);
  k_st2<VH, VW><<<sms, VB, SV2, st>>>(r, f(r, 64), state, fs, ss, guide, fg, sg, static_cast<half*>(o4), s2, f(s2, 128), h, f(h, 64), w + G_S * 32, N);          // the guide in 8 bit takes the place of h
  k_st3<VH, VW><<<sms, VB, SV3, st>>>(s2, f(s2, 128), fg == I8C32 ? static_cast<const char*>(guide) : h, f(h, 64), static_cast<char*>(logits), w + G_U * 32, N);
  return static_cast<int>(cudaGetLastError());
}
