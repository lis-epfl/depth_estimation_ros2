// Launches of the gated fusion of transformer output and pyramid (tail_feature_fusion.cuh)
#include "tail_feature_fusion.cuh"
#include "tail.h"
using namespace sa;
constexpr int FH = ROWS0, FW = 128, FHW = FH * FW, FB = 32 * SG_W, G_GATE = FL<8>::END, G_FF = G_GATE + FL<16>::END;
constexpr size_t SH_G8 = static_cast<size_t>(ST_SHARED_GROUPS(FL<8>::WC + SG_W, FL<8>::END)) * 512, SH_F8 = static_cast<size_t>(ST_SHARED_GROUPS(FL<16>::WC + SG_W, FL<16>::END)) * 512;
int st_ff_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
  lim(k_ff<true, FH, FW>, SH_G8); lim(k_ff<false, FH, FW>, SH_F8); return static_cast<int>(e);
}
int st_ff_weight_bytes() { return G_FF * 512; }
size_t st_ff_workspace_bytes(int N) { return static_cast<size_t>(N) * FHW * (4 * 64 + 4) + 512; }
// a, b: [>= N, 64, H, W] (the first N images are used: the left ones); result at ws: s8 C/32 [N,64,H,W], then one step per cell
extern "C" int st_ff(const void* a, const void* b, int fa, int fb, float sa_, float sb_, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const size_t B = static_cast<size_t>(N) * FHW * 64; char *o = static_cast<char*>(ws), *z = o + B + B / 16, *q[2] = {z + B, z + 2 * B}; float* so = reinterpret_cast<float*>(o + B); int* mx = reinterpret_cast<int*>(z + 3 * B); const uint4* w = static_cast<const uint4*>(wt);
  const void* x[2] = {a, b}; const int f[2] = {fa, fb}; const int* m[2] = {nullptr, nullptr}; const int np = static_cast<int>(B / 2);
  if (fa == F16HWC || fb == F16HWC) k_zero<0><<<1, 32, 0, st>>>(mx, 2);
  for (int i = 0; i < 2; ++i) if (f[i] == F16HWC) { k_amax<0><<<256, 256, 0, st>>>(static_cast<const half2*>(x[i]), mx + i, np); k_f2q<FH, FW><<<N * FHW / 32, 128, 0, st>>>(x[i], mx + i, q[i]); x[i] = q[i]; m[i] = mx + i; }
  const char *xa = static_cast<const char*>(x[0]), *xb = static_cast<const char*>(x[1]);
  k_ff<true, FH, FW><<<sms, FB, SH_G8, st>>>(xa, xb, sa_, sb_, m[0], m[1], nullptr, z, nullptr, w, N);
  k_ff<false, FH, FW><<<sms, FB, SH_F8, st>>>(xa, xb, sa_, sb_, m[0], m[1], z, o, so, w + G_GATE * 32, N);
  return static_cast<int>(cudaGetLastError());
}
