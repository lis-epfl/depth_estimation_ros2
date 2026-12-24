// Launches with 2:4 sparse 3 x 3 layers (tail_sparse_layers.cuh): verification stage and up-sampling head (kind 9 with hs = 1), gated fusion of the transformer's output with the pyramid (first part of kind 8)
#include "tail_sparse_layers.cuh"
#include "tail.h"
using namespace sa;
constexpr int SPH_ = ROWS0, SPW = 128, SPN = SPH_ * SPW, SPB_ = 32 * SG_W, GS1 = V0::END, GS2 = GS1 + V1S::END, GS3 = GS2 + V1S::END, GS4 = GS3 + V3::END, GS_ALL = GS4 + V4S::ALL;
constexpr size_t SS0 = static_cast<size_t>(ST_SHARED_GROUPS(V0::WC + SG_W, V0::END)) * 512, SS1 = static_cast<size_t>(ST_SHARED_GROUPS(V1S::WC + SG_W, V1S::END)) * 512, SS3 = static_cast<size_t>(ST_SHARED_GROUPS(V3::WC + SG_W, V3::END)) * 512,
                 SS4 = static_cast<size_t>(ST_SHARED_GROUPS(V4S::WC + SG_W, V4S::END) + SG_W * XB<3>::GROUPS) * 512;
template <int NM> constexpr size_t SSF = static_cast<size_t>(ST_SHARED_GROUPS(FLS<NM>::WC + SG_W, FLS<NM>::END) + SG_W * XB<NM / 2>::GROUPS) * 512;
int st_sparse_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
  lim(k_v0<SPH_, SPW>, SS0); lim(k_v1s<false, SPH_, SPW>, SS1); lim(k_v1s<true, SPH_, SPW>, SS1); lim(k_v3<SPH_, SPW>, SS3); lim(k_v4s<SPH_, SPW>, SS4); lim(k_ffs<true, SPH_, SPW>, SSF<4>); lim(k_ffs<false, SPH_, SPW>, SSF<8>); return static_cast<int>(e);
}
int st_head_sparse_weight_bytes() { return GS_ALL * 512; }
int st_ff_sparse_weight_bytes() { return (FLS<4>::END + FLS<8>::END) * 512; }
extern "C" int st_head_sparse(const void* look, const void* state, const void* guide, void* o4, void* logits, int fx, int fs, float sx, float ss, const void* wt, void* ws, int N, int sms, cudaStream_t st) {      // workspace: st_head8_workspace_bytes
  const size_t n = static_cast<size_t>(N) * SPN; char *a = static_cast<char*>(ws), *h = a + 64 * n, *r = h + 64 * n, *s2 = r + 64 * n, *lq = s2 + 128 * n, *sq = s2; const uint4* w = static_cast<const uint4*>(wt);
  const char *x = static_cast<const char*>(look), *s = static_cast<const char*>(state);
  if (fx != I8C32) { k_v_q<8, SPH_, SPW><<<static_cast<int>(n / 32), 128, 0, st>>>(look, lq); x = lq; sx = 1.f / 127.f; }
  if (fs != I8C32) { sq = lq + 64 * n; k_v_q<16, SPH_, SPW><<<static_cast<int>(n / 32), 128, 0, st>>>(state, sq); s = sq; ss = 1.f / 127.f; }
  k_v0<SPH_, SPW><<<sms, SPB_, SS0, st>>>(x, sx, s, ss, a, w, N);
  k_v1s<false, SPH_, SPW><<<sms, SPB_, SS1, st>>>(a, nullptr, h, w + GS1 * 32, N);
  k_v1s<true, SPH_, SPW><<<sms, SPB_, SS1, st>>>(h, a, r, w + GS2 * 32, N);
  k_v3<SPH_, SPW><<<sms, SPB_, SS3, st>>>(r, s, ss, static_cast<const char*>(guide), static_cast<half*>(o4), s2, h, w + GS3 * 32, N);          // the guide in 8 bit takes the place of h
  k_v4s<SPH_, SPW><<<sms, SPB_, SS4, st>>>(s2, h, static_cast<char*>(logits), w + GS4 * 32, N);
  return static_cast<int>(cudaGetLastError());
}
// a, b, result: as st_ff (tail.h)
extern "C" int st_ff_sparse(const void* a, const void* b, int fa, int fb, float sa_, float sb_, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const size_t B = static_cast<size_t>(N) * SPN * 64; char *o = static_cast<char*>(ws), *z = o + B + B / 16, *q[2] = {z + B, z + 2 * B}; float* so = reinterpret_cast<float*>(o + B); int* mx = reinterpret_cast<int*>(z + 3 * B); const uint4* w = static_cast<const uint4*>(wt);
  const void* x[2] = {a, b}; const int f[2] = {fa, fb}; const int* m[2] = {nullptr, nullptr}; const int np = static_cast<int>(B / 2);
  if (fa == F16HWC || fb == F16HWC) k_zero<0><<<1, 32, 0, st>>>(mx, 2);
  for (int i = 0; i < 2; ++i) if (f[i] == F16HWC) { k_amax<0><<<256, 256, 0, st>>>(static_cast<const half2*>(x[i]), mx + i, np); k_f2q<SPH_, SPW><<<N * SPN / 32, 128, 0, st>>>(x[i], mx + i, q[i]); x[i] = q[i]; m[i] = mx + i; }
  const char *xa = static_cast<const char*>(x[0]), *xb = static_cast<const char*>(x[1]);
  k_ffs<true, SPH_, SPW><<<sms, SPB_, SSF<4>, st>>>(xa, xb, sa_, sb_, m[0], m[1], nullptr, z, nullptr, w, N);
  k_ffs<false, SPH_, SPW><<<sms, SPB_, SSF<8>, st>>>(xa, xb, sa_, sb_, m[0], m[1], z, o, so, w + FLS<4>::END * 32, N);
  return static_cast<int>(cudaGetLastError());
}
