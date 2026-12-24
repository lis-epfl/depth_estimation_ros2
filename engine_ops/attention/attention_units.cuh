// Launches of the kernels in attention_kernels.h, one compilation unit per group of kernels (UNIT = 1 .. 5, see unit1.cu .. unit5.cu)
#include "attention_kernels.h"
#include "attention_units.h"
using namespace sf;
#define W(p) static_cast<const uint4*>(p)
#define FF(f, CALL) switch (f) { case 0: CALL(F16H, F16H); break; case 1: CALL(F16H, I8); break; case 2: CALL(I8, F16H); break; default: CALL(I8, I8); }
#define DONE return static_cast<int>(cudaGetLastError())
#if UNIT == 1
int sfu_e1(int W1, const void* z0, const void* z1, void* out, int f0, int f1, float s0, float s1, const void* w, int P, cudaStream_t st) {
#define E_(a, b) if (W1 == 64) k_e1<a, b, 64><<<P * ROWS1, 256 / M1, 2 * kv_bytes(8, 4), st>>>(z0, z1, out, s0, s1, W(w), P); else k_e1<a, b, 32><<<P * ROWS1, 128 / M1, 2 * kv_bytes(8, 2), st>>>(z0, z1, out, s0, s1, W(w), P)
  FF(f0 * 2 + f1, E_) DONE;
}
#elif UNIT == 2
template <int F, int W1, int W2> static void e2(const void* t1e, const void* z2, void* out, float s2, const uint4* w, int P, cudaStream_t st) { k_e2<F, W1, W2><<<P * ROWS2, 4 * W2, 2 * kv_bytes(16, W2 / 16), st>>>(t1e, z2, out, s2, w, P); }
int sfu_e2(int W1, int W2, const void* t1e, const void* z2, void* out, int f2, float s2, const void* w, int P, cudaStream_t st) {
#define E_(F) if (W2 == 32) e2<F, 64, 32>(t1e, z2, out, s2, W(w), P, st); else if (W1 == 32) e2<F, 32, 16>(t1e, z2, out, s2, W(w), P, st); else e2<F, 64, 16>(t1e, z2, out, s2, W(w), P, st)
  if (f2) { E_(I8); } else { E_(F16H); } DONE;
}
int sfu_d2(int W2, const void* t2e, const void* t3u, void* out, const void* w, int P, cudaStream_t st) {
  if (W2 == 32) k_d2<16, 32><<<P * ROWS2, 128, 2 * kv_bytes(16, 2), st>>>(t2e, t3u, out, W(w), P); else k_d2<8, 16><<<P * ROWS2, 64, 2 * kv_bytes(16, 1), st>>>(t2e, t3u, out, W(w), P);
  DONE;
}
#elif UNIT == 3
template <int W3> static void g0(int f3, const void* t2e, const void* z3, void* zs, void* kv, float s3, const uint4* w, int N, cudaStream_t st) { if (f3) k_g0<I8, W3><<<N, 32 * wpv3(W3), 0, st>>>(t2e, z3, zs, kv, s3, w); else k_g0<F16H, W3><<<N, 32 * wpv3(W3), 0, st>>>(t2e, z3, zs, kv, s3, w); }
int sfu_g0(int W3, const void* t2e, const void* z3, void* zs, void* kv, int f3, float s3, const void* w, int N, cudaStream_t st) { if (W3 == 16) g0<16>(f3, t2e, z3, zs, kv, s3, W(w), N, st); else g0<8>(f3, t2e, z3, zs, kv, s3, W(w), N, st); DONE; }
template <int W3> static void g1(bool last, const void* zs, const void* kv, void* zo, void* ko, const uint4* w, int N, cudaStream_t st) {
  constexpr size_t S = kv_bytes(16, wpv3(W3)); if (last) k_g1<W3, true><<<N, 32 * wpv3(W3), S, st>>>(zs, kv, zo, ko, w, N / 2); else k_g1<W3, false><<<N, 32 * wpv3(W3), S, st>>>(zs, kv, zo, ko, w, N / 2);
}
int sfu_g1(int W3, bool last, const void* zs, const void* kv, void* zo, void* ko, const void* w, int N, cudaStream_t st) { if (W3 == 16) g1<16>(last, zs, kv, zo, ko, W(w), N, st); else g1<8>(last, zs, kv, zo, ko, W(w), N, st); DONE; }
template <int W3> static int gi() { int r = cudaFuncSetAttribute(k_g1<W3, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kv_bytes(16, wpv3(W3))); return r ? r : cudaFuncSetAttribute(k_g1<W3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kv_bytes(16, wpv3(W3))); }
int sfu_g_init() { const int r = gi<16>(); return r ? r : gi<8>(); }
#elif UNIT == 4
int sfu_d1r(int W1, int W2, const void* t1e, const void* t2u, void* out, void* rng, float U, const void* w, int P, int* nr, cudaStream_t st) {
  float* r = static_cast<float*>(rng); if (nr) *nr = P * ROWS1 * (W1 == 32 ? 4 : 8) / M1;
  if (W1 == 32) k_d1<16, 32><<<P * ROWS1, 128 / M1, 2 * kv_bytes(8, 2), st>>>(t1e, t2u, out, W(w), P, r, U);
  else if (W2 == 32) k_d1<32, 64><<<P * ROWS1, 256 / M1, 2 * kv_bytes(8, 4), st>>>(t1e, t2u, out, W(w), P, r, U);
  else k_d1<16, 64><<<P * ROWS1, 256 / M1, 2 * kv_bytes(8, 4), st>>>(t1e, t2u, out, W(w), P, r, U);
  DONE;
}
int sfu_d1(int W1, int W2, const void* t1e, const void* t2u, void* out, const void* w, int P, cudaStream_t st) { return sfu_d1r(W1, W2, t1e, t2u, out, nullptr, 1.f, w, P, nullptr, st); }
int sfu_lin(int CI, const void* in, void* out, int fi, float si, const void* w, int N, int H, int Wc, cudaStream_t st) {      // CI -> 64 channels
  if (CI == 64) { const int nb = N * H * Wc / 32 / 4; if (fi) k_lin<I8, 2, 8, 8><<<nb, 128, 0, st>>>(in, out, si, W(w), H, Wc); else k_lin<F16H, 2, 8, 8><<<nb, 128, 0, st>>>(in, out, si, W(w), H, Wc); }
  else { const int nb = N * H * Wc / 16 / 4; if (fi) k_lin<I8, 1, 16, 8><<<nb, 128, 0, st>>>(in, out, si, W(w), H, Wc); else k_lin<F16H, 1, 16, 8><<<nb, 128, 0, st>>>(in, out, si, W(w), H, Wc); }
  DONE;
}
template <int M, int CB, int HB, int R> static void fu(int f, const void* z0, const void* t, void* out, float s0, float so, const uint4* w, int N, int H, int Wd, cudaStream_t st) {
  const int nb = N * H * Wd / (16 * M) / 4;
#define F_(a, b) k_fuse<a, b, M, CB, HB, R><<<nb, 128, 0, st>>>(z0, t, out, s0, so, w, H, Wd)
  FF(f, F_)
}
int sfu_fuse(int C, int R, const void* z0, const void* t, void* out, int f0, int fo, float s0, float so, const void* w, int N, int H, int Wd, cudaStream_t st) {
  const int f = f0 * 2 + fo; if (C == 128) fu<1, 16, HF2, 2>(f, z0, t, out, s0, so, W(w), N, H, Wd, st); else if (R == 2) fu<MT, 8, HT0, 2>(f, z0, t, out, s0, so, W(w), N, H, Wd, st); else fu<MT, 8, HT0, 4>(f, z0, t, out, s0, so, W(w), N, H, Wd, st);
  DONE;
}
#elif UNIT == 5
template <int W3, bool FULL> static void p3(int f, const void* in, void* z3, void* t3, float si, float so, const uint4* w, int N, cudaStream_t st) {
#define P_(a, b) k_pyr3<a, b, W3, FULL><<<N, 32 * wpv3(W3), static_cast<size_t>(kv_bytes(16, wpv3(W3))), st>>>(in, z3, t3, si, so, w)
  FF(f, P_)
}
int sfu_pyr3(int W3, const void* in, void* z3, void* t3, int fi, int fo, float si, float so, const void* w, int N, cudaStream_t st) {
  const int f = fi * 2 + fo; if (W3 == 16) { if (t3) p3<16, true>(f, in, z3, t3, si, so, W(w), N, st); else p3<16, false>(f, in, z3, t3, si, so, W(w), N, st); } else { if (t3) p3<8, true>(f, in, z3, t3, si, so, W(w), N, st); else p3<8, false>(f, in, z3, t3, si, so, W(w), N, st); }
  DONE;
}
template <int W3, bool FULL> static int pi() {
  int r = 0;
#define I_(a, b) r |= cudaFuncSetAttribute(k_pyr3<a, b, W3, FULL>, cudaFuncAttributeMaxDynamicSharedMemorySize, kv_bytes(16, wpv3(W3)));
  I_(F16H, F16H) I_(F16H, I8) I_(I8, F16H) I_(I8, I8) return r;
}
int sfu_p_init() { return pi<16, true>() | pi<16, false>() | pi<8, true>() | pi<8, false>(); }
#endif
