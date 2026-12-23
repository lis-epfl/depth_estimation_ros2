// SphLook, see sph_match2.h. One thread block = one image row, one warp = 16 left positions (tile row I0). 40 KB of shared memory and few registers: four
// blocks per SM of an Orin, which hide the waits for global memory.
//   phase 1   every thread one position (left or right): layer norm as in SphMatch2, FP16 features to shared memory; the five rows of the disparity
//             that the local shape needs, and the first match, too
//   phase 2   each warp computes the 16 x 16 score tiles its 16 windows touch (tensor cores); what lies inside a row's window (22 columns) is kept, in FP16
//   phase 3   two threads per position: hf = 0 the 9 fine samples and the 8 near neighbours, hf = 1 the 9 coarse samples and the 8 far neighbours, everything in
//             packed FP16 (two channels per instruction); 64 bytes per position
#include <cmath>
#include "sph_common.h"

namespace {

struct KArgsL { SphLookArgs a; Packed k; uint32_t k2, b2, lo, hi; int qsat; float ex_ratio; };   // channel in [-1, 1] = 2 y - 1 -> y * k2 + b2 (INT8: 1536 + value: the low byte); lo, hi: limits of y

template <int W> struct CfgL : Geo<W> {
  using G = Geo<W>; static constexpr int WN = G::F_B, DS = WN + G::WP * 48, BYTES = DS + G::WP * 12;
  static_assert(W != 128 || BYTES <= 40960, "four blocks per SM of an Orin (measured: 40960 bytes, 41472 are too many)");
};
__device__ __forceinline__ uint32_t two(uint32_t a, uint32_t b) { return prmt(a, b, 0x5410u); }                                    // (low half of a, low half of b)

template <int W, int TYPE, int INFMT> __global__ void __launch_bounds__(Geo<W>::T, TYPE == SPH_INT8 ? 4 : 3) look_kernel(const KArgsL A) {
  using G = CfgL<W>;
  constexpr int WP = G::WP; constexpr bool FULL = G::FULL;
  extern __shared__ __align__(16) char sm[];
  uint32_t* WN = (uint32_t*)(sm + G::WN); uint16_t* DS = (uint16_t*)(sm + G::DS); // windows [WP][12] pairs of scores; disparity rows y - 3, y - 1, y, y + 1, y + 3 and the first match [6][WP]
  const int tid = threadIdx.x, I0 = tid >> 5, t = tid & 31, g = t >> 2, q = t & 3, n = blockIdx.y, y = blockIdx.x, H = A.a.H;
  const size_t pl = (size_t)H * W;

  // ---- phase 1
  {
    const int v = tid >= WP, x = tid - (v ? WP : 0); uint32_t o[C / 2]; uint16_t d0 = 0, d1 = 0, d2 = 0;
    if (FULL || x < W) {
      const uint16_t* D = (const uint16_t*)A.a.d1 + (size_t)n * pl + x; const uint16_t* E = (const uint16_t*)(v ? A.a.disp0 : A.a.d1) + (size_t)n * pl + x;
      d0 = D[(size_t)(v ? min(y + 1, H - 1) : max(y - 3, 0)) * W]; d1 = D[(size_t)(v ? min(y + 3, H - 1) : max(y - 1, 0)) * W]; d2 = E[(size_t)y * W];
      load_norm<TYPE, INFMT>(A.a.in, A.a.n, A.k, H, W, v * A.a.B + n, y, x, o);
    } else { UNROLL for (int k = 0; k < C / 2; k++) o[k] = 0u; }
    uint16_t* s = DS + (v ? 3 * WP : 0) + x; s[0] = d0; s[WP] = d1; s[2 * WP] = d2;
    float2* z = (float2*)(sm + G::WN) + tid * 3; z[0] = z[1] = z[2] = make_float2(0.f, 0.f);                                        // empty windows: columns outside of the image are zero
    if (v) store_right(sm, tid, o); else store_left(sm, x, o);
  }
  __syncthreads();

  // ---- phase 2
  constexpr float r1 = (float)W / (W - 1), r2 = (float)(W / 2) / (W / 2 - 1);
  const int row = t >> 1, i = I0 * 16 + row, hf = t & 1; const uint32_t dh = DS[2 * WP + i]; const float d = __half2float(asH2(dh).x);
  const float pm = fmaxf((float)i - fmaxf(d, 0.f), -12.f);                        // d >= 0 by definition; left of column -12 every sample is zero
  const float x1 = (pm - 4.f) * r1 - 0.5f, x2 = (pm * 0.5f - 4.f) * r2 - 0.5f, f1 = floorf(x1), f2 = floorf(x2);
  const bool joint = A.a.ex != nullptr; const size_t at = (size_t)y * W + i;
  uint4 xe = make_uint4(0u, 0u, 0u, 0u); uint32_t lh = 0u;                        // joint form: the global loads go out now and are used at the end. hf = 1: bytes 0 .. 15 of ex and l1, hf = 0: bytes 16 .. 31 and l0
  if (joint && (FULL || i < W)) {
    if (A.a.re_type == SPH_INT8) xe = ((const uint4*)A.a.ex)[((size_t)n * pl + at) * 2 + (1 - hf)];
    lh = ((const uint16_t*)(hf ? A.a.l1 : A.a.l0))[(size_t)n * pl + at];
  }
  const int j0 = 2 * (int)f2, o = (int)f1 - j0;                                   // window: columns j0 .. j0 + 21; the fine samples start o = 3 .. 6 columns into it
  {
    const int j1 = min(j0 + 21, W - 1); unsigned mask = j1 < 0 || (!FULL && i >= W) ? 0u : (2u << (j1 >> 4)) - (1u << (max(j0, 0) >> 4));                                // the tiles this row's window touches
    UNROLL for (int e = 2; e < 32; e <<= 1) mask |= __shfl_xor_sync(0xffffffffu, mask, e);
    const int ca = 2 * q - __shfl_sync(0xffffffffu, j0, 2 * g), cb = 2 * q - __shfl_sync(0xffffffffu, j0, 2 * g + 16);              // columns relative to the windows of the rows g, g + 8
    uint32_t *wa = WN + (I0 * 16 + g) * 12, *wb = wa + 8 * 12;
    int pl[4], pr[2]; left_quads(g, q, pl); right_words(g, q, pr); uint4 a[4]; UNROLL for (int m = 0; m < 4; m++) a[m] = *(const uint4*)(sm + I0 * 2048 + pl[m]);
    NOUNROLL while (mask) {
      const int J = __ffs(mask) - 1; mask &= mask - 1; const char* p = sm + (WP + J * 16) * 128;
      const uint4 b0[2] = {*(const uint4*)(p + pr[0]), *(const uint4*)(p + pr[1])}, b1[2] = {*(const uint4*)(p + pr[0] + 1024), *(const uint4*)(p + pr[1] + 1024)};
      float s[8]; tile_scores(a, b0, b1, s); const unsigned u = ca + J * 16, z = cb + J * 16;
      if (u < 22u) wa[u >> 1] = hpack(s[0], s[1]);
      if (u + 8u < 22u) wa[(u + 8u) >> 1] = hpack(s[2], s[3]);
      if (z < 22u) wb[z >> 1] = hpack(s[4], s[5]);
      if (z + 8u < 22u) wb[(z + 8u) >> 1] = hpack(s[6], s[7]);
    }
    __syncwarp();
  }

  // ---- phase 3. Q[m] = samples 2 m, 2 m + 1 of this thread's level; E[m] = its neighbour channels 2 m, 2 m + 1
  if (!FULL && i >= W) return;
  uint32_t P[6], Q[5], E[4], M;
  const uint32_t* w = WN + i * 12;
  if (hf) {                                                                       // coarse level: sums of column pairs (twice the mean)
    const uint4 *z = (const uint4*)w, z0 = z[0], z1 = z[1], z2 = z[2]; const uint32_t u[12] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w, z2.x, z2.y, z2.z, z2.w};
    UNROLL for (int m = 0; m < 6; m++) P[m] = hadd(prmt(u[2 * m], u[2 * m + 1], 0x5410u), prmt(u[2 * m], u[2 * m + 1], 0x7632u));
  } else {
    const uint32_t* z = w + (o >> 1); const uint32_t sel = o & 1 ? 0x5432u : 0x3210u; uint32_t u[7];
    UNROLL for (int m = 0; m < 7; m++) u[m] = z[m];
    UNROLL for (int m = 0; m < 6; m++) P[m] = prmt(u[m], u[m + 1], sel);
  }
  {
    // sample e at t + e * delta past support point e: below 1 or (barely) above
    constexpr float da = 1.f / (W - 1), db = 1.f / (W / 2 - 1); const float tt = hf ? x2 - f2 : x1 - f1, dl = hf ? db : da; const uint32_t ks = hf ? 0x1C001C00u : 0x20002000u, half = 0x38003800u;    // 1 / 256, 1 / 128
    UNROLL for (int m = 0; m < 5; m++) {
      const float e0 = tt + 2 * m * dl, e1 = tt + (2 * m + 1) * dl; const uint32_t e = hpack(e0, e1), b = prmt(P[m], P[m + 1], 0x5432u);
      uint32_t v = hfma(hadd_sat(e, 0u), hadd(b, P[m] ^ 0x80008000u), P[m]); v = hfma(hadd_sat(e, 0xBC00BC00u), hadd(P[m + 1], b ^ 0x80008000u), v);
      Q[m] = hfma_sat(v, ks, half);
    }
    const uint32_t md = (dh | dh << 16) ^ 0x80008000u, dd = hadd(DS[5 * WP + i] * 0x10001u, md) ^ 0x80008000u;                     // -d, -d; d - first match
    M = hfma_sat(dd, 0x28003400u, half);                                                                                            // / 2, / 16
    const int st = hf ? 3 : 1, xm = max(i - st, 0), xp = min(i + st, W - 1); const uint16_t *up = DS + (hf ? 0 : WP), *mi = DS + 2 * WP, *dn = DS + (hf ? 4 * WP : 3 * WP); const uint32_t kn = hf ? 0x31553155u : 0x38003800u;    // 1 / 6, 1 / 2
    const uint32_t a0 = up[xm], a1 = up[i], a2 = up[xp], a3 = mi[xm], a4 = mi[xp], a5 = dn[xm], a6 = dn[i], a7 = dn[xp];
    E[0] = hfma_sat(hadd(two(a0, a1), md), kn, half); E[1] = hfma_sat(hadd(two(a2, a3), md), kn, half); E[2] = hfma_sat(hadd(two(a4, a5), md), kn, half); E[3] = hfma_sat(hadd(two(a6, a7), md), kn, half);
  }
  auto fin = [&](uint32_t y) {
    if (A.qsat) asm("max.f16x2 %0, %1, %2;\n\tmin.f16x2 %0, %0, %3;" : "=&r"(y) : "r"(y), "r"(A.lo), "r"(A.hi));
    return hfma(y, A.k2, A.b2);
  };
  UNROLL for (int m = 0; m < 5; m++) Q[m] = fin(Q[m]);
  UNROLL for (int m = 0; m < 4; m++) E[m] = fin(E[m]);
  M = fin(M);
  uint32_t th = 0u;                                                               // tanh(l / 3) = 1 - 2 / (exp(2 l / 3) + 1) = 2 y - 1 with y = 1 - 1 / (exp(..) + 1)
  if (joint) { const float e = ex2(__half2float(asH2(lh).x) * (2.f / 3.f * L2E)); th = fin(hpack(1.f - rcp(fminf(e, 1e30f) + 1.f), 0.5f)); }
  if (A.a.re_type == SPH_INT8) {                                                  // [n][2][H][W][32]: whole sectors per instruction
    const uint32_t s0 = prmt(Q[0], Q[1], 0x6420u), s1 = prmt(Q[2], Q[3], 0x6420u), n0 = prmt(E[0], E[1], 0x6420u), n1 = prmt(E[2], E[3], 0x6420u);
    const uint32_t x0 = __shfl_xor_sync(0xffffffffu, hf ? s0 : n0, 1), x1 = __shfl_xor_sync(0xffffffffu, hf ? s1 : n1, 1);
    const uint4 a = hf ? make_uint4(prmt(prmt(s1, Q[4], 0x0043u), M, 0x6410u), x0, x1, n0) : make_uint4(s0, s1, prmt(Q[4], x0, 0x6540u), prmt(x0, x1, 0x6543u));
    uint4 z = make_uint4(hf ? n1 : 0u, 0u, 0u, 0u);                               // second slice, hf = 1: its left half
    if (joint) {                                                                  // bytes 36 .. 58: ex, 59 and 60: the two logits
      if (A.ex_ratio != 1.f) {                                                    // ex in another scale (not the case for the range [-1, 1] on both)
        uint32_t* p = &xe.x;
        UNROLL for (int e = 0; e < 4; e++) {
          float f[4]; UNROLL for (int c = 0; c < 4; c++) f[c] = QM + fminf(fmaxf((float)(int8_t)(p[e] >> (8 * c)) * A.ex_ratio, -127.f), 127.f);
          p[e] = pack4(f[0], f[1], f[2], f[3]);
        }
      }
      const uint32_t x3 = __shfl_xor_sync(0xffffffffu, xe.w, 1), t1 = __shfl_xor_sync(0xffffffffu, th & 0xFFu, 1);
      z = hf ? make_uint4(n1, xe.x, xe.y, xe.z) : make_uint4(x3, xe.x, (xe.y & 0xFFFFFFu) | th << 24, t1);
    }
    uint4* r = (uint4*)A.a.re + ((size_t)(2 * n) * pl + at) * 2; r[hf] = a; r[2 * pl + (1 - hf)] = z;
  } else if (A.a.re_format == SPH_LINEAR) {
    uint16_t* r = (uint16_t*)A.a.re + (size_t)n * (joint ? 61 : 36) * pl + at; auto put = [&](int c, uint32_t u) { r[c * pl] = (uint16_t)u; r[(c + 1) * pl] = (uint16_t)(u >> 16); };
    UNROLL for (int m = 0; m < 4; m++) { put((hf ? 9 : 0) + 2 * m, Q[m]); put((hf ? 28 : 20) + 2 * m, E[m]); }
    r[(hf ? 17 : 8) * pl] = (uint16_t)Q[4]; if (hf) put(18, M);
    if (joint) { const uint16_t* z = (const uint16_t*)A.a.ex + (size_t)n * 23 * pl + at; UNROLL for (int e = 0; e < 12; e++) if (2 * e + hf < 23) r[(36 + 2 * e + hf) * pl] = z[(2 * e + hf) * pl]; r[(59 + hf) * pl] = (uint16_t)th; }
  } else {                                                                        // C/16: slices 0 .. 15, 16 .. 31, 32 .. 47
    const uint32_t y0 = __shfl_xor_sync(0xffffffffu, hf ? prmt(Q[3], Q[4], 0x5432u) : Q[4], 1), y1 = __shfl_xor_sync(0xffffffffu, E[2], 1), y2 = __shfl_xor_sync(0xffffffffu, E[3], 1);
    uint4* r = (uint4*)A.a.re + ((size_t)((joint ? 4 : 3) * n) * pl + at) * 2; const size_t sl = 2 * pl;
    r[hf] = hf ? make_uint4(two(y0, Q[0]), prmt(Q[0], Q[1], 0x5432u), prmt(Q[1], Q[2], 0x5432u), prmt(Q[2], Q[3], 0x5432u)) : make_uint4(Q[0], Q[1], Q[2], Q[3]);
    r[sl + hf] = hf ? make_uint4(y1, y2, E[0], E[1]) : make_uint4(y0, M, E[0], E[1]);
    if (!joint) r[2 * sl + 1 - hf] = hf ? make_uint4(E[2], E[3], 0u, 0u) : make_uint4(0u, 0u, 0u, 0u);
    else {                                                                        // channels 32 .. 35 far neighbours, 36 .. 58 ex, 59, 60 logits
      const uint4* z = (const uint4*)A.a.ex + ((size_t)(2 * n) * pl + at) * 2; const uint4 u = z[0], v = z[1], w = z[sl]; const uint32_t t1 = __shfl_xor_sync(0xffffffffu, th & 0xFFFFu, 1);
      r[2 * sl + 1 - hf] = hf ? make_uint4(E[2], E[3], u.x, u.y) : make_uint4(u.z, u.w, v.x, v.y);
      r[3 * sl + 1 - hf] = hf ? make_uint4(v.z, v.w, w.x, w.y) : make_uint4(w.z, (w.w & 0xFFFFu) | th << 16, t1, 0u);
    }
  }
}

template <int W, int TYPE, int INFMT> int go(const KArgsL& a, cudaStream_t s, bool prepare) {
  auto* f = look_kernel<W, TYPE, INFMT>;
  if (prepare) {
    int carve = 100;
    const int r = (int)cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, CfgL<W>::BYTES);
    return r ? r : (int)cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, carve);
  }
  f<<<dim3(a.a.H, a.a.B), Geo<W>::T, CfgL<W>::BYTES, s>>>(a);
  return (int)cudaGetLastError();
}
template <int W> int by_in(const KArgsL& a, int type, int inf, cudaStream_t s, bool prep) {
  if (type == SPH_INT8 && inf == SPH_CHW32) return go<W, SPH_INT8, SPH_CHW32>(a, s, prep);
  if (type == SPH_HALF && inf == SPH_CHW16) return go<W, SPH_HALF, SPH_CHW16>(a, s, prep);
  if (type == SPH_HALF && inf == SPH_LINEAR) return go<W, SPH_HALF, SPH_LINEAR>(a, s, prep);
  return -3;
}
int dispatch(const KArgsL& a, int W, int type, int inf, cudaStream_t s, bool prep) {
  if (W == 128) return by_in<128>(a, type, inf, s, prep);
#ifndef SPHM_ONLY128
  if (W == 144) return by_in<144>(a, type, inf, s, prep);
  if (W == 72) return by_in<72>(a, type, inf, s, prep);
  if (W == 64) return by_in<64>(a, type, inf, s, prep);
#endif
  return -1;
}
}  // namespace

int sph_look_launch(const SphLookArgs& a, int W, int in_type, int in_format, cudaStream_t stream) {
  KArgsL k; k.a = a; pack_norm(a.n, k.k); const bool q = a.re_type == SPH_INT8; const float qk = q ? 1.f / a.re_scale : 1.f, b = (q ? 1536.f : 0.f) - qk, h = 63.5f / qk;
  auto pair = [](float x) { const __half2 v = __floats2half2_rn(x, x); return *(const uint32_t*)&v; };
  k.k2 = pair(2.f * qk); k.b2 = pair(b); k.qsat = q && qk > 127.01f; k.lo = pair(0.5f - h); k.hi = pair(0.5f + h);
  k.ex_ratio = q && a.ex ? a.ex_scale / a.re_scale : 1.f; if (fabsf(k.ex_ratio - 1.f) < 1e-4f) k.ex_ratio = 1.f;
  if (a.ex && (!a.l0 || !a.l1)) return -4;
  return dispatch(k, W, in_type, in_format, stream, false);
}

int sph_look_prepare(int W) {
  if (W == 0) {
    int r = 0;
    for (int w : {128, 144, 72, 64}) { const int e = sph_look_prepare(w); if (e != -1) r |= e; }
    return r;
  }
  static const int in[][2] = {{SPH_INT8, SPH_CHW32}, {SPH_HALF, SPH_CHW16}, {SPH_HALF, SPH_LINEAR},
  };
  KArgsL a = {}; int rc = 0;
  for (auto& i : in) { const int r = dispatch(a, W, i[0], i[1], 0, true); if (r) rc = r; }
  return rc;
}
