// The two attention blocks of the refiner's coarsest level (enc3s.0, dec3s.0: N images x 7 (9) x 16 cells, 256 channels, 8 heads of 32)
//   x += Wp softmax(q k^T / sqrt 32) v,  q, k, v = Wq, Wk, Wv LN(x) (+ bv);        x += W2 relu(W1 LN(x) + b1) + b2            (LN: no weights, eps 1e-5)
// Launches per block:  k_l3a  attention: ONE THREAD BLOCK PER IMAGE AND HALF OF THE HEADS (4 images = the 8 SMs of the board): keys and values never leave its shared memory; its
//                             part of the projection goes to memory (fp16), k_l3f adds the two parts. Warps 0 - 6 (8) = the rows of 16 cells.
//                      k_l3f  feed-forward: one warp = one row of an image.
// x between the launches: s8 (C/32) with one step per cell. The layer norm needs no 8-bit form of its own: with x = s q the exact int32 sums W q give
//   W LN(x) = (W q) rs + (row sums of W) mrs,   rs = s / sqrt(var x + eps),  mrs = - mean(q) rs.       Channel order of tokens and hidden layers: tail_tokens.h
#pragma once
#include "tail_verification.cuh"

namespace sa {

DFI float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI float rsqrt_(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI float quad_sum(float x) { x += sx(x, 1); x += sx(x, 2); return x; }
DFI float quad_max(float x) { x = fmaxf(x, sx(x, 1)); x = fmaxf(x, sx(x, 2)); return x; }
DFI void ldm4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// the largest |value| of a cell (4 threads) -> step s of its 8-bit values, v = 1 / s (a number of fp16), not below the floor xmin
struct Cells { half2 inv[2]; float v[2], s[2]; };
DFI Cells cell_steps(half2 m0, half2 m1, float xmin) {
  half2 m = __hmax2(h2(__byte_perm(u2(m0), u2(m1), 0x5410u)), h2(__byte_perm(u2(m0), u2(m1), 0x7632u)));
  m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2)));
  const float a[2] = {__low2float(m), __high2float(m)}; Cells r;
  UNROLL for (int i = 0; i < 2; ++i) { const half h = __float2half(127.f * rcp(fmaxf(a[i], xmin))); r.inv[i] = __half2half2(h); r.v[i] = __half2float(h); r.s[i] = rcp(r.v[i]); }
  return r;
}

constexpr int L3H = ROWS3, L3N = 16 * L3H, L3G = 2 * L3H, L3T = 32 * (L3H > 8 ? L3H : 8);       // rows (one warp each), cells, half rows (groups of 8 cells)
constexpr size_t L3S = (static_cast<size_t>(L3N) * 4 + 511) & ~static_cast<size_t>(511);        // bytes of an image's steps (a float per cell): 112 cells fit into 512, 144 do not
#if ROWS_ARE_72 && !defined(ST_STAGE)
constexpr bool L3_OVER = true;        // 144 cells need more shared memory than an Orin gives a block (160 KB): the keys take the place of the weights of the values
#else
constexpr bool L3_OVER = false;
#endif
// k_l3a: constants {k[2], row sum[2]} of Wq, Wk, Wv (16 blocks of outputs each) | bv | k of Wp (32 blocks) | Wq | Wk | Wv | Wp (over Wq in shared memory) || keys, values        (other GPUs than an Orin: behind the constants the staging area, one group for EVERY warp, 7 or 9 rows)
struct LA { static constexpr int CQ = 0, CK = 2, CV = 4, BV = 6, CP = 7, WC = 9, WQ = WC, WK = WQ + 64, WV = WK + 64, WP = WV + 64, END = WP + 64, KS = L3_OVER ? WV : ST_SHARED_GROUPS(WC + L3T / 32, WP), VS = KS + 4 * L3G, SH = VS + 4 * L3G; };
// k_l3f: constants {k[2], row sum[2]} of W1, b1, {k[2], b2[2]} of W2 | W1 | W2
struct LF { static constexpr int C1 = 0, B1 = 4, C2 = 6, WC = 10, W1 = WC, W2 = W1 + 128, END = W2 + 128; };

DFI int dot4(uint32_t a, uint32_t b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DFI uint4 ldwv(const uint4* p) { uint4 r; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }       // issued where it stands
DFI void ln_cells(const uint32_t (&a)[1][8][4], const float (&s)[2], float (&rs)[2], float (&mrs)[2]) {
  UNROLL for (int hf = 0; hf < 2; ++hf) {
    int n = 0, q = 0; UNROLL for (int k = 0; k < 16; ++k) { const uint32_t v = a[0][k >> 1][2 * (k & 1) + hf]; n = dot4(v, 0x01010101u, n); q = dot4(v, v, q); }
    uint32_t n_ = n, q_ = q; n_ += sx(n_, 1); n_ += sx(n_, 2); q_ += sx(q_, 1); q_ += sx(q_, 2);
    const float m = static_cast<int>(n_) * (1.f / 256.f), var = fmaf(static_cast<int>(q_), 1.f / 256.f, -m * m); rs[hf] = rsqrt_(fmaf(var * s[hf], s[hf], 1e-5f)) * s[hf]; mrs[hf] = -m * rs[hf];
  }
}
// 8 output blocks (from n0 on) of W LN(x) (+ b) as fp16 pairs y[n][hf]; ST = output groups per 32 inputs
template <bool B, int ST>
DFI void lnprod(const uint32_t (&a)[1][8][4], WA w, uint32_t kc, uint32_t kb, int n0, const float (&rs)[2], const float (&mrs)[2], uint32_t (&y)[8][2]) {
  int d[1][8][4]; prod8<false, 8, 8, ST, 1, 8>(a, w, n0, d); const float c[2] = {-MAGF * rs[0], -MAGF * rs[1]};
  UNROLL for (int n = 0; n < 8; ++n) {
    const K4 k = ldk4(kc + (n0 + n) * 64); float2 b = make_float2(0.f, 0.f); if (B) b = ldk2(kb + (n0 + n) * 32);
    UNROLL for (int hf = 0; hf < 2; ++hf) y[n][hf] = pk(fmaf(fmaf(__int_as_float(d[0][n][2 * hf]), rs[hf], c[hf]), k.a0, fmaf(mrs[hf], k.b0, b.x)), fmaf(fmaf(__int_as_float(d[0][n][2 * hf + 1]), rs[hf], c[hf]), k.a1, fmaf(mrs[hf], k.b1, b.y)));
  }
}
template <int D>
__global__ __launch_bounds__(L3T, 1) void k_l3a(const char* x, const float* st, float sx_, uint4* part, const uint4* wt) {
  extern __shared__ __align__(16) uint4 sh[]; const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2, img = blockIdx.x >> 1; wt += (blockIdx.x & 1) * LA::END * 32;
  for (int g = w; (L3H <= 8 || w < 8) && g < ST_SHARED_GROUPS(LA::WC, LA::WP); g += 8) sh[g * 32 + t] = ldw(wt + g * 32 + t);
  __syncthreads();
  const WA wa = ST_WADDR(wt, sh, LA::WC); const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(sh)), k4a = s0 + 16 * j, k2a = s0 + 8 * j;
  uint2* ks = reinterpret_cast<uint2*>(sh + LA::KS * 32) + t; uint32_t* vs = reinterpret_cast<uint32_t*>(sh + LA::VS * 32) + t; uint32_t q[16][2];
#ifndef ST_STAGE
  uint4 pw[8]; if (L3H <= 8 || w < 8) { UNROLL for (int i = 0; i < 8; ++i) pw[i] = ldwv(wt + (LA::WP + w + 8 * i) * 32 + t); }
#endif
  if (w < L3H) {
    uint32_t a[1][8][4]; const char* p = Word<I8C32>::template at<32>(x, img, L3N, w * 16 + r, j); float s[2], rs[2], mrs[2];
    UNROLL for (int k = 0; k < 16; ++k) UNROLL for (int hf = 0; hf < 2; ++hf) a[0][k >> 1][2 * (k & 1) + hf] = ldgw(p + hf * 256 + Word<I8C32>::off(k, L3N));
    UNROLL for (int hf = 0; hf < 2; ++hf) s[hf] = st ? st[img * L3N + w * 16 + r + 8 * hf] : sx_;
    ln_cells(a, s, rs, mrs);
    if constexpr (L3_OVER) {                                             // values first; when every warp has them, their weights make room for the keys
      static_assert(!L3_OVER || (L3H == 9 && LA::VS >= LA::WP), "every warp has a row of cells; the values do not touch their own weights");
      CHUNKS for (int ch = 0; ch < 2; ++ch) {
        uint32_t y[8][2]; lnprod<true, 8>(a, wa + LA::WV * 512, k4a + LA::CV * 512, k2a + LA::BV * 512, ch * 8, rs, mrs, y);
        UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int n = 0; n < 8; ++n) vs[((2 * w + hf) * 16 + ch * 8 + n) * 32] = y[n][hf];
      }
      __syncthreads();
      CHUNKS for (int ch = 0; ch < 2; ++ch) {
        uint32_t y[8][2]; lnprod<false, 8>(a, wa + LA::WK * 512, k4a + LA::CK * 512, 0u, ch * 8, rs, mrs, y);
        UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int n = 0; n < 4; ++n) ks[((2 * w + hf) * 8 + ch * 4 + n) * 32] = make_uint2(y[2 * n][hf], y[2 * n + 1][hf]);
      }
    } else CHUNKS for (int ch = 0; ch < 2; ++ch) {
      uint32_t y[8][2];
      lnprod<false, 8>(a, wa + LA::WK * 512, k4a + LA::CK * 512, 0u, ch * 8, rs, mrs, y);
      UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int n = 0; n < 4; ++n) ks[((2 * w + hf) * 8 + ch * 4 + n) * 32] = make_uint2(y[2 * n][hf], y[2 * n + 1][hf]);
      lnprod<true, 8>(a, wa + LA::WV * 512, k4a + LA::CV * 512, k2a + LA::BV * 512, ch * 8, rs, mrs, y);
      UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int n = 0; n < 8; ++n) vs[((2 * w + hf) * 16 + ch * 8 + n) * 32] = y[n][hf];
    }
    CHUNKS for (int ch = 0; ch < 2; ++ch) {
      UNROLL for (int n = 0; n < 8; ++n) { q[n][0] = q[n + 8][0]; q[n][1] = q[n + 8][1]; }
      uint32_t y[8][2]; lnprod<false, 8>(a, wa + LA::WQ * 512, k4a + LA::CQ * 512, 0u, ch * 8, rs, mrs, y); UNROLL for (int n = 0; n < 8; ++n) { q[n + 8][0] = y[n][0]; q[n + 8][1] = y[n][1]; }
    }
  }
  __syncthreads();
#ifndef ST_STAGE
  if (L3H <= 8 || w < 8) { UNROLL for (int i = 0; i < 8; ++i) sh[(LA::WQ + w + 8 * i) * 32 + t] = pw[i]; }
  __syncthreads(); const WA wp = wa + LA::WQ * 512;
#else
  const WA wp = wa + LA::WP * 512;
#endif
  if (w >= L3H) return;
  constexpr float sc = 0.17677669529663687f * 1.4426950408889634f; const uint32_t va = s0 + LA::VS * 512 + (((t >> 3) & 1) * 16 + (t >> 4)) * 128 + (t & 7) * 16; uint32_t o[16][2]; half2 m[2] = {h2(0u), h2(0u)};
  CHUNKS for (int hd = 0; hd < 4; ++hd) {
    float e[L3G][4]; UNROLL for (int n = 0; n < L3G; ++n) e[n][0] = e[n][1] = e[n][2] = e[n][3] = 0.f;
    UNROLL for (int kk = 0; kk < 2; ++kk) UNROLL for (int n = 0; n < L3G; ++n) { const uint2 b = ks[(n * 8 + hd * 2 + kk) * 32]; mma(e[n], q[2 * kk][0], q[2 * kk][1], q[2 * kk + 1][0], q[2 * kk + 1][1], b.x, b.y); }
    uint32_t pr[L3G][2]; float is[2];
    UNROLL for (int hf = 0; hf < 2; ++hf) {
      float mx = -3e38f, sum = 0.f; UNROLL for (int n = 0; n < L3G; ++n) mx = fmaxf(mx, fmaxf(e[n][2 * hf], e[n][2 * hf + 1])); mx = quad_max(mx) * -sc;
      UNROLL for (int n = 0; n < L3G; ++n) { const float u = ex2(fmaf(e[n][2 * hf], sc, mx)), v = ex2(fmaf(e[n][2 * hf + 1], sc, mx)); sum += u + v; pr[n][hf] = pk(u, v); }
      is[hf] = rcp(quad_sum(sum));
    }
    float f[4][4]; UNROLL for (int n = 0; n < 4; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.f;
    UNROLL for (int kk = 0; kk < L3H; ++kk) UNROLL for (int n = 0; n < 4; n += 2) {
      uint32_t b0, b1, b2, b3; ldm4t(b0, b1, b2, b3, va + (2 * kk * 16 + hd * 4 + n) * 128);
      mma(f[n], pr[2 * kk][0], pr[2 * kk][1], pr[2 * kk + 1][0], pr[2 * kk + 1][1], b0, b1); mma(f[n + 1], pr[2 * kk][0], pr[2 * kk][1], pr[2 * kk + 1][0], pr[2 * kk + 1][1], b2, b3);
    }
    UNROLL for (int n = 0; n < 12; ++n) UNROLL for (int hf = 0; hf < 2; ++hf) { q[n][hf] = q[n + 4][hf]; o[n][hf] = o[n + 4][hf]; }       // the next head's queries move to the front
    UNROLL for (int n = 0; n < 4; ++n) UNROLL for (int hf = 0; hf < 2; ++hf) { const uint32_t v = pk(f[n][2 * hf] * is[hf], f[n][2 * hf + 1] * is[hf]); o[12 + n][hf] = v; m[hf] = __hmax2(m[hf], habs2(v)); }
  }
  const Cells c = cell_steps(m[0], m[1], 0.004f); uint32_t a[1][4][4]; UNROLL for (int n = 0; n < 16; n += 2) UNROLL for (int hf = 0; hf < 2; ++hf) a[0][n >> 2][(n & 2) + hf] = q_s8(o[n][hf], o[n + 1][hf], c.inv[hf]);
  uint4* P = part + (blockIdx.x * L3H + w) * 512 + t;
  CHUNKS for (int ch = 0; ch < 4; ++ch) {
    int d[1][8][4]; prod8<false, 4, 8, 16, 1, 4>(a, wp, ch * 8, d); uint32_t y[8][2];
    UNROLL for (int n = 0; n < 8; ++n) { const float2 k = ldk2(k2a + LA::CP * 512 + (ch * 8 + n) * 32); UNROLL for (int hf = 0; hf < 2; ++hf) y[n][hf] = pk(fmaf(__int_as_float(d[0][n][2 * hf]), c.s[hf], -MAGF * c.s[hf]) * k.x, fmaf(__int_as_float(d[0][n][2 * hf + 1]), c.s[hf], -MAGF * c.s[hf]) * k.y); }
    UNROLL for (int i = 0; i < 4; ++i) stw(P + (ch * 4 + i) * 32, y[2 * i][0], y[2 * i][1], y[2 * i + 1][0], y[2 * i + 1][1]);
  }
}
// FO: Q8S = s8 with one step per cell (o, so) | I8C32, F16HWC = tensor of the engine (so_ = 1 / scale)
template <int FO>
__global__ __launch_bounds__(256, 1) void k_l3f(const char* x, const float* st, float sx_, const uint4* part, char* o, float* so, float so_, const uint4* wt, int N) {
  SHARED_HEAD(wt, LF::WC, LF::END) const uint32_t k2a = kb - 8 * j;
  for (int u = blockIdx.x + w * gridDim.x; u < N * L3H; u += gridDim.x * SG_W) {
    const int img = u / L3H, row = u % L3H, cell = row * 16 + r; uint32_t z[32][2]; half2 m[2] = {h2(0u), h2(0u)}; uint32_t a[1][8][4]; float s[2], rs[2], mrs[2];
    {
      const char* p = Word<I8C32>::template at<32>(x, img, L3N, cell, j); const uint4* P = part + (img * 2 * L3H + row) * 512 + t; half2 si[2]; UNROLL for (int hf = 0; hf < 2; ++hf) si[hf] = hc2(st ? st[img * L3N + cell + 8 * hf] : sx_);
      UNROLL for (int g = 0; g < 16; ++g) {
        const uint4 u0 = ldw(P + g * 32), u1 = ldw(P + (L3H * 16 + g) * 32); const uint32_t v[2][2] = {{ldgw(p + Word<I8C32>::off(g, L3N)) ^ 0x80808080u, 0u}, {ldgw(p + 256 + Word<I8C32>::off(g, L3N)) ^ 0x80808080u, 0u}};
        z[2 * g][0] = u2(__hfma2(i8_lo(v[0][0]), si[0], __hadd2(h2(u0.x), h2(u1.x)))); z[2 * g][1] = u2(__hfma2(i8_lo(v[1][0]), si[1], __hadd2(h2(u0.y), h2(u1.y))));
        z[2 * g + 1][0] = u2(__hfma2(i8_hi(v[0][0]), si[0], __hadd2(h2(u0.z), h2(u1.z)))); z[2 * g + 1][1] = u2(__hfma2(i8_hi(v[1][0]), si[1], __hadd2(h2(u0.w), h2(u1.w))));
        UNROLL for (int hf = 0; hf < 2; ++hf) m[hf] = __hmax2(m[hf], __hmax2(habs2(z[2 * g][hf]), habs2(z[2 * g + 1][hf])));
      }
      const Cells c = cell_steps(m[0], m[1], 0.004f); UNROLL for (int g = 0; g < 16; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) a[0][g >> 1][2 * (g & 1) + hf] = q_s8(z[2 * g][hf], z[2 * g + 1][hf], c.inv[hf]);
      s[0] = c.s[0]; s[1] = c.s[1]; ln_cells(a, s, rs, mrs);
    }
    CHUNKS for (int ch = 0; ch < 4; ++ch) {
      uint32_t h[8][2], aq[1][2][4]; float sh_[2]; lnprod<true, 16>(a, wa + LF::W1 * 512, kb + LF::C1 * 512, k2a + LF::B1 * 512, ch * 8, rs, mrs, h);
      UNROLL for (int hf = 0; hf < 2; ++hf) {
        half2 v = h2(0u); UNROLL for (int n = 0; n < 8; ++n) v = __hmax2(v, h2(h[n][hf])); const half2 inv = cell_inv(v, 255.f, sh_[hf]);
        UNROLL for (int n = 0; n < 8; n += 2) aq[0][n >> 2][(n & 2) + hf] = q_u8(h[n][hf], h[n + 1][hf], inv);
      }
      UNROLL for (int oc = 0; oc < 4; ++oc) {
        int d[1][8][4]; prod8<true, 2, 8, 16, 1, 2>(aq, wa + (LF::W2 + ch * 32) * 512, oc * 8, d);
        UNROLL for (int n = 0; n < 8; ++n) {
          const K4 k = ldk4(kb + LF::C2 * 512 + (oc * 8 + n) * 64); const float b = ch ? 0.f : 1.f;
          UNROLL for (int hf = 0; hf < 2; ++hf) { const float c = -MAGF * sh_[hf]; z[oc * 8 + n][hf] = u2(__hadd2(h2(z[oc * 8 + n][hf]), h2(pk(fmaf(fmaf(__int_as_float(d[0][n][2 * hf]), sh_[hf], c), k.a0, k.b0 * b), fmaf(fmaf(__int_as_float(d[0][n][2 * hf + 1]), sh_[hf], c), k.a1, k.b1 * b))))); }
        }
      }
    }
    char* q = const_cast<char*>(Word<(FO == F16HWC ? F16HWC : I8C32)>::template at<32>(o, img, L3N, cell, j)); constexpr int ROW = 8 * (FO == F16HWC ? 512 : 32);
    UNROLL for (int hf = 0; hf < 2; ++hf) {
      half2 f = hc2(so_);
      if constexpr (FO == Q8S) { half2 v = h2(0u); UNROLL for (int n = 0; n < 32; ++n) v = __hmax2(v, habs2(z[n][hf])); float s_; f = cell_inv(v, 127.f, s_); if (!j) so[img * L3N + cell + 8 * hf] = s_; }
      UNROLL for (int g = 0; g < 16; ++g) {
        if constexpr (FO == Q8S) *reinterpret_cast<uint32_t*>(q + hf * ROW + Word<I8C32>::off(g, L3N)) = q_s8(z[2 * g][hf], z[2 * g + 1][hf], f);
        else if constexpr (FO == I8C32) *reinterpret_cast<uint32_t*>(q + hf * ROW + Word<I8C32>::off(g, L3N)) = to_i8(__hmul2(h2(z[2 * g][hf]), f), __hmul2(h2(z[2 * g + 1][hf]), f));
        else *reinterpret_cast<uint2*>(q + hf * ROW + Word<F16HWC>::off(g, L3N)) = make_uint2(z[2 * g][hf], z[2 * g + 1][hf]);
      }
    }
  }
}
// fp16 HWC8 -> s8 with one step per cell
template <int D> __global__ __launch_bounds__(128) void k_l3q(const void* x, char* o, float* so) {
  const int t = threadIdx.x & 31, j = t & 3, u = blockIdx.x * 4 + (threadIdx.x >> 5), img = u / (L3N / 8), cell = (u % (L3N / 8)) * 8 + (t >> 2); uint2 v[16]; half2 m = h2(0u); const char* p = Word<F16HWC>::template at<32>(x, img, L3N, cell, j);
  UNROLL for (int k = 0; k < 16; ++k) { v[k] = *reinterpret_cast<const uint2*>(p + Word<F16HWC>::off(k, L3N)); m = __hmax2(m, __hmax2(habs2(v[k].x), habs2(v[k].y))); }
  float s; const half2 inv = cell_inv(m, 127.f, s); char* q = const_cast<char*>(Word<I8C32>::template at<32>(o, img, L3N, cell, j)); UNROLL for (int k = 0; k < 16; ++k) *reinterpret_cast<uint32_t*>(q + Word<I8C32>::off(k, L3N)) = q_s8(v[k].x, v[k].y, inv); if (!j) so[img * L3N + cell] = s;
}


}  // namespace sa
