// Verification stage and up-sampling head behind the recurrent unit in one node:
//   a  = relu(C0 * look + H s + b)                      look = [N,61,H,W] of the node SphLook (int8 C/32, or fp16 HWC8), s = state [N,128,H,W] in [-1, 1]; C0: 3 x 3; all inputs in [-1, 1]
//   h  = relu(Ca * a + ba),  r = relu(a + Cb * h + bb)  residual block, 64 channels
//   o4 = Co * r + bo                                    four planes (fp16)
//   s' = s + D r + d                                    corrected state
//   y  = E relu(U * (s' | g) + bu) + be                 g = guide [N,64,H,W], U: 3 x 3, 192 -> 96, E: 1 x 1, 96 -> 64 (logits)
// All other products are 8 bit with one step per cell found at run time. Launches: k_st0 (a) | k_st1<0> (h) | k_st1<1> (r) | k_st2 (o4, s', guide in 8 bit) | k_st3 (y). Persistent, one thread block per SM.
#include "tail_refiner_input8.cuh"

namespace sa {

DFI uint2 ldg2(const char* p) { uint2 r; asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
// eight 32-bit words of the state (values in [-1, 1]): the engine's int8 tensor (step in sh) or fp16 (step 1 / 127)
// the same for 64 channels (look-up, step 1 / 127 or that of the tensor): two operands
template <int F, int HW> DFI void ld_look(const void* p, int img, int cell, int j, uint32_t (*q)[4], int hf) {
  if constexpr (F == I8C32) LdN<HW, 0, 4>::go(Word<I8C32>::template at<8>(p, img, HW, cell, j), q, hf);
  else { const char* b = Word<F16HWC>::template at<8>(p, img, HW, cell, j); UNROLL for (int k = 0; k < 4; ++k) { const uint2 v = ldg2(b + Word<F16HWC>::off(k, HW)); q[k >> 1][2 * (k & 1) + hf] = q_s8(v.x, v.y, hc2(127.f)); } }
}
template <int HW> DFI void ld_state(int F, const void* p, int img, int cell, int j, uint32_t (*q)[4], int hf) {
  if (F == I8C32) LdN<HW, 0, 8>::go(Word<I8C32>::template at<16>(p, img, HW, cell, j), q, hf);
  else { const char* b = Word<F16HWC>::template at<16>(p, img, HW, cell, j); UNROLL for (int k = 0; k < 8; ++k) { const uint2 v = ldg2(b + Word<F16HWC>::off(k, HW)); q[k >> 1][2 * (k & 1) + hf] = q_s8(v.x, v.y, hc2(127.f)); } }
}
#define ST_IQ const int img = u / PER, q = u % PER
#define SHARED_HEAD(WT, NC, ALL) \
  extern __shared__ __align__(16) uint4 sh[]; const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2; const uint4* wc = WT; \
  for (int g = w; g < ST_SHARED_GROUPS(NC, ALL); g += SG_W) sh[g * 32 + t] = ldw(wc + g * 32 + t); \
  __syncthreads(); const WA wa = ST_WADDR(wc, sh, NC); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 16 * j;
DFI void ld_mg(uint32_t (&mg)[4], uint32_t a) { asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(mg[0]), "=r"(mg[1]), "=r"(mg[2]), "=r"(mg[3]) : "r"(a)); }
// hidden values (fp16 pairs of NB blocks) -> ReLU -> u8 with one step per cell
template <int NB> DFI void put_u8(const uint32_t (&h)[NB], char* o, float* so, int img, int HW, int cell, int j) {
  half2 m = h2(0u); UNROLL for (int n = 0; n < NB; ++n) m = __hmax2(m, h2(h[n]));
  float s; const half2 inv = cell_inv(m, 255.f, s); char* p = const_cast<char*>(Word<I8C32>::template at<NB>(o, img, HW, cell, j));
  UNROLL for (int k = 0; k < NB / 2; ++k) *reinterpret_cast<uint32_t*>(p + Word<I8C32>::off(k, HW)) = q_u8(h[2 * k], h[2 * k + 1], inv);
  if (!j) so[img * HW + cell] = s;
}

// all inputs of the look-up lie in [-1, 1] and have one fixed step (sx), so all taps are summed exactly in int32
// weights: constants of 8 output blocks: {k of H [2], b [2]} | {k of C0 [2], 0, 0} (2 groups) | C0 [dx][dy][k][n / 2] | H [k][n / 2]
struct S0 { static constexpr int WX = 2, WH = WX + 72, END = WH + 16; };
template <int FX, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_st0(const void* x, float sx_, const void* s_, int fs, float ss, char* o, float* so, const uint4* wt, int N) {
  constexpr int NB = 8, TG = 2, HW = H * W, PER = HW / 32, RW = W / 16; SHARED_HEAD(wt, S0::WX, S0::END)
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 2 * (q / RW), x0 = (q % RW) * 16 + r, cell = row * W + x0; int z[TG][NB][4];
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NB; ++n) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = MAGIC;
    {
      uint32_t a[TG][2][4];
      auto get = [&](bool ok, int o_, int g, int hf) { ld_look<FX, HW>(x, img, cell + (ok ? o_ : 0), j, a[g], hf); UNROLL for (int k = 0; k < 2; ++k) { uint32_t &v0 = a[g][k][hf], &v1 = a[g][k][2 + hf]; v0 = ok ? v0 : 0u; v1 = ok ? v1 : 0u; } };
      CHUNKS for (int dx = 0; dx < 3; ++dx) {
        bool in[2]; UNROLL for (int hf = 0; hf < 2; ++hf) { const int xx = x0 + 8 * hf + dx - 1; in[hf] = xx >= 0 && xx < W; get(in[hf] && row > 0, 8 * hf + dx - 1 - W, 0, hf); }
        CHUNKS for (int dy = 0; dy < 3; ++dy) {
          UNROLL for (int hf = 0; hf < 2; ++hf) get(in[hf] && (dy < 2 || row + 2 < H), 8 * hf + dx - 1 + dy * W, 1, hf);
          const WA wt_ = wa + (S0::WX + (dx * 3 + dy) * 8) * 512;
          UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int n = 0; n < NB; n += 2) {
            uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * 4 + n / 2) * 512);
            UNROLL for (int g = 0; g < TG; ++g) { mm<false>(z[g][n], a[g][k], b0, b1); mm<false>(z[g][n + 1], a[g][k], b2, b3); }
          }
          UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i];
        }
      }
    }
    uint32_t aq[TG][4][4]; int d[TG][NB][4]; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) ld_state<HW>(fs, s_, img, cell + g * W + 8 * hf, j, aq[g], hf);
    prod8<false, 4, NB, NB / 2>(aq, wa + S0::WH * 512, 0, d); const float st = fs == I8C32 ? ss : 1.f / 127.f;
    uint32_t h[TG][2][NB];
    UNROLL for (int n = 0; n < NB; ++n) {
      const K4 c = ldk4(kb + n * 64), e0 = ldk4(kb + 512 + n * 64); const float e_a0 = e0.a0 * sx_, e_a1 = e0.a1 * sx_, k0 = c.a0 * st, k1 = c.a1 * st;
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) h[g][hf][n] = pk(fmaf(__int_as_float(z[g][n][2 * hf]) - MAGF, e_a0, fmaf(__int_as_float(d[g][n][2 * hf]) - MAGF, k0, c.b0)), fmaf(__int_as_float(z[g][n][2 * hf + 1]) - MAGF, e_a1, fmaf(__int_as_float(d[g][n][2 * hf + 1]) - MAGF, k1, c.b1)));
    }
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) put_u8<NB>(h[g][hf], o, so, img, HW, cell + g * W + 8 * hf, j);
  }
}

// 3 x 3, 64 -> 64, u8 inputs; ADD: + the tensor (r_, sr) of the same kind, then ReLU -> u8
template <bool ADD, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_st1(const char* a, const float* sa_, const char* r_, const float* sr, char* o, float* so, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 32, RW = W / 16; CONV_HEAD(2, 8, wt)
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ;
    conv33<2, 8, true, false, HW, H, W>(a, sa_, img, 2 * (q / RW), (q % RW) * 16 + r, j, wa, kb, mg, [&](const uint32_t (&h)[8], int cell) {
      uint32_t y[8];
      if constexpr (ADD) {
        const char* p = Word<I8C32>::template at<8>(r_, img, HW, cell, j); const half2 s = __half2half2(__float2half(sr[img * HW + cell]));
        UNROLL for (int k = 0; k < 4; ++k) { const uint32_t v = ldgw(p + Word<I8C32>::off(k, HW)); y[2 * k] = u2(__hfma2(__hadd2(h2(__byte_perm(v, 0x64u, 0x4140u)), hc2(-1024.f)), s, h2(h[2 * k]))); y[2 * k + 1] = u2(__hfma2(__hadd2(h2(__byte_perm(v, 0x64u, 0x4342u)), hc2(-1024.f)), s, h2(h[2 * k + 1]))); }      // 0x6400 + v = 1024 + v
      } else UNROLL for (int n = 0; n < 8; ++n) y[n] = h[n];
      put_u8<8>(y, o, so, img, HW, cell, j);
    });
  }
}

// o4 = 3 x 3, 64 -> 4 planes; s' = s + D r + d -> s8 with one step per cell; guide -> the same
//   weights: constants of the convolution (2 blocks) | start values | constants of D (16 blocks: 2 groups) | convolution (18 groups) | D [k][n / 2]
struct S2 { static constexpr int C1 = 2, WC = 4, WD = WC + 18, END = WD + 16; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_st2(const char* a, const float* sa_, const void* s_, int fs, float ss, const void* g_, int fg, float sg_, half* o4, char* o, float* so, char* og, float* sog, const uint4* wt, int N) {
  constexpr int TG = 2, HW = H * W, PER = HW / 32, RW = W / 16; SHARED_HEAD(wt, S2::WC, S2::END) uint32_t mg[4]; ld_mg(mg, kb - 16 * j + 512);
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 2 * (q / RW), x0 = (q % RW) * 16 + r;
    conv33<2, 2, true, false, HW, H, W>(a, sa_, img, row, x0, j, wa + (S2::WC - CL<2, 2>::WC) * 512, kb, mg, [&](const uint32_t (&h)[2], int cell) {
      if (!j) { half* p = o4 + static_cast<long long>(img) * 4 * HW + cell; const half2 v0 = h2(h[0]), v1 = h2(h[1]); p[0] = __low2half(v0); p[HW] = __high2half(v0); p[2 * HW] = __low2half(v1); p[3 * HW] = __high2half(v1); }
    });
    uint32_t aq[TG][2][4]; float sq[TG][2]; const half2 hs = hc2(fs == I8C32 ? ss : 1.f / 127.f);
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { const int cell = (row + g) * W + x0 + 8 * hf; LdN<HW, 0, 4>::go(Word<I8C32>::template at<8>(a, img, HW, cell, j), aq[g], hf); sq[g][hf] = sa_[img * HW + cell]; }
    uint32_t y[TG][2][16];
    UNROLL for (int n0 = 0; n0 < 16; n0 += 4) {
      int d[TG][4][4]; prod8<true, 2, 4, 8>(aq, wa + S2::WD * 512, n0, d);
      UNROLL for (int n = 0; n < 4; ++n) { const K4 c = ldk4(kb + S2::C1 * 512 + (n0 + n) * 64);
        UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { const float s = sq[g][hf], m = -MAGF * s; y[g][hf][n0 + n] = pk(fmaf(fmaf(__int_as_float(d[g][n][2 * hf]), s, m), c.a0, c.b0), fmaf(fmaf(__int_as_float(d[g][n][2 * hf + 1]), s, m), c.a1, c.b1)); } }
    }
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const int cell = (row + g) * W + x0 + 8 * hf; uint32_t v[4][4]; ld_state<HW>(fs, s_, img, cell, j, v, 0);
      UNROLL for (int k = 0; k < 8; ++k) { const uint32_t b = v[k >> 1][2 * (k & 1)] ^ 0x80808080u; y[g][hf][2 * k] = u2(__hfma2(i8_lo(b), hs, h2(y[g][hf][2 * k]))); y[g][hf][2 * k + 1] = u2(__hfma2(i8_hi(b), hs, h2(y[g][hf][2 * k + 1]))); }
      store_q8s([&](int n) { return y[g][hf][n]; }, const_cast<char*>(Word<I8C32>::template at<16>(o, img, HW, cell, j)), so + img * HW + cell, HW, j);
      if (fg == F16HWC) {
        const char* p = Word<F16HWC>::template at<8>(g_, img, HW, cell, j); uint32_t c[8]; half2 m = h2(0u); UNROLL for (int k = 0; k < 4; ++k) { const uint2 x = ldg2(p + Word<F16HWC>::off(k, HW)); c[2 * k] = x.x; c[2 * k + 1] = x.y; m = __hmax2(m, __hmax2(habs2(x.x), habs2(x.y))); }
        float s; const half2 inv = cell_inv(m, 127.f, s); char* e = const_cast<char*>(Word<I8C32>::template at<8>(og, img, HW, cell, j)); UNROLL for (int k = 0; k < 4; ++k) *reinterpret_cast<uint32_t*>(e + Word<I8C32>::off(k, HW)) = q_s8(c[2 * k], c[2 * k + 1], inv);
        if (!j) sog[img * HW + cell] = s;
      } else if (!j) sog[img * HW + cell] = sg_;
    }
  }
}

// logits: 3 x 3, 128 (s', steps ss) + 64 (guide, steps sg) -> 96, ReLU, 1 x 1 -> 64 as fp16 [N][H][W][64]
//   shared memory: constants of the convolution (12 blocks: 768 bytes), start value (16 bytes) | convolution [dx][dy][k: 4 state, 2 guide][n / 2]: 326 groups = all there is; read from global memory: E in register order [k][n / 2] (12 groups), its constants (1 group)
struct S3 { static constexpr int WC = 2, END = WC + 324, WE = END, CE = WE + 12, ALL = CE + 1; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_st3(const char* x, const float* sx_, const char* g_, const float* sg_, char* o, const uint4* wt, int N) {
  constexpr int NB = 12, TG = 2, HW = H * W, PER = HW / 32, RW = W / 16; SHARED_HEAD(wt, S3::WC, S3::END) uint32_t mg[4]; ld_mg(mg, kb - 16 * j + 768);
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 2 * (q / RW), x0 = (q % RW) * 16 + r, cell = row * W + x0; uint32_t aq[TG][3][4]; float sq[TG][2];
    {
      float z[TG][NB][4], c0[TG][2] = {}; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NB; ++n) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = 0.f;
      const char *xp = x + (static_cast<long long>(img) * 4 * HW + cell) * 32 + 4 * j, *gp = g_ + (static_cast<long long>(img) * 2 * HW + cell) * 32 + 4 * j; const float *xs = sx_ + img * HW + cell, *gs = sg_ + img * HW + cell;
      uint32_t a[TG][6][4]; float s[TG][2][2];
      auto get = [&](bool ok, int o_, int g, int hf) { o_ = ok ? o_ : 0; LdN<HW, 0, 8>::go(xp + o_ * 32, a[g], hf); LdN<HW, 0, 4>::go(gp + o_ * 32, a[g] + 4, hf); const float v0 = xs[o_], v1 = gs[o_]; s[g][hf][0] = ok ? v0 : 0.f; s[g][hf][1] = ok ? v1 : 0.f; };
      CHUNKS for (int dx = 0; dx < 3; ++dx) {
        bool in[2]; UNROLL for (int hf = 0; hf < 2; ++hf) { const int xx = x0 + 8 * hf + dx - 1; in[hf] = xx >= 0 && xx < W; get(in[hf] && row > 0, 8 * hf + dx - 1 - W, 0, hf); }
        CHUNKS for (int dy = 0; dy < 3; ++dy) {
          UNROLL for (int hf = 0; hf < 2; ++hf) get(in[hf] && (dy < 2 || row + 2 < H), 8 * hf + dx - 1 + dy * W, 1, hf);
          UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) c0[g][hf] += s[g][hf][0] + s[g][hf][1];
          const WA wt_ = wa + (S3::WC + (dx * 3 + dy) * 36) * 512;
          UNROLL for (int n = 0; n < NB; n += 2) UNROLL for (int p = 0; p < 2; ++p) {
            int e[TG][2][4]; const int k0 = p ? 4 : 0, k1 = p ? 6 : 4;
            UNROLL for (int k = k0; k < k1; ++k) {
              uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * 6 + n / 2) * 512);
              UNROLL for (int g = 0; g < TG; ++g) { if (k == k0) { mm0<false>(e[g][0], a[g][k], b0, b1, mg); mm0<false>(e[g][1], a[g][k], b2, b3, mg); } else { mm<false>(e[g][0], a[g][k], b0, b1); mm<false>(e[g][1], a[g][k], b2, b3); } }
            }
            UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int b = 0; b < 2; ++b) UNROLL for (int i = 0; i < 4; ++i) fmat(z[g][n + b][i], __int_as_float(e[g][b][i]), s[g][i >> 1][p]);
          }
          UNROLL for (int k = 0; k < 6; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i];
          UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int p = 0; p < 2; ++p) s[0][hf][p] = s[1][hf][p];
        }
      }
      uint32_t h[TG][2][NB]; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) c0[g][hf] *= -MAGF;
      UNROLL for (int n = 0; n < NB; ++n) { const K4 c = ldk4(kb + n * 64); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) h[g][hf][n] = pk(fmaf(z[g][n][2 * hf] + c0[g][hf], c.a0, c.b0), fmaf(z[g][n][2 * hf + 1] + c0[g][hf], c.a1, c.b1)); }
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        half2 m = h2(0u); UNROLL for (int n = 0; n < NB; ++n) m = __hmax2(m, h2(h[g][hf][n])); const half2 inv = cell_inv(m, 255.f, sq[g][hf]); UNROLL for (int k = 0; k < NB / 2; ++k) aq[g][k >> 1][2 * (k & 1) + hf] = q_u8(h[g][hf][2 * k], h[g][hf][2 * k + 1], inv);
      }
    }
    int e[TG][8][4];
    UNROLL for (int k = 0; k < 3; ++k) UNROLL for (int n = 0; n < 8; n += 2) {
      const uint4 b = ldw(wt + (S3::WE + k * 4 + n / 2) * 32 + t);
      UNROLL for (int g = 0; g < TG; ++g) { if (k == 0) { mm0<true>(e[g][n], aq[g][k], b.x, b.y, mg); mm0<true>(e[g][n + 1], aq[g][k], b.z, b.w, mg); } else { mm<true>(e[g][n], aq[g][k], b.x, b.y); mm<true>(e[g][n + 1], aq[g][k], b.z, b.w); } }
    }
    UNROLL for (int k = 0; k < 4; ++k) {
      const uint4 c0 = ldw(wt + S3::CE * 32 + 8 * k + j), c1 = ldw(wt + S3::CE * 32 + 8 * k + 4 + j); const float ka = __uint_as_float(c0.x), kb_ = __uint_as_float(c0.y), ba = __uint_as_float(c0.z), bb = __uint_as_float(c0.w), kc = __uint_as_float(c1.x), kd = __uint_as_float(c1.y), bc = __uint_as_float(c1.z), bd = __uint_as_float(c1.w);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        const float s = sq[g][hf], m = -MAGF * s; auto y = [&](int n, int i, float kk, float bias) { return fmaf(fmaf(__int_as_float(e[g][n][2 * hf + i]), s, m), kk, bias); };
        char* p = const_cast<char*>(Word<F16HWC>::template at<8>(o, img, HW, cell + g * W + 8 * hf, j)); *reinterpret_cast<uint2*>(p + Word<F16HWC>::off(k, HW)) = make_uint2(pk(y(2 * k, 0, ka, ba), y(2 * k, 1, kb_, bb)), pk(y(2 * k + 1, 0, kc, bc), y(2 * k + 1, 1, kd, bd)));
      }
    }
  }
}


}  // namespace sa
