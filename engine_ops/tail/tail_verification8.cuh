// The verification stage and the up-sampling head of tail_verification.cuh with ONE STEP PER TENSOR instead of one per cell (the same formulas and names):
//   a = relu(C0 * look + H s + b) | h = relu(Ca * a + ba) | r = relu(a + Cb * h + bb) | o4 = Co * r + bo, s' = s + D r + d, g8 = guide in 8 bit | y = E relu(U * (s' | g8) + bu) + be
// a, h, r and the 96 hidden values of the head: u8, s' and g8: s8, full scales from the calibration file (the tool that prepares the graph puts them into the constants; larger values clip, as in a quantised
// layer of the engine). So every sum is an exact int32 over all taps and all inputs: what is added (the state's product, a, s) is rounded into the units of the sums and is their start value.
// Launches: k_v0 (a) | k_v1 (h) | k_v2 (r) | k_v3 (o4, s', g8) | k_v4 (y). Persistent, one thread block per SM; a warp owns 4 lines x 16 cells with all channels, in k_v4 2 lines x 16 cells.
#pragma once
#include "tail_skip_branch.cuh"

namespace sa {

// z += 3 x 3 convolution of a u8 tensor (64 channels) to NB blocks of 8 channels on 4 lines x 16 cells (conv64 with fewer outputs)
template <int NB, int H, int W> DFI void conv64n(const char* p, int row, int x0, WA w, int (&z)[4][NB][4]) {
  constexpr int HW = H * W;
  CHUNKS for (int dx = 0; dx < 3; ++dx) {
    uint32_t a[6][2][4]; const char* pd = p + (dx - 1) * 32; const int c0 = x0 + dx - 1, c1 = c0 + 8; const bool i0 = c0 >= 0, i1 = c1 < W, up = row > 0, dn = row + 4 < H;
    ld64_if<HW, W, -1, 0>(i0 && up, pd, a[0]); ld64_if<HW, W, -1, 1>(i1 && up, pd, a[0]); ld64_if<HW, W, 0, 0>(i0, pd, a[1]); ld64_if<HW, W, 0, 1>(i1, pd, a[1]); ld64_if<HW, W, 1, 0>(i0, pd, a[2]); ld64_if<HW, W, 1, 1>(i1, pd, a[2]);
    ld64_if<HW, W, 2, 0>(i0, pd, a[3]); ld64_if<HW, W, 2, 1>(i1, pd, a[3]); ld64_if<HW, W, 3, 0>(i0, pd, a[4]); ld64_if<HW, W, 3, 1>(i1, pd, a[4]); ld64_if<HW, W, 4, 0>(i0 && dn, pd, a[5]); ld64_if<HW, W, 4, 1>(i1 && dn, pd, a[5]);
    UNROLL for (int dy = 0; dy < 3; ++dy) UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int n = 0; n < NB; n += 2) {
      uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, w + ((dx * 3 + dy) * NB + k * (NB / 2) + n / 2) * 512);
      UNROLL for (int g = 0; g < 4; ++g) { mm<true>(z[g][n], a[g + dy][k], b0, b1); mm<true>(z[g][n + 1], a[g + dy][k], b2, b3); }
    }
  }
}
// start values of the sums of 32 channels (words M .. M + 3 of a cell) from an 8-bit tensor: byte (X = 0x80808080: signed ones + 128) x k + b in units of the sums
template <int HW, int W, uint32_t X, int M, int M0, int G, int HF> DFI void start_w(const char* p, int (&z)[4][8][4], const K4& k0, const K4& k1) {
  const uint32_t v = ldgo<(M >> 1) * HW * 32 + (M & 1) * 16 + (G * W + 8 * HF) * 32>(p) ^ X; int *e = z[G][2 * (M - M0)], *f = z[G][2 * (M - M0) + 1];
  e[2 * HF] = __float_as_int(fmaf(byte_f(v, 0), k0.a0, k0.b0)); e[2 * HF + 1] = __float_as_int(fmaf(byte_f(v, 1), k0.a1, k0.b1)); f[2 * HF] = __float_as_int(fmaf(byte_f(v, 2), k1.a0, k1.b0)); f[2 * HF + 1] = __float_as_int(fmaf(byte_f(v, 3), k1.a1, k1.b1));
}
template <int HW, int W, uint32_t X, int M, int M0> DFI void start_m(const char* p, uint32_t kc, int (&z)[4][8][4]) {
  const K4 k0 = ldk4(kc + 128 * M), k1 = ldk4(kc + 128 * M + 64);
  start_w<HW, W, X, M, M0, 0, 0>(p, z, k0, k1); start_w<HW, W, X, M, M0, 0, 1>(p, z, k0, k1); start_w<HW, W, X, M, M0, 1, 0>(p, z, k0, k1); start_w<HW, W, X, M, M0, 1, 1>(p, z, k0, k1);
  start_w<HW, W, X, M, M0, 2, 0>(p, z, k0, k1); start_w<HW, W, X, M, M0, 2, 1>(p, z, k0, k1); start_w<HW, W, X, M, M0, 3, 0>(p, z, k0, k1); start_w<HW, W, X, M, M0, 3, 1>(p, z, k0, k1);
}
// 32 channels of the output (words M .. of a cell, M0 = first word of the block of sums)
template <int HW, int W, uint32_t X, int M, int M0, int G, int HF> DFI void put_w(const int (&z)[4][8][4], const K4& k0, const K4& k1, char* o) {
  const int *e = z[G][2 * (M - M0)], *f = z[G][2 * (M - M0) + 1];
  stgo<(M >> 1) * HW * 32 + (M & 1) * 16 + (G * W + 8 * HF) * 32>(o, bytes4(fmas(__int_as_float(e[2 * HF]), k0.a0, k0.b0), fmas(__int_as_float(e[2 * HF + 1]), k0.a1, k0.b1), fmas(__int_as_float(f[2 * HF]), k1.a0, k1.b0), fmas(__int_as_float(f[2 * HF + 1]), k1.a1, k1.b1)) ^ X);
}
template <int HW, int W, uint32_t X, int M, int M0> DFI void put_m(const int (&z)[4][8][4], uint32_t kc, char* o) {
  const K4 k0 = ldk4(kc + 128 * M), k1 = ldk4(kc + 128 * M + 64);
  put_w<HW, W, X, M, M0, 0, 0>(z, k0, k1, o); put_w<HW, W, X, M, M0, 0, 1>(z, k0, k1, o); put_w<HW, W, X, M, M0, 1, 0>(z, k0, k1, o); put_w<HW, W, X, M, M0, 1, 1>(z, k0, k1, o);
  put_w<HW, W, X, M, M0, 2, 0>(z, k0, k1, o); put_w<HW, W, X, M, M0, 2, 1>(z, k0, k1, o); put_w<HW, W, X, M, M0, 3, 0>(z, k0, k1, o); put_w<HW, W, X, M, M0, 3, 1>(z, k0, k1, o);
}
// the products of 4 lines x 16 cells with a 1 x 1 matrix: KQ operands of 32 inputs -> 8 blocks of 8 outputs (ST: groups of the matrix between two operands)
template <bool U, int KQ, int ST> DFI void prod_1(const uint32_t (&a)[4][KQ][4], WA w, int (&z)[4][8][4]) {
  UNROLL for (int k = 0; k < KQ; ++k) UNROLL for (int n = 0; n < 8; n += 2) { uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, w + (k * ST + n / 2) * 512); UNROLL for (int g = 0; g < 4; ++g) { mm<U>(z[g][n], a[g][k], b0, b1); mm<U>(z[g][n + 1], a[g][k], b2, b3); } }
}
// fp16 -> s8 with a fixed step, larger values clip: k = 1 / (255 step); 128 / 255 has a rounding error in fp16 that the tool puts into the bias of the head's first layer
DFI half2 fmas2(half2 a, half2 b, half2 c) { uint32_t r; asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(u2(a)), "r"(u2(b)), "r"(u2(c))); return h2(r); }                       // clamped to [0, 1]
DFI uint32_t q_s8c(uint32_t a, uint32_t b, half2 k) { const half2 o = hc2(128.f / 255.f), f = hc2(255.f), m = hc2(1024.f); return __byte_perm(u2(__hfma2(fmas2(h2(a), k, o), f, m)), u2(__hfma2(fmas2(h2(b), k, o), f, m)), 0x6420u) ^ 0x80808080u; }
#define V_CELLS(PERX) const int img = u / (PERX), q = u % (PERX), row = 4 * (q / RW), x0 = (q % RW) * 16 + r; const bool left = q % RW == 0, right = q % RW == RW - 1; \
  const long long c64 = (static_cast<long long>(img * 2) * HW + row * W + x0) * 32 + 4 * j, c128 = (static_cast<long long>(img * 4) * HW + row * W + x0) * 32 + 4 * j

// a. Weights: {k[2], b[2]} of 8 output blocks in units of a's full scale, k for a step 1 of the look-up (one unit of the sums) | {unit of H s / unit of the sums [2] (both steps 1), 0, 0} | C0 [dx][dy][k][n / 2] | H [k][n / 2]
struct V0 { static constexpr int WC = 2, WH = WC + 72, END = WH + 16; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_v0(const char* x, float sx_, const char* s, float ss, char* a, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; SHARED_HEAD(wt, V0::WC, V0::END)
  if (threadIdx.x < 32) { float *c = reinterpret_cast<float*>(sh) + 4 * threadIdx.x, *e = c + 128; for (int i = 0; i < 2; ++i) { c[i] *= sx_; c[2 + i] = fmaf(c[i], -MAGF, c[2 + i]); e[i] *= ss / sx_; e[2 + i] = fmaf(e[i], -MAGF, MAGF); } }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    V_CELLS(PER); int z[4][8][4]; start64(z);
    { uint32_t v[4][4][4]; const char* p = s + c128; ld128<HW, W, 0, 0>(p, v[0]); ld128<HW, W, 0, 1>(p, v[0]); ld128<HW, W, 1, 0>(p, v[1]); ld128<HW, W, 1, 1>(p, v[1]); ld128<HW, W, 2, 0>(p, v[2]); ld128<HW, W, 2, 1>(p, v[2]); ld128<HW, W, 3, 0>(p, v[3]); ld128<HW, W, 3, 1>(p, v[3]);
      prod_1<false, 4, 4>(v, wa + V0::WH * 512, z); }
    UNROLL for (int n = 0; n < 8; ++n) { const K4 c = ldk4(kb + 512 + n * 64); UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int i = 0; i < 4; ++i) fmaib(z[g][n][i], i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0); }
    conv64<false, H, W>(x + c64, row, x0, left, right, wa + V0::WC * 512, z); words64<HW, W, 0u>(z, kb, a + c64);
  }
}
// h (ADD = false) and r (ADD: + a, in units of the sums). Weights: {k[2], b[2]} so that the full range of the output is [0, 1] and the start value 1.5 2^23 is taken off | the same for a's bytes -> start values | C [dx][dy][k][n / 2]
struct V1 { static constexpr int WC = 2, END = WC + 72; };
template <bool ADD, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_v1(const char* x, const char* a, char* o, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; SHARED_HEAD(wt, V1::WC, V1::END)
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    V_CELLS(PER); int z[4][8][4]; (void)c128;
    if constexpr (ADD) { start_m<HW, W, 0u, 0, 0>(a + c64, kb + 512, z); start_m<HW, W, 0u, 1, 0>(a + c64, kb + 512, z); start_m<HW, W, 0u, 2, 0>(a + c64, kb + 512, z); start_m<HW, W, 0u, 3, 0>(a + c64, kb + 512, z); } else start64(z);
    conv64<true, H, W>(x + c64, row, x0, left, right, wa + V1::WC * 512, z); words64<HW, W, 0u>(z, kb, o + c64);
  }
}
// o4, s', g8. Weights: {k[2], b[2]} of 2 output blocks of Co, value of the output | {k[2], b[2]} of 16 blocks of s' (the full range is [0, 1]) | the same: bytes of s -> start values, for a step 1 of s | 1 / (255 x step of g8) (one word) | Co [dx][dy][k] | D [k][n / 2]
struct V3 { static constexpr int KS = 1, KI = 3, KG = 5, WC = 6, WD = WC + 18, END = WD + 16; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_v3(const char* x, const char* s, float ss, const char* g_, half* o4, char* o, char* og, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; SHARED_HEAD(wt, V3::WC, V3::END) const half2 inv = __half2half2(__float2half(*reinterpret_cast<const float*>(reinterpret_cast<const char*>(sh) + V3::KG * 512)));
  if (threadIdx.x < 64) { float* c = reinterpret_cast<float*>(reinterpret_cast<char*>(sh) + V3::KI * 512) + 4 * threadIdx.x; for (int i = 0; i < 2; ++i) { c[i] *= ss; c[2 + i] = fmaf(c[i], -(MAGF + 128.f), MAGF); } }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    V_CELLS(PER); (void)left; (void)right;
    {
      int z[4][2][4]; UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = MAGIC;
      conv64n<2, H, W>(x + c64, row, x0, wa + V3::WC * 512, z);
      const K4 k0 = ldk4(kb), k1 = ldk4(kb + 64); half* p = o4 + static_cast<long long>(img) * 4 * HW + row * W + x0;
      UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        float y[4] = {fmaf(__int_as_float(z[g][0][2 * hf]), k0.a0, k0.b0), fmaf(__int_as_float(z[g][0][2 * hf + 1]), k0.a1, k0.b1), fmaf(__int_as_float(z[g][1][2 * hf]), k1.a0, k1.b0), fmaf(__int_as_float(z[g][1][2 * hf + 1]), k1.a1, k1.b1)};
        UNROLL for (int c = 0; c < 4; ++c) { y[c] += sx(y[c], 1); if (!j) p[g * W + 8 * hf + c * HW] = __float2half(y[c]); }      // rows 4 - 7 of the matrix (thread j = 1) hold what the 8-bit rounding of the rows 0 - 3 leaves over
      }
    }
    uint32_t v[4][2][4]; { const char* p = x + c64; ld64<HW, W, 0, 0>(p, v[0]); ld64<HW, W, 0, 1>(p, v[0]); ld64<HW, W, 1, 0>(p, v[1]); ld64<HW, W, 1, 1>(p, v[1]); ld64<HW, W, 2, 0>(p, v[2]); ld64<HW, W, 2, 1>(p, v[2]); ld64<HW, W, 3, 0>(p, v[3]); ld64<HW, W, 3, 1>(p, v[3]); }
    {
      int z[4][8][4]; const char* p = s + c128; char* e = o + c128; const uint32_t ki = kb + V3::KI * 512, ks = kb + V3::KS * 512; constexpr uint32_t X = 0x80808080u;
      start_m<HW, W, X, 0, 0>(p, ki, z); start_m<HW, W, X, 1, 0>(p, ki, z); start_m<HW, W, X, 2, 0>(p, ki, z); start_m<HW, W, X, 3, 0>(p, ki, z); prod_1<true, 2, 8>(v, wa + V3::WD * 512, z);
      put_m<HW, W, X, 0, 0>(z, ks, e); put_m<HW, W, X, 1, 0>(z, ks, e); put_m<HW, W, X, 2, 0>(z, ks, e); put_m<HW, W, X, 3, 0>(z, ks, e);
      start_m<HW, W, X, 4, 4>(p, ki, z); start_m<HW, W, X, 5, 4>(p, ki, z); start_m<HW, W, X, 6, 4>(p, ki, z); start_m<HW, W, X, 7, 4>(p, ki, z); prod_1<true, 2, 8>(v, wa + (V3::WD + 4) * 512, z);
      put_m<HW, W, X, 4, 4>(z, ks, e); put_m<HW, W, X, 5, 4>(z, ks, e); put_m<HW, W, X, 6, 4>(z, ks, e); put_m<HW, W, X, 7, 4>(z, ks, e);
    }
    UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const int cell = (row + g) * W + x0 + 8 * hf; const char* p = Word<F16HWC>::template at<8>(g_, img, HW, cell, j); char* e = const_cast<char*>(Word<I8C32>::template at<8>(og, img, HW, cell, j));
      UNROLL for (int k = 0; k < 4; ++k) { const uint2 t2 = ldg2(p + Word<F16HWC>::off(k, HW)); *reinterpret_cast<uint32_t*>(e + Word<I8C32>::off(k, HW)) = q_s8c(t2.x, t2.y, inv); }
    }
  }
}
// y as fp16 [N][H][W][8 OB]: OB = 8 blocks (one value per cell), 18 (two values per cell: the logits of the second one in the channels 64 .. 127, its corrections from 128 on, tail_plugin.cpp) or 20 (and the trust of every output pixel from 144 on) or 22 (and 16 features from 160 on).
// Weights: {k[2], b[2]} of 12 output blocks of U, the full range of the hidden values is [0, 1] (2 groups) | U [dx][dy][k: 4 of s', 2 of g8][n / 2], in units of k x step of s' | E in register order [k][n / 2] | {k[2], b[2]} of E (1 or 3 groups)
struct V4 { static constexpr int WC = 2, END = WC + 324, WE = END; };
template <int OB> struct V4E { static constexpr int CE = V4::WE + 3 * OB / 2, ALL = CE + (OB + 7) / 8; };
// NN output blocks of E from block n0 on: aq = hidden values (u8) of 2 lines x 16 cells
template <int NN, int OB, int HW, int W, int TG> DFI void v4_out(const uint32_t (&aq)[TG][3][4], const uint4* wt, char* o, int img, int cell, int t, int j, int n0) {
  int e[TG][NN][4]; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NN; ++n) UNROLL for (int i = 0; i < 4; ++i) e[g][n][i] = MAGIC;
  UNROLL for (int k = 0; k < 3; ++k) UNROLL for (int n = 0; n < NN; n += 2) { const uint4 b = ldw(wt + (V4::WE + k * (OB / 2) + (n0 + n) / 2) * 32 + t); UNROLL for (int g = 0; g < TG; ++g) { mm<true>(e[g][n], aq[g][k], b.x, b.y); mm<true>(e[g][n + 1], aq[g][k], b.z, b.w); } }
  UNROLL for (int k = 0; k < NN / 2; ++k) {
    const int kk = k + n0 / 2; const uint4 c0 = ldw(wt + V4E<OB>::CE * 32 + 8 * kk + j), c1 = ldw(wt + V4E<OB>::CE * 32 + 8 * kk + 4 + j);
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      auto y = [&](int n, int i, uint32_t kf, uint32_t bias) { return fmaf(__int_as_float(e[g][n][2 * hf + i]), __uint_as_float(kf), __uint_as_float(bias)); }; char* p = const_cast<char*>(Word<F16HWC>::template at<OB>(o, img, HW, cell + g * W + 8 * hf, j));
      *reinterpret_cast<uint2*>(p + Word<F16HWC>::off(kk, HW)) = make_uint2(pk(y(2 * k, 0, c0.x, c0.z), y(2 * k, 1, c0.y, c0.w)), pk(y(2 * k + 1, 0, c1.x, c1.z), y(2 * k + 1, 1, c1.y, c1.w)));
    }
  }
}
template <int HW, int W, int G, int HF> DFI void ld192_if(bool ok, const char* p, const char* g, uint32_t (&a)[6][4]) {
  UNROLL for (int k = 0; k < 6; ++k) a[k][HF] = a[k][2 + HF] = 0u;
  if (ok) {
    constexpr int O = (G * W + 8 * HF) * 32, B = HW * 32;
    a[0][HF] = ldgo<O>(p); a[0][2 + HF] = ldgo<O + 16>(p); a[1][HF] = ldgo<O + B>(p); a[1][2 + HF] = ldgo<O + B + 16>(p); a[2][HF] = ldgo<O + 2 * B>(p); a[2][2 + HF] = ldgo<O + 2 * B + 16>(p); a[3][HF] = ldgo<O + 3 * B>(p); a[3][2 + HF] = ldgo<O + 3 * B + 16>(p);
    a[4][HF] = ldgo<O>(g); a[4][2 + HF] = ldgo<O + 16>(g); a[5][HF] = ldgo<O + B>(g); a[5][2 + HF] = ldgo<O + B + 16>(g);
  }
}
template <int H, int W, int OB>
__global__ __launch_bounds__(32 * SG_W, 1) void k_v4(const char* x, const char* g_, char* o, const uint4* wt, int N) {
  constexpr int NB = 12, TG = 2, HW = H * W, PER = HW / 32, RW = W / 16; SHARED_HEAD(wt, V4::WC, V4::END)
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 2 * (q / RW), x0 = (q % RW) * 16 + r, cell = row * W + x0; const bool up = row > 0, dn = row + 2 < H; uint32_t aq[TG][3][4];
    {
      const char *p0 = x + (static_cast<long long>(img * 4) * HW + cell) * 32 + 4 * j, *p1 = g_ + (static_cast<long long>(img * 2) * HW + cell) * 32 + 4 * j;
      int z[TG][NB][4]; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NB; ++n) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = MAGIC;
      CHUNKS for (int dx = 0; dx < 3; ++dx) {
        uint32_t a[4][6][4]; const char *pd = p0 + (dx - 1) * 32, *gd = p1 + (dx - 1) * 32; const bool i0 = x0 + dx - 1 >= 0, i1 = x0 + dx + 7 < W;
        ld192_if<HW, W, -1, 0>(i0 && up, pd, gd, a[0]); ld192_if<HW, W, -1, 1>(i1 && up, pd, gd, a[0]); ld192_if<HW, W, 0, 0>(i0, pd, gd, a[1]); ld192_if<HW, W, 0, 1>(i1, pd, gd, a[1]);
        ld192_if<HW, W, 1, 0>(i0, pd, gd, a[2]); ld192_if<HW, W, 1, 1>(i1, pd, gd, a[2]); ld192_if<HW, W, 2, 0>(i0 && dn, pd, gd, a[3]); ld192_if<HW, W, 2, 1>(i1 && dn, pd, gd, a[3]);
        UNROLL for (int dy = 0; dy < 3; ++dy) UNROLL for (int k = 0; k < 6; ++k) UNROLL for (int n = 0; n < NB; n += 2) {
          uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wa + (V4::WC + (dx * 3 + dy) * 36 + k * 6 + n / 2) * 512);
          UNROLL for (int g = 0; g < TG; ++g) { mm<false>(z[g][n], a[g + dy][k], b0, b1); mm<false>(z[g][n + 1], a[g + dy][k], b2, b3); }
        }
      }
      UNROLL for (int m = 0; m < NB / 2; ++m) {
        const K4 k0 = ldk4(kb + 128 * m), k1 = ldk4(kb + 128 * m + 64);
        UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { const int *e = z[g][2 * m], *f = z[g][2 * m + 1];
          aq[g][m >> 1][2 * (m & 1) + hf] = bytes4(fmas(__int_as_float(e[2 * hf]), k0.a0, k0.b0), fmas(__int_as_float(e[2 * hf + 1]), k0.a1, k0.b1), fmas(__int_as_float(f[2 * hf]), k1.a0, k1.b0), fmas(__int_as_float(f[2 * hf + 1]), k1.a1, k1.b1)); }
      }
    }
    v4_out<8, OB, HW, W>(aq, wt, o, img, cell, t, j, 0);
    if constexpr (OB > 8) { v4_out<8, OB, HW, W>(aq, wt, o, img, cell, t, j, 8); v4_out<OB - 16, OB, HW, W>(aq, wt, o, img, cell, t, j, 16); }
  }
}
// fp16 [N][H][W][C] -> s8 C/32 with the step 1 / 127 (look-up and state of an engine without INT8)
template <int CB, int H, int W> __global__ __launch_bounds__(128) void k_v_q(const void* x, char* o) {
  constexpr int HW = H * W; const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), img = u / (HW / 8), cell = (u % (HW / 8)) * 8 + (t >> 2);
  const char* p = Word<F16HWC>::template at<CB>(x, img, HW, cell, t & 3); char* q = const_cast<char*>(Word<I8C32>::template at<CB>(o, img, HW, cell, t & 3));
  UNROLL for (int k = 0; k < CB / 2; ++k) { const uint2 v = ldg2(p + Word<F16HWC>::off(k, HW)); *reinterpret_cast<uint32_t*>(q + Word<I8C32>::off(k, HW)) = q_s8(v.x, v.y, hc2(127.f)); }
}

}  // namespace sa
