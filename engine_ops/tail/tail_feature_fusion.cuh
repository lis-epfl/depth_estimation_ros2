// Gated fusion of the transformer's output with the feature pyramid (feat_fusion_layer), left images only, 64 + 64 -> 64 channels:
//   w = clip(sigmoid(Wg2 relu(Cg0 * (a | b) + bg0) + bg2), 0.01, 0.99),   f = Wf2 relu(Cf0 * (a | b) + bf0) + bf2 + w a + (1 - w) b        (Cg0, Cf0: 3 x 3)
// a, b: s8 (C/32) with ONE STEP EACH (the engine's INT8 tensors; fp16 tensors are converted first with one step per tensor found at run time): the nine taps of an input are summed exactly in int32,
// the sum of the input with the smaller step is brought to the other step once. Hidden values u8 with one step per cell; f: s8 with one step per cell (Q8S, 64 channels).
// Kernels: k_ff (first the gate, then the rest; persistent, one thread block per SM); for fp16 inputs before it k_zero, k_amax and k_f2q (to s8).
#pragma once
#include "tail_residual_block.cuh"

namespace sa {

template <int NB> struct FL { static constexpr int MG = NB / 8 + 1, WC = MG + 1, WL = WC + 18 * NB, END = WL + NB; };        // constants {k[2], b[2]} of the convolution (NB blocks), of the 1 x 1 layer (8 blocks) | start values | [input][dx][dy][k][n / 2] | 1 x 1 [k][n / 2] (NB / 4 x 4)
template <int HW, int K> DFI void ld2(const char* p, uint32_t (*a)[4], int hf) { a[K >> 1][2 * (K & 1) + hf] = ldgi<(K >> 1) * HW * 32 + (K & 1) * 16>(p); }
template <int HW> DFI void ld_64(bool ok, const char* p, uint32_t (*a)[4], int hf) { UNROLL for (int k = 0; k < 2; ++k) a[k][hf] = a[k][2 + hf] = 0u; if (ok) { ld2<HW, 0>(p, a, hf); ld2<HW, 1>(p, a, hf); ld2<HW, 2>(p, a, hf); ld2<HW, 3>(p, a, hf); } }

template <int NB, int H, int W>
DFI void conv2f(const char* xa, const char* xb, float sa_, float sb_, int img, int row, int x0, int j, WA w, int (&d)[2][NB][4]) {
  constexpr int TG = 2, HW = H * W; const int cell = row * W + x0; const bool sw = sa_ > sb_; const float rr = sw ? sb_ / sa_ : sa_ / sb_, c = MAGF * (1.f - rr);
  UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NB; ++n) UNROLL for (int i = 0; i < 4; ++i) d[g][n][i] = MAGIC;
  CHUNKS for (int i = 0; i < 2; ++i) {
    const int part = i ^ (sw ? 1 : 0); const char* p = (part ? xb : xa) + (static_cast<long long>(img) * 2 * HW + cell) * 32 + 4 * j; uint32_t a[TG][2][4];
    CHUNKS for (int dx = 0; dx < 3; ++dx) {
      bool in[2]; UNROLL for (int hf = 0; hf < 2; ++hf) { const int x = x0 + 8 * hf + dx - 1; in[hf] = x >= 0 && x < W; ld_64<HW>(in[hf] && row > 0, p + (8 * hf + dx - 1 - W) * 32, a[0], hf); }
      CHUNKS for (int dy = 0; dy < 3; ++dy) {
        UNROLL for (int hf = 0; hf < 2; ++hf) ld_64<HW>(in[hf] && (dy < 2 || row + 2 < H), p + (8 * hf + dx - 1 + dy * W) * 32, a[1], hf);
        const WA wt = w + (part * 9 + dx * 3 + dy) * NB * 512;
        UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int n = 0; n < NB; n += 2) {
          uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt + (k * (NB / 2) + n / 2) * 512);
          UNROLL for (int g = 0; g < TG; ++g) { mmaq(d[g][n], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b0, b1); mmaq(d[g][n + 1], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b2, b3); }
        }
        UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int e = 0; e < 4; ++e) a[0][k][e] = a[1][k][e];
      }
    }
    if (i == 0) UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NB; ++n) UNROLL for (int e = 0; e < 4; ++e) d[g][n][e] = __float_as_int(fmaf(__int_as_float(d[g][n][e]), rr, c));
  }
}

DFI half inv_of(int m) { return __float2half(127.f * rcp(fmaxf(__int_as_float(m), 0.004f))); }
// GATE: w (8 bit: 127.498 tanh(y / 2) + 128) of 64 channels -> o; else f -> o (s8) and so (steps), wc = the gate
template <bool GATE, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_ff(const char* xa, const char* xb, float sa_, float sb_, const int* ma, const int* mb, const char* wc, char* o, float* so, const uint4* wt, int N) {
  constexpr int NB = GATE ? 8 : 16, TG = 2, HW = H * W, PER = HW / 32, RW = W / 16; using L = FL<NB>;
  extern __shared__ __align__(16) uint4 sh[]; const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2;
  if (ma) sa_ = rcp(__half2float(inv_of(*ma))); if (mb) sb_ = rcp(__half2float(inv_of(*mb)));        // converted fp16 tensors: the step found at run time
  for (int g = w; g < ST_SHARED_GROUPS(L::WC, L::END); g += SG_W) sh[g * 32 + t] = ldw(wt + g * 32 + t);
  __syncthreads();
  if (threadIdx.x < NB * 4) { float* q = reinterpret_cast<float*>(sh) + 4 * threadIdx.x; const float s = fmaxf(sa_, sb_); UNROLL for (int i = 0; i < 2; ++i) { const float k = q[i] * s; q[i] = k; q[2 + i] = fmaf(k, -MAGF, q[2 + i]); } }       // y = k (1.5 2^23 + sum) + b
  __syncthreads();
  const WA wa = ST_WADDR(wt, sh, L::WC); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 16 * j;
  uint32_t mg[4]; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(mg[0]), "=r"(mg[1]), "=r"(mg[2]), "=r"(mg[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + L::MG * 512));
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    const int img = u / PER, q = u % PER, row = 2 * (q / RW), x0 = (q % RW) * 16 + r; uint32_t aq[TG][NB / 4][4]; float s[TG][2];
    {
      int d[TG][NB][4]; conv2f<NB, H, W>(xa, xb, sa_, sb_, img, row, x0, j, wa + L::WC * 512, d);
      uint32_t h[TG][2][NB];
      UNROLL for (int n = 0; n < NB; ++n) { const K4 c = ldk4(kb + n * 64); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) h[g][hf][n] = pk(fmaf(__int_as_float(d[g][n][2 * hf]), c.a0, c.b0), fmaf(__int_as_float(d[g][n][2 * hf + 1]), c.a1, c.b1)); }
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        half2 m = h2(0u); UNROLL for (int n = 0; n < NB; ++n) m = __hmax2(m, h2(h[g][hf][n])); m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2)));
        const half v = __float2half(255.f * rcp(fmaxf(fmaxf(__low2float(m), __high2float(m)), 0.004f))); const half2 inv = __half2half2(v); s[g][hf] = rcp(__half2float(v));
        UNROLL for (int k = 0; k < NB / 2; ++k) aq[g][k >> 1][2 * (k & 1) + hf] = q_u8(h[g][hf][2 * k], h[g][hf][2 * k + 1], inv);
      }
    }
    int e[TG][8][4]; const WA wl = wa + L::WL * 512;
    UNROLL for (int k = 0; k < NB / 4; ++k) UNROLL for (int n = 0; n < 8; n += 2) {
      uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wl + (k * 4 + n / 2) * 512);
      UNROLL for (int g = 0; g < TG; ++g) { if (k == 0) { mm0<true>(e[g][n], aq[g][k], b0, b1, mg); mm0<true>(e[g][n + 1], aq[g][k], b2, b3, mg); } else { mm<true>(e[g][n], aq[g][k], b0, b1); mm<true>(e[g][n + 1], aq[g][k], b2, b3); } }
    }
    uint32_t y[TG][2][8]; float yt[TG][2][8][2];
    UNROLL for (int n = 0; n < 8; ++n) {
      const K4 c = ldk4(kb + (NB + n) * 64);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { const float v = s[g][hf], z = -MAGF * v; yt[g][hf][n][0] = fmaf(fmaf(__int_as_float(e[g][n][2 * hf]), v, z), c.a0, c.b0); yt[g][hf][n][1] = fmaf(fmaf(__int_as_float(e[g][n][2 * hf + 1]), v, z), c.a1, c.b1); if (!GATE) y[g][hf][n] = pk(yt[g][hf][n][0], yt[g][hf][n][1]); }
    }
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const long long at = (static_cast<long long>(img) * 2 * HW + (row + g) * W + x0 + 8 * hf) * 32 + 4 * j;
      if constexpr (GATE) {
        UNROLL for (int k = 0; k < 4; ++k) {
          const float* v = yt[g][hf][2 * k]; const float* v2 = yt[g][hf][2 * k + 1]; constexpr float M8 = 8388736.f;
          *reinterpret_cast<uint32_t*>(o + at + (k >> 1) * HW * 32 + (k & 1) * 16) = madu<24>(fbits(fmaf(tanh_(v2[1]), 127.498f, M8 + 181.f)), madu<16>(fbits(fmaf(tanh_(v2[0]), 127.498f, M8)), madu<8>(fbits(fmaf(tanh_(v[1]), 127.498f, M8)), fbits(fmaf(tanh_(v[0]), 127.498f, M8)))));
        }
      } else {
        const half2 ka = hc2(sa_), kb_ = hc2(-sb_), lo = hc2(.01f), hi = hc2(.99f), z4 = hc2(-4.f), q4 = hc2(.25f); half2 m = h2(0u);
        UNROLL for (int k = 0; k < 4; ++k) {
          const int off = (k >> 1) * HW * 32 + (k & 1) * 16; const uint32_t a = ldgw(xa + at + off) ^ 0x80808080u, b = ldgw(xb + at + off) ^ 0x80808080u, z = ldgw(wc + at + off);
          UNROLL for (int c = 0; c < 2; ++c) {
            const half2 bv = c ? i8_hi(b) : i8_lo(b), av = c ? i8_hi(a) : i8_lo(a), nb = __hmul2(bv, kb_);                                                    // -b
            half2 g_ = h2(c ? __byte_perm(z, 0x3cu, 0x4342u) : __byte_perm(z, 0x3cu, 0x4140u)); g_ = __hmin2(__hmax2(__hfma2(g_, hc2(4.f), z4), lo), hi);     // 0x3c00 + z = 1 + z / 1024
            const half2 v = __hsub2(__hfma2(g_, __hfma2(av, ka, nb), h2(y[g][hf][2 * k + c])), nb); y[g][hf][2 * k + c] = u2(v); m = __hmax2(m, habs2(u2(v)));
          }
        }
        m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2))); const half v = __float2half(127.f * rcp(fmaxf(fmaxf(__low2float(m), __high2float(m)), 0.004f))); const half2 inv = __half2half2(v);
        UNROLL for (int k = 0; k < 4; ++k) *reinterpret_cast<uint32_t*>(o + at + (k >> 1) * HW * 32 + (k & 1) * 16) = q_s8(y[g][hf][2 * k], y[g][hf][2 * k + 1], inv);
        if (!j) so[img * HW + (row + g) * W + x0 + 8 * hf] = rcp(__half2float(v));
      }
    }
  }
}

// fp16 tensor [N][H][W][64] -> s8 with one step for all of it: 1. the largest value (atomic maximum of the bits of a float), 2. the 8-bit values
template <int D> __global__ void k_amax(const half2* x, int* mx, int n) {             // n = number of pairs
  half2 m = h2(0u); for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) m = __hmax2(m, __habs2(x[i]));
  float v = fmaxf(__low2float(m), __high2float(m)); UNROLL for (int k = 16; k; k >>= 1) v = fmaxf(v, sx(v, k)); if (!(threadIdx.x & 31)) atomicMax(mx, __float_as_int(v));
}
template <int H, int W> __global__ __launch_bounds__(128) void k_f2q(const void* x, const int* mx, char* o) {
  constexpr int HW = H * W; const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), img = u / (HW / 8), cell = (u % (HW / 8)) * 8 + (t >> 2); const half2 inv = __half2half2(inv_of(*mx));
  const char* p = Word<F16HWC>::template at<8>(x, img, HW, cell, t & 3); char* q = const_cast<char*>(Word<I8C32>::template at<8>(o, img, HW, cell, t & 3));
  UNROLL for (int k = 0; k < 4; ++k) { const uint2 v = *reinterpret_cast<const uint2*>(p + Word<F16HWC>::off(k, HW)); *reinterpret_cast<uint32_t*>(q + Word<I8C32>::off(k, HW)) = q_s8(v.x, v.y, inv); }
}
template <int D> __global__ void k_zero(int* p, int n) { const int i = threadIdx.x; if (i < n) p[i] = 0; }


}  // namespace sa
