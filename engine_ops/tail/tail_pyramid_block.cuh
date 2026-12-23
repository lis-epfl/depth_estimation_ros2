// Residual block with 64 channels (feature pyramid, levels 0 and 1; eight images):
//   out = C2 * relu(C1 * x + b1) + W2 relu(W1 x + w1) + b2        (C1, C2: 3 x 3, W1, W2: 1 x 1), and on request its 2 x 2 average
// All values in 8 bit with ONE STEP per tensor: x: s8 with the engine's scale (an fp16 tensor is converted first with one step for all of it, found at run time); the hidden values: u8, full scale from
// the calibration file (the tool that prepares the graph puts it into the constants; larger values clip, as in a quantised layer of the engine). So every sum is an exact int32 over all taps: the 1 x 1 branch
// is rounded into the units of the 3 x 3 branch and is the start value of its sums. out, average: INT8 C/32 with the engine's scales, or fp16 HWC8.
// Launches: k_rb0 (both hidden tensors) | k_rb1. Persistent, one thread block per SM; a warp owns 4 lines x 16 cells with all channels.
#pragma once
#include "tail_verification.cuh"

namespace sa {

template <int OFF> DFI uint32_t ldgo(const char* p) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1 + %2];" : "=r"(r) : "l"(p), "n"(OFF)); return r; }
template <int OFF> DFI void stgo(char* p, uint32_t v) { asm volatile("st.global.u32 [%0 + %2], %1;" :: "l"(p), "r"(v), "n"(OFF) : "memory"); }
DFI float fmas(float a, float b, float c) { float r; asm("fma.rn.ftz.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }                        // clamped to [0, 1]
DFI void fmaib(int& z, float a, float b) { asm volatile("fma.rn.ftz.f32 %0, %0, %1, %2;" : "+r"(z) : "f"(a), "f"(b)); }                                              // on the bits of a float: z = z a + b
// four values in [0, 1] -> four bytes 0 .. 255 (2^23 + v has the integer v in its low bits; 181: takes the exponent bits of the first value out of the top byte)
DFI uint32_t bytes4(float a, float b, float c, float d) { return madu<24>(fbits(fmaf(d, 255.f, 8388608.f + 181.f)), madu<16>(fbits(fmaf(c, 255.f, 8388608.f)), madu<8>(fbits(fmaf(b, 255.f, 8388608.f)), fbits(fmaf(a, 255.f, 8388608.f))))); }

// the four words a thread needs of a cell's 64 channels, column HF of two operands; the cell G lines below and 8 HF columns right of p
template <int HW, int W, int G, int HF> DFI void ld64(const char* p, uint32_t (&a)[2][4]) {
  constexpr int O = (G * W + 8 * HF) * 32; a[0][HF] = ldgo<O>(p); a[0][2 + HF] = ldgo<O + 16>(p); a[1][HF] = ldgo<O + HW * 32>(p); a[1][2 + HF] = ldgo<O + HW * 32 + 16>(p);
}
template <int HW, int W, int G, int HF> DFI void ld64_if(bool ok, const char* p, uint32_t (&a)[2][4]) { a[0][HF] = a[0][2 + HF] = a[1][HF] = a[1][2 + HF] = 0u; if (ok) ld64<HW, W, G, HF>(p, a); }
// z += 3 x 3 convolution of an 8-bit tensor (64 channels, U: u8) on 4 lines x 16 cells; p = the thread's first word of its first cell, w = first weight group [dx][dy][k][n / 2]
template <bool U, int H, int W> DFI void conv64(const char* p, int row, int x0, bool left, bool right, WA w, int (&z)[4][8][4]) {
  constexpr int HW = H * W;
  CHUNKS for (int dx = 0; dx < 3; ++dx) {
    uint32_t a[6][2][4]; const char* pd = p + (dx - 1) * 32;                                     // lines -1 .. 4 of this column of taps
    if (row > 0 && row + 4 < H && !(dx == 0 && left) && !(dx == 2 && right)) {
      ld64<HW, W, -1, 0>(pd, a[0]); ld64<HW, W, -1, 1>(pd, a[0]); ld64<HW, W, 0, 0>(pd, a[1]); ld64<HW, W, 0, 1>(pd, a[1]); ld64<HW, W, 1, 0>(pd, a[2]); ld64<HW, W, 1, 1>(pd, a[2]);
      ld64<HW, W, 2, 0>(pd, a[3]); ld64<HW, W, 2, 1>(pd, a[3]); ld64<HW, W, 3, 0>(pd, a[4]); ld64<HW, W, 3, 1>(pd, a[4]); ld64<HW, W, 4, 0>(pd, a[5]); ld64<HW, W, 4, 1>(pd, a[5]);
    } else {
      const int c0 = x0 + dx - 1, c1 = c0 + 8; const bool i0 = c0 >= 0 && c0 < W, i1 = c1 >= 0 && c1 < W, up = row > 0, dn = row + 4 < H;
      ld64_if<HW, W, -1, 0>(i0 && up, pd, a[0]); ld64_if<HW, W, -1, 1>(i1 && up, pd, a[0]); ld64_if<HW, W, 0, 0>(i0, pd, a[1]); ld64_if<HW, W, 0, 1>(i1, pd, a[1]); ld64_if<HW, W, 1, 0>(i0, pd, a[2]); ld64_if<HW, W, 1, 1>(i1, pd, a[2]);
      ld64_if<HW, W, 2, 0>(i0, pd, a[3]); ld64_if<HW, W, 2, 1>(i1, pd, a[3]); ld64_if<HW, W, 3, 0>(i0, pd, a[4]); ld64_if<HW, W, 3, 1>(i1, pd, a[4]); ld64_if<HW, W, 4, 0>(i0 && dn, pd, a[5]); ld64_if<HW, W, 4, 1>(i1 && dn, pd, a[5]);
    }
    UNROLL for (int dy = 0; dy < 3; ++dy) UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int n = 0; n < 8; n += 2) {
      uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, w + ((dx * 3 + dy) * 8 + k * 4 + n / 2) * 512);
      UNROLL for (int g = 0; g < 4; ++g) { mm<U>(z[g][n], a[g + dy][k], b0, b1); mm<U>(z[g][n + 1], a[g + dy][k], b2, b3); }
    }
  }
}
// the 1 x 1 convolution on the same cells
template <bool U, int HW, int W> DFI void conv64_1(const char* p, WA w, int (&z)[4][8][4]) {
  uint32_t a[4][2][4]; ld64<HW, W, 0, 0>(p, a[0]); ld64<HW, W, 0, 1>(p, a[0]); ld64<HW, W, 1, 0>(p, a[1]); ld64<HW, W, 1, 1>(p, a[1]); ld64<HW, W, 2, 0>(p, a[2]); ld64<HW, W, 2, 1>(p, a[2]); ld64<HW, W, 3, 0>(p, a[3]); ld64<HW, W, 3, 1>(p, a[3]);
  UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int n = 0; n < 8; n += 2) {
    uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, w + (k * 4 + n / 2) * 512); UNROLL for (int g = 0; g < 4; ++g) { mm<U>(z[g][n], a[g][k], b0, b1); mm<U>(z[g][n + 1], a[g][k], b2, b3); }
  }
}
DFI void start64(int (&z)[4][8][4]) { UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = MAGIC; }
// a word of the output: sums -> bytes (X = 0x80808080: signed values), M = word 0 .. 3 of a cell, G, HF = cell; k0, k1 = {scale[2], offset[2]} of its two output blocks, so that the full range is [0, 1]
template <int HW, int W, uint32_t X, int M, int G, int HF> DFI void word64(const int (&z)[4][8][4], const K4& k0, const K4& k1, char* o) {
  const int *e = z[G][2 * M], *f = z[G][2 * M + 1]; const float a = fmas(__int_as_float(e[2 * HF]), k0.a0, k0.b0), b = fmas(__int_as_float(e[2 * HF + 1]), k0.a1, k0.b1), c = fmas(__int_as_float(f[2 * HF]), k1.a0, k1.b0), d = fmas(__int_as_float(f[2 * HF + 1]), k1.a1, k1.b1);
  stgo<(M >> 1) * HW * 32 + (M & 1) * 16 + (G * W + 8 * HF) * 32>(o, bytes4(a, b, c, d) ^ X);
}
template <int HW, int W, uint32_t X, int M> DFI void words64_(const int (&z)[4][8][4], uint32_t kc, char* o) {
  const K4 k0 = ldk4(kc + 128 * M), k1 = ldk4(kc + 128 * M + 64);
  word64<HW, W, X, M, 0, 0>(z, k0, k1, o); word64<HW, W, X, M, 0, 1>(z, k0, k1, o); word64<HW, W, X, M, 1, 0>(z, k0, k1, o); word64<HW, W, X, M, 1, 1>(z, k0, k1, o);
  word64<HW, W, X, M, 2, 0>(z, k0, k1, o); word64<HW, W, X, M, 2, 1>(z, k0, k1, o); word64<HW, W, X, M, 3, 0>(z, k0, k1, o); word64<HW, W, X, M, 3, 1>(z, k0, k1, o);
}
template <int HW, int W, uint32_t X> DFI void words64(const int (&z)[4][8][4], uint32_t kc, char* o) { words64_<HW, W, X, 0>(z, kc, o); words64_<HW, W, X, 1>(z, kc, o); words64_<HW, W, X, 2>(z, kc, o); words64_<HW, W, X, 3>(z, kc, o); }

DFI half inv_of_(int m) { return __float2half(127.f * rcp(fmaxf(__int_as_float(m), 0.004f))); }
// weights: constants {k[2], b[2]} of 8 output blocks of C1 | of W1, both in units of the hidden tensor's full scale | C1 [dx][dy][k][n / 2] | W1 [k][n / 2]
struct RB0 { static constexpr int WC = 2, WL = WC + 72, END = WL + 8; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_rb0(const char* x, float s, const int* mx, char* a, char* b, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; static_assert(H % 4 == 0, "lines"); SHARED_HEAD(wt, RB0::WC, RB0::END)
  if (mx) s = rcp(__half2float(inv_of_(*mx)));
  if (threadIdx.x < 64) { float* c = reinterpret_cast<float*>(sh) + 4 * threadIdx.x; for (int i = 0; i < 2; ++i) { c[i] *= s; c[2 + i] = fmaf(c[i], -MAGF, c[2 + i]); } }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 4 * (q / RW), x0 = (q % RW) * 16 + r; const long long o = (static_cast<long long>(img * 2) * HW + row * W + x0) * 32 + 4 * j; int z[4][8][4];
    start64(z); conv64_1<false, HW, W>(x + o, wa + RB0::WL * 512, z); words64<HW, W, 0u>(z, kb + 512, b + o);
    start64(z); conv64<false, H, W>(x + o, row, x0, q % RW == 0, q % RW == RW - 1, wa + RB0::WC * 512, z); words64<HW, W, 0u>(z, kb, a + o);
  }
}

// weights: {k[2], b[2]} of 8 output blocks (k = step of a sum of the 3 x 3 branch in units of the output) | {k of the 1 x 1 branch / k [2], 0, 0} | C2 | W2
struct RB1 { static constexpr int WC = 2, WL = WC + 72, END = WL + 8; };
template <int F> DFI void put64(const uint32_t (&h)[8], char* o, int img, int HW, int cell, int j) {
  char* p = const_cast<char*>(Word<F>::template at<8>(o, img, HW, cell, j));
  UNROLL for (int k = 0; k < 4; ++k) if constexpr (F == I8C32) *reinterpret_cast<uint32_t*>(p + Word<F>::off(k, HW)) = to_i8(h2(h[2 * k]), h2(h[2 * k + 1])); else *reinterpret_cast<uint2*>(p + Word<F>::off(k, HW)) = make_uint2(h[2 * k], h[2 * k + 1]);
}
// FO, FP: formats of out and of its average (FP = 0: none); so, sp = 1 / scale
template <int FO, int FP, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_rb1(const char* a, const char* b, char* o, char* op, float so, float sp, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; SHARED_HEAD(wt, RB1::WC, RB1::END)
  constexpr int KP = ST_SHARED_GROUPS(RB1::WC + SG_W, RB1::END) * 512;                            // behind the weights: constants of the average {k[2], b[2]}
  if (threadIdx.x < 32) {
    float *c = reinterpret_cast<float*>(sh) + 4 * threadIdx.x, *e = c + 128, *f = reinterpret_cast<float*>(reinterpret_cast<char*>(sh) + KP) + 4 * threadIdx.x;
    for (int i = 0; i < 2; ++i) {
      const float k = c[i], v = c[2 + i], p = FP == I8C32 ? sp : 1.f; f[i] = k * p * .25f; f[2 + i] = fmaf(f[i], -2.f * MAGF, v * p * .5f); e[2 + i] = fmaf(e[i], -MAGF, MAGF);
      if (FO == I8C32) { c[i] = k * so * (1.f / 255.f); c[2 + i] = fmaf(c[i], -MAGF, fmaf(v, so, 128.f) * (1.f / 255.f)); } else c[2 + i] = fmaf(k, -MAGF, v);
    }
  }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 4 * (q / RW), x0 = (q % RW) * 16 + r, cell = row * W + x0; const long long c8 = (static_cast<long long>(img * 2) * HW + cell) * 32 + 4 * j; int z[4][8][4];
    start64(z); conv64_1<true, HW, W>(b + c8, wa + RB1::WL * 512, z);
    UNROLL for (int n = 0; n < 8; ++n) { const K4 c = ldk4(kb + 512 + n * 64); UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int i = 0; i < 4; ++i) fmaib(z[g][n][i], i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0); }
    conv64<true, H, W>(a + c8, row, x0, q % RW == 0, q % RW == RW - 1, wa + RB1::WC * 512, z);
    if constexpr (FO == I8C32) words64<HW, W, 0x80808080u>(z, kb, o + c8);
    else UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      uint32_t y[8]; UNROLL for (int n = 0; n < 8; ++n) { const K4 c = ldk4(kb + n * 64); y[n] = pk(fmaf(__int_as_float(z[g][n][2 * hf]), c.a0, c.b0), fmaf(__int_as_float(z[g][n][2 * hf + 1]), c.a1, c.b1)); }
      put64<F16HWC>(y, o, img, HW, cell + g * W + 8 * hf, j);
    }
    if constexpr (FP != 0) {              // threads with even r keep the pooled cell of their first cell, odd r that of the second one
      const int e = r & 1; uint32_t y[2][8];
      UNROLL for (int n = 0; n < 8; ++n) {
        const K4 c = ldk4(kb + KP + n * 64);
        UNROLL for (int g = 0; g < 2; ++g) {
          const int *z0 = z[2 * g][n], *z1 = z[2 * g + 1][n]; float v[4]; UNROLL for (int i = 0; i < 4; ++i) v[i] = fmaf(__int_as_float(z0[i]) + __int_as_float(z1[i]), i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0);
          const uint32_t h0 = pk(v[0], v[1]), h1 = pk(v[2], v[3]); y[g][n] = u2(__hadd2(h2(e ? h1 : h0), h2(sx(e ? h0 : h1, 4))));
        }
      }
      UNROLL for (int g = 0; g < 2; ++g) put64<FP>(y[g], op, img, HW / 4, (row / 2 + g) * (W / 2) + (x0 - r) / 2 + (r >> 1) + 4 * e, j);
    }
  }
}

// fp16 tensor [N][H][W][64] -> s8 with one step for all of it: 1. the largest value (atomic maximum of the bits of a float), 2. the 8-bit values
template <int D> __global__ void k_rb_zero(int* p) { if (!threadIdx.x) *p = 0; }
template <int D> __global__ void k_rb_max(const half2* x, int* mx, int n) {             // n = number of pairs
  half2 m = h2(0u); for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) m = __hmax2(m, __habs2(x[i]));
  float v = fmaxf(__low2float(m), __high2float(m)); UNROLL for (int k = 16; k; k >>= 1) v = fmaxf(v, sx(v, k)); if (!(threadIdx.x & 31)) atomicMax(mx, __float_as_int(v));
}
template <int H, int W> __global__ __launch_bounds__(128) void k_rb_q(const void* x, const int* mx, char* o) {
  constexpr int HW = H * W; const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), img = u / (HW / 8), cell = (u % (HW / 8)) * 8 + (t >> 2); const half2 inv = __half2half2(inv_of_(*mx));
  const char* p = Word<F16HWC>::template at<8>(x, img, HW, cell, t & 3); char* q = const_cast<char*>(Word<I8C32>::template at<8>(o, img, HW, cell, t & 3));
  UNROLL for (int k = 0; k < 4; ++k) { const uint2 v = *reinterpret_cast<const uint2*>(p + Word<F16HWC>::off(k, HW)); *reinterpret_cast<uint32_t*>(q + Word<I8C32>::off(k, HW)) = q_s8(v.x, v.y, inv); }
}


}  // namespace sa
