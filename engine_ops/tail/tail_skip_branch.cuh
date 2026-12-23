// The 1 x 1 branch of the refiner's residual blocks with 128 channels, with the addition and the 2 x 2 average behind it:
//   out = y + W2 relu(W1 x + b1) + b2        (x = input of the block, y = output of its 3 x 3 branch), and on request the 2 x 2 average of out
// 8-bit values with one step per tensor: x, y, out, average with the engine's scales, the hidden values u8 with their full scale from the calibration file (larger ones clip). All sums are exact int32;
// y is rounded into the units of the products and is the start value of the sums. One launch instead of two or three layers: every tensor passes through the memory once.
// Persistent: one thread block per SM holds all weights in shared memory; a warp owns 2 lines x 16 cells with all channels. fp16 tensors (engines without INT8): x is converted first (one step for all of it).
#pragma once
#include "tail_pyramid_block.cuh"

namespace sa {

template <int HW, int W, int G, int HF> DFI void ld128(const char* p, uint32_t (&a)[4][4]) {
  constexpr int O = (G * W + 8 * HF) * 32, B = HW * 32;
  a[0][HF] = ldgo<O>(p); a[0][2 + HF] = ldgo<O + 16>(p); a[1][HF] = ldgo<O + B>(p); a[1][2 + HF] = ldgo<O + B + 16>(p); a[2][HF] = ldgo<O + 2 * B>(p); a[2][2 + HF] = ldgo<O + 2 * B + 16>(p); a[3][HF] = ldgo<O + 3 * B>(p); a[3][2 + HF] = ldgo<O + 3 * B + 16>(p);
}
template <bool U> DFI void prod128(const uint32_t (&a)[2][4][4], WA w, int (&d)[2][16][4]) {
  UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int n = 0; n < 16; n += 2) {
    uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, w + (k * 8 + n / 2) * 512); UNROLL for (int g = 0; g < 2; ++g) { mm<U>(d[g][n], a[g][k], b0, b1); mm<U>(d[g][n + 1], a[g][k], b2, b3); }
  }
}
DFI uint32_t word128(const int (&d)[2][16][4], int m, int g, int hf, const K4& k0, const K4& k1) {                          // four sums -> bytes, the constants map the full range to [0, 1]
  const int *e = d[g][2 * m], *f = d[g][2 * m + 1];
  return bytes4(fmas(__int_as_float(e[2 * hf]), k0.a0, k0.b0), fmas(__int_as_float(e[2 * hf + 1]), k0.a1, k0.b1), fmas(__int_as_float(f[2 * hf]), k1.a0, k1.b0), fmas(__int_as_float(f[2 * hf + 1]), k1.a1, k1.b1));
}
DFI float byte_f(uint32_t v, int i) { return __uint_as_float(__byte_perm(v, 0x4b400000u, 0x7650u + i)); }                     // 1.5 2^23 + byte i
template <int HW, int W, int M, int G, int HF> DFI void start_word(const char* p, int (&d)[2][16][4], const K4& k0, const K4& k1) {
  const uint32_t v = ldgo<(M >> 1) * HW * 32 + (M & 1) * 16 + (G * W + 8 * HF) * 32>(p) ^ 0x80808080u; int *e = d[G][2 * M], *f = d[G][2 * M + 1];
  e[2 * HF] = __float_as_int(fmaf(byte_f(v, 0), k0.a0, k0.b0)); e[2 * HF + 1] = __float_as_int(fmaf(byte_f(v, 1), k0.a1, k0.b1)); f[2 * HF] = __float_as_int(fmaf(byte_f(v, 2), k1.a0, k1.b0)); f[2 * HF + 1] = __float_as_int(fmaf(byte_f(v, 3), k1.a1, k1.b1));
}
template <int HW, int W, int M> DFI void start_words(const char* p, int (&d)[2][16][4], uint32_t kc) {
  const K4 k0 = ldk4(kc + 128 * M), k1 = ldk4(kc + 128 * M + 64); start_word<HW, W, M, 0, 0>(p, d, k0, k1); start_word<HW, W, M, 0, 1>(p, d, k0, k1); start_word<HW, W, M, 1, 0>(p, d, k0, k1); start_word<HW, W, M, 1, 1>(p, d, k0, k1);
}
template <int HW, int W, int M> DFI void out_words(const int (&d)[2][16][4], uint32_t kc, char* o) {
  const K4 k0 = ldk4(kc + 128 * M), k1 = ldk4(kc + 128 * M + 64); constexpr int O = (M >> 1) * HW * 32 + (M & 1) * 16;
  stgo<O>(o, word128(d, M, 0, 0, k0, k1) ^ 0x80808080u); stgo<O + 256>(o, word128(d, M, 0, 1, k0, k1) ^ 0x80808080u); stgo<O + W * 32>(o, word128(d, M, 1, 0, k0, k1) ^ 0x80808080u); stgo<O + W * 32 + 256>(o, word128(d, M, 1, 1, k0, k1) ^ 0x80808080u);
}

// weights: {k[2], b[2]} of 16 output blocks of W1 in units of the hidden tensor's full scale | {k[2], b[2]} of W2 (k = value of one unit of its sums) | W1 [k][n / 2] | W2 [k][n / 2]
struct SB { static constexpr int WC = 4, W2 = WC + 32, END = W2 + 32; };
// F: format of y, out and average (x: s8); POOL: with the average; s = step of x (mx: found at run time), sy = step of y, so, sp = 1 / scale of out and average
template <int F, bool POOL, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_skip(const char* x, float s, const int* mx, const char* y, float sy, char* o, char* op, float so, float sp, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 32, RW = W / 16; SHARED_HEAD(wt, SB::WC, SB::END)
  constexpr int KY = ST_SHARED_GROUPS(SB::WC + SG_W, SB::END) * 512, KP = KY + 1024;                // behind the weights: constants of y and of the average
  if (mx) s = rcp(__half2float(inv_of_(*mx)));
  if (threadIdx.x < 64) {
    float *c = reinterpret_cast<float*>(sh) + 4 * threadIdx.x, *e = c + 256; char* b = reinterpret_cast<char*>(sh); float *f = reinterpret_cast<float*>(b + KY) + 4 * threadIdx.x, *p = reinterpret_cast<float*>(b + KP) + 4 * threadIdx.x;
    for (int i = 0; i < 2; ++i) {
      const float k = e[i], v = e[2 + i], q = F == I8C32 ? sp : 1.f; c[i] *= s; c[2 + i] = fmaf(c[i], -MAGF, c[2 + i]);
      if (F == I8C32) { f[i] = sy / k; f[2 + i] = fmaf(f[i], -(MAGF + 128.f), MAGF); e[i] = k * so * (1.f / 255.f); e[2 + i] = fmaf(e[i], -MAGF, fmaf(v, so, 128.f) * (1.f / 255.f)); } else { f[i] = 1.f / k; f[2 + i] = MAGF; e[2 + i] = fmaf(k, -MAGF, v); }
      p[i] = k * q * .25f; p[2 + i] = fmaf(p[i], -2.f * MAGF, v * q * .5f);
    }
  }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 2 * (q / RW), x0 = (q % RW) * 16 + r, cell = row * W + x0; const long long c8 = (static_cast<long long>(img * 4) * HW + cell) * 32 + 4 * j; int d[2][16][4]; uint32_t a[2][4][4];
    ld128<HW, W, 0, 0>(x + c8, a[0]); ld128<HW, W, 0, 1>(x + c8, a[0]); ld128<HW, W, 1, 0>(x + c8, a[1]); ld128<HW, W, 1, 1>(x + c8, a[1]);
    UNROLL for (int g = 0; g < 2; ++g) UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int i = 0; i < 4; ++i) d[g][n][i] = MAGIC;
    prod128<false>(a, wa + SB::WC * 512, d);
    UNROLL for (int m = 0; m < 8; ++m) { const K4 k0 = ldk4(kb + 128 * m), k1 = ldk4(kb + 128 * m + 64); UNROLL for (int g = 0; g < 2; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) a[g][m >> 1][2 * (m & 1) + hf] = word128(d, m, g, hf, k0, k1); }
    if constexpr (F == I8C32) {
      const char* p = y + c8; const uint32_t kc = kb + KY; start_words<HW, W, 0>(p, d, kc); start_words<HW, W, 1>(p, d, kc); start_words<HW, W, 2>(p, d, kc); start_words<HW, W, 3>(p, d, kc); start_words<HW, W, 4>(p, d, kc); start_words<HW, W, 5>(p, d, kc); start_words<HW, W, 6>(p, d, kc); start_words<HW, W, 7>(p, d, kc);
    } else UNROLL for (int g = 0; g < 2; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const char* p = Word<F16HWC>::template at<16>(y, img, HW, cell + g * W + 8 * hf, j);
      UNROLL for (int m = 0; m < 8; ++m) {
        const uint2 v = ldg2(p + Word<F16HWC>::off(m, HW)); const K4 k0 = ldk4(kb + KY + 128 * m), k1 = ldk4(kb + KY + 128 * m + 64); int *e = d[g][2 * m], *f = d[g][2 * m + 1];
        e[2 * hf] = __float_as_int(fmaf(__low2float(h2(v.x)), k0.a0, k0.b0)); e[2 * hf + 1] = __float_as_int(fmaf(__high2float(h2(v.x)), k0.a1, k0.b1)); f[2 * hf] = __float_as_int(fmaf(__low2float(h2(v.y)), k1.a0, k1.b0)); f[2 * hf + 1] = __float_as_int(fmaf(__high2float(h2(v.y)), k1.a1, k1.b1));
      }
    }
    prod128<true>(a, wa + SB::W2 * 512, d);
    if constexpr (F == I8C32) {
      char* p = o + c8; const uint32_t kc = kb + 1024; out_words<HW, W, 0>(d, kc, p); out_words<HW, W, 1>(d, kc, p); out_words<HW, W, 2>(d, kc, p); out_words<HW, W, 3>(d, kc, p); out_words<HW, W, 4>(d, kc, p); out_words<HW, W, 5>(d, kc, p); out_words<HW, W, 6>(d, kc, p); out_words<HW, W, 7>(d, kc, p);
    } else UNROLL for (int g = 0; g < 2; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      char* p = const_cast<char*>(Word<F16HWC>::template at<16>(o, img, HW, cell + g * W + 8 * hf, j));
      UNROLL for (int m = 0; m < 8; ++m) {
        const K4 k0 = ldk4(kb + 1024 + 128 * m), k1 = ldk4(kb + 1024 + 128 * m + 64); const int *e = d[g][2 * m], *f = d[g][2 * m + 1];
        *reinterpret_cast<uint2*>(p + Word<F16HWC>::off(m, HW)) = make_uint2(pk(fmaf(__int_as_float(e[2 * hf]), k0.a0, k0.b0), fmaf(__int_as_float(e[2 * hf + 1]), k0.a1, k0.b1)), pk(fmaf(__int_as_float(f[2 * hf]), k1.a0, k1.b0), fmaf(__int_as_float(f[2 * hf + 1]), k1.a1, k1.b1)));
      }
    }
    if constexpr (POOL) {                  // threads with even r keep the pooled cell of their first cell, odd r that of the second one
      const int e = r & 1; uint32_t h[16];
      UNROLL for (int n = 0; n < 16; ++n) {
        const K4 c = ldk4(kb + KP + n * 64); float v[4]; UNROLL for (int i = 0; i < 4; ++i) v[i] = fmaf(__int_as_float(d[0][n][i]) + __int_as_float(d[1][n][i]), i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0);
        const uint32_t h0 = pk(v[0], v[1]), h1 = pk(v[2], v[3]); h[n] = u2(__hadd2(h2(e ? h1 : h0), h2(sx(e ? h0 : h1, 4))));
      }
      char* p = const_cast<char*>(Word<F>::template at<16>(op, img, HW / 4, (row / 2) * (W / 2) + (x0 - r) / 2 + (r >> 1) + 4 * e, j));
      UNROLL for (int m = 0; m < 8; ++m) if constexpr (F == I8C32) *reinterpret_cast<uint32_t*>(p + Word<F>::off(m, HW / 4)) = to_i8(h2(h[2 * m]), h2(h[2 * m + 1])); else *reinterpret_cast<uint2*>(p + Word<F>::off(m, HW / 4)) = make_uint2(h[2 * m], h[2 * m + 1]);
    }
  }
}
// fp16 [N][H][W][128] -> s8 C/32 with the step of the largest value
template <int H, int W> __global__ __launch_bounds__(128) void k_skip_q(const void* x, const int* mx, char* o) {
  constexpr int HW = H * W; const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), img = u / (HW / 8), cell = (u % (HW / 8)) * 8 + (t >> 2); const half2 inv = __half2half2(inv_of_(*mx));
  const char* p = Word<F16HWC>::template at<16>(x, img, HW, cell, t & 3); char* q = const_cast<char*>(Word<I8C32>::template at<16>(o, img, HW, cell, t & 3));
  UNROLL for (int k = 0; k < 8; ++k) { const uint2 v = *reinterpret_cast<const uint2*>(p + Word<F16HWC>::off(k, HW)); *reinterpret_cast<uint32_t*>(q + Word<I8C32>::off(k, HW)) = q_s8(v.x, v.y, inv); }
}

}  // namespace sa
