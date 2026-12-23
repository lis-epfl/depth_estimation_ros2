// The recurrent unit of the refiner (two passes: 3 x 1 along the lines, 1 x 3 along the columns), 128 + 128 channels
//   z = sigmoid(Wz * (h | x) + bz),  r = sigmoid(Wr * (h | x) + br),  q = tanh(Wq * (r h | x) + bq),  h <- (1 - z) h + z q
// 8-bit products. h and r h: s8 with the step 1 / 127 (|h| <= 1). x: s8 with one step per CELL found at run time (k_gru_x), nothing clips; since the three taps of a convolution
// have different steps, the products of every tap are summed on their own (exact int32) and added up as fp32. Weights s8, one step per output for the h part and one for the x part.
// Launches: k_gru_x (only for fp16 x) | pass 1: k_gru<0> (half of the blocks z, half r h), k_gru<1> (q and the new state) | pass 2: k_gru<2>, k_gru<3>.
// Persistent: one thread block per SM holds the weights of one convolution (98 KB) in shared memory; a warp owns 2 lines x 16 cells with all channels.
// All 8-bit tensors in TensorRT's order C/32 HW32 (a thread owns 32-bit words); loaded word by word: the four registers of an operand are then in place without copies.
#pragma once
#include "tail_products2.h"
#ifndef SG_W
#define SG_W 8
#endif
#define TAPS CHUNKS            // the taps stay a loop: short code
#ifndef SG_NC
#define SG_NC 2              // output blocks at a time in the x part
#endif

namespace sa {

// weight stream: six convolutions z1 r1 q1 z2 r2 q2, each: constants 32 bytes per output block and thread j {kh[2], b[2], kx[2], 0, 0} (2048 bytes) | one group with the start value of the
// integer sums in all words | h part [tap][k][n / 2] | x part, 96 groups each
struct GL { static constexpr int MG = 4, WH = 5, WX = WH + 96, END = WX + 96, ALL = 6 * END; };

DFI void mmaq0(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint32_t (&m)[4]) {              // d = m + a b
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
}
DFI void fmat(float& z, float a, float b) { asm volatile("fma.rn.ftz.f32 %0, %1, %2, %0;" : "+f"(z) : "f"(a), "f"(b)); }                       // z += a b, in place
DFI void fmai(float& z, float a, float b) { asm volatile("fma.rn.ftz.f32 %0, %0, %1, %2;" : "+f"(z) : "f"(a), "f"(b)); }                       // z = z a + b, in place
DFI uint32_t ldgw(const char* p) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
// the 8 words a thread needs of a cell's 128 channels -> column hf (rows r / r + 8) of four operands; ok = false: zeros (outside of the image). HW = 7168: offsets as immediate operands, one address per cell
template <int OFF> DFI uint32_t ldgi(const char* p) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1 + %2];" : "=r"(r) : "l"(p), "n"(OFF)); return r; }
template <int HW, int K> DFI void ld1(const char* p, uint32_t (&a)[4][4], int hf) { a[K >> 1][2 * (K & 1) + hf] = ldgi<(K >> 1) * HW * 32 + (K & 1) * 16>(p); }
template <int HW> DFI void ld_i8c(const char* p, uint32_t (&a)[4][4], int hf) { ld1<HW, 0>(p, a, hf); ld1<HW, 1>(p, a, hf); ld1<HW, 2>(p, a, hf); ld1<HW, 3>(p, a, hf); ld1<HW, 4>(p, a, hf); ld1<HW, 5>(p, a, hf); ld1<HW, 6>(p, a, hf); ld1<HW, 7>(p, a, hf); }
template <int HW> DFI void ld_if(bool ok, const char* p, uint32_t (&a)[4][4], int hf) {
  UNROLL for (int k = 0; k < 4; ++k) a[k][hf] = a[k][2 + hf] = 0u;
  if (ok) ld_i8c<HW>(p, a, hf);
}

// x in fp16 (HWC) -> 8 bit with one step per cell
template <int H, int W>
__global__ __launch_bounds__(128) void k_gru_x(const void* x, char* xq, float* sx_) {
  constexpr int HW = H * W; const int t = threadIdx.x & 31, j = t & 3, u = blockIdx.x * 4 + (threadIdx.x >> 5), img = u / (HW / 16), cell = (u % (HW / 16)) * 16 + (t >> 2);
  uint32_t v[8][2][2]; half2 m[2];
  UNROLL for (int hf = 0; hf < 2; ++hf) {
    const char* p = Word<F16HWC>::template at<16>(x, img, HW, cell + 8 * hf, j);
    UNROLL for (int k = 0; k < 8; ++k) { const uint2 b = *reinterpret_cast<const uint2*>(p + Word<F16HWC>::off(k, HW)); v[k][hf][0] = b.x; v[k][hf][1] = b.y; const half2 y = __hmax2(__habs2(h2(b.x)), __habs2(h2(b.y))); m[hf] = k ? __hmax2(m[hf], y) : y; }
  }
  half2 a = __hmax2(h2(__byte_perm(u2(m[0]), u2(m[1]), 0x5410u)), h2(__byte_perm(u2(m[0]), u2(m[1]), 0x7632u))); a = __hmax2(a, h2(sx(u2(a), 1))); a = __hmax2(a, h2(sx(u2(a), 2)));
  UNROLL for (int hf = 0; hf < 2; ++hf) {
    const half h = __float2half(127.f * rcp(fmaxf(hf ? __high2float(a) : __low2float(a), 0.004f))); const half2 inv = __half2half2(h); char* o = const_cast<char*>(Word<I8C32>::template at<16>(xq, img, HW, cell + 8 * hf, j));
    UNROLL for (int k = 0; k < 8; ++k) *reinterpret_cast<uint32_t*>(o + Word<I8C32>::off(k, HW)) = q_s8(v[k][hf][0], v[k][hf][1], inv);
    if (!j) sx_[img * HW + cell + 8 * hf] = rcp(__half2float(h));
  }
}

// ST: 0, 2 = z (even blocks: words 127 tanh(y / 2) + 128) and r h (odd blocks) of pass 1, 2; 1, 3 = q and the new state. PC: x has one step per cell (sx_), else the step xs. FO: output of pass 2 (F16HWC | I8C32, so = 1 / scale)
template <int ST, bool PC, int FO, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_gru(const char* h, const char* x, const float* sx_, float xs, const char* hc, const char* zc, char* o0, char* o1, float so, const uint4* wt, int N) {
  // h: operand of the h part (state or r h), hc: the state (for r h and the new state), zc: z; o0: z | new state | output, o1: r h
  constexpr bool ZR = !(ST & 1), V = ST < 2; constexpr int TG = 2, HW = H * W, RW = W / 16, PER = HW / 32;
  extern __shared__ __align__(16) uint4 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2; const bool isr = ZR && (blockIdx.x & 1);
  const uint4* wc = wt + ((ST >> 1) * 3 + (ZR ? isr : 2)) * GL::END * 32;
  for (int g = w; g < ST_SHARED_GROUPS(GL::WH, GL::END); g += SG_W) sh[g * 32 + t] = ldw(wc + g * 32 + t);
  __syncthreads();
  const WA wa = ST_WADDR(wc, sh, GL::WH); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 32 * j;
  const int nb = ZR ? gridDim.x >> 1 : gridDim.x, ib = ZR ? blockIdx.x >> 1 : blockIdx.x, total = N * PER, step = nb * SG_W;
  uint32_t mg[4]; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(mg[0]), "=r"(mg[1]), "=r"(mg[2]), "=r"(mg[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + GL::MG * 512));
  CHUNKS for (int u = ib * SG_W + w; u < total; u += step) {
    const int img = u / PER, q = u % PER, row = 2 * (q / RW), x0 = (q % RW) * 16 + r;
    int d[TG][16][4]; float c0[TG][2] = {};
    {   // h part: the three taps have one step
      uint32_t a[TG][4][4]; const char* hp = Word<I8C32>::template at<16>(h, img, HW, row * W + x0, j);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int i = 0; i < 4; ++i) d[g][n][i] = MAGIC;
      if (V) UNROLL for (int hf = 0; hf < 2; ++hf) ld_if<HW>(row > 0, hp + (8 * hf - W) * 32, a[0], hf);
      TAPS for (int tap = 0; tap < 3; ++tap) {
        UNROLL for (int g = V; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf)
          if (V) ld_if<HW>(tap < 2 || row + 2 < H, hp + (tap * W + 8 * hf) * 32, a[1], hf); else ld_if<HW>(x0 + 8 * hf + tap - 1 >= 0 && x0 + 8 * hf + tap - 1 < W, hp + (g * W + 8 * hf + tap - 1) * 32, a[g], hf);
        const WA wt_ = wa + (GL::WH + tap * 32) * 512;
        UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int n = 0; n < 16; n += 2) {
          uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * 8 + n / 2) * 512);
          UNROLL for (int g = 0; g < TG; ++g) { mmaq(d[g][n], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b0, b1); mmaq(d[g][n + 1], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b2, b3); }
        }
        if (V) UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i];
      }
    }
    float (&z)[TG][16][4] = reinterpret_cast<float(&)[TG][16][4]>(d);                       // from here on in units of kx: z = kh sum + b + sums of the taps x steps
    UNROLL for (int n = 0; n < 16; ++n) { const K4 c = ldk4(kb + n * 128); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int i = 0; i < 4; ++i) fmai(z[g][n][i], i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0); }
    {   // x part: one step per cell; cells outside of the image: step 0, any address
      uint32_t a[TG][4][4]; float s[TG][2]; const char* xp = Word<I8C32>::template at<16>(x, img, HW, row * W + x0, j); const float* sp = sx_ + img * HW + row * W + x0;
      auto get = [&](bool ok, int o, int g, int hf) { o = ok ? o : 0; ld_i8c<HW>(xp + o * 32, a[g], hf); const float v = PC ? sp[o] : xs; s[g][hf] = ok ? v : 0.f; };
      if (V) UNROLL for (int hf = 0; hf < 2; ++hf) get(row > 0, 8 * hf - W, 0, hf);
      TAPS for (int tap = 0; tap < 3; ++tap) {
        UNROLL for (int g = V; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf)
          if (V) get(tap < 2 || row + 2 < H, tap * W + 8 * hf, 1, hf); else get(x0 + 8 * hf + tap - 1 >= 0 && x0 + 8 * hf + tap - 1 < W, g * W + 8 * hf + tap - 1, g, hf);
        UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) c0[g][hf] += s[g][hf];
        const WA wt_ = wa + (GL::WX + tap * 32) * 512;
        UNROLL for (int n0 = 0; n0 < 16; n0 += SG_NC) {
          int e[TG][SG_NC][4];
          UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int n = 0; n < SG_NC; n += 2) {
            uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * 8 + (n0 + n) / 2) * 512);
            UNROLL for (int g = 0; g < TG; ++g) {
              if (k == 0) { mmaq0(e[g][n], a[g][k], b0, b1, mg); mmaq0(e[g][n + 1], a[g][k], b2, b3, mg); }
              else { mmaq(e[g][n], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b0, b1); mmaq(e[g][n + 1], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b2, b3); }
            }
          }
          UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < SG_NC; ++n) UNROLL for (int i = 0; i < 4; ++i) fmat(z[g][n0 + n][i], __int_as_float(e[g][n][i]), s[g][i >> 1]);
        }
        if (V) { UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i]; s[0][0] = s[1][0]; s[0][1] = s[1][1]; }
      }
    }
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const float c = c0[g][hf] * -MAGF; const int cell = (row + g) * W + x0 + 8 * hf;
      const char *hq = Word<I8C32>::template at<16>(hc, img, HW, cell, j), *zq = Word<I8C32>::template at<16>(zc, img, HW, cell, j); char* oq = const_cast<char*>(Word<FO>::template at<16>(ZR && isr ? o1 : o0, img, HW, cell, j));
      UNROLL for (int m = 0; m < 8; ++m) {
        float y[4];
        UNROLL for (int b = 0; b < 2; ++b) { const float2 kx = ldk2(kb + (2 * m + b) * 128 + 16); y[2 * b] = tanh_((z[g][2 * m + b][2 * hf] + c) * kx.x); y[2 * b + 1] = tanh_((z[g][2 * m + b][2 * hf + 1] + c) * kx.y); }
        const int off = Word<I8C32>::off(m, HW); const half2 half_ = hc2(0.5f), mg_ = hc2(1536.f); uint32_t o = 0;
        if constexpr (ZR) {
          if (!isr) o = madu<24>(fbits(fmaf(y[3], 127.498f, 8388608.f + 128.f + 181.f)), madu<16>(fbits(fmaf(y[2], 127.498f, 8388736.f)), madu<8>(fbits(fmaf(y[1], 127.498f, 8388736.f)), fbits(fmaf(y[0], 127.498f, 8388736.f)))));
          else { const uint32_t v = ldgw(hq + off) ^ 0x80808080u; o = __byte_perm(u2(__hfma2(__hfma2(h2(pk(y[0], y[1])), half_, half_), i8_lo(v), mg_)), u2(__hfma2(__hfma2(h2(pk(y[2], y[3])), half_, half_), i8_hi(v), mg_)), 0x6420u); }
        } else {
          const half2 y0 = h2(pk(y[0], y[1])), y1 = h2(pk(y[2], y[3])); const uint32_t v = ldgw(hq + off) ^ 0x80808080u, zw = ldgw(zq + off);
          const half2 one = hc2(1.f), h0 = i8_lo(v), h1 = i8_hi(v), z0 = __hsub2(h2(__byte_perm(zw, 0x3cu, 0x4140u)), one), z1 = __hsub2(h2(__byte_perm(zw, 0x3cu, 0x4342u)), one);       // z / 4
          const half2 d0 = __hfma2(y0, hc2(508.f), __hmul2(h0, hc2(-4.f))), d1 = __hfma2(y1, hc2(508.f), __hmul2(h1, hc2(-4.f)));
          if constexpr (ST == 1) o = __byte_perm(u2(__hfma2(z0, d0, __hadd2(h0, mg_))), u2(__hfma2(z1, d1, __hadd2(h1, mg_))), 0x6420u);
          else {
            const half2 k = hc2((FO == I8C32 ? so : 1.f) * (1.f / 127.f)), u0 = __hmul2(__hfma2(z0, d0, h0), k), u1 = __hmul2(__hfma2(z1, d1, h1), k);
            if constexpr (FO == I8C32) o = to_i8(u0, u1); else *reinterpret_cast<uint2*>(oq + Word<FO>::off(m, HW)) = make_uint2(u2(u0), u2(u1));
          }
        }
        if (FO == I8C32) *reinterpret_cast<uint32_t*>(oq + off) = o;
      }
    }
  }
}

// ---- x with ONE STEP for all cells (the engine's 8-bit tensor): everything is summed as integers. The h part is rounded into units of the x part (kx xs, about 5e-5 of the argument of
// tanh; the sum is a float with the exponent of 1.5 2^23, its bits are the start value of the integer sums), then the three taps of x go into the same int32 sums. The constants
// {kh / kx, b / kx, kx} of the stream are converted once per block for the step xs: {kh / (kx xs), 1.5 2^23 + b / (kx xs), kx xs, - 1.5 2^23 kx xs}. A sum beyond 2^22 stays monotonous (tanh = 1 long before).
template <int OFF> DFI void stgi(char* p, uint32_t v) { asm volatile("st.global.u32 [%0 + %2], %1;" :: "l"(p), "r"(v), "n"(OFF) : "memory"); }
DFI void fmaii(int& z, float a, float b) { asm volatile("fma.rn.ftz.f32 %0, %0, %1, %2;" : "+r"(z) : "f"(a), "f"(b)); }                       // bits of a float: z = z a + b
// tanh of the sums, gates and the new state: words of four channels, loads and stores with fixed offsets from one address
template <int HW, int M, int G, int HF, int W> struct Off { static constexpr int V = (M >> 1) * HW * 32 + (M & 1) * 16 + (G * W + 8 * HF) * 32; };
template <int ST, int FO, int H, int W, int M, int G, int HF>
DFI void word1(const int (&d)[2][16][4], const K4& k0, const K4& k1, bool isr, const char* hq, const char* zq, char* oq, char* of, float so) {
  constexpr bool ZR = !(ST & 1); constexpr int HW = H * W, OFF = Off<HW, M, G, HF, W>::V; const int *e = d[G][2 * M], *f = d[G][2 * M + 1];
  const float y0 = tanh_(fmaf(__int_as_float(e[2 * HF]), k0.a0, k0.b0)), y1 = tanh_(fmaf(__int_as_float(e[2 * HF + 1]), k0.a1, k0.b1)), y2 = tanh_(fmaf(__int_as_float(f[2 * HF]), k1.a0, k1.b0)), y3 = tanh_(fmaf(__int_as_float(f[2 * HF + 1]), k1.a1, k1.b1));
  const half2 mg = hc2(1536.f); uint32_t o = 0;
  if constexpr (ZR) {
    if (!isr) o = madu<24>(fbits(fmaf(y3, 127.498f, 8388608.f + 128.f + 181.f)), madu<16>(fbits(fmaf(y2, 127.498f, 8388736.f)), madu<8>(fbits(fmaf(y1, 127.498f, 8388736.f)), fbits(fmaf(y0, 127.498f, 8388736.f)))));
    else { const uint32_t v = ldgi<OFF>(hq) ^ 0x80808080u; const half2 half_ = hc2(.5f); o = __byte_perm(u2(__hfma2(__hfma2(h2(pk(y0, y1)), half_, half_), i8_lo(v), mg)), u2(__hfma2(__hfma2(h2(pk(y2, y3)), half_, half_), i8_hi(v), mg)), 0x6420u); }
  } else {
    const half2 q0 = h2(pk(y0, y1)), q1 = h2(pk(y2, y3)); const uint32_t v = ldgi<OFF>(hq) ^ 0x80808080u, zw = ldgi<OFF>(zq);
    const half2 one = hc2(1.f), h0 = i8_lo(v), h1 = i8_hi(v), z0 = __hsub2(h2(__byte_perm(zw, 0x3cu, 0x4140u)), one), z1 = __hsub2(h2(__byte_perm(zw, 0x3cu, 0x4342u)), one);       // z / 4
    const half2 d0 = __hfma2(q0, hc2(508.f), __hmul2(h0, hc2(-4.f))), d1 = __hfma2(q1, hc2(508.f), __hmul2(h1, hc2(-4.f)));
    if constexpr (ST == 1) o = __byte_perm(u2(__hfma2(z0, d0, __hadd2(h0, mg))), u2(__hfma2(z1, d1, __hadd2(h1, mg))), 0x6420u);
    else {
      const half2 k = hc2((FO == I8C32 ? so : 1.f) * (1.f / 127.f)), u0 = __hmul2(__hfma2(z0, d0, h0), k), u1 = __hmul2(__hfma2(z1, d1, h1), k);
      if constexpr (FO == I8C32) o = to_i8(u0, u1); else *reinterpret_cast<uint2*>(of + (G * W + 8 * HF) * 256 + Word<FO>::off(M, HW)) = make_uint2(u2(u0), u2(u1));
    }
  }
  if constexpr (FO == I8C32) stgi<OFF>(oq, o);
}
template <int ST, int FO, int H, int W, int M>
DFI void words1(const int (&d)[2][16][4], uint32_t kb, bool isr, const char* hq, const char* zq, char* oq, char* of, float so) {
  const K4 k0 = ldk4(kb + 2 * M * 128 + 16), k1 = ldk4(kb + (2 * M + 1) * 128 + 16);
  word1<ST, FO, H, W, M, 0, 0>(d, k0, k1, isr, hq, zq, oq, of, so); word1<ST, FO, H, W, M, 0, 1>(d, k0, k1, isr, hq, zq, oq, of, so); word1<ST, FO, H, W, M, 1, 0>(d, k0, k1, isr, hq, zq, oq, of, so); word1<ST, FO, H, W, M, 1, 1>(d, k0, k1, isr, hq, zq, oq, of, so);
}
template <int ST, int FO, int H, int W>
DFI void out1(const int (&d)[2][16][4], bool isr, const char* hq, const char* zq, char* o, long long cell, int img, int c, int j, uint32_t kb, float so) {
  char *oq = o + cell, *of = FO == F16HWC ? o + (static_cast<long long>(img) * (H * W) + c) * 256 + 8 * j : nullptr;
  words1<ST, FO, H, W, 0>(d, kb, isr, hq, zq, oq, of, so); words1<ST, FO, H, W, 1>(d, kb, isr, hq, zq, oq, of, so); words1<ST, FO, H, W, 2>(d, kb, isr, hq, zq, oq, of, so); words1<ST, FO, H, W, 3>(d, kb, isr, hq, zq, oq, of, so);
  words1<ST, FO, H, W, 4>(d, kb, isr, hq, zq, oq, of, so); words1<ST, FO, H, W, 5>(d, kb, isr, hq, zq, oq, of, so); words1<ST, FO, H, W, 6>(d, kb, isr, hq, zq, oq, of, so); words1<ST, FO, H, W, 7>(d, kb, isr, hq, zq, oq, of, so);
}
template <int ST, int FO, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_gru1(const char* h, const char* x, float xs, const char* hc, const char* zc, char* o0, char* o1, float so, const uint4* wt, int N) {
  constexpr bool ZR = !(ST & 1), V = ST < 2; constexpr int TG = 2, HW = H * W, RW = W / 16, PER = HW / 32;
  extern __shared__ __align__(16) uint4 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2; const bool isr = ZR && (blockIdx.x & 1);
  const uint4* wc = wt + ((ST >> 1) * 3 + (ZR ? isr : 2)) * GL::END * 32;
  for (int g = w; g < ST_SHARED_GROUPS(GL::WH, GL::END); g += SG_W) sh[g * 32 + t] = ldw(wc + g * 32 + t);
  __syncthreads();
  if (threadIdx.x < 64) { float* c = reinterpret_cast<float*>(sh) + 8 * threadIdx.x; const float q = 1.f / xs; for (int i = 0; i < 2; ++i) { c[i] *= q; c[2 + i] = fmaf(c[2 + i], q, MAGF); c[4 + i] *= xs; c[6 + i] = c[4 + i] * -MAGF; } }
  __syncthreads();
  const WA wa = ST_WADDR(wc, sh, GL::WH); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 32 * j;
  const int nb = ZR ? gridDim.x >> 1 : gridDim.x, ib = ZR ? blockIdx.x >> 1 : blockIdx.x, total = N * PER, step = nb * SG_W;
  CHUNKS for (int u = ib * SG_W + w; u < total; u += step) {
    const int img = u / PER, q = u % PER, row = 2 * (q / RW), x0 = (q % RW) * 16 + r; const long long cell = (static_cast<long long>(img * 4) * HW + row * W + x0) * 32 + 4 * j;
    int d[TG][16][4]; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int i = 0; i < 4; ++i) d[g][n][i] = MAGIC;
    auto part = [&](const char* p, int G0) {              // sums of the three taps of one input
      uint32_t a[TG][4][4];
      if (V) UNROLL for (int hf = 0; hf < 2; ++hf) ld_if<HW>(row > 0, p + (8 * hf - W) * 32, a[0], hf);
      TAPS for (int tap = 0; tap < 3; ++tap) {
        UNROLL for (int g = V; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf)
          if (V) ld_if<HW>(tap < 2 || row + 2 < H, p + (tap * W + 8 * hf) * 32, a[1], hf); else ld_if<HW>(x0 + 8 * hf + tap - 1 >= 0 && x0 + 8 * hf + tap - 1 < W, p + (g * W + 8 * hf + tap - 1) * 32, a[g], hf);
        const WA wt_ = wa + (G0 + tap * 32) * 512;
        UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int n = 0; n < 16; n += 2) {
          uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * 8 + n / 2) * 512);
          UNROLL for (int g = 0; g < TG; ++g) { mmaq(d[g][n], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b0, b1); mmaq(d[g][n + 1], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], b2, b3); }
        }
        if (V) UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i];
      }
    };
    part(h + cell, GL::WH);
    UNROLL for (int n = 0; n < 16; ++n) { const K4 c = ldk4(kb + n * 128); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int i = 0; i < 4; ++i) fmaii(d[g][n][i], i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0); }
    part(x + cell, GL::WX);
    out1<ST, FO, H, W>(d, isr, hc + cell, zc + cell, (ZR && isr ? o1 : o0), cell, img, row * W + x0, j, kb, so);
  }
}


}  // namespace sa
