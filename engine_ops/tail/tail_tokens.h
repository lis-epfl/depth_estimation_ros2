// Building blocks of the persistent 1 x 1 kernels: products in int8, conversions on pairs of fp16.
//
// CHANNEL ORDER. In the tensor-core result layout a thread (row r = tid / 4, j = tid % 4) owns the columns 2j, 2j + 1 of every block of 8. All kernels keep
// their token channels in the order
//     entry 2j + i of block 2g + b  =  channel 16 g + 4 j + 2 b + i  of the network
// Then the values a thread owns are 32-bit words of an int8 tensor (channels 4j .. 4j + 3 of a group of 16) and 64-bit words of an fp16 tensor: no
// exchange between threads, no 2-byte accesses (a store of 2-byte pairs costs 2.7 x the time of a store of words on the board: partial sectors), and four
// packed results of a fusion are the int8 operand of the next product. The weights are permuted once, offline.
#pragma once
#include "tail_shared.h"

namespace sa {

DFI void mmaq(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DFI float tanh_(float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI half2 h2(uint32_t v) { return *reinterpret_cast<half2*>(&v); }
DFI uint32_t u2(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
DFI half2 hc2(float x) { return __half2half2(__float2half(x)); }

// int8 bytes <-> fp16 pairs: 0x64 qq is 1024 + qq as fp16, 0x6600 + q is 1536 + q
DFI half2 i8_lo(uint32_t biased) { return __hadd2(h2(__byte_perm(biased, 0x64u, 0x4140u)), hc2(-1152.f)); }     // bytes 0, 1 (biased = word ^ 0x80808080)
DFI half2 i8_hi(uint32_t biased) { return __hadd2(h2(__byte_perm(biased, 0x64u, 0x4342u)), hc2(-1152.f)); }     // bytes 2, 3
// four values in units of int8 steps -> a word, saturated
DFI uint32_t to_i8(half2 a, half2 b) {
  const half2 hi = hc2(127.f), lo = hc2(-128.f), m = hc2(1536.f);
  return __byte_perm(u2(__hadd2(__hmax2(__hmin2(a, hi), lo), m)), u2(__hadd2(__hmax2(__hmin2(b, hi), lo), m)), 0x6420u);
}
// the same for values known to stay inside +-127.5 steps: scaling and rounding in one fma
DFI uint32_t to_i8_scaled(half2 a, half2 b, half2 inv) { const half2 m = hc2(1536.f); return __byte_perm(u2(__hfma2(a, inv, m)), u2(__hfma2(b, inv, m)), 0x6420u); }

constexpr int MAGIC = 0x4b400000;                                      // 1.5 * 2^23: integer start value of the int32 sums

// bilinear x (2, R) of an internal tensor (F16T) on packed pairs of fp16
template <int CB, int R>
DFI void tup2(const uint4* p, int HW, int H, int W, int ty, int tx, int t, uint32_t (&y)[CB], int img) {
  const int x = tx + (t >> 2), j = t & 3, y0 = max((ty - 1) >> 1, 0), y1 = min((ty + 1) >> 1, H - 1); const float fy = (ty & 1) ? 0.25f : 0.75f;
  const int num = 2 * x + 1 - R, xf = num >> (R == 4 ? 3 : 2); const float fx = (num - xf * 2 * R) * (1.f / (2 * R)); const int x0 = max(xf, 0), x1 = min(xf + 1, W - 1);
  const uint4* b = p + (img * HW * 4 + j) * (CB / 4); const uint4 *q0 = b + (y0 * W + x0) * CB, *q1 = b + (y0 * W + x1) * CB, *q2 = b + (y1 * W + x0) * CB, *q3 = b + (y1 * W + x1) * CB;
  const half2 w0 = hc2((1 - fy) * (1 - fx)), w1 = hc2((1 - fy) * fx), w2 = hc2(fy * (1 - fx)), w3 = hc2(fy * fx);
  UNROLL for (int c = 0; c < CB; c += 4) {
    const uint4 a0 = ldw(q0 + c / 4), a1 = ldw(q1 + c / 4), a2 = ldw(q2 + c / 4), a3 = ldw(q3 + c / 4);
#define SA_U(m) u2(__hfma2(h2(a3.m), w3, __hfma2(h2(a2.m), w2, __hfma2(h2(a1.m), w1, __hmul2(h2(a0.m), w0)))))
    y[c] = SA_U(x); y[c + 1] = SA_U(y); y[c + 2] = SA_U(z); y[c + 3] = SA_U(w);
#undef SA_U
  }
}

// ---- words of external tensors: address of the word / pair of words of thread (cell, j), group g of 16 channels at + word_off(g)
template <int F> struct Word;
template <> struct Word<I8C32> {
  template <int CB> DFI static const char* at(const void* p, int img, int HW, int cell, int j) { return reinterpret_cast<const char*>(p) + (static_cast<long long>(img) * (CB / 4) * HW + cell) * 32 + 4 * j; }
  DFI static int off(int g, int HW) { return (g >> 1) * HW * 32 + (g & 1) * 16; }
};
template <> struct Word<F16HWC> {
  template <int CB> DFI static const char* at(const void* p, int img, int HW, int cell, int j) { return reinterpret_cast<const char*>(p) + (static_cast<long long>(img) * HW + cell) * (16 * CB) + 8 * j; }
  DFI static int off(int g, int) { return g * 32; }
};

}  // namespace sa
