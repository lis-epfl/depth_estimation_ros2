// Tensor access of the kernels in the channel order of tail_tokens.h (whole words), results as packed fp16 pairs a[c][hf] (c = block of 8)
#pragma once
#include "tail_tokens.h"

namespace sa {

// mean of PY x PX cells per token (tokens ty, tx .. tx + 7 of the coarse grid; H, W = size of the fine tensor); PY = PX = 1: plain load
template <int F, int CB, int PY, int PX>
DFI void load7(const void* p, int img, int H, int W, int ty, int tx, int t, float s, uint32_t (*a)[2], int hf) {
  const int HW = H * W, j = t & 3, cell = ty * PY * W + (tx + (t >> 2)) * PX; constexpr int NC = PY * PX, STEP = F == I8C32 ? 32 : 16 * CB; const char* q = Word<F>::template at<CB>(p, img, HW, cell, j);
  static_assert(F != I8C32 || NC <= 4, "sums of 4 biased bytes stay below 1024");
  if constexpr (F == I8C32) {
    const half2 off = hc2(-(1024.f + 128.f * NC)), f = hc2(s / NC);
    UNROLL for (int g = 0; g < CB / 2; ++g) {
      const char* r = q + Word<F>::off(g, HW); half2 u, v;
      if constexpr (NC == 1) { const uint32_t b = *reinterpret_cast<const uint32_t*>(r) ^ 0x80808080u; u = h2(__byte_perm(b, 0x64u, 0x4140u)); v = h2(__byte_perm(b, 0x64u, 0x4342u)); }
      else {
        uint32_t lo = 0x64006400u, hi = 0x64006400u;                         // sums of bytes 0, 2 and 1, 3 in fields of 16 bits: 1024 + sum as fp16
        UNROLL for (int y = 0; y < PY; ++y) UNROLL for (int x = 0; x < PX; ++x) { const uint32_t b = *reinterpret_cast<const uint32_t*>(r + (y * W + x) * STEP) ^ 0x80808080u; lo += b & 0x00ff00ffu; hi += (b >> 8) & 0x00ff00ffu; }
        u = h2(__byte_perm(lo, hi, 0x5410u)); v = h2(__byte_perm(lo, hi, 0x7632u));
      }
      a[2 * g][hf] = u2(__hmul2(__hadd2(u, off), f)); a[2 * g + 1][hf] = u2(__hmul2(__hadd2(v, off), f));
    }
  } else {
    UNROLL for (int g = 0; g < CB / 2; ++g) {
      const char* r = q + Word<F>::off(g, HW);
      if constexpr (NC == 1) { const uint2 v = *reinterpret_cast<const uint2*>(r); a[2 * g][hf] = v.x; a[2 * g + 1][hf] = v.y; }
      else {
        float m[4] = {0.f, 0.f, 0.f, 0.f};
        UNROLL for (int y = 0; y < PY; ++y) UNROLL for (int x = 0; x < PX; ++x) { const uint2 v = *reinterpret_cast<const uint2*>(r + (y * W + x) * STEP); madd(v.x, 1.f / NC, m[0], m[1]); madd(v.y, 1.f / NC, m[2], m[3]); }
        a[2 * g][hf] = pk(m[0], m[1]); a[2 * g + 1][hf] = pk(m[2], m[3]);
      }
    }
  }
}
template <int F, int CB>
DFI void load7(const void* p, int img, int HW, int pos, int t, float s, uint32_t (*a)[2], int hf) { load7<F, CB, 1, 1>(p, img, 1, HW, 0, pos, t, s, a, hf); }

}  // namespace sa
