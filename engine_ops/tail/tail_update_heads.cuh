// The last layers of the refiner's update heads with the additions behind them:
//   disparity  = max(d0 + V1 * h1, 0)        V1: 3 x 3, 128 -> 1 (the two parts of the split convolution added up)
//   logits     = l0, l1 + V2 * h2            V2: 3 x 3, 128 -> 2
// h1, h2: s8 (C/32) with one step each: the nine taps are summed exactly in int32. Four lines x 16 cells per warp. Result: fp16 planes.
// Weights: two 8-bit parts per output, the second one = what the rounding of the first leaves (outputs 2j + i of one matrix product come for free):
// one part alone costs .046 cells rms and .3 points of the synthetic score.
#pragma once
#include "tail_pyramid_block.cuh"

namespace sa {
// The logit updates are rounded and clipped to a step c (0: not at all), as an 8-bit engine does with the output of that convolution (calibrated range +- 8.07 here, the exact values reach 19).
// It changes the synthetic score by less than what 8 sets can show. What did matter: rounding the two parts of the disparity layer exactly as the 8-bit engine does (the tool that prepares the graph).
// weights: constants {k1, k2[2], c}, {the same of the second parts, 1 / c} (32 bytes) | [input][dx][dy][k / 2]: two operands with one output block each
struct UP { static constexpr int WC = 1, WI = 9 * 2, END = WC + 2 * WI; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_upd(const char* h1, const char* h2_, float s1, float s2, const int* m1, const int* m2, const half* d0, const half* l0, const half* l1, half* o0, half* o1, half* o2, const uint4* wt, int N) {
  constexpr int TG = 4, HW = H * W, PER = HW / (16 * TG), RW = W / 16; static_assert(H % TG == 0, "lines"); SHARED_HEAD(wt, UP::WC, UP::END)
  if (m1) s1 = rcp(__half2float(inv_of_(*m1))); if (m2) s2 = rcp(__half2float(inv_of_(*m2)));
  const float4 kk = *reinterpret_cast<const float4*>(sh); const float4 kf = reinterpret_cast<const float4*>(sh)[1]; const float k0 = kk.x * s1, k1 = kk.y * s2, k2 = kk.z * s2, f0 = kf.x * s1, f1 = kf.y * s2, f2 = kf.z * s2;
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    const int img = u / PER, q = u % PER, row = TG * (q / RW), x0 = (q % RW) * 16 + r, cell = row * W + x0; int d[2][TG][4];
    UNROLL for (int e = 0; e < 2; ++e) UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int i = 0; i < 4; ++i) d[e][g][i] = MAGIC;
    UNROLL for (int e = 0; e < 2; ++e) {
      const char* p = Word<I8C32>::template at<16>(e ? h2_ : h1, img, HW, cell, j); uint32_t a[TG][4][4];
      CHUNKS for (int dx = 0; dx < 3; ++dx) {
        bool in[2]; UNROLL for (int hf = 0; hf < 2; ++hf) { const int xx = x0 + 8 * hf + dx - 1; in[hf] = xx >= 0 && xx < W; UNROLL for (int g = 0; g < TG - 1; ++g) ld_if<HW>(in[hf] && (g || row > 0), p + (8 * hf + dx - 1 + (g - 1) * W) * 32, a[g], hf); }
        CHUNKS for (int dy = 0; dy < 3; ++dy) {
          UNROLL for (int hf = 0; hf < 2; ++hf) ld_if<HW>(in[hf] && (dy < 2 || row + TG < H), p + (8 * hf + dx - 1 + (TG - 2 + dy) * W) * 32, a[TG - 1], hf);
          UNROLL for (int k = 0; k < 4; k += 2) {
            uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wa + (UP::WC + e * UP::WI + (dx * 3 + dy) * 2 + k / 2) * 512);
            UNROLL for (int g = 0; g < TG; ++g) { mm<false>(d[e][g], a[g][k], b0, b1); mm<false>(d[e][g], a[g][k + 1], b2, b3); }
          }
          UNROLL for (int g = 0; g < TG - 1; ++g) UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 4; ++i) a[g][k][i] = a[g + 1][k][i];
        }
      }
    }
    // from h1: outputs 0, 1 = first and second part; from h2: outputs 0, 1 = first parts, 2, 3 = second parts (the entries of the threads with j = 1)
    float z[TG][2][2]; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int i = 0; i < 2; ++i) z[g][hf][i] = __shfl_xor_sync(~0u, __int_as_float(d[1][g][2 * hf + i]) - MAGF, 1);
    if (!j) UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const long long c = static_cast<long long>(img) * HW + cell + g * W + 8 * hf; auto y = [&](int e, int i, float k) { return (__int_as_float(d[e][g][2 * hf + i]) - MAGF) * k; };
      auto cl = [&](float u) { return kk.w > 0.f ? fmaxf(fminf(fmaf(u, kf.w, MAGF) - MAGF, 127.f), -128.f) * kk.w : u; };
      o0[c] = __float2half(fmaxf(__half2float(d0[c]) + y(0, 0, k0) + y(0, 1, f0), 0.f)); o1[c] = __float2half(__half2float(l0[c]) + cl(y(1, 0, k1) + z[g][hf][0] * f1)); o2[c] = __float2half(__half2float(l1[c]) + cl(y(1, 1, k2) + z[g][hf][1] * f2));
    }
  }
}
// fp16 tensor with 128 channels -> s8 with one step for all of it (its largest value: k_rb_max)
template <int H, int W> __global__ __launch_bounds__(128) void k_up_q(const void* x, const int* mx, char* o) {
  constexpr int HW = H * W; const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), img = u / (HW / 8), cell = (u % (HW / 8)) * 8 + (t >> 2); const half2 inv = __half2half2(inv_of_(*mx));
  const char* p = Word<F16HWC>::template at<16>(x, img, HW, cell, t & 3); char* q = const_cast<char*>(Word<I8C32>::template at<16>(o, img, HW, cell, t & 3));
  UNROLL for (int k = 0; k < 8; ++k) { const uint2 v = *reinterpret_cast<const uint2*>(p + Word<F16HWC>::off(k, HW)); *reinterpret_cast<uint32_t*>(q + Word<I8C32>::off(k, HW)) = q_s8(v.x, v.y, inv); }
}


}  // namespace sa
