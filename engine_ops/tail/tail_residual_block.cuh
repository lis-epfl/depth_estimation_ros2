// Residual block of the refiner's U-Net at level 0 (enc0, dec0), 128 channels:
//   out = C2 * relu(C1 * x + b1) + W2 relu(W1 x + w1) + b2        (C1, C2: 3 x 3 convolutions, W1, W2: 1 x 1)
// 8-bit products with ONE STEP PER CELL found at run time (s8 inputs, u8 hidden values after the ReLU): no calibration, nothing clips. The products of the taps of a convolution have the steps
// of different cells: every tap is summed on its own (exact int32) and added up as fp32.
// Launches: k_q8s (only for fp16 x: 8-bit values and steps) | k_res<0>: x -> hidden values of both branches | k_res<1>: hidden values -> out.
// Persistent: one thread block per SM holds the weights of a launch (166 KB) in shared memory; a warp owns 2 lines x 16 cells with all channels.
// Internal tensors "Q8S": 8-bit values in TensorRT's order C/32 HW32 and one fp32 step per cell.
#pragma once
#include "tail_recurrent_unit.cuh"

#ifndef SG_DY
#define SG_DY CHUNKS         // UNROLL: no register copies between the lines, three times the code
#endif

namespace sa {

// weight stream of a launch: constants 32 bytes per output block and thread j (2048 bytes): launch 0 {kA[2], bA[2], kB[2], bB[2]}, launch 1 {kA[2], kB[2], b[2], 0, 0} | start values of the sums | 3 x 3 [dx][dy][k][n / 2] | 1 x 1 [k][n / 2]
struct SL { static constexpr int MG = 4, WC = 5, WL = WC + 288, END = WL + 32, ALL = 2 * END; };

template <bool U> DFI void mm0(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint32_t (&m)[4]) {              // d = m + a b
  if constexpr (U) asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(m[0]), "r"(m[1]), "r"(m[2]), "r"(m[3]));
  else mmaq0(d, a, b0, b1, m);
}
template <bool U> DFI void mm(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { if constexpr (U) mmau(d, a[0], a[1], a[2], a[3], b0, b1); else mmaq(d, a[0], a[1], a[2], a[3], b0, b1); }

// one step for all cells (x in the engine's own int8 format)
template <int D> __global__ void k_steps(float* s, float v, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) s[i] = v; }

// SS: steps per cell of the inputs (2: channels 0-63 and 64-127 have their own: arrays [N][2][H][W])
// ST 0: a = b = x (s8) -> o0 = hidden values of the convolution branch, o1 = of the 1 x 1 branch (u8, steps s0, s1). ST 1: a, b = these -> o0 = out: FO = F16HWC | I8C32 with so = 1 / scale | Q8S (steps s0)
template <int ST, int FO, int SS, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_res(const char* a_, const float* sa_, const char* b_, const float* sb_, char* o0, float* s0, char* o1, float* s1, float so, const uint4* wt, int N) {
  constexpr bool U = ST; constexpr int TG = 2, HW = H * W, RW = W / 16, PER = HW / 32;
  extern __shared__ __align__(16) uint4 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2; const uint4* wc = wt + ST * SL::END * 32;
  for (int g = w; g < ST_SHARED_GROUPS(SL::WC, SL::END); g += SG_W) sh[g * 32 + t] = ldw(wc + g * 32 + t);
  __syncthreads();
  const WA wa = ST_WADDR(wc, sh, SL::WC); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 32 * j; const int total = N * PER, step = gridDim.x * SG_W;
  uint32_t mg[4]; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(mg[0]), "=r"(mg[1]), "=r"(mg[2]), "=r"(mg[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + SL::MG * 512));
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < total; u += step) {
    const int img = u / PER, q = u % PER, row = 2 * (q / RW), x0 = (q % RW) * 16 + r;
    float z[TG][16][4], c0[TG][2] = {};
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = 0.f;
    {   // 3 x 3: z = sum over the taps of step x products (+ 1.5 2^23 sum of the steps)
      const char* ap = Word<I8C32>::template at<16>(a_, img, HW, row * W + x0, j); const float* sp = sa_ + img * SS * HW + row * W + x0; uint32_t a[TG][4][4]; float s[TG][2][SS];
      auto get = [&](bool ok, int o, int g, int hf) { o = ok ? o : 0; ld_i8c<HW>(ap + o * 32, a[g], hf); UNROLL for (int e = 0; e < SS; ++e) { const float v = sp[o + e * HW]; s[g][hf][e] = ok ? v : 0.f; } };          // outside of the image: step 0, any address
      CHUNKS for (int dx = 0; dx < 3; ++dx) {
        bool in[2]; UNROLL for (int hf = 0; hf < 2; ++hf) { const int x = x0 + 8 * hf + dx - 1; in[hf] = x >= 0 && x < W; get(in[hf] && row > 0, 8 * hf + dx - 1 - W, 0, hf); }
        SG_DY for (int dy = 0; dy < 3; ++dy) {
          UNROLL for (int hf = 0; hf < 2; ++hf) get(in[hf] && (dy < 2 || row + 2 < H), 8 * hf + dx - 1 + dy * W, 1, hf);
          UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int e = 0; e < SS; ++e) c0[g][hf] += s[g][hf][e];
          const WA wt_ = wa + (SL::WC + (dx * 3 + dy) * 32) * 512;
          UNROLL for (int n0 = 0; n0 < 16; n0 += SG_NC) {
            int e[TG][SG_NC][4];
            UNROLL for (int k = 0; k < 4; ++k) { UNROLL for (int n = 0; n < SG_NC; n += 2) {
              uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * 8 + (n0 + n) / 2) * 512);
              UNROLL for (int g = 0; g < TG; ++g) { if (k % (4 / SS) == 0) { mm0<U>(e[g][n], a[g][k], b0, b1, mg); mm0<U>(e[g][n + 1], a[g][k], b2, b3, mg); } else { mm<U>(e[g][n], a[g][k], b0, b1); mm<U>(e[g][n + 1], a[g][k], b2, b3); } }
            }
            if (k % (4 / SS) == 4 / SS - 1) UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < SG_NC; ++n) UNROLL for (int i = 0; i < 4; ++i) fmat(z[g][n0 + n][i], __int_as_float(e[g][n][i]), s[g][i >> 1][k * SS / 4]); }
          }
          UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i];
          UNROLL for (int e = 0; e < SS; ++e) { s[0][0][e] = s[1][0][e]; s[0][1][e] = s[1][1][e]; }
        }
      }
    }
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) c0[g][hf] *= -MAGF;
    // hidden values y (before the ReLU, divided by 64: the constants k, b of launch 0 contain that factor; fits into fp16) of 128 channels -> u8 with one step per cell
    auto put = [&](const float (&y)[TG][16][4], char* o, float* st_) {
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        half2 h[16], m = h2(0u); UNROLL for (int n = 0; n < 16; ++n) { h[n] = h2(pk(y[g][n][2 * hf], y[g][n][2 * hf + 1])); m = __hmax2(m, h[n]); }
        m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2))); const float mx = fmaxf(fmaxf(__low2float(m), __high2float(m)), 0.004f * ST_SC); const half v = __float2half(255.f * rcp(mx)); const half2 inv = __half2half2(v);
        const int cell = (row + g) * W + x0 + 8 * hf; char* p = const_cast<char*>(Word<I8C32>::template at<16>(o, img, HW, cell, j));
        UNROLL for (int k = 0; k < 8; ++k) *reinterpret_cast<uint32_t*>(p + Word<I8C32>::off(k, HW)) = q_u8(u2(h[2 * k]), u2(h[2 * k + 1]), inv);
        if (!j) st_[img * HW + cell] = rcp(__half2float(v)) / ST_SC;
      }
    };
    if (ST == 0) { UNROLL for (int n = 0; n < 16; ++n) { const K4 c = ldk4(kb + n * 128); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = fmaf(z[g][n][i] + c0[g][i >> 1], i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0); } put(z, o0, s0); }
    {   // 1 x 1
      uint32_t a[TG][4][4]; float s[TG][2][SS]; int e[TG][16][4];
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { const int cell = (row + g) * W + x0 + 8 * hf; ld_i8c<HW>(Word<I8C32>::template at<16>(b_, img, HW, cell, j), a[g], hf); UNROLL for (int v = 0; v < SS; ++v) s[g][hf][v] = sb_[(img * SS + v) * HW + cell]; }
      const WA wt_ = wa + SL::WL * 512;
      UNROLL for (int n0 = 0; n0 < 16; n0 += 8) UNROLL for (int k = 0; k < 4; ++k) { UNROLL for (int n = n0; n < n0 + 8; n += 2) {
        uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wt_ + (k * 8 + n / 2) * 512);
        UNROLL for (int g = 0; g < TG; ++g) { if (k % (4 / SS) == 0) { mm0<U>(e[g][n], a[g][k], b0, b1, mg); mm0<U>(e[g][n + 1], a[g][k], b2, b3, mg); } else { mm<U>(e[g][n], a[g][k], b0, b1); mm<U>(e[g][n + 1], a[g][k], b2, b3); } }
        if (ST == 1 && k == 3) UNROLL for (int b = 0; b < 2; ++b) {
          const K4 c = ldk4(kb + (n + b) * 128); const float2 bi = ldk2(kb + (n + b) * 128 + 16);           // kA, kB, b
          UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int i = 0; i < 4; ++i) { const float y = fmaf(__int_as_float(e[g][n + b][i]), s[g][i >> 1][0], -MAGF * s[g][i >> 1][0]); z[g][n + b][i] = fmaf(z[g][n + b][i] + c0[g][i >> 1], i & 1 ? c.a1 : c.a0, fmaf(y, i & 1 ? c.b1 : c.b0, i & 1 ? bi.y : bi.x)); }
        }
      }
      if (ST == 0 && k % (4 / SS) == 4 / SS - 1) UNROLL for (int n = n0; n < n0 + 8; ++n) UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int i = 0; i < 4; ++i) { const float s_ = s[g][i >> 1][k * SS / 4], v = fmaf(__int_as_float(e[g][n][i]), s_, -MAGF * s_); z[g][n][i] = k < 4 / SS ? v : z[g][n][i] + v; } }
      if (ST == 0) {
        UNROLL for (int n = 0; n < 16; ++n) { const K4 c = ldk4(kb + n * 128 + 16); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int i = 0; i < 4; ++i) z[g][n][i] = fmaf(z[g][n][i], i & 1 ? c.a1 : c.a0, i & 1 ? c.b1 : c.b0); }
        put(z, o1, s1);
      } else UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        if constexpr (FO == Q8S) {
          const int cell = (row + g) * W + x0 + 8 * hf;
          store_q8s([&](int n) { return pk(z[g][n][2 * hf], z[g][n][2 * hf + 1]); }, const_cast<char*>(Word<I8C32>::template at<16>(o0, img, HW, cell, j)), s0 + img * HW + cell, HW, j); continue;
        } else {
        const float f = FO == I8C32 ? so : 1.f; char* p = const_cast<char*>(Word<FO>::template at<16>(o0, img, HW, (row + g) * W + x0 + 8 * hf, j));
        UNROLL for (int k = 0; k < 8; ++k) {
          const uint32_t v0 = pk(z[g][2 * k][2 * hf] * f, z[g][2 * k][2 * hf + 1] * f), v1 = pk(z[g][2 * k + 1][2 * hf] * f, z[g][2 * k + 1][2 * hf + 1] * f);
          if constexpr (FO == I8C32) *reinterpret_cast<uint32_t*>(p + Word<FO>::off(k, HW)) = to_i8(h2(v0), h2(v1)); else *reinterpret_cast<uint2*>(p + Word<FO>::off(k, HW)) = make_uint2(v0, v1);
        } }
      }
    }
  }
}


}  // namespace sa
