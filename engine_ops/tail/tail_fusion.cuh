// Gated fusion of the refiner's U-Net with 128 channels, persistent (one thread block per SM holds all weights):
//   out = W4 relu(W3 c + b3) + b4 + w x + (1 - w) y,   w = clamp(sigmoid(W2 relu(W1 c + b1) + b2), 0.01, 0.99),   c = (x | y),  x = z0,  y = t up x 2
// z0, out [N,128,H,W] int8 C/32 or fp16 HWC; t = internal tensor (F16T) of half the size. Number formats: tail_products.h.
// Weight stream: {k, k, b, b} (fp16) per output block and pair for W1, W3, W2, W4 (5 groups), then W1 [128,256], W3 [256,256], W2 [128,128], W4 [128,256] in s8
#include "tail_products.h"
#ifndef ST_TG
#define ST_TG 2              // groups of 16 cells per warp
#endif
#ifndef ST_NC
#define ST_NC 4              // output blocks at a time
#endif
#ifndef ST_HC
#define ST_HC 8              // hidden channels / 8 at a time
#endif
#ifndef ST_W
#define ST_W 8               // warps per thread block
#endif

namespace sa {

constexpr int UK1 = 0, UK3 = 512, UK2 = 1536, UK4 = 2048 /* bytes */, UW1 = 5 /* groups of 512 bytes */, UW3 = UW1 + 64, UW2 = UW3 + 128, UW4 = UW2 + 32, UEND = UW4 + 64;

template <int FO, int H, int W>
__global__ __launch_bounds__(32 * ST_W, 1) void k_ufuse
(const void* z0, const uint4* tl, void* out, int f0, float s0, float so, const uint4* wt, int N) {
  constexpr int CB = 16, TG = ST_TG, HW = H * W, PER = HW / (16 * TG), RW = W / (16 * TG);
  extern __shared__ __align__(16) uint4 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3; const float iso = FO == I8C32 ? so : 1.f;
  for (int g = w; g < ST_SHARED_GROUPS(UW1, UEND); g += ST_W) sh[g * 32 + t] = ldw(wt + g * 32 + t);
  __syncthreads();
  if (threadIdx.x < 128) { uint32_t* q = reinterpret_cast<uint32_t*>(sh) + UK4 / 4 + threadIdx.x; *q = u2(__hmul2(h2(*q), hc2(iso))); }
  __syncthreads();
  const WA wa = ST_WADDR(wt, sh, UW1); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 8 * j;
  const int total = N * PER, step = gridDim.x * ST_W; const half2 hs0 = hc2(s0);
  CHUNKS for (int u = blockIdx.x * ST_W + w; u < total; u += step) {
    const int img = u / PER, q = u % PER, row = q / RW, x0 = (q % RW) * 16 * TG;
    uint32_t aq[TG][8][4]; Rows rs[TG];
    UNROLL for (int g = 0; g < TG; ++g) {
      uint32_t v[2][2 * CB]; half2 m[2];
      UNROLL for (int hf = 0; hf < 2; ++hf) {
        const int x = x0 + 16 * g + 8 * hf; uint32_t y[CB];
        tup2<CB, 2>(tl, HW / 4, H / 2, W / 2, row, x, t, y, img);
        if (f0 == I8C32) {
          const char* p = Word<I8C32>::template at<CB>(z0, img, HW, row * W + x + (t >> 2), j);
          UNROLL for (int k = 0; k < CB / 2; ++k) { const uint32_t b = *reinterpret_cast<const uint32_t*>(p + Word<I8C32>::off(k, HW)) ^ 0x80808080u; v[hf][2 * k] = u2(__hmul2(i8_lo(b), hs0)); v[hf][2 * k + 1] = u2(__hmul2(i8_hi(b), hs0)); }
        } else {
          const char* p = Word<F16HWC>::template at<CB>(z0, img, HW, row * W + x + (t >> 2), j);
          UNROLL for (int k = 0; k < CB / 2; ++k) { const uint2 b = *reinterpret_cast<const uint2*>(p + Word<F16HWC>::off(k, HW)); v[hf][2 * k] = b.x; v[hf][2 * k + 1] = b.y; }
        }
        UNROLL for (int k = 0; k < CB; ++k) v[hf][CB + k] = y[k];
        m[hf] = habs2(v[hf][0]); UNROLL for (int k = 1; k < 2 * CB; ++k) m[hf] = __hmax2(m[hf], habs2(v[hf][k]));
      }
      rs[g] = row_steps(m[0], m[1], 127.f);
      UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int k = 0; k < CB; ++k) aq[g][k >> 1][2 * (k & 1) + hf] = q_s8(v[hf][2 * k], v[hf][2 * k + 1], rs[g].inv[hf]);
    }
    uint32_t z[TG][CB][2];
    bias8<CB>(kb + UK2, z); mlp8<8, 16, ST_HC, CB, ST_NC>(aq, rs, wa + UW1 * 512, wa + UW2 * 512, kb + UK1, kb + UK2, z);              // half of the gate's logit
    UNROLL for (int n = 0; n < CB; ++n) {
      const KB v = ldk(kb + UK4 + n * 32); const int k = n >> 1; const half2 k001 = hc2(0.01f), k098 = hc2(0.98f);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        const uint32_t xq = aq[g][k >> 1][2 * (k & 1) + hf] ^ 0x80808080u, yq = aq[g][4 + (k >> 1)][2 * (k & 1) + hf] ^ 0x80808080u;
        const half2 y = n & 1 ? i8_hi(yq) : i8_lo(yq), e = __hsub2(n & 1 ? i8_hi(xq) : i8_lo(xq), y), l = h2(z[g][n][hf]);                 // y, x - y in steps of the cell
        const half2 r = h2(pk(__saturatef(fmaf(tanh_(__low2float(l)), 0.51020408f, 0.5f)), __saturatef(fmaf(tanh_(__high2float(l)), 0.51020408f, 0.5f))));       // (w - 0.01) / 0.98
        z[g][n][hf] = u2(__hfma2(__hfma2(__hmul2(r, k098), e, __hfma2(e, k001, y)), hc2(rs[g].s[hf] * (iso * 64.f)), v.b));
      }
    }
    mlp8<8, 32, ST_HC, CB, ST_NC>(aq, rs, wa + UW3 * 512, wa + UW4 * 512, kb + UK3, kb + UK4, z);
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      if constexpr (FO == Q8S) {
        const int cell = row * W + x0 + 16 * g + 8 * hf + (t >> 2);
        store_q8s([&](int n) { return z[g][n][hf]; }, const_cast<char*>(Word<I8C32>::template at<CB>(out, img, HW, cell, j)), reinterpret_cast<float*>(static_cast<char*>(out) + static_cast<long long>(N) * HW * 128) + img * HW + cell, HW, j); continue;
      } else {
      char* p = const_cast<char*>(Word<FO>::template at<CB>(out, img, HW, row * W + x0 + 16 * g + 8 * hf + (t >> 2), j));
      UNROLL for (int k = 0; k < CB / 2; ++k) {
        if constexpr (FO == I8C32) *reinterpret_cast<uint32_t*>(p + Word<FO>::off(k, HW)) = to_i8(h2(z[g][2 * k][hf]), h2(z[g][2 * k + 1][hf])); else *reinterpret_cast<uint2*>(p + Word<FO>::off(k, HW)) = make_uint2(z[g][2 * k][hf], z[g][2 * k + 1][hf]);
      } }
    }
  }
}

#define I_(FO) template __global__ void k_ufuse<FO, ROWS0, 128>(const void*, const uint4*, void*, int, float, float, const uint4*, int); \
               template __global__ void k_ufuse<FO, ROWS1, 64>(const void*, const uint4*, void*, int, float, float, const uint4*, int);
I_(I8C32)
I_(F16HWC)
template __global__ void k_ufuse<Q8S, ROWS0, 128>(const void*, const uint4*, void*, int, float, float, const uint4*, int);
#undef I_

}  // namespace sa
