// The input stage of the refiner in one persistent kernel (one thread block per SM holds all weights), 16 TG cells per pass of a warp:
//   ctx  = Wc2 relu(Wc1 f + bc1) + bc2                                 f = fused features [N,64,H,W]
//   c1   = Wa2 relu(Wa1 s1 + ba1) + ba2,  c2 = Wb2 relu(Wb1 s2 + bb1) + bb2      s1, s2 = correlation samples [N,9,H,W]
//   co   = Wo2 relu(3 x 3 convolution of the two logits + bo1) + bo2
//   cat  = relu(X (d | c1 | c2 | ctx | co) + bx)                       d = disparity features [N,96,H,W];   outputs: cat [N,256,H,W], tanh(ctx) [N,128,H,W]
// The layers without an activation in between are merged: X c1 = (Xa Wa2) relu(..) ..., so the last product reads 384 hidden channels (u8) and d (s8).
// Number formats: tail_products.h. Row r of a group of 16 tokens = cell 2 r, row r + 8 = cell 2 r + 1 (a 32-bit word of a plane holds both rows of a thread).
// Weight stream, groups of 512 bytes: see RL below
#include "tail_products.h"
#ifndef SR_TG
#define SR_TG 2
#endif
#ifndef SR_W
#define SR_W 8
#endif
#ifndef SR_OC
#define SR_OC 4              // output blocks at a time (last product)
#endif

namespace sa {

enum { F16I = 2 };           // internal tensor (F16T)
struct RL {                  // groups: constants {k, b} (fp16) | bc2, kc2 ... | matrices
  static constexpr int KC1 = 0 /* bytes */, KC2 = 512, KX = 1024 /* 256 outputs x 3 sets: 3072 bytes: {k, b}, b only in the first set */, BA = 4096 /* fp32 biases: corr 1, corr 2 (96 + 96), logits 64 */;
  static constexpr int C1 = 10, C2 = C1 + 16, A1 = C2 + 32, B1 = A1 + 6, O1 = B1 + 6, XC = O1 + 8, XA = XC + 64, XD = XA + 128, END = XD + 48;       // Wc1 [128,64] s8, Wc2 [128,128] s8, Wa1 / Wb1 [96,16] fp16, Wo1 [64,32] fp16, X ctx [256,128], X (c1 | c2 | co) [256,256], X d [256,96]
};

// 8 tokens (cells pos + 2 r + hf) of a tensor as fp16 pairs in the kernels' channel order; format at run time
template <int CB>
DFI void load_r(int F, const void* p, int img, int HW, int cell, int j, half2 s, uint32_t (*a)[2], int hf) {
  if (F == I8C32) {
    const char* q = Word<I8C32>::template at<CB>(p, img, HW, cell, j);
    UNROLL for (int g = 0; g < CB / 2; ++g) { const uint32_t b = *reinterpret_cast<const uint32_t*>(q + Word<I8C32>::off(g, HW)) ^ 0x80808080u; a[2 * g][hf] = u2(__hmul2(i8_lo(b), s)); a[2 * g + 1][hf] = u2(__hmul2(i8_hi(b), s)); }
  } else if (F == F16HWC) {
    const char* q = Word<F16HWC>::template at<CB>(p, img, HW, cell, j);
    UNROLL for (int g = 0; g < CB / 2; ++g) { const uint2 v = *reinterpret_cast<const uint2*>(q + Word<F16HWC>::off(g, HW)); a[2 * g][hf] = v.x; a[2 * g + 1][hf] = v.y; }
  } else { const uint4* q = tcell(p, CB, img, HW, cell, j); UNROLL for (int c = 0; c < CB; c += 4) { const uint4 v = ldw(q + c / 4); a[c][hf] = v.x; a[c + 1][hf] = v.y; a[c + 2][hf] = v.z; a[c + 3][hf] = v.w; } }
}
template <int CB> DFI void step_quant(const uint32_t (&v)[CB][2], Rows& rs, uint32_t (*q)[4]) {
  half2 m[2] = {__habs2(h2(v[0][0])), __habs2(h2(v[0][1]))};
  UNROLL for (int k = 1; k < CB; ++k) UNROLL for (int hf = 0; hf < 2; ++hf) m[hf] = __hmax2(m[hf], __habs2(h2(v[k][hf])));
  rs = row_steps(m[0], m[1], 127.f);
  UNROLL for (int k = 0; k < CB; k += 2) UNROLL for (int hf = 0; hf < 2; ++hf) q[k >> 2][(k & 2) + hf] = q_s8(v[k][hf], v[k + 1][hf], rs.inv[hf]);
}
// fp16 products with K16 operands of 16 inputs: h[g][n0 ..] = relu later; bias fp32 at b (shared, thread j)
template <int K16, int NB, int HB, int TG>
DFI void lin_h(const uint32_t (&a)[TG][2 * K16][2], WA w, uint32_t b, uint32_t (&h)[TG][HB][2], int n0) {
  float d[TG][NB][4];
  UNROLL for (int n = 0; n < NB; ++n) { float x, y; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(x), "=f"(y) : "r"(b + n * 32)); UNROLL for (int g = 0; g < TG; ++g) { d[g][n][0] = d[g][n][2] = x; d[g][n][1] = d[g][n][3] = y; } }
  prodh<K16, NB, NB / 2>(a, w, d);
  UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NB; ++n) UNROLL for (int hf = 0; hf < 2; ++hf) h[g][n0 + n][hf] = pk(d[g][n][2 * hf], d[g][n][2 * hf + 1]);
}
template <int KQ, bool U, int OC, int ST, int TG>
DFI void acc_out(const uint32_t (&q)[TG][KQ][4], const Rows (&rs)[TG], WA w, uint32_t kb, int n0, uint32_t (&z)[TG][OC][2]) {
  int d[TG][OC][4]; prod8<U, KQ, OC, ST>(q, w, n0, d);
  UNROLL for (int n = 0; n < OC; ++n) { KB v = ldk(kb + (n0 + n) * 32); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { v.b = h2(z[g][n][hf]); z[g][n][hf] = u2(fin2(d[g][n][2 * hf], d[g][n][2 * hf + 1], rs[g], hf, v)); } }
}

// f, d: formats ff, fd at run time (I8C32 | F16HWC with the scales sf, sd; d also F16I = internal); c1, c2: planes in fp16; lg0, lg1: the two logits (fp16 planes);
// o1 = cat, o2 = tanh(ctx) (FO, FT: I8C32 with so = 1 / scale, or F16HWC)
template <int FO, int FT, int H, int W>
__global__ __launch_bounds__(32 * SR_W, 1) void k_refin(const void* f, const half* c1, const half* c2, const half* lg0, const half* lg1, const void* d, void* o1, void* o2, int ff, int fd, float sf, float sd, float so1, float so2, const uint4* wt, int N) {
  constexpr int TG = SR_TG, HW = H * W, PER = HW / (16 * TG), RW = W / (16 * TG);
  extern __shared__ __align__(16) uint4 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2; const float i1 = FO == I8C32 ? so1 : 1.f;
  for (int g = w; g < ST_SHARED_GROUPS(RL::C1, RL::END); g += SR_W) sh[g * 32 + t] = ldw(wt + g * 32 + t);
  __syncthreads();
  { uint32_t* q = reinterpret_cast<uint32_t*>(sh) + RL::KX / 4; for (int i = threadIdx.x; i < 768; i += 32 * SR_W) q[i] = u2(__hmul2(h2(q[i]), hc2(i1))); }
  __syncthreads();
  const WA wa = ST_WADDR(wt, sh, RL::C1); const uint32_t kb = static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 8 * j;
  const int total = N * PER, step = gridDim.x * SR_W; const half2 z0 = h2(0u);
  CHUNKS for (int u = blockIdx.x * SR_W + w; u < total; u += step) {
    const int img = u / PER, q = u % PER, row = q / RW, x0 = (q % RW) * 16 * TG + 2 * r, cell = row * W + x0;
    uint32_t qc[TG][4][4], qa[TG][8][4], qd[TG][3][4]; Rows rc[TG], ra[TG], rd[TG];
    {   // context: 128 hidden channels
      uint32_t aq[TG][2][4], h[TG][16][2]; Rows rs[TG];
      UNROLL for (int g = 0; g < TG; ++g) {
        if (ff == I8C32) {
          UNROLL for (int hf = 0; hf < 2; ++hf) { const char* p = Word<I8C32>::template at<8>(f, img, HW, cell + 16 * g + hf, j); UNROLL for (int k = 0; k < 4; ++k) aq[g][k >> 1][2 * (k & 1) + hf] = *reinterpret_cast<const uint32_t*>(p + Word<I8C32>::off(k, HW)); rs[g].s[hf] = sf * ST_SC; rs[g].c[hf] = sf * (ST_SC * -12582912.f); }
        } else { uint32_t v[8][2]; UNROLL for (int hf = 0; hf < 2; ++hf) load_r<8>(ff, f, img, HW, cell + 16 * g + hf, j, z0, v, hf); step_quant<8>(v, rs[g], aq[g]); }
      }
      hidden8<2, 16, SR_OC>(aq, rs, wa + RL::C1 * 512, kb + RL::KC1, h); quant8<16>(h, qc, rc);
    }
    {   // tanh(ctx)
      UNROLL for (int n0 = 0; n0 < 16; n0 += SR_OC) {
        int e[TG][SR_OC][4]; prod8<true, 4, SR_OC, 8>(qc, wa + RL::C2 * 512, n0, e);
        UNROLL for (int n = 0; n < SR_OC; n += 2) {
          const KB v[2] = {ldk(kb + RL::KC2 + (n0 + n) * 32), ldk(kb + RL::KC2 + (n0 + n + 1) * 32)};
          UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
            half2 x[2]; UNROLL for (int b = 0; b < 2; ++b) { const half2 y = fin2(e[g][n + b][2 * hf], e[g][n + b][2 * hf + 1], rc[g], hf, v[b]); x[b] = h2(pk(tanh_(__low2float(y)), tanh_(__high2float(y)))); }
            char* p = const_cast<char*>(Word<FT>::template at<16>(o2, img, HW, cell + 16 * g + hf, j)) + Word<FT>::off((n0 + n) / 2, HW);
            if constexpr (FT == I8C32) *reinterpret_cast<uint32_t*>(p) = to_i8(__hmul2(x[0], hc2(so2)), __hmul2(x[1], hc2(so2))); else *reinterpret_cast<uint2*>(p) = make_uint2(u2(x[0]), u2(x[1]));
          }
        }
      }
    }
    {   // correlation samples (2 x 96 hidden channels) and the two logits (64)
      uint32_t h[TG][32][2];
      UNROLL for (int c = 0; c < 2; ++c) {
        uint32_t a[TG][2][2]; const half* s = c ? c2 : c1;
        UNROLL for (int g = 0; g < TG; ++g) {
          const half* p = s + (static_cast<long long>(img) * 9 + 2 * j) * HW + cell + 16 * g; const uint32_t v0 = *reinterpret_cast<const uint32_t*>(p), v1 = *reinterpret_cast<const uint32_t*>(p + HW), v2 = j ? 0u : *reinterpret_cast<const uint32_t*>(p + 8 * HW);
          a[g][0][0] = __byte_perm(v0, v1, 0x5410u); a[g][0][1] = __byte_perm(v0, v1, 0x7632u); a[g][1][0] = v2 & 0xffffu; a[g][1][1] = v2 >> 16;
        }
        lin_h<1, 12, 32>(a, wa + (c ? RL::B1 : RL::A1) * 512, kb + RL::BA + c * 384, h, 12 * c);
      }
      uint32_t a[TG][4][2];
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        const int x = x0 + 16 * g + hf; half v[6];
        UNROLL for (int e = 0; e < 6; ++e) {                                  // inputs 2 j, 2 j + 1, 8 + 2 j, 9 + 2 j, 16, 17: plane k / 9, line k / 3 % 3, column k % 3
          const int k = 8 * (e >> 1) + 2 * j + (e & 1), pl = k >= 9, m = k - 9 * pl, dy = m / 3, y = row + dy - 1, xx = x + (m - 3 * dy) - 1; const bool in = k < 18 && y >= 0 && y < H && xx >= 0 && xx < W;
          v[e] = in ? (pl ? lg1 : lg0)[img * HW + y * W + xx] : __float2half(0.f);
        }
        a[g][0][hf] = u2(__halves2half2(v[0], v[1])); a[g][1][hf] = u2(__halves2half2(v[2], v[3])); a[g][2][hf] = u2(__halves2half2(v[4], v[5])); a[g][3][hf] = 0u;
      }
      lin_h<2, 8, 32>(a, wa + RL::O1 * 512, kb + RL::BA + 768, h, 24);
      quant8<32>(h, qa, ra);
    }
    UNROLL for (int g = 0; g < TG; ++g) { uint32_t v[12][2]; UNROLL for (int hf = 0; hf < 2; ++hf) load_r<12>(fd, d, img, HW, cell + 16 * g + hf, j, hc2(sd), v, hf); step_quant<12>(v, rd[g], qd[g]); }
    CHUNKS for (int n0 = 0; n0 < 32; n0 += 2 * SR_OC) UNROLL for (int n1 = 0; n1 < 2 * SR_OC; n1 += SR_OC) {
      uint32_t z[TG][SR_OC][2]; const int m0 = n0 + n1;
      UNROLL for (int n = 0; n < SR_OC; ++n) { const KB v = ldk(kb + RL::KX + (m0 + n) * 32); UNROLL for (int g = 0; g < TG; ++g) z[g][n][0] = z[g][n][1] = u2(v.b); }
      acc_out<4, true, SR_OC, 16>(qc, rc, wa + RL::XC * 512, kb + RL::KX, m0, z); acc_out<8, true, SR_OC, 16>(qa, ra, wa + RL::XA * 512, kb + RL::KX + 1024, m0, z); acc_out<3, false, SR_OC, 16>(qd, rd, wa + RL::XD * 512, kb + RL::KX + 2048, m0, z);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        char* p = const_cast<char*>(Word<FO>::template at<32>(o1, img, HW, cell + 16 * g + hf, j));
        UNROLL for (int n = 0; n < SR_OC; n += 2) {
          const half2 x = __hmax2(h2(z[g][n][hf]), z0), y = __hmax2(h2(z[g][n + 1][hf]), z0); char* o = p + Word<FO>::off((m0 + n) / 2, HW);
          if constexpr (FO == I8C32) { const half2 m = hc2(1024.f), hi = hc2(127.f); *reinterpret_cast<uint32_t*>(o) = __byte_perm(u2(__hadd2(__hmin2(x, hi), m)), u2(__hadd2(__hmin2(y, hi), m)), 0x6420u); }
          else *reinterpret_cast<uint2*>(o) = make_uint2(u2(x), u2(y));
        }
      }
    }
  }
}


}  // namespace sa
