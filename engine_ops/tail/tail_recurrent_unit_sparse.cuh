// The recurrent unit of tail_recurrent_unit.cuh for weights with TWO ZEROS IN EVERY FOUR CONSECUTIVE INPUT CHANNELS (2:4 sparse) and features in int8 with one step for the whole tensor.
// The sparse instruction of the tensor cores (mma.sp, sm_80 and newer) multiplies 16 outputs x 64 inputs (32 of them stored) with 8 cells: twice the work of the dense one in the same time. The weights of a
// convolution need 63 instead of 98 KB, so those of the gate z and of the candidate q lie together in the shared memory: z never leaves the registers, the features are read once less.
//   launches: k_gru_s<0> r h | k_gru_s<1> z, q and the new state | k_gru_s<2>, k_gru_s<3> the same for the second pass
// The sparse operand can only be A (the rows), so the roles are exchanged: A = weights [16 outputs][64 inputs], B = activations [64 inputs][8 cells], results [16 outputs][8 cells].
//   thread (r = t / 4, j = t % 4) holds of B: cell r, words j, j + 4, ... of the channels, the same words in the same registers as in the dense kernel;
//   of the results: the rows r and r + 8 (outputs) for the cells 2 j, 2 j + 1. The packer sorts the outputs so that a thread's rows of all eight operands are four whole words: operand m, row r + 8 h = channel 32 (m >> 1) + 4 r + 2 (m & 1) + h.
// One integer sum over both parts and all taps: the sums of the h part (step 1 / 127) are rounded into the units of the x part, then the x part goes on in the same registers. |sum of a part| <= 192 x 127 x 127 = 3.10e6 < 2^22;
//   pack_gsp.min_step() is the smallest step of the features for which no input can leave the 23 bits: the graph tool refuses smaller ones.
#include "tail_recurrent_unit.cuh"

namespace sa {

// weight stream: six convolutions z1 r1 q1 z2 r2 q2, each: constants 32 bytes per operand m and row r {kh[2], b[2], kx[2], 0, 0} (2048 bytes) | one group with the start value of the sums |
//   h part [tap][m][k] (48 groups) | its metadata [tap][m / 2] (12 groups: the words of (m, k), (m, k + 1), (m + 1, k), (m + 1, k + 1)) | x part the same.      Metadata: which two of every four inputs are stored, 2 bits each
struct GSL { static constexpr int WH = 5, EH = WH + 48, WX = EH + 12, EX = WX + 48, END = EX + 12, ALL = 6 * END; };

DFI void msp(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t e) {                                       // d += a b
  asm volatile("mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(e));
}
// activations a[g][K >> 1][2 (K & 1) + hf], K = 0 .. 7 = word group of the 128 channels, as the B operand of (g, hf), inputs 64 k .. 64 k + 63
#define SPB(a, g, hf, k) a[g][2 * (k)][hf], a[g][2 * (k)][2 + (hf)], a[g][2 * (k) + 1][hf], a[g][2 * (k) + 1][2 + (hf)]
DFI half2 tanh2(half2 x) { uint32_t r; asm("tanh.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u2(x))); return h2(r); }

// sums of one convolution (h part, change of units, x part) for the warp's 2 lines x 16 cells: d[operand m][2 g + hf][2 (half of the rows) + cell], value = (d - 1.5 2^23) kx sx
template <bool V, int HW, int H, int W>
DFI void conv_s(const char* h, const char* x, int img, int row, int x0, int j, WA wa, uint32_t kb, float isx, int (&d)[8][4][4]) {
  constexpr int TG = 2;
  UNROLL for (int m = 0; m < 8; ++m) UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int i = 0; i < 4; ++i) d[m][b][i] = MAGIC;
  auto part = [&](const char* p_, int WQ, int WE) {
    uint32_t a[TG][4][4]; const char* hp = Word<I8C32>::template at<16>(p_, img, HW, row * W + x0, j);
    if (V) UNROLL for (int hf = 0; hf < 2; ++hf) ld_if<HW>(row > 0, hp + (8 * hf - W) * 32, a[0], hf);
    TAPS for (int tap = 0; tap < 3; ++tap) {
      UNROLL for (int g = V; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf)
        if (V) ld_if<HW>(tap < 2 || row + 2 < H, hp + (tap * W + 8 * hf) * 32, a[1], hf); else ld_if<HW>(x0 + 8 * hf + tap - 1 >= 0 && x0 + 8 * hf + tap - 1 < W, hp + (g * W + 8 * hf + tap - 1) * 32, a[g], hf);
      const WA wt_ = wa + (WQ + tap * 16) * 512, we = wa + (WE + tap * 4) * 512;
      UNROLL for (int m0 = 0; m0 < 8; m0 += 2) {
        uint32_t e[4]; ldg4(e[0], e[1], e[2], e[3], we + (m0 / 2) * 512);
        UNROLL for (int k = 0; k < 2; ++k) UNROLL for (int m = m0; m < m0 + 2; ++m) {
          uint32_t v[4]; ldg4(v[0], v[1], v[2], v[3], wt_ + (m * 2 + k) * 512);
          UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) msp(d[m][2 * g + hf], v, SPB(a, g, hf, k), e[2 * (m - m0) + k]);
        }
      }
      if (V) UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < 4; ++i) a[0][k][i] = a[1][k][i];
    }
  };
  part(h, GSL::WH, GSL::EH);
  UNROLL for (int m = 0; m < 8; ++m) {
    const K4 c = ldk4(kb + m * 256); const float f0 = c.a0 * isx, f1 = c.a1 * isx, g0 = fmaf(c.b0, isx, MAGF), g1 = fmaf(c.b1, isx, MAGF);
    UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int i = 0; i < 4; ++i) d[m][b][i] = __float_as_int(fmaf(__int_as_float(d[m][b][i]), i & 2 ? f1 : f0, i & 2 ? g1 : g0));
  }
  part(x, GSL::WX, GSL::EX);
}
// tanh of the four values of word (q4, b, cc)
DFI void word_tanh(const int (&d)[8][4][4], int q4, int b, int cc, const float (&f)[4], const float (&c)[4], half2& y0, half2& y1) {
  auto val = [&](int i) { return fmaf(__int_as_float(d[2 * q4 + (i >> 1)][b][2 * (i & 1) + cc]), f[i], c[i]); }; y0 = tanh2(h2(pk(val(0), val(1)))); y1 = tanh2(h2(pk(val(2), val(3))));
}

// ST 0, 2: hc = state, o_ = r h; ST 1, 3: hc = state, rh = r h, o_ = new state (after pass 2 the output: FO, so = 1 / scale). sx: step of the features. One thread block per SM
constexpr int GS_W = 8;
template <int ST, int FO, int H, int W>
__global__ __launch_bounds__(32 * GS_W, 1) void k_gru_s(const char* hc, const char* x, const char* rh, char* o_, float sx, float so, const uint4* wt, int N) {
  constexpr bool ZQ = ST & 1, V = ST < 2; constexpr int HW = H * W, RW = W / 16, PER = HW / 32;
  extern __shared__ __align__(16) uint4 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, j = t & 3, r = t >> 2; const uint4* wc = wt + (ST >> 1) * 3 * GSL::END * 32; const float isx = 1.f / sx;
  // convolutions in the stream: z, r, q; shared memory: r alone | z, then q
  const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(sh)); uint32_t kb[2]; WA wa[2];
#ifdef ST_STAGE
  constexpr int SG = GSL::WH;
#else
  constexpr int SG = GSL::END;
#endif
  for (int c = 0; c < 1 + ZQ; ++c) {
    const uint4* q = wc + (ZQ ? 2 * c : 1) * GSL::END * 32; for (int g = w; g < SG; g += GS_W) sh[(c * SG + g) * 32 + t] = ldw(q + g * 32 + t);
    kb[c] = s0 + c * SG * 512 + 32 * r;
#ifdef ST_STAGE
    wa[c] = WA{reinterpret_cast<const char*>(q + t), s0 + (2 * SG + w) * 512 + 16 * t};
#else
    wa[c] = s0 + c * SG * 512 + 16 * t;
#endif
  }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * GS_W + w; u < N * PER; u += gridDim.x * GS_W) {
    const int img = u / PER, q = u % PER, row = 2 * (q / RW), x0 = (q % RW) * 16 + r, xc = (q % RW) * 16 + 2 * j; int d[8][4][4]; uint32_t z[ZQ ? 4 : 1][4][2];                 // z as 128 + 127 tanh(y / 2) in 8 bits
    if constexpr (ZQ) {
      conv_s<V, HW, H, W>(hc, x, img, row, x0, j, wa[0], kb[0], isx, d);
      UNROLL for (int q4 = 0; q4 < 4; ++q4) {
        const float2 k0 = ldk2(kb[0] + 2 * q4 * 256 + 16), k1 = ldk2(kb[0] + (2 * q4 + 1) * 256 + 16); const float f[4] = {k0.x * sx, k0.y * sx, k1.x * sx, k1.y * sx}, c[4] = {f[0] * -MAGF, f[1] * -MAGF, f[2] * -MAGF, f[3] * -MAGF};
        UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int cc = 0; cc < 2; ++cc) { half2 y0, y1; word_tanh(d, q4, b, cc, f, c, y0, y1); z[q4][b][cc] = __byte_perm(u2(__hfma2(y0, hc2(127.f), hc2(1152.f))), u2(__hfma2(y1, hc2(127.f), hc2(1152.f))), 0x6420u); }
      }
    }
    conv_s<V, HW, H, W>(ZQ ? rh : hc, x, img, row, x0, j, wa[ZQ], kb[ZQ], isx, d);
    UNROLL for (int q4 = 0; q4 < 4; ++q4) {
      const uint32_t kc = kb[ZQ]; const float2 k0 = ldk2(kc + 2 * q4 * 256 + 16), k1 = ldk2(kc + (2 * q4 + 1) * 256 + 16); const int off = Word<I8C32>::off(2 * q4, HW);
      const float f[4] = {k0.x * sx, k0.y * sx, k1.x * sx, k1.y * sx}, c[4] = {f[0] * -MAGF, f[1] * -MAGF, f[2] * -MAGF, f[3] * -MAGF};
      UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int cc = 0; cc < 2; ++cc) {
        const int cell = (row + (b >> 1)) * W + xc + cc + 8 * (b & 1); const uint32_t v = ldgw(Word<I8C32>::template at<16>(hc, img, HW, cell, r) + off) ^ 0x80808080u; char* oq = const_cast<char*>(Word<FO>::template at<16>(o_, img, HW, cell, r));
        half2 y0, y1; word_tanh(d, q4, b, cc, f, c, y0, y1); const half2 half_ = hc2(0.5f), mg_ = hc2(1536.f), h0 = i8_lo(v), h1 = i8_hi(v); uint32_t o;
        if constexpr (!ZQ) o = __byte_perm(u2(__hfma2(__hfma2(y0, half_, half_), h0, mg_)), u2(__hfma2(__hfma2(y1, half_, half_), h1, mg_)), 0x6420u);
        else {                                                                          // h + z (q - h)
          const uint32_t zw = z[q4][b][cc]; const half2 one = hc2(1.f), z0 = __hsub2(h2(__byte_perm(zw, 0x3cu, 0x4140u)), one), z1 = __hsub2(h2(__byte_perm(zw, 0x3cu, 0x4342u)), one);       // z / 4
          const half2 d0 = __hfma2(y0, hc2(508.f), __hmul2(h0, hc2(-4.f))), d1 = __hfma2(y1, hc2(508.f), __hmul2(h1, hc2(-4.f)));
          if constexpr (ST == 1) o = __byte_perm(u2(__hfma2(z0, d0, __hadd2(h0, mg_))), u2(__hfma2(z1, d1, __hadd2(h1, mg_))), 0x6420u);
          else {
            const half2 k = hc2((FO == I8C32 ? so : 1.f) * (1.f / 127.f)), u0 = __hmul2(__hfma2(z0, d0, h0), k), u1 = __hmul2(__hfma2(z1, d1, h1), k);
            if constexpr (FO == I8C32) o = to_i8(u0, u1); else *reinterpret_cast<uint2*>(oq + Word<FO>::off(2 * q4, HW)) = make_uint2(u2(u0), u2(u1));
          }
        }
        if (FO == I8C32) *reinterpret_cast<uint32_t*>(oq + off) = o;
      }
    }
  }
}

}  // namespace sa
