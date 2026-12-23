// The residual block of tail_pyramid_block.cuh for 3 x 3 weights with TWO ZEROS IN EVERY FOUR CONSECUTIVE INPUT CHANNELS (2:4 sparse): same tensors, steps and sums, half the products of the 3 x 3 layers.
// The sparse operand of mma.sp (16 outputs x 64 inputs, 32 of them stored) can only be A, so the roles are exchanged: A = weights, B = 8 cells. A thread (r = t / 4, j = t % 4) reads the same words of the inputs as in the dense
// kernel (cell r, words j and j + 4 of both blocks of 32 channels), but owns other results: word r (channels 4 r .. 4 r + 3) of both blocks for the cells 2 j and 2 j + 1. So a thread also holds complete 2 x 2 groups of cells.
//   operand m, row r + 8 h = channel 32 (m >> 1) + 4 r + 2 (m & 1) + h          (the packer sorts the outputs like this)
// The 1 x 1 layers are dense: every matrix = its inputs (0, 1) of each four + its inputs (2, 3) of each four, two sparse operands with constant index words; as many instructions as before.
#pragma once
#include "tail_pyramid_block.cuh"

namespace sa {

template <bool U> DFI void msp64(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2][4], int hf, uint32_t e) {                                              // d += a b; b = both blocks of a line, hf = which 8 cells
#define ST_SP(T) asm volatile("mma.sp.sync.aligned.m16n8k64.row.col.s32.s8." T ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n" \
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0][hf]), "r"(b[0][2 + hf]), "r"(b[1][hf]), "r"(b[1][2 + hf]), "r"(e))
  if constexpr (U) ST_SP("u8"); else ST_SP("s8");
#undef ST_SP
}
DFI void start64s(int (&d)[4][8][4]) { UNROLL for (int m = 0; m < 4; ++m) UNROLL for (int b = 0; b < 8; ++b) UNROLL for (int i = 0; i < 4; ++i) d[m][b][i] = MAGIC; }
// d[m][2 g + hf][2 h + c] += 3 x 3 convolution, line g, cell 8 hf + 2 j + c; p = the thread's first word of its first cell; w = [dx][dy] {index words of the four operands | operands m = 0 .. 3}
template <bool U, int H, int W> DFI void sconv64(const char* p, int row, int x0, bool left, bool right, WA w, int (&d)[4][8][4]) {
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
    UNROLL for (int dy = 0; dy < 3; ++dy) {
      const WA wt_ = w + (dx * 3 + dy) * 5 * 512; uint32_t e[4]; ldg4(e[0], e[1], e[2], e[3], wt_);
      UNROLL for (int m = 0; m < 4; ++m) {
        uint32_t v[4]; ldg4(v[0], v[1], v[2], v[3], wt_ + (m + 1) * 512); UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) msp64<U>(d[m][2 * g + hf], v, a[g + dy], hf, e[m]);
      }
    }
  }
}
// the (dense) 1 x 1 convolution on the same cells; w = [m][inputs 0, 1 | 2, 3 of every four]
template <bool U, int HW, int W> DFI void sconv64_1(const char* p, WA w, int (&d)[4][8][4]) {
  uint32_t a[4][2][4]; ld64<HW, W, 0, 0>(p, a[0]); ld64<HW, W, 0, 1>(p, a[0]); ld64<HW, W, 1, 0>(p, a[1]); ld64<HW, W, 1, 1>(p, a[1]); ld64<HW, W, 2, 0>(p, a[2]); ld64<HW, W, 2, 1>(p, a[2]); ld64<HW, W, 3, 0>(p, a[3]); ld64<HW, W, 3, 1>(p, a[3]);
  UNROLL for (int s = 0; s < 2; ++s) UNROLL for (int m = 0; m < 4; ++m) {
    uint32_t v[4]; ldg4(v[0], v[1], v[2], v[3], w + (2 * m + s) * 512); UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) msp64<U>(d[m][2 * g + hf], v, a[g], hf, s ? 0xeeeeeeeeu : 0x44444444u);
  }
}
// a word of the output in 8 bit: block Q of 32 channels, line G, cell 8 HF + 2 j + C; k0, k1 = {scale[2], offset[2]} of its two operands
template <int HW, int W, uint32_t X, int Q, int G, int HF, int C> DFI void sword64(const int (&d)[4][8][4], const K4& k0, const K4& k1, char* o) {
  const int *e = d[2 * Q][2 * G + HF], *f = d[2 * Q + 1][2 * G + HF];
  const float a = fmas(__int_as_float(e[C]), k0.a0, k0.b0), b = fmas(__int_as_float(e[2 + C]), k0.a1, k0.b1), c = fmas(__int_as_float(f[C]), k1.a0, k1.b0), g = fmas(__int_as_float(f[2 + C]), k1.a1, k1.b1);
  stgo<(Q * HW + G * W + 8 * HF + C) * 32>(o, bytes4(a, b, c, g) ^ X);
}
template <int HW, int W, uint32_t X, int Q> DFI void swords64_(const int (&d)[4][8][4], uint32_t kr, char* o) {
  const K4 k0 = ldk4(kr + 256 * Q), k1 = ldk4(kr + 256 * Q + 128);
#define ST_SW(G) sword64<HW, W, X, Q, G, 0, 0>(d, k0, k1, o); sword64<HW, W, X, Q, G, 0, 1>(d, k0, k1, o); sword64<HW, W, X, Q, G, 1, 0>(d, k0, k1, o); sword64<HW, W, X, Q, G, 1, 1>(d, k0, k1, o);
  ST_SW(0) ST_SW(1) ST_SW(2) ST_SW(3)
#undef ST_SW
}
template <int HW, int W, uint32_t X> DFI void swords64(const int (&d)[4][8][4], uint32_t kr, char* o) { swords64_<HW, W, X, 0>(d, kr, o); swords64_<HW, W, X, 1>(d, kr, o); }
template <int F> DFI void sput64(uint32_t y0, uint32_t y1, char* o, int img, int HW, int cell, int r, int q4) {                                                                   // four channels of a cell (fp16 pairs)
  char* p = const_cast<char*>(Word<F>::template at<8>(o, img, HW, cell, r)) + Word<F>::off(2 * q4, HW); if constexpr (F == I8C32) *reinterpret_cast<uint32_t*>(p) = to_i8(h2(y0), h2(y1)); else *reinterpret_cast<uint2*>(p) = make_uint2(y0, y1);
}

// weights of both kernels: constants of k_rb0 / k_rb1 per operand m and row r {k[2], b[2]} (128 bytes per m), two groups | 3 x 3 [dx][dy] {index words, 4 operands} | 1 x 1 [m][half]
struct RBS { static constexpr int WC = 2, WL = WC + 45, END = WL + 8; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_rbs0(const char* x, float s, const int* mx, char* a, char* b, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; static_assert(H % 4 == 0, "lines"); SHARED_HEAD(wt, RBS::WC, RBS::END) const uint32_t kr = kb - 16 * j + 16 * r;
  if (mx) s = rcp(__half2float(inv_of_(*mx)));
  if (threadIdx.x < 64) { float* c = reinterpret_cast<float*>(sh) + 4 * threadIdx.x; for (int i = 0; i < 2; ++i) { c[i] *= s; c[2 + i] = fmaf(c[i], -MAGF, c[2 + i]); } }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 4 * (q / RW), cx = (q % RW) * 16; const long long l = static_cast<long long>(img * 2) * HW + row * W + cx, o = (l + 2 * j) * 32 + 4 * r; const char* p = x + (l + r) * 32 + 4 * j; int d[4][8][4];
    start64s(d); sconv64_1<false, HW, W>(p, wa + RBS::WL * 512, d); swords64<HW, W, 0u>(d, kr + 512, b + o);
    start64s(d); sconv64<false, H, W>(p, row, cx + r, q % RW == 0, q % RW == RW - 1, wa + RBS::WC * 512, d); swords64<HW, W, 0u>(d, kr, a + o);
  }
}
template <int FO, int FP, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_rbs1(const char* a, const char* b, char* o, char* op, float so, float sp, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; SHARED_HEAD(wt, RBS::WC, RBS::END) const uint32_t kr = kb - 16 * j + 16 * r;
  constexpr int KP = ST_SHARED_GROUPS(RBS::WC + SG_W, RBS::END) * 512;                            // behind the weights: constants of the average {k[2], b[2]}
  if (threadIdx.x < 32) {
    float *c = reinterpret_cast<float*>(sh) + 4 * threadIdx.x, *e = c + 128, *f = reinterpret_cast<float*>(reinterpret_cast<char*>(sh) + KP) + 4 * threadIdx.x;
    for (int i = 0; i < 2; ++i) {
      const float k = c[i], v = c[2 + i], p = FP == I8C32 ? sp : 1.f; f[i] = k * p * .25f; f[2 + i] = fmaf(f[i], -4.f * MAGF, v * p); e[2 + i] = fmaf(e[i], -MAGF, MAGF);
      if (FO == I8C32) { c[i] = k * so * (1.f / 255.f); c[2 + i] = fmaf(c[i], -MAGF, fmaf(v, so, 128.f) * (1.f / 255.f)); } else c[2 + i] = fmaf(k, -MAGF, v);
    }
  }
  __syncthreads();
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 4 * (q / RW), cx = (q % RW) * 16; const long long l = static_cast<long long>(img * 2) * HW + row * W + cx, pi = (l + r) * 32 + 4 * j; int d[4][8][4];
    start64s(d); sconv64_1<true, HW, W>(b + pi, wa + RBS::WL * 512, d);
    UNROLL for (int m = 0; m < 4; ++m) { const K4 c = ldk4(kr + 512 + m * 128); UNROLL for (int g = 0; g < 8; ++g) UNROLL for (int i = 0; i < 4; ++i) fmaib(d[m][g][i], i & 2 ? c.a1 : c.a0, i & 2 ? c.b1 : c.b0); }
    sconv64<true, H, W>(a + pi, row, cx + r, q % RW == 0, q % RW == RW - 1, wa + RBS::WC * 512, d);
    if constexpr (FO == I8C32) swords64<HW, W, 0x80808080u>(d, kr, o + (l + 2 * j) * 32 + 4 * r);
    else UNROLL for (int q4 = 0; q4 < 2; ++q4) {
      const K4 c0 = ldk4(kr + 256 * q4), c1 = ldk4(kr + 256 * q4 + 128);
      UNROLL for (int g = 0; g < 4; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int c = 0; c < 2; ++c) {
        const int *e = d[2 * q4][2 * g + hf], *f = d[2 * q4 + 1][2 * g + hf];
        sput64<F16HWC>(pk(fmaf(__int_as_float(e[c]), c0.a0, c0.b0), fmaf(__int_as_float(e[2 + c]), c0.a1, c0.b1)), pk(fmaf(__int_as_float(f[c]), c1.a0, c1.b0), fmaf(__int_as_float(f[2 + c]), c1.a1, c1.b1)), o, img, HW, (row + g) * W + cx + 8 * hf + 2 * j + c, r, q4);
      }
    }
    if constexpr (FP != 0) UNROLL for (int q4 = 0; q4 < 2; ++q4) {
      const K4 c0 = ldk4(kr + KP + 256 * q4), c1 = ldk4(kr + KP + 256 * q4 + 128);
      UNROLL for (int g = 0; g < 2; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        auto sum = [&](int m, int h) { const int *e = d[m][4 * g + hf], *f = d[m][4 * g + 2 + hf]; return (__int_as_float(e[2 * h]) + __int_as_float(e[2 * h + 1])) + (__int_as_float(f[2 * h]) + __int_as_float(f[2 * h + 1])); };
        sput64<FP>(pk(fmaf(sum(2 * q4, 0), c0.a0, c0.b0), fmaf(sum(2 * q4, 1), c0.a1, c0.b1)), pk(fmaf(sum(2 * q4 + 1, 0), c1.a0, c1.b0), fmaf(sum(2 * q4 + 1, 1), c1.a1, c1.b1)), op, img, HW / 4, (row / 2 + g) * (W / 2) + cx / 2 + 4 * hf + j, r, q4);
      }
    }
  }
}

}  // namespace sa
