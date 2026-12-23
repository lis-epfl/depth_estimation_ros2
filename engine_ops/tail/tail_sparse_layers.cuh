// 3 x 3 layers whose weights have TWO ZEROS IN EVERY FOUR CONSECUTIVE INPUT CHANNELS (2:4 sparse), in the stages with one step per tensor:
//   k_v1s, k_v4s: the kernels k_v1 and k_v4 of tail_verification8.cuh (the same tensors, constants and results, byte for byte) | k_ffs: the gated fusion of tail_feature_fusion.cuh, here with one step per hidden tensor
// The sparse instruction (mma.sp, sm_80 and newer) multiplies 16 outputs x 64 inputs (32 of them stored) with 8 cells, twice the work of the dense one in the same time. Its sparse operand can only be A (the rows):
//   A = weights, B = activations. A thread (r = t / 4, j = t % 4) holds of the activations the cell r, words j, j + 4, .. (as in the dense kernels), of the results the outputs r and r + 8 for the cells 2 j and 2 j + 1.
//   The packer sorts the outputs so that a thread's results are whole words of a cell: operand m, row r + 8 h = channel 32 (m >> 1) + 4 r + 2 (m & 1) + h.
// Weights of a layer: [tap][i] (i = k x NM + m: 64 inputs k, operand m; 512 bytes each) | metadata [tap][i / 4]: which two of every four inputs are stored, one word per thread and operand
#pragma once
#include "tail_verification8.cuh"
#include "tail_feature_fusion.cuh"

namespace sa {

template <bool U> DFI void msp8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t e) {                    // d += a b; U: b is u8, else s8
#define MSP8(T) asm volatile("mma.sp.sync.aligned.m16n8k64.row.col.s32.s8." T ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n" \
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(e))
  if constexpr (U) MSP8("u8"); else MSP8("s8");
#undef MSP8
}
template <int NM, int NG> DFI void start_sp(int (&d)[NM][NG][4]) { UNROLL for (int m = 0; m < NM; ++m) UNROLL for (int b = 0; b < NG; ++b) UNROLL for (int i = 0; i < 4; ++i) d[m][b][i] = MAGIC; }
// one tap of 3 x 3 (K x 64 inputs, NM x 16 outputs) on GL lines x 16 cells: a = lines of activations [line][2 K][4] of this tap's column, y0 = first line; wt = weights of the tap, we = its metadata; d[m][2 line + half][2 h + cell]
template <bool U, int K, int NM, int GL, int NL> DFI void tap_sp(const uint32_t (&a)[NL][2 * K][4], int y0, WA wt, WA we, int (&d)[NM][2 * GL][4]) {
  uint32_t e[4];
  UNROLL for (int i = 0; i < K * NM; ++i) {
    const int k = i / NM, m = i % NM; if (i % 4 == 0) ldg4(e[0], e[1], e[2], e[3], we + (i / 4) * 512); uint32_t v[4]; ldg4(v[0], v[1], v[2], v[3], wt + i * 512);
    UNROLL for (int g = 0; g < GL; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) msp8<U>(d[m][2 * g + hf], v, a[g + y0][2 * k][hf], a[g + y0][2 * k][2 + hf], a[g + y0][2 * k + 1][hf], a[g + y0][2 * k + 1][2 + hf], e[i % 4]);
  }
}
// word r of block Q (32 channels) of the cell 2 j + CC of group (G, HF), relative to the thread's first word: address, and the four sums in it (operands 2 Q and 2 Q + 1, rows r and r + 8)
template <int HW, int W, int Q, int G, int HF, int CC> struct WSP { static constexpr int OFF = Q * HW * 32 + (G * W + 8 * HF + CC) * 32; };
DFI K4 ksp(uint32_t kr, int m) { return ldk4(kr + 128 * m); }                                     // {k[2], b[2]} of the rows r, r + 8 of operand m
template <int HW, int W, uint32_t X, int Q, int G, int HF, int CC> DFI void put_sp(const int (&a)[4], const int (&b)[4], const K4& k0, const K4& k1, char* o) {
  stgo<WSP<HW, W, Q, G, HF, CC>::OFF>(o, bytes4(fmas(__int_as_float(a[CC]), k0.a0, k0.b0), fmas(__int_as_float(a[2 + CC]), k0.a1, k0.b1), fmas(__int_as_float(b[CC]), k1.a0, k1.b0), fmas(__int_as_float(b[2 + CC]), k1.a1, k1.b1)) ^ X);
}
template <int HW, int W, int Q, int G, int HF, int CC> DFI void get_sp(const char* p, int (&a)[4], int (&b)[4], const K4& k0, const K4& k1) {                    // start values from the bytes of a u8 tensor
  const uint32_t v = ldgo<WSP<HW, W, Q, G, HF, CC>::OFF>(p);
  a[CC] = __float_as_int(fmaf(byte_f(v, 0), k0.a0, k0.b0)); a[2 + CC] = __float_as_int(fmaf(byte_f(v, 1), k0.a1, k0.b1)); b[CC] = __float_as_int(fmaf(byte_f(v, 2), k1.a0, k1.b0)); b[2 + CC] = __float_as_int(fmaf(byte_f(v, 3), k1.a1, k1.b1));
}
template <int HW, int W, bool GET, int Q> DFI void words_sp4(int (&d)[4][8][4], uint32_t kr, const char* p, char* o) {
  const K4 k0 = ksp(kr, 2 * Q), k1 = ksp(kr, 2 * Q + 1);
#define WSP1(G, HF, CC) if constexpr (GET) get_sp<HW, W, Q, G, HF, CC>(p, d[2 * Q][2 * G + HF], d[2 * Q + 1][2 * G + HF], k0, k1); else put_sp<HW, W, 0u, Q, G, HF, CC>(d[2 * Q][2 * G + HF], d[2 * Q + 1][2 * G + HF], k0, k1, o);
#define WSP4(G) WSP1(G, 0, 0) WSP1(G, 0, 1) WSP1(G, 1, 0) WSP1(G, 1, 1)
  WSP4(0) WSP4(1) WSP4(2) WSP4(3)
#undef WSP4
#undef WSP1
}
// z += 3 x 3 convolution of a u8 tensor with 64 channels on 4 lines x 16 cells, 64 outputs; p = the thread's first word of its first cell
template <int H, int W> DFI void conv64s(const char* p, int row, int x0, bool left, bool right, WA wt, WA we, int (&d)[4][8][4]) {
  constexpr int HW = H * W;
  CHUNKS for (int dx = 0; dx < 3; ++dx) {
    uint32_t a[6][2][4]; const char* pd = p + (dx - 1) * 32;
    if (row > 0 && row + 4 < H && !(dx == 0 && left) && !(dx == 2 && right)) {
      ld64<HW, W, -1, 0>(pd, a[0]); ld64<HW, W, -1, 1>(pd, a[0]); ld64<HW, W, 0, 0>(pd, a[1]); ld64<HW, W, 0, 1>(pd, a[1]); ld64<HW, W, 1, 0>(pd, a[2]); ld64<HW, W, 1, 1>(pd, a[2]);
      ld64<HW, W, 2, 0>(pd, a[3]); ld64<HW, W, 2, 1>(pd, a[3]); ld64<HW, W, 3, 0>(pd, a[4]); ld64<HW, W, 3, 1>(pd, a[4]); ld64<HW, W, 4, 0>(pd, a[5]); ld64<HW, W, 4, 1>(pd, a[5]);
    } else {
      const int c0 = x0 + dx - 1, c1 = c0 + 8; const bool i0 = c0 >= 0 && c0 < W, i1 = c1 >= 0 && c1 < W, up = row > 0, dn = row + 4 < H;
      ld64_if<HW, W, -1, 0>(i0 && up, pd, a[0]); ld64_if<HW, W, -1, 1>(i1 && up, pd, a[0]); ld64_if<HW, W, 0, 0>(i0, pd, a[1]); ld64_if<HW, W, 0, 1>(i1, pd, a[1]); ld64_if<HW, W, 1, 0>(i0, pd, a[2]); ld64_if<HW, W, 1, 1>(i1, pd, a[2]);
      ld64_if<HW, W, 2, 0>(i0, pd, a[3]); ld64_if<HW, W, 2, 1>(i1, pd, a[3]); ld64_if<HW, W, 3, 0>(i0, pd, a[4]); ld64_if<HW, W, 3, 1>(i1, pd, a[4]); ld64_if<HW, W, 4, 0>(i0 && dn, pd, a[5]); ld64_if<HW, W, 4, 1>(i1 && dn, pd, a[5]);
    }
    UNROLL for (int dy = 0; dy < 3; ++dy) tap_sp<true, 1, 4, 4, 6>(a, dy, wt + ((dx * 3 + dy) * 4) * 512, we + (dx * 3 + dy) * 512, d);
  }
}

// h (ADD = false) and r (ADD). Weights: {k[2], b[2]} of [m][r] | the same: bytes of a -> start values | [dx][dy][m] | metadata [dx][dy]
struct V1S { static constexpr int WC = 2, WE = WC + 36, END = WE + 9; };
template <bool ADD, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_v1s(const char* x, const char* a, char* o, const uint4* wt, int N) {
  constexpr int HW = H * W, PER = HW / 64, RW = W / 16; SHARED_HEAD(wt, V1S::WC, V1S::END) const uint32_t kr = kb + 16 * (r - j);
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    V_CELLS(PER); (void)c128; const long long cs = c64 + 32 * (2 * j - r) + 4 * (r - j); int d[4][8][4];
    if constexpr (ADD) { words_sp4<HW, W, true, 0>(d, kr + 512, a + cs, nullptr); words_sp4<HW, W, true, 1>(d, kr + 512, a + cs, nullptr); } else start_sp(d);
    conv64s<H, W>(x + c64, row, x0, left, right, wa + V1S::WC * 512, wa + V1S::WE * 512, d); words_sp4<HW, W, false, 0>(d, kr, nullptr, o + cs); words_sp4<HW, W, false, 1>(d, kr, nullptr, o + cs);
  }
}

// exchange of the roles behind a sparse layer: bytes [2 lines][NQ blocks of 32 channels][16 cells][32] of a warp in shared memory; written by outputs (put_x), read by cells as the A operands of a dense 1 x 1 layer (get_x)
DFI void st_s(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
template <int NQ> struct XB { static constexpr int GROUPS = 2 * NQ; };                             // 512-byte groups per warp
template <int NQ, int NM> DFI void put_x(const int (&d)[NM][4][4], uint32_t kr, uint32_t bx, int r, int j) {
  static_assert(NM == 2 * NQ, "outputs");
  UNROLL for (int q = 0; q < NQ; ++q) {
    const K4 k0 = ksp(kr, 2 * q), k1 = ksp(kr, 2 * q + 1);
    UNROLL for (int g = 0; g < 2; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int c = 0; c < 2; ++c) {
      const int(&a)[4] = d[2 * q][2 * g + hf]; const int(&b)[4] = d[2 * q + 1][2 * g + hf];
      st_s(bx + (g * NQ + q) * 512 + (8 * hf + 2 * j + c) * 32 + 4 * r, bytes4(fmas(__int_as_float(a[c]), k0.a0, k0.b0), fmas(__int_as_float(a[2 + c]), k0.a1, k0.b1), fmas(__int_as_float(b[c]), k1.a0, k1.b0), fmas(__int_as_float(b[2 + c]), k1.a1, k1.b1)));
    }
  }
}
template <int NQ> DFI void get_x(uint32_t bx, int t, uint32_t (&aq)[2][NQ][4]) {
  __syncwarp(); const uint32_t p = bx + (t & 7) * 32 + ((t >> 3) & 1) * 16 + (t >> 4) * 256;
  UNROLL for (int g = 0; g < 2; ++g) UNROLL for (int q = 0; q < NQ; ++q) ldm4(aq[g][q][0], aq[g][q][2], aq[g][q][1], aq[g][q][3], p + (g * NQ + q) * 512);
  __syncwarp();
}

// y as in k_v4. Weights: {k[2], b[2]} of [m][r] (2 groups) | U [dx][dy][k: 2 of s', 1 of g8][m] | metadata [dx][dy][i / 4] | E and its constants as in V4
struct V4S { static constexpr int WC = 2, WE = WC + 162, END = WE + 45, CE = END + 12, ALL = CE + 1; };
template <int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_v4s(const char* x, const char* g_, char* o, const uint4* wt, int N) {
  constexpr int TG = 2, HW = H * W, PER = HW / 32, RW = W / 16, XG = ST_SHARED_GROUPS(V4S::WC + SG_W, V4S::END); SHARED_HEAD(wt, V4S::WC, V4S::END)
  const uint32_t kr = kb + 16 * (r - j), bx = kb - 16 * j + (XG + w * XB<3>::GROUPS) * 512;
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 2 * (q / RW), x0 = (q % RW) * 16 + r, cell = row * W + x0; const bool up = row > 0, dn = row + 2 < H; uint32_t aq[TG][3][4];
    {
      const char *p0 = x + (static_cast<long long>(img * 4) * HW + cell) * 32 + 4 * j, *p1 = g_ + (static_cast<long long>(img * 2) * HW + cell) * 32 + 4 * j; int d[6][4][4]; start_sp(d);
      CHUNKS for (int dx = 0; dx < 3; ++dx) {
        uint32_t a[4][6][4]; const char *pd = p0 + (dx - 1) * 32, *gd = p1 + (dx - 1) * 32; const bool i0 = x0 + dx - 1 >= 0, i1 = x0 + dx + 7 < W;
        ld192_if<HW, W, -1, 0>(i0 && up, pd, gd, a[0]); ld192_if<HW, W, -1, 1>(i1 && up, pd, gd, a[0]); ld192_if<HW, W, 0, 0>(i0, pd, gd, a[1]); ld192_if<HW, W, 0, 1>(i1, pd, gd, a[1]);
        ld192_if<HW, W, 1, 0>(i0, pd, gd, a[2]); ld192_if<HW, W, 1, 1>(i1, pd, gd, a[2]); ld192_if<HW, W, 2, 0>(i0 && dn, pd, gd, a[3]); ld192_if<HW, W, 2, 1>(i1 && dn, pd, gd, a[3]);
        UNROLL for (int dy = 0; dy < 3; ++dy) tap_sp<false, 3, 6, 2, 4>(a, dy, wa + (V4S::WC + (dx * 3 + dy) * 18) * 512, wa + (V4S::WE + (dx * 3 + dy) * 5) * 512, d);
      }
      put_x<3>(d, kr, bx, r, j); get_x<3>(bx, t, aq);
    }
    int e[TG][8][4]; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int i = 0; i < 4; ++i) e[g][n][i] = MAGIC;
    UNROLL for (int k = 0; k < 3; ++k) UNROLL for (int n = 0; n < 8; n += 2) { const uint4 b = ldw(wt + (V4S::END + k * 4 + n / 2) * 32 + t); UNROLL for (int g = 0; g < TG; ++g) { mm<true>(e[g][n], aq[g][k], b.x, b.y); mm<true>(e[g][n + 1], aq[g][k], b.z, b.w); } }
    UNROLL for (int k = 0; k < 4; ++k) {
      const uint4 c0 = ldw(wt + V4S::CE * 32 + 8 * k + j), c1 = ldw(wt + V4S::CE * 32 + 8 * k + 4 + j);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
        auto y = [&](int n, int i, uint32_t kk, uint32_t bias) { return fmaf(__int_as_float(e[g][n][2 * hf + i]), __uint_as_float(kk), __uint_as_float(bias)); }; char* p = const_cast<char*>(Word<F16HWC>::template at<8>(o, img, HW, cell + g * W + 8 * hf, j));
        *reinterpret_cast<uint2*>(p + Word<F16HWC>::off(k, HW)) = make_uint2(pk(y(2 * k, 0, c0.x, c0.z), y(2 * k, 1, c0.y, c0.w)), pk(y(2 * k + 1, 0, c1.x, c1.z), y(2 * k + 1, 1, c1.y, c1.w)));
      }
    }
  }
}

// Gated fusion of transformer output (a) and pyramid (b), 64 + 64 -> 64 channels: formulas of tail_feature_fusion.cuh; both 3 x 3 layers sparse, their hidden values u8 with one step per tensor (full scales in the constants)
// Weights: {k[2], b[2]} of [m][r] in units of the hidden tensor's full scale, for a step 1 of the inputs | {k[2], b[2]} of the 1 x 1 layer, 8 blocks | [input][dx][dy][m] | metadata [input][dx][dy][m / 4] | 1 x 1 [k][n / 2]
template <int NM> struct FLS { static constexpr int C1 = NM / 4, WC = C1 + 1, WE = WC + 18 * NM, WL = WE + 18 * NM / 4, END = WL + 2 * NM; };
template <bool GATE, int H, int W>
__global__ __launch_bounds__(32 * SG_W, 1) void k_ffs(const char* xa, const char* xb, float sa_, float sb_, const int* ma, const int* mb, const char* wc_, char* o, float* so, const uint4* wt, int N) {
  constexpr int NM = GATE ? 4 : 8, NQ = NM / 2, TG = 2, HW = H * W, PER = HW / 32, RW = W / 16, XG = ST_SHARED_GROUPS(FLS<NM>::WC + SG_W, FLS<NM>::END); using L = FLS<NM>; SHARED_HEAD(wt, L::WC, L::END)
  if (ma) sa_ = rcp(__half2float(inv_of(*ma))); if (mb) sb_ = rcp(__half2float(inv_of(*mb)));        // converted fp16 tensors: the step found at run time
  if (threadIdx.x < NM * 8) { float* q = reinterpret_cast<float*>(sh) + 4 * threadIdx.x; const float s = fmaxf(sa_, sb_); UNROLL for (int i = 0; i < 2; ++i) { const float k = q[i] * s; q[i] = k; q[2 + i] = fmaf(k, -MAGF, q[2 + i]); } }
  __syncthreads();
  const uint32_t kr = kb + 16 * (r - j), bx = kb - 16 * j + (XG + w * XB<NQ>::GROUPS) * 512; const bool sw = sa_ > sb_; const float rr = sw ? sb_ / sa_ : sa_ / sb_, cr = MAGF * (1.f - rr);
  CHUNKS for (int u = blockIdx.x * SG_W + w; u < N * PER; u += gridDim.x * SG_W) {
    ST_IQ, row = 2 * (q / RW), x0 = (q % RW) * 16 + r; const long long c64 = (static_cast<long long>(img * 2) * HW + row * W + x0) * 32 + 4 * j; uint32_t aq[TG][NQ][4];
    {
      int d[NM][4][4]; start_sp(d); const bool up = row > 0, dn = row + 2 < H;
      CHUNKS for (int i = 0; i < 2; ++i) {
        const int part = i ^ (sw ? 1 : 0); const char* p = (part ? xb : xa) + c64;                  // the input with the smaller step first: its sum is rounded into the units of the other one
        CHUNKS for (int dx = 0; dx < 3; ++dx) {
          uint32_t a[4][2][4]; const char* pd = p + (dx - 1) * 32; const int c0 = x0 + dx - 1, c1 = c0 + 8; const bool i0 = c0 >= 0, i1 = c1 < W; const int tp = part * 9 + dx * 3;
          ld64_if<HW, W, -1, 0>(i0 && up, pd, a[0]); ld64_if<HW, W, -1, 1>(i1 && up, pd, a[0]); ld64_if<HW, W, 0, 0>(i0, pd, a[1]); ld64_if<HW, W, 0, 1>(i1, pd, a[1]);
          ld64_if<HW, W, 1, 0>(i0, pd, a[2]); ld64_if<HW, W, 1, 1>(i1, pd, a[2]); ld64_if<HW, W, 2, 0>(i0 && dn, pd, a[3]); ld64_if<HW, W, 2, 1>(i1 && dn, pd, a[3]);
          UNROLL for (int dy = 0; dy < 3; ++dy) tap_sp<false, 1, NM, 2, 4>(a, dy, wa + (L::WC + (tp + dy) * NM) * 512, wa + (L::WE + (tp + dy) * (NM / 4)) * 512, d);
        }
        if (i == 0) UNROLL for (int m = 0; m < NM; ++m) UNROLL for (int b = 0; b < 4; ++b) UNROLL for (int e = 0; e < 4; ++e) d[m][b][e] = __float_as_int(fmaf(__int_as_float(d[m][b][e]), rr, cr));
      }
      put_x<NQ>(d, kr, bx, r, j); get_x<NQ>(bx, t, aq);
    }
    int e[TG][8][4]; const WA wl = wa + L::WL * 512; UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int i = 0; i < 4; ++i) e[g][n][i] = MAGIC;
    UNROLL for (int k = 0; k < NQ; ++k) UNROLL for (int n = 0; n < 8; n += 2) { uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, wl + (k * 4 + n / 2) * 512); UNROLL for (int g = 0; g < TG; ++g) { mm<true>(e[g][n], aq[g][k], b0, b1); mm<true>(e[g][n + 1], aq[g][k], b2, b3); } }
    float yt[TG][2][8][2];
    UNROLL for (int n = 0; n < 8; ++n) { const K4 c = ldk4(kb + L::C1 * 512 + n * 64); UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { yt[g][hf][n][0] = fmaf(__int_as_float(e[g][n][2 * hf]), c.a0, c.b0); yt[g][hf][n][1] = fmaf(__int_as_float(e[g][n][2 * hf + 1]), c.a1, c.b1); } }
    UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const long long at = c64 + (g * W + 8 * hf) * 32;
      if constexpr (GATE) {
        UNROLL for (int k = 0; k < 4; ++k) {
          const float* v = yt[g][hf][2 * k]; const float* v2 = yt[g][hf][2 * k + 1]; constexpr float M8 = 8388736.f;
          *reinterpret_cast<uint32_t*>(o + at + (k >> 1) * HW * 32 + (k & 1) * 16) = madu<24>(fbits(fmaf(tanh_(v2[1]), 127.498f, M8 + 181.f)), madu<16>(fbits(fmaf(tanh_(v2[0]), 127.498f, M8)), madu<8>(fbits(fmaf(tanh_(v[1]), 127.498f, M8)), fbits(fmaf(tanh_(v[0]), 127.498f, M8)))));
        }
      } else {
        const half2 ka = hc2(sa_), kb_ = hc2(-sb_), lo = hc2(.01f), hi = hc2(.99f), z4 = hc2(-4.f); half2 m = h2(0u); uint32_t y[8];
        UNROLL for (int k = 0; k < 4; ++k) {
          const int off = (k >> 1) * HW * 32 + (k & 1) * 16; const uint32_t a = ldgw(xa + at + off) ^ 0x80808080u, b = ldgw(xb + at + off) ^ 0x80808080u, z = ldgw(wc_ + at + off);
          UNROLL for (int c = 0; c < 2; ++c) {
            const half2 bv = c ? i8_hi(b) : i8_lo(b), av = c ? i8_hi(a) : i8_lo(a), nb = __hmul2(bv, kb_);                                                    // -b
            half2 g2 = h2(c ? __byte_perm(z, 0x3cu, 0x4342u) : __byte_perm(z, 0x3cu, 0x4140u)); g2 = __hmin2(__hmax2(__hfma2(g2, hc2(4.f), z4), lo), hi);     // 0x3c00 + z = 1 + z / 1024
            const half2 v = __hsub2(__hfma2(g2, __hfma2(av, ka, nb), h2(pk(yt[g][hf][2 * k + c][0], yt[g][hf][2 * k + c][1]))), nb); y[2 * k + c] = u2(v); m = __hmax2(m, habs2(u2(v)));
          }
        }
        m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2))); const half v = __float2half(127.f * rcp(fmaxf(fmaxf(__low2float(m), __high2float(m)), 0.004f))); const half2 inv = __half2half2(v);
        UNROLL for (int k = 0; k < 4; ++k) *reinterpret_cast<uint32_t*>(o + at + (k >> 1) * HW * 32 + (k & 1) * 16) = q_s8(y[2 * k], y[2 * k + 1], inv);
        if (!j) so[img * HW + (row + g) * W + x0 + 8 * hf] = rcp(__half2float(v));
      }
    }
  }
}

}  // namespace sa
