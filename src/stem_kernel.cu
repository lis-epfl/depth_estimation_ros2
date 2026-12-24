// See include/depth_estimation_ros2/stem_kernel.h.
//
// sk_stem_kernel: one block per view (8 views, 8 SMs on the Orin NX). A block sweeps over the view's 256 cell columns, two per step; the four
// layers run at the same time, each one step behind the layer it reads; the columns still needed live in rings in shared memory (whole columns
// of 112 rows + one zero row on each side, so no pixel is computed twice). Step s, 12 warps:
//   a  = relu(c0(image))       columns 2 s, 2 s + 1         2 x 3 cells x 32 bytes -> 32     warps 0, 1
//   r1 = relu(r1(a))           columns 2 s - 3, 2 s - 2     3 x 3 x 32 -> 32                 warps 7, 9, 10, 11
//   r2 = relu(r2(r1) + a)      columns 2 s - 6, 2 s - 5     3 x 3 x 32 -> 32                 warps 2, 3, 6, 8
//   y  = down(r2), stride 2    out column s - 4             3 x 3 x 32 -> 2 x 32             warps 4 (channels 0 .. 31), 5 (32 .. 63)
// (the warps' shares: every group of four warps with the same number mod 4 = one tensor core has about the same number of products).
// An m tile = 16 rows of one column: a loaded tile serves both output columns of the step. Weights and scales stay in registers.
// Pictures with more rows go through the same kernel in two strips of 80 (128 or 144 cell rows) or 96 rows (160) that
// overlap: 100 KB of shared memory hold whole columns of 112 rows and not more. A strip's own output rows end 2 rows inside its false borders,
// where nothing depends on the rows that it does not see: the result is that of one sweep over whole columns, bit for bit.
// Shared memory: a 32-byte record is split into its two 16-byte halves, kept in two planes [column][row][16]: eight neighbouring rows of a plane
// are 128 contiguous bytes, so an ldmatrix never meets a bank conflict; the planes' bases are chosen so that the 8-byte stores do not either.
// Arithmetic: activations are 32-byte records (u8, one scale per channel), weights s8, sums s32 on the tensor cores (mma m16n8k32: one 3 x 3
// tap's 32 channels per product); then round(clamp(sum * M + Z, 0, 255)) with two fused multiply-adds (the sum's conversion to float is free:
// |sum| < 2^22; the float -> integer unit is eight times slower than the multipliers and was the bottleneck).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "depth_estimation_ros2/stem_kernel.h"

namespace {
char g_err[256] = "";
int Fail(const char* m) { snprintf(g_err, sizeof g_err, "%s", m); return -1; }

constexpr int kCH = 112, kCW = 256, kST = 384;                               // cell rows (of the usual picture) / columns; threads
constexpr int CI = 6, CA = 8, CB = 6, CC = 6;                                // ring columns: image, a, r1, r2
// The rings of a block that sees CH cell rows
template <int CH>
struct Ring {
  static constexpr int CS = (CH + 2) * 16, CD = (CH / 2 + 1) * 16;           // bytes of a ring column of a half-record plane; of r2's even / odd rows
  // planes: 8-byte stores are served in groups of 16 threads = 4 rows x 32 bytes, which must cover the 32 banks once: the second half-record plane
  // lies 64 bytes (mod 128) behind the first; r2 keeps its even and its odd rows apart (down reads every second row): bases 0, 64, 16, 80 (mod 128)
  static constexpr int pI = CI * CS, pA = CA * CS + 64, pB = CB * CS, pC = CC * CD + 96, pO = CC * CD + 112;
  static_assert(pI % 128 == 64 && pA % 128 == 64 && pB % 128 == 64 && pC % 128 == 64 && (pC + pO) % 128 == 16, "bank layout");
  static constexpr int oI = 0, oA = 2 * pI, oB = oA + pA + CA * CS + 64, oC = oB + 2 * pB, kSmem = oC + 2 * pC + pO + CC * CD;
  static_assert(oA % 16 == 0 && oB % 16 == 0 && oC % 16 == 0 && kSmem <= 100 * 1024, "shared memory");
};

struct StemDev {
  const int8_t* img;
  int8_t* out;
  const uint2* w[5];                                                         // a, r1, r2, down's channels 0 .. 31, 32 .. 63: [tap][n tile][lane] B fragments
  const float4* q[5];                                                        // [n tile * 4 + t]: (M', Z') of channels 8 t + 2 n, + 1
  const int2* k2;                                                            // the residual's factors
};
struct Strips { int rows, off, half; };                                      // a taller picture: its cell rows; first cell row of the second strip; output rows of the first one

__device__ __forceinline__ uint32_t sptr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
template <int OFF>
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a), "n"(OFF));
}
template <bool SA>
__device__ __forceinline__ void mma32(int (&c)[4], const uint32_t (&a)[4], uint2 b) {   // s32 += (u8 | s8) x s8, 16 x 8 x 32
  if (SA)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
  else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {   // asynchronous 16-byte copy; bytes 0 = zero fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
// The sums start at kMagicI = the bits of 1.5 x 2^23, so that sum s ends as the float 12582912 + s (exact for |s| < 2^22): no conversion.
constexpr int kMagicI = 0x4B400000;
// low byte = round(255 sat(s M' + Z')) with M' = M / 255, Z' = (Z - 12582912 M) / 255: the clamp is the multiply-add's own saturation, the rounding
// the addition of 2^23 (the upper bytes are not zero)
__device__ __forceinline__ uint32_t to_u8(int s, float m, float z) {
  float y;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;\n" : "=f"(y) : "f"(__int_as_float(s)), "f"(m), "f"(z));
  return static_cast<uint32_t>(__float_as_int(fmaf(y, 255.f, 8388608.f)));
}
__device__ __forceinline__ uint32_t pack4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410); }
__device__ __forceinline__ void st8(uint32_t a, uint32_t x, uint32_t y) { asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(a), "r"(x), "r"(y) : "memory"); }
__device__ __forceinline__ uint2 ld8(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t slot6(int x) { return static_cast<uint32_t>(x + 12) % 6u; }

struct Regs {                                                                // what a warp keeps in registers
  uint2 b[9][4];
  float4 q[4];
  int2 k[4];
};
// the 8 values of one row half (h = 0: rows 0 .. 7 of the m tile, 1: 8 .. 15) -> 8 bytes: bytes 2 n, 2 n + 1 = channels 8 t + 2 n, + 1
__device__ __forceinline__ uint2 quant8(const int (&c)[4][4], int h, const Regs& R) {
  uint32_t v[8];
#pragma unroll
  for (int n = 0; n < 4; ++n) { v[2 * n] = to_u8(c[n][2 * h], R.q[n].x, R.q[n].y); v[2 * n + 1] = to_u8(c[n][2 * h + 1], R.q[n].z, R.q[n].w); }
  return make_uint2(pack4(v[0], v[1], v[2], v[3]), pack4(v[4], v[5], v[6], v[7]));
}

// Layer L (0 a, 1 r1, 2 r2) of a step: two output columns of the 16-row tile whose input rows start at ci[column] (column - 1 .. + 2)
template <int L>
__device__ __forceinline__ void unit(const Regs& R, const uint32_t (&ci)[4], const uint32_t (&co)[2], const uint32_t (&cr)[2], const uint32_t (&mk)[2], int i) {
  constexpr int TR = L == 0 ? 2 : 3, TO = L == 2 ? 128 : 256, HO = L == 2 ? 64 : 128;   // tap rows; bytes from tile to tile, from row half to row half (output)
  int acc[2][4][4];
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int n = 0; n < 4; ++n) acc[u][n][0] = acc[u][n][1] = acc[u][n][2] = acc[u][n][3] = kMagicI;
  uint32_t a[2][4];                                                          // two loaded tiles in flight
  ldsm4<0>(a[0], ci[0] + 256 * i);
#pragma unroll
  for (int e = 0; e < 4 * TR; ++e) {
    const int j = e / TR, y = e % TR;                                        // input column, tap row
    if (e + 1 < 4 * TR) {
      const int f = e + 1, jj = f / TR;
      if (f % TR == 0) ldsm4<0>(a[f & 1], ci[jj & 3] + 256 * i);
      else if (f % TR == 1) ldsm4<16>(a[f & 1], ci[jj & 3] + 256 * i);
      else ldsm4<32>(a[f & 1], ci[jj & 3] + 256 * i);
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      if (j <= 2) mma32<L == 0>(acc[0][n], a[e & 1], R.b[(y * 3 + j) % 9][n]);
      if (j >= 1) mma32<L == 0>(acc[1][n], a[e & 1], R.b[(y * 3 + j + 8) % 9][n]);
    }
  }
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (L == 2) {                                                          // the residual
        const uint2 r = ld8(cr[u] + 256 * i + 128 * h);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const uint32_t w = n < 2 ? r.x : r.y;
          acc[u][n][2 * h] += static_cast<int>(__byte_perm(w, 0u, 0x4440 + 2 * (n & 1))) * R.k[n].x;
          acc[u][n][2 * h + 1] += static_cast<int>(__byte_perm(w, 0u, 0x4441 + 2 * (n & 1))) * R.k[n].y;
        }
      }
      const uint2 v = quant8(acc[u], h, R);
      st8(co[u] + TO * i + HO * h, L == 2 ? v.x : v.x & mk[u], L == 2 ? v.y : v.y & mk[u]);
    }
}

// all steps of a warp that computes tiles i0 .. i1 - 1 of layer L (0 a, 1 r1, 2 r2, 3 down); wl: its weights (3, 4: down's channels 0 .. 31, 32 .. 63)
template <int L, int CH>
__device__ __forceinline__ void run(const StemDev& p, const Strips& z, uint32_t sm, int wl, int i0, int i1) {
  constexpr int CS = Ring<CH>::CS, CD = Ring<CH>::CD, pI = Ring<CH>::pI, pA = Ring<CH>::pA, pB = Ring<CH>::pB, pC = Ring<CH>::pC, pO = Ring<CH>::pO;
  constexpr int oI = Ring<CH>::oI, oA = Ring<CH>::oA, oB = Ring<CH>::oB, oC = Ring<CH>::oC;
  constexpr bool STRIP = CH != kCH;
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, view = blockIdx.x, lrow = (lane & 15) * 16;
  const int rows = STRIP ? z.rows : kCH, r_off = STRIP && blockIdx.y ? z.off : 0;      // the picture's cell rows; the strip's first one
  Regs R;
#pragma unroll
  for (int c = 0; c < 9; ++c)
#pragma unroll
    for (int n = 0; n < 4; ++n) R.b[c][n] = L == 0 && c >= 6 ? make_uint2(0u, 0u) : p.w[wl][(c * 4 + n) * 32 + lane];
#pragma unroll
  for (int n = 0; n < 4; ++n) { R.q[n] = p.q[wl][4 * n + t]; R.k[n] = L == 2 ? p.k2[4 * n + t] : make_int2(0, 0); }
  // image columns x, x + 1: thread tid copies chunk tid (and tid + 384) of 112 rows x 2 columns x 2 half records; neighbouring chunks are
  // contiguous in global memory and lie on different banks
  const int8_t* src = p.img + (static_cast<size_t>(view) * rows + r_off) * kCW * 32;
  auto fetch = [&](int x) {
    const uint32_t s0 = slot6(x) * CS, s1 = slot6(x + 1) * CS;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = tid + k * kST, r = i >> 2, c = (i >> 1) & 1, xx = x + c;
      if ((STRIP || k) && i >= 4 * CH) break;
      const bool in = static_cast<unsigned>(xx) < kCW;
      cp16(sm + oI + (i & 1) * pI + (c ? s1 : s0) + (r + 1) * 16, src + (in ? (r * kCW + xx) * 32 + (i & 1) * 16 : 0), in ? 16 : 0);
    }
  };
  constexpr int OP = L == 0 ? oI : L == 1 ? oA : oB, PP = L == 0 ? pI : L == 1 ? pA : pB;   // the ring read, its half-record planes
  const uint32_t bi = sm + OP + (lane >> 4) * PP + lrow;                       // row -1 of the ring = the first tap's row of output row 0
  const uint32_t bo = L == 0 ? sm + oA + (t >> 1) * pA + (t & 1) * 8 + (g + 1) * 16
                    : L == 1 ? sm + oB + (t >> 1) * pB + (t & 1) * 8 + (g + 1) * 16
                             : sm + oC + (t >> 1) * pC + (g & 1) * (pC + pO) + (t & 1) * 8 + ((g + 1) >> 1) * 16;
  const uint32_t br = sm + oA + (t >> 1) * pA + (t & 1) * 8 + (g + 1) * 16;  // (the residual's record part)
  const uint32_t bd = sm + oC + (lane >> 4) * pC + lrow;                     // down's input: even rows; the odd ones pC + pO further
  __syncthreads();
  fetch(-1); fetch(1);
  for (int s = 0; s < kCW / 2 + 4; ++s) {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    fetch(2 * s + 3);
    if (L <= 2) {
      const int x = L == 0 ? 2 * s : L == 1 ? 2 * s - 3 : 2 * s - 6;         // first of the two output columns
      if (x + 1 < 0 || x > kCW + (L == 0 ? 0 : -1)) continue;                // (a: also columns 256, 257 = zeros)
      uint32_t ci[4], co[2], cr[2] = {0u, 0u};
      const uint32_t mk[2] = {static_cast<unsigned>(x) < kCW ? ~0u : 0u, static_cast<unsigned>(x + 1) < kCW ? ~0u : 0u};
#pragma unroll
      for (int j = 0; j < 4; ++j) ci[j] = bi + (L == 1 ? static_cast<uint32_t>(x - 1 + j) & 7u : slot6(x - 1 + j)) * CS;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        co[u] = bo + (L == 0 ? (static_cast<uint32_t>(x + u) & 7u) * CS : slot6(x + u) * (L == 2 ? CD : CS));
        if (L == 2) cr[u] = br + (static_cast<uint32_t>(x + u) & 7u) * CS;
      }
      for (int i = i0; i < i1; ++i) unit<L>(R, ci, co, cr, mk, i);
    } else {
      const int k = s - 4;                                                   // output column; input columns 2 k - 1 .. 2 k + 1
      if (k < 0) continue;
      uint32_t ci[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) ci[j] = bd + slot6(2 * k - 1 + j) * CD;
      for (int i = i0; i < i1; ++i) {                                        // 16 output rows from 0, 16, 32, 40 (112 cell rows)
        const int r0 = min(16 * i, CH / 2 - 16);
        int acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = kMagicI;
        uint32_t a[2][4];
        ldsm4<pC + pO>(a[0], ci[0] + 16 * r0);
#pragma unroll
        for (int e = 0; e < 9; ++e) {                                        // tap row y (rows 2 r - 1, 2 r, 2 r + 1), column j
          const int j = e / 3, y = e % 3;
          if (e < 8) {
            const int f = e + 1;
            if (f % 3 == 0) ldsm4<pC + pO>(a[f & 1], ci[f / 3 % 3] + 16 * r0);
            else if (f % 3 == 1) ldsm4<0>(a[f & 1], ci[f / 3 % 3] + 16 * r0);
            else ldsm4<pC + pO + 16>(a[f & 1], ci[f / 3 % 3] + 16 * r0);
          }
#pragma unroll
          for (int n = 0; n < 4; ++n) mma32<false>(acc[n], a[e & 1], R.b[y * 3 + j][n]);
        }
        int8_t* o = p.out + (((static_cast<size_t>(view * 2 + (wl == 4)) * (rows / 2) + r_off / 2 + r0 + g) * (kCW / 2)) + k) * 32 + 8 * t;
#pragma unroll
        for (int h = 0; h < 2; ++h) {                                        // (u8 of the value + 128, then the sign bits flipped)
          const uint2 v = quant8(acc, h, R);
          if (STRIP && (r_off / 2 + r0 + g + 8 * h < z.half) == (blockIdx.y != 0)) continue;       // the other strip's row
          *reinterpret_cast<uint2*>(o + h * 8 * (kCW / 2) * 32) = make_uint2(v.x ^ 0x80808080u, v.y ^ 0x80808080u);
        }
      }
    }
  }
}

// warp -> layer and its share of the tiles of 16 rows, one hex digit per warp (warp 0 = the last digit): 7 tiles (down: 4), 5 (3) or 6 (3)
template <int CH> struct Share;
template <> struct Share<112> { static constexpr unsigned long long layer = 0x111212432200ull, i0 = 0x462604002040ull, i1 = 0x674726444274ull; };
template <> struct Share<80> { static constexpr unsigned long long layer = 0x111212432200ull, i0 = 0x432403002020ull, i1 = 0x543524333252ull; };
template <> struct Share<96> { static constexpr unsigned long long layer = 0x111212432200ull, i0 = 0x432503002030ull, i1 = 0x643625333263ull; };

template <int CH>
__device__ __forceinline__ void stem(const StemDev& p, const Strips& z, uint32_t* smem) {
  const uint32_t sm = sptr(smem);
  for (int i = threadIdx.x; i < Ring<CH>::kSmem / 16; i += kST) reinterpret_cast<uint4*>(smem)[i] = make_uint4(0u, 0u, 0u, 0u);
  const int w = 4 * (threadIdx.x >> 5), layer = static_cast<int>(Share<CH>::layer >> w) & 15, i0 = static_cast<int>(Share<CH>::i0 >> w) & 15, i1 = static_cast<int>(Share<CH>::i1 >> w) & 15;
  if (layer == 0) run<0, CH>(p, z, sm, 0, i0, i1);
  else if (layer == 1) run<1, CH>(p, z, sm, 1, i0, i1);
  else if (layer == 2) run<2, CH>(p, z, sm, 2, i0, i1);
  else run<3, CH>(p, z, sm, layer, i0, i1);
}
// the usual size: whole columns
__global__ void __launch_bounds__(kST, 1) sk_stem_kernel(const StemDev p) {
  extern __shared__ __align__(16) unsigned char smem[];
  stem<kCH>(p, Strips{}, reinterpret_cast<uint32_t*>(smem));
}
template <int CH>
__global__ void __launch_bounds__(kST, 1) sk_strip_kernel(const StemDev p, const Strips z) {
  extern __shared__ __align__(16) unsigned char smem[];
  stem<CH>(p, z, reinterpret_cast<uint32_t*>(smem));
}

// ---------------------------------------------------------------------------------------------------------- guide --
// 2 x 4 cells, stride 2, 24 -> 64 channels, left views, fp16 [4][56][128][64] (56 = half the cell rows). Tiles of 8 rows x 32 columns of the output, two input tiles in
// shared memory (one loads while the other is used): [record half][row parity][66 columns][8 rows][16 bytes], a column = 128 contiguous bytes
// (no bank conflicts for ldmatrix) + 32 bytes (none for the 16-byte copies either). An m tile = 8 rows x 2 output columns; weights in registers.
constexpr int kGT = 256, kGC = 66, gS = 160, gH = kGC * gS, gP = 2 * gH, gB = 2 * gP, kGSmem = 2 * gB;
static_assert(gH % 128 == 64 && kGSmem <= 100 * 1024, "guide: bank layout");
// S8: the output as s8 in TensorRT's C/32 layout [4][2][56][128][32] instead (qh: as for the ring records)
// CR: cell rows of the picture (a compile-time number: the usual size runs the same machine code as before there were others)
template <bool S8, int CR>
__global__ void __launch_bounds__(kGT, 1) sk_guide_kernel(const int8_t* __restrict__ img, void* __restrict__ out, const uint2* __restrict__ wh, const float4* __restrict__ qh, int tiles) {
  constexpr int tv = CR / 4;                                                 // tiles of a view (tiles: of all pairs)
  constexpr size_t np = static_cast<size_t>(CR / 2) * 128;                   // output pixels of a view
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint2 B[8][8];
  float4 q[8];
#pragma unroll
  for (int c = 0; c < 8; ++c)
#pragma unroll
    for (int n = 0; n < 8; ++n) B[c][n] = wh[(c * 8 + n) * 32 + lane];
#pragma unroll
  for (int n = 0; n < 8; ++n) q[n] = qh[4 * n + t];
  const uint32_t sm = sptr(smem);
  auto fetch = [&](int tl, int bf) {                                         // chunk = (parity, row pair, column pair | row, column, half)
    const int v = tl / tv, ty = (tl - v * tv) >> 2, x0 = 64 * (tl & 3) - 1;
#pragma unroll
    for (int k = 0; k < 9; ++k) {                                            // 2 x 8 x 66 x 2 chunks = 264 groups of 8 = 33 columns pairs x 4 row pairs x 2
      const int i = tid + k * kGT;
      if (i >= 2 * 8 * kGC * 2) break;
      const int gr = i >> 3, cp = gr >> 3, rp = (gr >> 1) & 3, par = gr & 1, row = 2 * rp + ((i >> 2) & 1), col = 2 * cp + ((i >> 1) & 1), h = i & 1, x = x0 + col;
      const bool in = static_cast<unsigned>(x) < kCW;
      cp16(sm + static_cast<uint32_t>(bf * gB + par * gP + h * gH + col * gS + row * 16), img + (in ? ((v * CR + 16 * ty + 2 * row + par) * kCW + x) * 32 + h * 16 : 0), in ? 16 : 0);
    }
  };
  if (static_cast<int>(blockIdx.x) < tiles) fetch(blockIdx.x, 0);
  int bf = 0;
  for (int tl = blockIdx.x; tl < tiles; tl += gridDim.x, bf ^= 1) {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();
    if (tl + static_cast<int>(gridDim.x) < tiles) fetch(tl + gridDim.x, bf ^ 1);
    const int v = tl / tv, ty = (tl - v * tv) >> 2;
    const size_t px = static_cast<size_t>(8 * ty + g) * 128 + 32 * (tl & 3) + 4 * warp;   // output pixel (row g of the m tiles)
    __half* o = static_cast<__half*>(out) + (static_cast<size_t>(v) * np + px) * 64 + 8 * t;
    uint8_t* o8 = static_cast<uint8_t*>(out) + (static_cast<size_t>(v * 2) * np + px) * 32 + 8 * t;
    for (int m = 0; m < 2; ++m) {                                            // output columns 4 warp + 2 m, + 1
      int acc[8][4];
#pragma unroll
      for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = kMagicI;
      const uint32_t ad = sm + static_cast<uint32_t>(bf * gB + (lane >> 4) * gH + (2 * (4 * warp + 2 * m) + 2 * ((lane >> 3) & 1)) * gS + (lane & 7) * 16);
      uint32_t a[2][4];
      ldsm4<0>(a[0], ad);
#pragma unroll
      for (int c = 0; c < 8; ++c) {                                          // tap = row (c / 4), column (c % 4) of the 2 x 4 cells
        switch (c) {
          case 0: ldsm4<gS>(a[1], ad); break;
          case 1: ldsm4<2 * gS>(a[0], ad); break;
          case 2: ldsm4<3 * gS>(a[1], ad); break;
          case 3: ldsm4<gP>(a[0], ad); break;
          case 4: ldsm4<gP + gS>(a[1], ad); break;
          case 5: ldsm4<gP + 2 * gS>(a[0], ad); break;
          case 6: ldsm4<gP + 3 * gS>(a[1], ad); break;
          default: break;
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) mma32<true>(acc[n], a[c & 1], B[c][n]);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int k = 0; k < 2; ++k) {                                        // 8 channels = 16 bytes per thread
          if (S8) {                                                          // (u8 of the value + 128, then the sign bits flipped)
            uint32_t b[8];
#pragma unroll
            for (int n = 0; n < 4; ++n) { const float4 f = q[4 * k + n]; b[2 * n] = to_u8(acc[4 * k + n][2 * h], f.x, f.y); b[2 * n + 1] = to_u8(acc[4 * k + n][2 * h + 1], f.z, f.w); }
            *reinterpret_cast<uint2*>(o8 + (2 * m + h) * 32 + static_cast<size_t>(k) * np * 32) =
                make_uint2(pack4(b[0], b[1], b[2], b[3]) ^ 0x80808080u, pack4(b[4], b[5], b[6], b[7]) ^ 0x80808080u);
          } else {
            uint32_t w[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              const float4 f = q[4 * k + n];
              const __half2 x = __floats2half2_rn(fmaf(__int_as_float(acc[4 * k + n][2 * h]), f.x, f.y), fmaf(__int_as_float(acc[4 * k + n][2 * h + 1]), f.z, f.w));
              w[n] = *reinterpret_cast<const uint32_t*>(&x);
            }
            *reinterpret_cast<uint4*>(o + (2 * m + h) * 64 + 32 * k) = make_uint4(w[0], w[1], w[2], w[3]);
          }
        }
    }
  }
}

template <int CR>
__global__ void sk_half_kernel(const int8_t* __restrict__ in, __half* __restrict__ out, float s, int views) {
  constexpr int np = CR / 2 * 128;                                          // output pixels of a view
  const int i = blockIdx.x * blockDim.x + threadIdx.x;                      // views x np pixels
  if (i >= views * np) return;
  const int v = i / np, p = i - v * np;
  for (int c = 0; c < 64; ++c) out[static_cast<size_t>(i) * 64 + c] = __float2half_rn(s * in[(static_cast<size_t>(v * 2 + (c >> 5)) * np + p) * 32 + (c & 31)]);
}

struct Handle {
  void* mem = nullptr;
  StemDev p{};
  const uint2* wh = nullptr;
  const float4 *qh = nullptr, *qh8 = nullptr;                                // guide: fp16 values / s8
  float s_out = 0.f, s_guide = 0.f;
  int pairs = 4, gmax = 1, rows = kCH;                                       // gmax: blocks of the guide kernel that run at the same time; cell rows of the pictures (sk_set_rows)
};

// calls f with the picture's cell rows as a compile-time number
template <class F>
void ForRows(int rows, F f) {
  if (rows == 112) f(std::integral_constant<int, 112>());
  else if (rows == 128) f(std::integral_constant<int, 128>());
  else if (rows == 144) f(std::integral_constant<int, 144>());
  else f(std::integral_constant<int, 160>());
}
template <int CR>
cudaError_t GuideMemory() {
  const cudaError_t e = cudaFuncSetAttribute(sk_guide_kernel<false, CR>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGSmem);
  return e == cudaSuccess ? cudaFuncSetAttribute(sk_guide_kernel<true, CR>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGSmem) : e;
}
template <bool S8>
void RunGuide(const Handle& h, const void* image, void* out, const float4* q, void* stream) {
  ForRows(h.rows, [&](auto cr) {
    const int tiles = h.pairs * h.rows / 4;                                 // (four per 16 cell rows)
    sk_guide_kernel<S8, decltype(cr)::value><<<std::min(h.gmax, tiles), kGT, kGSmem, static_cast<cudaStream_t>(stream)>>>(static_cast<const int8_t*>(image), out, h.wh, q, tiles);
  });
}

// B fragments of weights [O][I][taps] s8 (I <= 32 bytes of a record; the rest 0): [tap][n tile][lane]
// The value (n tile n, column g) of the products = output channel 32 (n / 4) + 8 (g / 2) + 2 (n mod 4) + (g & 1): a thread's values of four n tiles
// are then neighbours in the output record and leave in one store
std::vector<uint2> Frags(const int8_t* w, int O, int I, int T) {
  std::vector<uint2> f(static_cast<size_t>(T) * (O / 8) * 32);
  for (int c = 0; c < T; ++c)
    for (int n = 0; n < O / 8; ++n)
      for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, t = l & 3;
        uint32_t u[2] = {0u, 0u};
        for (int h = 0; h < 2; ++h)
          for (int b = 0; b < 4; ++b) {
            const int k = 16 * h + 4 * t + b;
            const int o = 32 * (n >> 2) + 8 * (g >> 1) + 2 * (n & 3) + (g & 1);
            const int8_t v = k < I ? w[(static_cast<size_t>(o) * I + k) * T + c] : 0;
            u[h] |= static_cast<uint32_t>(static_cast<uint8_t>(v)) << (8 * b);
          }
        f[(static_cast<size_t>(c) * (O / 8) + n) * 32 + l] = make_uint2(u[0], u[1]);
      }
  return f;
}
std::vector<float4> Quant(const float* M, const float* Z, int O) {           // [n tile * 4 + t]
  std::vector<float4> q(O / 2);
  for (int n = 0; n < O / 8; ++n)
    for (int t = 0; t < 4; ++t) {
      const int c = 32 * (n >> 2) + 8 * t + 2 * (n & 3);
      auto z = [&](int i) { return static_cast<float>(static_cast<double>(Z[i]) - 12582912.0 * static_cast<double>(M[i])); };
      q[n * 4 + t] = make_float4(M[c], z(c), M[c + 1], z(c + 1));
    }
  return q;
}
std::vector<float4> RingQuant(const float* M, const float* Z) {              // 32 channels: [n tile * 4 + t], for to_u8()
  std::vector<float4> q(16);
  for (int n = 0; n < 4; ++n)
    for (int t = 0; t < 4; ++t) {
      const int c = 8 * t + 2 * n;
      auto z = [&](int i) { return static_cast<float>((static_cast<double>(Z[i]) - 12582912.0 * static_cast<double>(static_cast<float>(M[i] / 255.0)) * 255.0) / 255.0); };
      q[n * 4 + t] = make_float4(static_cast<float>(M[c] / 255.0), z(c), static_cast<float>(M[c + 1] / 255.0), z(c + 1));
    }
  return q;
}
}  // namespace

extern "C" {

const char* sk_last_error(void) { return g_err; }

void* sk_create(const void* blob, size_t bytes) {
  constexpr size_t nw = 32 * 24 * 6 + 2 * 32 * 32 * 9 + 64 * 32 * 9 + 64 * 24 * 8, nf = 32 * 4 + 32 * 3 + 64 * 2 + 64 * 2 + 1;
  int32_t ver = 0;                                                          // version 2 = one more float at the end: the guide's s8 scale
  if (blob && bytes > 8) memcpy(&ver, static_cast<const char*>(blob) + 4, 4);
  if (!blob || bytes < 8 || memcmp(blob, "STM1", 4) != 0 || (ver != 1 && ver != 2) || bytes != 8 + nw + (nf + (ver == 2)) * 4) { Fail("stem weights: not a .stm file of version 1 or 2"); return nullptr; }
  float sg = 0.f;
  if (ver == 2) memcpy(&sg, static_cast<const char*>(blob) + 8 + nw + nf * 4, 4);
  if (!(sg >= 0.f && sg < 1e6f)) { Fail("stem weights: the guide's scale is not valid"); return nullptr; }
  const int8_t* w = static_cast<const int8_t*>(blob) + 8;
  std::vector<float> f(nf);
  memcpy(f.data(), w + nw, nf * 4);
  const int8_t *w1 = w + 32 * 24 * 6, *w2 = w1 + 32 * 32 * 9, *w3 = w2 + 32 * 32 * 9, *wh = w3 + 64 * 32 * 9;
  const float *M0 = f.data(), *Z0 = M0 + 32, *M1 = Z0 + 32, *Z1 = M1 + 32, *K = Z1 + 32, *M2 = K + 32, *Z2 = M2 + 32, *M3 = Z2 + 32, *Z3 = M3 + 64, *MH = Z3 + 64, *ZH = MH + 64;
  // A sum is read from the low bits of a float32 that starts at 1.5 x 2^23 (kMagicI): right only while |sum| < 2^22. The largest sum the weights can
  // give, over every output channel (n weights each): inputs 0 .. 255 (activations; with the residual's factor), or -128 .. 127 (the image)
  auto largest = [](const int8_t* v, int O, int n, bool image, const float* res) {
    double m = 0;
    for (int o = 0; o < O; ++o) {
      double pos = 0, neg = 0;
      for (int i = 0; i < n; ++i) { const int x = v[static_cast<size_t>(o) * n + i]; (x > 0 ? pos : neg) += std::abs(x); }
      if (res) (res[o] > 0 ? pos : neg) += std::fabs(static_cast<double>(res[o]));
      m = std::max(m, image ? 128.0 * (pos + neg) : 255.0 * std::max(pos, neg));
    }
    return m;
  };
  const double top = std::max({largest(w, 32, 24 * 6, true, nullptr), largest(w1, 32, 32 * 9, false, nullptr), largest(w2, 32, 32 * 9, false, K), largest(w3, 64, 32 * 9, false, nullptr),
                               largest(wh, 64, 24 * 8, true, nullptr)});
  if (!(top < 4194304.0)) {
    snprintf(g_err, sizeof g_err, "stem weights: a sum can reach %.0f, the kernels count to 4194303 only: these weights need another scale", top);
    return nullptr;
  }
  std::vector<int2> k2(16);
  for (int n = 0; n < 4; ++n) for (int t = 0; t < 4; ++t) k2[4 * n + t] = make_int2(static_cast<int>(K[8 * t + 2 * n]), static_cast<int>(K[8 * t + 2 * n + 1]));
  std::vector<unsigned char> all;
  size_t off[13];
  int no = 0;
  auto put = [&](const void* p, size_t n) { off[no++] = all.size(); all.insert(all.end(), static_cast<const unsigned char*>(p), static_cast<const unsigned char*>(p) + n); all.resize((all.size() + 255) & ~static_cast<size_t>(255)); };
  { const auto a = Frags(w, 32, 24, 6), b = Frags(w1, 32, 32, 9), c = Frags(w2, 32, 32, 9), d = Frags(w3, 32, 32, 9), d2 = Frags(w3 + 32 * 32 * 9, 32, 32, 9),
        e = Frags(wh, 64, 24, 8);
    put(a.data(), a.size() * 8); put(b.data(), b.size() * 8); put(c.data(), c.size() * 8); put(d.data(), d.size() * 8); put(d2.data(), d2.size() * 8); put(e.data(), e.size() * 8); }
  std::vector<float> Z3p(Z3, Z3 + 64), MG(64, 0.f), ZG(64, 0.f);             // (MG, ZG: the guide in units of its s8 scale, + 128)
  if (sg > 0.f) for (int c = 0; c < 64; ++c) { MG[c] = MH[c] / sg; ZG[c] = ZH[c] / sg + 128.f; }
  for (float& z : Z3p) z += 128.f;                                          // (down is rounded as u8 of the value + 128, then its sign bits are flipped)
  { const auto a = RingQuant(M0, Z0), b = RingQuant(M1, Z1), c = RingQuant(M2, Z2), d = RingQuant(M3, Z3p.data()), d2 = RingQuant(M3 + 32, Z3p.data() + 32), e = Quant(MH, ZH, 64);
    put(a.data(), a.size() * 16); put(b.data(), b.size() * 16); put(c.data(), c.size() * 16); put(d.data(), d.size() * 16); put(d2.data(), d2.size() * 16); put(e.data(), e.size() * 16);
    auto f8 = RingQuant(MG.data(), ZG.data()); const auto g8 = RingQuant(MG.data() + 32, ZG.data() + 32);
    f8.insert(f8.end(), g8.begin(), g8.end()); put(f8.data(), f8.size() * 16); }
  const size_t ok2 = all.size();
  all.insert(all.end(), reinterpret_cast<const unsigned char*>(k2.data()), reinterpret_cast<const unsigned char*>(k2.data()) + k2.size() * 8);
  Handle* h = new Handle;
  int dev = 0, sms = 0, occ = 0;
  cudaError_t e = cudaMalloc(&h->mem, all.size());
  if (e == cudaSuccess) e = cudaMemcpy(h->mem, all.data(), all.size(), cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(sk_stem_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring<112>::kSmem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(sk_strip_kernel<80>, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring<80>::kSmem);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(sk_strip_kernel<96>, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring<96>::kSmem);
  if (e == cudaSuccess) e = GuideMemory<112>();
  if (e == cudaSuccess) e = GuideMemory<128>();
  if (e == cudaSuccess) e = GuideMemory<144>();
  if (e == cudaSuccess) e = GuideMemory<160>();
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sk_guide_kernel<false, 112>, kGT, kGSmem);
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e != cudaSuccess || occ < 1) { snprintf(g_err, sizeof g_err, "sk_create: %s (shared memory %d / %d bytes)", cudaGetErrorString(e), Ring<112>::kSmem, kGSmem); if (h->mem) cudaFree(h->mem); delete h; return nullptr; }
  const char* b = static_cast<const char*>(h->mem);
  auto U = [&](int i) { return reinterpret_cast<const uint2*>(b + off[i]); };
  auto Q = [&](int i) { return reinterpret_cast<const float4*>(b + off[i]); };
  for (int i = 0; i < 5; ++i) { h->p.w[i] = U(i); h->p.q[i] = Q(6 + i); }
  h->wh = U(5); h->qh = Q(11); h->qh8 = Q(12); h->s_guide = sg;
  h->p.k2 = reinterpret_cast<const int2*>(b + ok2);
  h->s_out = f[nf - 1];
  h->gmax = sms * occ;
  return h;
}
int sk_set_rows(void* hv, int rows) {
  if (!hv || (rows != 112 && rows != 128 && rows != 144 && rows != 160)) return Fail("sk_set_rows: the kernels know pictures of 448, 512, 576 and 640 rows");
  static_cast<Handle*>(hv)->rows = rows;
  return 0;
}
void sk_destroy(void* hv) { Handle* h = static_cast<Handle*>(hv); if (h) { cudaFree(h->mem); delete h; } }
float sk_output_scale(void* h) { return h ? static_cast<Handle*>(h)->s_out : 0.f; }
float sk_guide_scale(void* h) { return h ? static_cast<Handle*>(h)->s_guide : 0.f; }

int sk_set_pairs(void* hv, int pairs) {
  if (!hv || pairs < 1) return Fail("sk_set_pairs: invalid argument");
  static_cast<Handle*>(hv)->pairs = pairs;
  return 0;
}

int sk_run(void* hv, const void* image, void* out, void* stream) {
  if (!hv || !image || !out) return Fail("sk_run: null argument");
  StemDev p = static_cast<Handle*>(hv)->p;
  p.img = static_cast<const int8_t*>(image); p.out = static_cast<int8_t*>(out);
  const int rows = static_cast<Handle*>(hv)->rows, views = 2 * static_cast<Handle*>(hv)->pairs;
  const Strips z{rows, rows - (rows > 144 ? 96 : 80), rows / 4};
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (rows == kCH) sk_stem_kernel<<<views, kST, Ring<kCH>::kSmem, st>>>(p);
  else if (rows <= 144) sk_strip_kernel<80><<<dim3(views, 2), kST, Ring<80>::kSmem, st>>>(p, z);
  else sk_strip_kernel<96><<<dim3(views, 2), kST, Ring<96>::kSmem, st>>>(p, z);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(cudaGetErrorString(e));
}
int sk_guide(void* hv, const void* image, void* out, void* stream) {
  if (!hv || !image || !out) return Fail("sk_guide: null argument");
  const Handle* h = static_cast<Handle*>(hv);
  RunGuide<false>(*h, image, out, h->qh, stream);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(cudaGetErrorString(e));
}
int sk_guide_s8(void* hv, const void* image, void* out, void* stream) {
  if (!hv || !image || !out) return Fail("sk_guide_s8: null argument");
  const Handle* h = static_cast<Handle*>(hv);
  if (!(h->s_guide > 0.f)) return Fail("sk_guide_s8: the stem weights have no scale for the guide");
  RunGuide<true>(*h, image, out, h->qh8, stream);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(cudaGetErrorString(e));
}

int sk_to_half(void* hv, const void* s8, void* out, void* stream) {
  if (!hv || !s8 || !out) return Fail("sk_to_half: null argument");
  const Handle* h = static_cast<Handle*>(hv);
  ForRows(h->rows, [&](auto cr) {
    sk_half_kernel<decltype(cr)::value><<<(2 * h->pairs * (h->rows / 2 * 128) + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const int8_t*>(s8), static_cast<__half*>(out), h->s_out, 2 * h->pairs);
  });
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(cudaGetErrorString(e));
}

}  // extern "C"
