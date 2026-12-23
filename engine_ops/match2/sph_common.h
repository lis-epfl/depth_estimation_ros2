// Device helpers shared by sph_match2.cu and sph_look.cu
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include "sph_match2.h"

#ifndef SPHM_GAP
#define SPHM_GAP 8
#endif
#define UNROLL _Pragma("unroll")
#define NOUNROLL _Pragma("unroll 1")

namespace {

constexpr int C = 64;
constexpr float L2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;

struct Packed { uint32_t g2[32], b2[32]; };                                      // gamma, beta as packed FP16 in the channel order of load_norm
inline void pack_norm(const SphNorm& n, Packed& k) {
  for (int m = 0; m < 16; m++)                                                    // word m = channels 4m .. 4m + 3: pairs (0, 2) and (1, 3)
    for (int b = 0; b < 2; b++) {
      const __half2 g = __floats2half2_rn(n.gamma[4 * m + b], n.gamma[4 * m + b + 2]), e = __floats2half2_rn(n.beta[4 * m + b], n.beta[4 * m + b + 2]);
      k.g2[2 * m + b] = *(const uint32_t*)&g; k.b2[2 * m + b] = *(const uint32_t*)&e;
    }
}

// One thread block = one image row. Rows of scores: row i of tile row I = i / 16 holds the columns 0 .. 16 (I + 2) - 1 contiguously.
template <int W> struct Geo {                                                     // (+ SPHM_GAP floats between two rows of a tile row: neighbouring rows in different banks)
  static constexpr int NT = (W + 15) / 16, T = 32 * NT, WP = NT * 16, NL = NT * (NT + 1) / 2;
  static constexpr bool FULL = W % 16 == 0;
  static constexpr int F_B = 2 * WP * C * 2, S_B = 512 * NT * (NT + 3) + 60 * SPHM_GAP * NT;
};
__device__ __forceinline__ constexpr int row_len(int I) { return (I + 2) * 16 + SPHM_GAP; }
__device__ __forceinline__ constexpr int row_base(int I) { return 128 * I * (I + 3) + 15 * SPHM_GAP * I; }                           // floats
__device__ __forceinline__ constexpr int tile_lin(int I, int J) { return I * (I + 1) / 2 + J; }

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float sin2pi(float x) { float y; x = (x - floorf(x + 0.5f)) * 6.283185307179586f; asm("sin.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float cos2pi(float x) { float y; x = (x - floorf(x + 0.5f)) * 6.283185307179586f; asm("cos.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float sat(float x) { return __saturatef(x); }
__device__ __forceinline__ float shx(float x, int m) { return __shfl_xor_sync(0xffffffffu, x, m); }
__device__ __forceinline__ __half2 asH2(uint32_t v) { return *(__half2*)&v; }
__device__ __forceinline__ uint32_t asU(__half2 v) { return *(uint32_t*)&v; }
// packed FP16 on 32-bit words (through asm: the compiler otherwise fetches packed constants half by half, five instructions per word)
__device__ __forceinline__ uint32_t hfma(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ uint32_t hfma_sat(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ uint32_t hadd_sat(uint32_t a, uint32_t b) { uint32_t d; asm("add.rn.sat.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t hpack(float a, float b) { return asU(__floats2half2_rn(a, b)); }
__device__ __forceinline__ uint32_t hadd(uint32_t a, uint32_t b) { uint32_t d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t fbits(float v) { return __float_as_uint(v); }
__device__ __forceinline__ float ubits(uint32_t v) { return __uint_as_float(v); }

// one position's 64 channels, normalised, as 32 packed FP16 pairs (the channel order inside is the same for left and right)
template <int TYPE, int FMT> __device__ __forceinline__ void load_norm(const void* in, const SphNorm& P, const Packed& K, int H, int W, int view, int y, int x, uint32_t (&o)[C / 2]) {
  if (TYPE == SPH_INT8) {                                                         // C/32: [N][2][H][W][32]
    const int8_t* p = (const int8_t*)in + ((size_t)(view * 2) * H * W + (size_t)y * W + x) * 32; const size_t sl = (size_t)H * W * 32;
    const uint4 r0 = *(const uint4*)p, r1 = *(const uint4*)(p + 16), r2 = *(const uint4*)(p + sl), r3 = *(const uint4*)(p + sl + 16);
    const uint32_t v[16] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w, r2.x, r2.y, r2.z, r2.w, r3.x, r3.y, r3.z, r3.w};
    int s1 = 0, s2 = 0;
    UNROLL for (int k = 0; k < 16; k++) {
      asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(s1) : "r"(v[k]), "r"(0x01010101), "r"(s1));
      asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(s2) : "r"(v[k]), "r"(v[k]), "r"(s2));
    }
    const uint32_t zero = (uint32_t)H >> 24;                                      // 0, unknown to the assembler: it would build every second packed constant out of halves (5 instructions)
    const float s = P.in_scale, mean = (float)s1 * (1.f / C), var = (float)(C * s2 - s1 * s1) * (1.f / (C * C));                 // exact integers
    // the whole part of the mean is taken off the integers (exact in FP16), only the rest (at most 1/2) enters the rounded offset: exact also when the 64
    // channels of a position are nearly equal (|mean| much larger than the deviation; before: normalised values wrong by up to 1.7 for a constant position)
    const float m0 = rintf(mean), inv = s * rsqrtf(s * s * var + P.eps), kf = (m0 - mean) * inv; const uint32_t off = hpack(-1152.f - m0, -1152.f - m0);
    // factor and offset rounded to FP16 four ways (-3/8 .. 3/8 of a unit in the last place), one per 16 channels: the rounding error
    // common to all channels of a position (it would shift a whole row of scores) becomes four times smaller
    const float u1 = ubits((fbits(inv) & 0x7F800000u) - (10u << 23)), u0 = kf == 0.f ? 0.f : ubits((fbits(kf) & 0x7F800000u) - (10u << 23));
    uint32_t k1[4], k0[4];
    UNROLL for (int j = 0; j < 4; j++) {
      const float x1 = fmaf(u1, ((float)j - 1.5f) * 0.25f, inv), x0 = fmaf(u0, ((float)(j ^ 1) - 1.5f) * 0.25f, kf); k1[j] = asU(__floats2half2_rn(x1, x1)); k0[j] = asU(__floats2half2_rn(x0, x0));
    }
    UNROLL for (int k = 0; k < 16; k++)
      UNROLL for (int b = 0; b < 2; b++) {                                        // bytes (0, 2), then (1, 3): biased byte in the mantissa of 1024 + (q + 128); minus 1152 and the whole part of the mean
        uint32_t u; const uint32_t z = b ? v[k] >> 8 : v[k];
        asm("lop3.b32 %0, %1, %2, %3, 0x9C;" : "=r"(u) : "r"(z), "r"(0x64806480u), "r"(0xFF00FF00u));
        o[2 * k + b] = hfma(hfma(hadd(u, off), k1[k / 4], k0[k / 4]), K.g2[2 * k + b], K.b2[2 * k + b] ^ zero);
      }
  } else {
    float f[C];
    if (FMT == SPH_CHW16) {                                                       // [N][4][H][W][16]
      const char* p = (const char*)in + ((size_t)(view * 4) * H * W + (size_t)y * W + x) * 32; const size_t sl = (size_t)H * W * 32;
      UNROLL for (int k = 0; k < 4; k++) {
        const uint4 r0 = *(const uint4*)(p + k * sl), r1 = *(const uint4*)(p + k * sl + 16); const uint32_t v[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        UNROLL for (int b = 0; b < 8; b++) { f[k * 16 + b * 2] = __low2float(asH2(v[b])); f[k * 16 + b * 2 + 1] = __high2float(asH2(v[b])); }
      }
    } else {                                                                      // linear [N][64][H][W]
      const size_t pl = (size_t)H * W, off = (size_t)view * C * pl + (size_t)y * W + x;
      UNROLL for (int c = 0; c < C; c++) f[c] = TYPE == SPH_FLOAT ? ((const float*)in)[off + c * pl] : __half2float(((const __half*)in)[off + c * pl]);
    }
    float s = 0.f;
    UNROLL for (int c = 0; c < C; c++) s += f[c];
    const float mean = s * (1.f / C); s = 0.f;
    UNROLL for (int c = 0; c < C; c++) { const float d = f[c] - mean; s += d * d; }
    const float inv = rsqrtf(s * (1.f / C) + P.eps), k0 = -mean * inv;
    UNROLL for (int c = 0; c < C; c += 2)
      o[c / 2] = asU(__floats2half2_rn(fmaf(fmaf(f[c], inv, k0), P.gamma[c], P.beta[c]), fmaf(fmaf(f[c + 1], inv, k0), P.gamma[c + 1], P.beta[c + 1])));
  }
}

// Features in shared memory (128 bytes per position). Shared memory has 32 banks of 4 bytes and serves a 128-bit access in groups of eight consecutive threads:
// their addresses must differ mod 128 bytes, otherwise they wait for each other. So the 16-byte words of a position are permuted with an XOR of its number (three bits).
// Left positions x, x + 8 (x = 16 I + g) interleaved word by word: one 128-bit load gives the four A operands of a tensor-core instruction in order (row g, row g + 8,
// row g, row g + 8): 256 bytes per pair, 16 quads. Quad 4 q + m (thread q, instruction m) lies at m / 2 * 128 + ((2 q + m % 2) ^ g) * 16: conflict-free for the
// stores (32 positions) and for the loads (eight threads = two rows g x four q). Right positions one after the other (pairs of words = B operands).
__device__ __forceinline__ void store_left(char* sm, int x, const uint32_t (&o)[C / 2]) {
  const int g = x & 7, base = ((x >> 4) * 8 + g) * 256 + g * 16 + ((x >> 3) & 1) * 4;
  UNROLL for (int j = 0; j < 8; j++) {                                            // quads k and k + 2
    uint32_t* d = (uint32_t*)(sm + (base ^ (j * 16))); const int k = (j >> 1) * 4 + (j & 1); d[0] = o[2 * k]; d[2] = o[2 * k + 1]; d[32] = o[2 * k + 4]; d[34] = o[2 * k + 5];
  }
}
__device__ __forceinline__ void store_right(char* sm, int pos, const uint32_t (&o)[C / 2]) {
  const int base = pos * 128 + (pos & 7) * 16;
  UNROLL for (int k = 0; k < 8; k++) *(uint4*)(sm + (base ^ (k * 16))) = make_uint4(o[4 * k], o[4 * k + 1], o[4 * k + 2], o[4 * k + 3]);
}
// addresses for thread (g, q): the four quads of tile row 0 (tile row I: + I * 2048 bytes), the two B words of position g (tile column J: + J * 2048, position g + 8: + 1024)
__device__ __forceinline__ void left_quads(int g, int q, int (&p)[4]) { p[0] = g * 256 + ((q * 2) ^ g) * 16; p[1] = p[0] ^ 16; p[2] = p[0] + 128; p[3] = p[1] + 128; }
__device__ __forceinline__ void right_words(int g, int q, int (&p)[2]) { p[0] = g * 128 + ((q * 2) ^ g) * 16; p[1] = p[0] ^ 16; }
// scores of a 16 x 16 tile: s[r * 4 + c] = row g + 8 r, column {2q, 2q + 1, 2q + 8, 2q + 9}[c]; a = A operands [4], b0 / b1 = 2 x 128 bit of the columns' positions g, g + 8
__device__ __forceinline__ void tile_scores(const uint4 (&a)[4], const uint4 (&b0)[2], const uint4 (&b1)[2], float (&s)[8]) {
  float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
  UNROLL for (int m = 0; m < 4; m++) {
    const uint4 &p = b0[m >> 1], &r = b1[m >> 1];
    mma16816(c0, a[m].x, a[m].y, a[m].z, a[m].w, m & 1 ? p.z : p.x, m & 1 ? p.w : p.y); mma16816(c1, a[m].x, a[m].y, a[m].z, a[m].w, m & 1 ? r.z : r.x, m & 1 ? r.w : r.y);
  }
  s[0] = c0[0]; s[1] = c0[1]; s[2] = c1[0]; s[3] = c1[1]; s[4] = c0[2]; s[5] = c0[3]; s[6] = c1[2]; s[7] = c1[3];
}
// d -> element (row g, column 2q) of the tile, L = floats per row
__device__ __forceinline__ void store_tile(float* d, int L, const float (&s)[8]) {
  *(float2*)d = make_float2(s[0], s[1]); *(float2*)(d + 8) = make_float2(s[2], s[3]); d += 8 * L; *(float2*)d = make_float2(s[4], s[5]); *(float2*)(d + 8) = make_float2(s[6], s[7]);
}

// The 2 x 9 cost samples of CostVolumeRW / bilinear_sampler at the column pm (a float; the match of row i): row -> column 0 of the row's scores;
// entries right of column W - 1 are stored as zeros, columns < 0 count as zero (whatever is stored there).
// NEG = how many of the 11 column pairs can lie left of column 0. Results: fine[e]; coarse[e] = TWICE the sample.
template <int W, int NEG> __device__ __forceinline__ void cost_samples(const float* row, float pm, float (&fine)[9], float (&coarse)[9]) {
  constexpr float r1 = (float)W / (W - 1), r2 = (float)(W / 2) / (W / 2 - 1), d1 = 1.f / (W - 1), d2 = 1.f / (W / 2 - 1);
  const float x1 = (pm - 4.f) * r1 - 0.5f, x2 = (pm * 0.5f - 4.f) * r2 - 0.5f, f1 = floorf(x1), f2 = floorf(x2), t1 = x1 - f1, t2 = x2 - f2;
  const int j2 = (int)f2, o = (int)f1 - 2 * j2;                                   // the fine samples start o = 3 .. 6 columns into the window of 22 columns
  const float2* z = (const float2*)(row + 2 * j2); float s[22], c[11];
  UNROLL for (int e = 0; e < 11; e++) {
    const float2 v = z[e]; s[2 * e] = v.x; s[2 * e + 1] = v.y;
    if (e < NEG) { const bool ok = f2 > -(float)e - 0.5f; s[2 * e] = ok ? s[2 * e] : 0.f; s[2 * e + 1] = ok ? s[2 * e + 1] : 0.f; }
    c[e] = s[2 * e] + s[2 * e + 1];
  }
  const bool b0 = (o - 3) & 1, b1 = (o - 3) & 2; float u[12], v[11];
  UNROLL for (int e = 0; e < 12; e++) u[e] = b1 ? s[5 + e] : s[3 + e];
  UNROLL for (int e = 0; e < 11; e++) v[e] = b0 ? u[e + 1] : u[e];
  float dv[10], dc[10];
  UNROLL for (int e = 0; e < 10; e++) { dv[e] = v[e + 1] - v[e]; dc[e] = c[e + 1] - c[e]; }
  UNROLL for (int e = 0; e < 9; e++) {                                            // position t + e * d past column e: below 1 or (barely) above
    fine[e] = fmaf(sat(t1 + e * d1), dv[e], v[e]); coarse[e] = fmaf(sat(t2 + e * d2), dc[e], c[e]);
    if (e) { fine[e] = fmaf(sat(t1 + (e * d1 - 1.f)), dv[e + 1], fine[e]); coarse[e] = fmaf(sat(t2 + (e * d2 - 1.f)), dc[e + 1], coarse[e]); }
  }
}

// n = 0 .. 8 tiles as at most three pieces of straight-line code: f(first slot, number of tiles, offset of the first tile). The loads of a piece can wait together
// instead of one after the other. Slot 0 = the diagonal tile (every warp has one), 1 - 4, 5 - 6, 7 (8 - 15) = the others
template <int V> struct Int { static constexpr int v = V; };
template <int NT, class Fn> __device__ __forceinline__ void pieces(int n, Fn&& f) {
  if (NT > 8 && (n & 8)) f(Int<8>{}, Int<8>{}, 0);
  if (NT > 4 && (n & 4)) f(Int<1>{}, Int<4>{}, 0);
  if (NT > 2 && (n & 2)) f(Int<5>{}, Int<2>{}, n & 4);
  if (n & 1) f(Int<7>{}, Int<1>{}, n & 6);
}
template <int NT> struct Slots { static constexpr int v = NT > 8 ? 16 : 8; };

// INT8 by addition: w = value + 49152.5 has the rounded value in bits 8 .. 15 (two's complement)
constexpr float QM = 49152.5f;
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ uint32_t pack4(float w0, float w1, float w2, float w3) { return prmt(prmt(fbits(w0), fbits(w1), 0x5151u), prmt(fbits(w2), fbits(w3), 0x5151u), 0x5410u); }
constexpr float Q0 = QM;                                                          // the value zero

}  // namespace
