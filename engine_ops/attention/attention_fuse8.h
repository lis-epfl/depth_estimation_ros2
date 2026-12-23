// Gated fusion with 64 channels, int8 form ("sq"): out = W4 relu(W3 c + b3) + b4 + g x + (1 - g) y,  g = clamp(sigmoid(W2 relu(W1 c + b1) + b2), .01, .99),
// c = (x | y), x = z0 [N,64,H,W] int8 C/32 (value = q s0), y = the coarse tensor t (fp16 internal, stored times U) x (2, R) bilinear.   U = so / 255 (int8 output, so = 1 / scale) or 1.
// Persistent warps, weights resident in shared memory, first matrices in int8:
//  * no register moves and no shuffles for the int8 operands: the 8 bytes a thread loads / makes are its operand words, the weight columns follow (the columns' order is free);
//  * one saturating fma per hidden value = integer -> float, bias and ReLU at once: h' = sat(d 2^-22 + b / sw 2^-22), d = the int32 sum (|d| < 2^21), sw = the output's weight scale;
//  * hidden pairs are pipelined (products of pair i + 1 are issued before pair i is converted and used), so arithmetic and products overlap inside a warp;
//  * the range of y comes from the kernel that wrote t (rng, exact maximum, no clipping); weights are quantised at the start of the kernel from the SAME weight stream the fp16 kernels use.
#pragma once
#include "attention_util.h"
namespace sf {
#ifndef QM
#define QM 2                        // cells / 16 per warp
#endif
#ifndef QW
#define QW 8                        // warps per SM
#endif
constexpr float QK = 1.f / 4194304.f;                                     // 2^-22
constexpr int QMAGIC = 0x4b400000;                                       // 1.5 * 2^23 as fp32 bits: integer start value of the sums
DFI void ldm4(u32& r0, u32& r1, u32& r2, u32& r3, u32 a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a)); }
DFI void mmaq(int (&d)[4], const u32 (&a)[4], u32 b0, u32 b1, const int (&c)[4]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
DFI void mmac(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1, const float (&c)[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
DFI float asat(float a, float b) { float r; asm("add.ftz.sat.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DFI float4 lds4f(u32 a) { float4 r; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(a)); return r; }
DFI float ldsf(u32 a) { float r; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(r) : "r"(a)); return r; }
DFI void stsf(u32 a, float x) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(x)); }
DFI void sts16(u32 a, u32 x) { asm volatile("st.shared.u16 [%0], %1;" :: "r"(a), "h"(static_cast<unsigned short>(x))); }

// ---- shared memory: biases [b1 | b3 | b2 | b4] in the stream's format (64 bytes per 16 values), then groups of 512 bytes
constexpr int Q_B1 = 0, Q_B3 = 256, Q_B2 = 768, Q_B4 = 1024, Q_W = 1536;             // first matrices [hidden pair 0..3 gate, 4..11 fusion][32 inputs]
constexpr int Q_V = Q_W + 48 * 512, Q_END = Q_V + 48 * 512;                          // second matrices [hidden pair][output pair]
// group of the stream (attention_device.h, mlp with chunks of HB = 2 blocks) of hidden pair p: first matrix (input step kb) at +kb, second matrix (output pair np) at +8 + np
DFI int q_grp(int p) { return p < 4 ? 1 + p * 12 : 51 + (p - 4) * 12; }
DFI float q_bias(const float* sec, int n) { return sec[(n & ~15) + ((n >> 1) & 3) * 4 + ((n >> 3) & 1) * 2 + (n & 1)]; }
DFI u32 i8c(float x) { return asu(fminf(fmaxf(x, -127.f), 127.f) + 12582912.f) & 0xffu; }

// weights -> shared memory: scales of the 192 hidden values, first matrices in int8, second matrices with the hidden scale (and the output's unit) folded in
DFI void q_setup(u32 b, const uint4* wt, float sx0, float sy, float U, bool i8out) {
  const int i = threadIdx.x, t = i & 31, w = i >> 5, r = t >> 2, j = t & 3; const float* fw = reinterpret_cast<const float*>(wt); const u32 pm = b + Q_V, sc = b + Q_W, NW = blockDim.x >> 5;   // scratch: partial maxima, scales
  for (int g = w; g < 96; g += NW) {
    const int kb = g & 7; const uint4 v = ldw(wt + (q_grp(g >> 3) + kb) * 32 + t); const u32 u[4] = {v.x, v.y, v.z, v.w}; const float f = kb < 4 ? sx0 : sy;
    UNROLL for (int e = 0; e < 2; ++e) { float a0, a1, a2, a3; upk(u[2 * e], a0, a1); upk(u[2 * e + 1], a2, a3); const float m = quad_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)))) * f; if (j == 0) stsf(pm + (g * 16 + 8 * e + r) * 4, m); }
  }
  __syncthreads();
  for (int n = i; n < 192; n += blockDim.x) {                               // hidden values: n = 0..63 gate, 64..191 fusion
    const int p = n >> 4; float m = 0.f; for (int kb = 0; kb < 8; ++kb) m = fmaxf(m, ldsf(pm + ((p * 8 + kb) * 16 + (n & 15)) * 4));
    const float bv = n < 64 ? q_bias(fw + 64, n) : q_bias(fw + 49 * 128 + 64, n - 64); const float s = fmaxf(fmaxf(m * (1.f / 127.f), fabsf(bv) * (1.f / 1048576.f)), 1e-20f);
    stsf(sc + n * 4, 1.f / s); stsf(sc + 1024 + n * 4, s * 4194304.f);
    stsf(b + (n < 64 ? Q_B1 : Q_B3 - 256) + ((n & ~15) + ((n >> 1) & 3) * 4 + ((n >> 3) & 1) * 2 + (n & 1)) * 4, bv / s * QK - 3.f);
  }
  if (i < 64) { stsf(b + Q_B2 + i * 4, fw[i] * 0.5f); stsf(b + Q_B4 + i * 4, fw[49 * 128 + i] * U + (i8out ? 128.f / 255.f : 0.f)); }
  __syncthreads();
  float is[12][2]; float s2[12][4];                                          // this thread's scales (read before the area is overwritten)
  UNROLL for (int p = 0; p < 12; ++p) { is[p][0] = ldsf(sc + (p * 16 + r) * 4); is[p][1] = ldsf(sc + (p * 16 + 8 + r) * 4); UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int a = 0; a < 2; ++a) s2[p][2 * h + a] = ldsf(sc + 1024 + (p * 16 + 8 * h + 2 * j + a) * 4); }
  __syncthreads();
  for (int p = 0; p < 12; ++p) {
    for (int kb = 0; kb < 8; ++kb) if ((p * 8 + kb) % NW == static_cast<u32>(w)) {
      const uint4 v = ldw(wt + (q_grp(p) + kb) * 32 + t); const u32 u[4] = {v.x, v.y, v.z, v.w}; const float f = kb < 4 ? sx0 : sy;
      UNROLL for (int e = 0; e < 2; ++e) UNROLL for (int h = 0; h < 2; ++h) { float x, y; upk(u[2 * e + h], x, y); const int c = 2 * (kb & 1) + h; const float k = f * is[p][e]; sts16(b + Q_W + (p * 4 + (kb >> 1)) * 512 + (2 * e + (c >> 1)) * 128 + r * 16 + 4 * j + 2 * (c & 1), i8c(x * k) | (i8c(y * k) << 8)); }
    }
    for (int np = 0; np < 4; ++np) if ((p * 4 + np) % NW == static_cast<u32>(w)) {
      const uint4 v = ldw(wt + (q_grp(p) + 8 + np) * 32 + t); const u32 u[4] = {v.x, v.y, v.z, v.w}; const float f = p < 4 ? 0.5f : U;
      UNROLL for (int e = 0; e < 2; ++e) UNROLL for (int h = 0; h < 2; ++h) { float x, y; upk(u[2 * e + h], x, y); x *= f * s2[p][2 * h]; y *= f * s2[p][2 * h + 1]; sts1(b + Q_V + (p * 4 + np) * 512 + (2 * e + h) * 128 + r * 16 + 4 * j, pk(fminf(fmaxf(x, -65000.f), 65000.f), fminf(fmaxf(y, -65000.f), 65000.f))); }
    }
  }
  __syncthreads();
}
// the same result (bit by bit) for 8 warps, with ONE memory latency: a thread loads all its groups of the stream at once and keeps them: warp w = input step w of the 12 first matrices
// and output pair w & 3 of 6 second matrices (hidden pairs w / 4, + 2, ..)
struct QLd { u32 a[12][4], c[6][4]; };
DFI void q_load(const uint4* wt, QLd& l) {
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5; const uint4 *g = wt + w * 32 + t, *h = wt + (8 + (w & 3) + 12 * (w >> 2)) * 32 + t;
  UNROLL for (int p = 0; p < 12; ++p) { const uint4 v = ldw(g + (p < 4 ? 1 + p * 12 : 51 + (p - 4) * 12) * 32); l.a[p][0] = v.x; l.a[p][1] = v.y; l.a[p][2] = v.z; l.a[p][3] = v.w; }
  UNROLL for (int i = 0; i < 6; ++i) { const uint4 v = ldw(h + (i < 2 ? 1 + i * 24 : 51 + (i - 2) * 24) * 32); l.c[i][0] = v.x; l.c[i][1] = v.y; l.c[i][2] = v.z; l.c[i][3] = v.w; }
}
DFI u32 i8r(float x, float k) { return asu(__fadd_rn(__fmul_rn(x, k), 12582912.f)); }                       // low byte = the rounded value (|x k| <= 127 by the choice of the scale; two roundings as in i8c)
template <bool i8out>
DFI void q_setup2(u32 b, const uint4* wt, const QLd& l, float sx0, float sy, float U) {
  const int i = threadIdx.x, t = i & 31, w = i >> 5, r = t >> 2, j = t & 3; const float* fw = reinterpret_cast<const float*>(wt); const u32 pm = b + Q_V, sc = b + Q_W; const float f = w < 4 ? sx0 : sy;
  UNROLL for (int p = 0; p < 12; ++p) UNROLL for (int e = 0; e < 2; ++e) {
    float a0, a1, a2, a3; upk(l.a[p][2 * e], a0, a1); upk(l.a[p][2 * e + 1], a2, a3); const float m = quad_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)))) * f; if (j == 0) stsf(pm + (w * 192 + p * 16 + 8 * e + r) * 4, m);
  }
  float bv = 0.f, o2 = 0.f, o4 = 0.f; if (i < 192) bv = i < 64 ? q_bias(fw + 64, i) : q_bias(fw + 49 * 128 + 64, i - 64); if (i < 64) { o2 = fw[i]; o4 = fw[49 * 128 + i]; }
  __syncthreads();
  if (i < 192) {
    float m = 0.f; UNROLL for (int k = 0; k < 8; ++k) m = fmaxf(m, ldsf(pm + (k * 192 + i) * 4)); const float s = fmaxf(fmaxf(m * (1.f / 127.f), fabsf(bv) * (1.f / 1048576.f)), 1e-20f);
    stsf(sc + i * 4, 1.f / s); stsf(sc + 1024 + i * 4, s * 4194304.f);
    stsf(b + (i < 64 ? Q_B1 : Q_B3 - 256) + ((i & ~15) + ((i >> 1) & 3) * 4 + ((i >> 3) & 1) * 2 + (i & 1)) * 4, bv / s * QK - 3.f);
  }
  if (i < 64) { stsf(b + Q_B2 + i * 4, o2 * 0.5f); stsf(b + Q_B4 + i * 4, o4 * U + (i8out ? 128.f / 255.f : 0.f)); }
  __syncthreads();
  const int p0 = w >> 2; float is[12][2], s2[6][4];                          // this thread's scales (read before the area is overwritten)
  UNROLL for (int p = 0; p < 12; ++p) UNROLL for (int e = 0; e < 2; ++e) is[p][e] = ldsf(sc + (p * 16 + 8 * e + r) * 4) * f;
  UNROLL for (int k = 0; k < 6; ++k) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int a = 0; a < 2; ++a) s2[k][2 * h + a] = ldsf(sc + 1024 + ((p0 + 2 * k) * 16 + 8 * h + 2 * j + a) * 4) * (k < 2 ? 0.5f : U);
  __syncthreads();
  const u32 d1 = b + Q_W + (w >> 1) * 512 + (w & 1) * 128 + r * 16 + 4 * j, d2 = b + Q_V + (p0 * 4 + (w & 3)) * 512 + r * 16 + 4 * j;
  UNROLL for (int p = 0; p < 12; ++p) UNROLL for (int e = 0; e < 2; ++e) {
    float x0, y0, x1, y1; upk(l.a[p][2 * e], x0, y0); upk(l.a[p][2 * e + 1], x1, y1); const float k = is[p][e];
    sts1(d1 + p * 2048 + e * 256, prmt<0x5410>(prmt<0x0040>(i8r(x0, k), i8r(y0, k)), prmt<0x0040>(i8r(x1, k), i8r(y1, k))));
  }
  UNROLL for (int k = 0; k < 6; ++k) UNROLL for (int e = 0; e < 2; ++e) UNROLL for (int h = 0; h < 2; ++h) {
    float x, y; upk(l.c[k][2 * e + h], x, y); x *= s2[k][2 * h]; y *= s2[k][2 * h + 1]; sts1(d2 + k * 4096 + (2 * e + h) * 128, pk(fminf(fmaxf(x, -65000.f), 65000.f), fminf(fmaxf(y, -65000.f), 65000.f)));
  }
  __syncthreads();
}
// everything before the loop (range of y, weights) as a function of its own: the loop's code then does not depend on it
#ifndef QNI
#define QNI 0
#endif
template <bool i8out>
__device__ __noinline__ float q_begin(u32 b, const uint4* wt, const float* rng, int nr, float s0, float U) {
  QLd ld; q_load(wt, ld); float mx = 0.f; for (int k = threadIdx.x & 31; k < nr; k += 32) mx = fmaxf(mx, rng[k]);
  UNROLL for (int d = 1; d < 32; d *= 2) mx = fmaxf(mx, sx(mx, d));
  const float sy = fmaxf(mx, 1e-6f) * (1.f / 127.f); q_setup2<i8out>(b, wt, ld, s0, sy / U, U); return sy;
}
#ifndef QS
#define QS 2                        // form of the setup (1: groups one by one, any number of warps)
#endif
// first matrices (int8) of hidden pair p, input steps K0 .. K1 - 1 (64 bytes of the 128 per 2 steps): d = sums, started from the magic number at step 0
template <int M, int K0, int K1>
DFI void q_first(const u32 (&aq)[M][4][4], u32 b, int p, int (&d)[M][2][4], const int (&mg)[4]) {
  UNROLL for (int k = K0; k < K1; ++k) {
    u32 b0, b1, b2, b3; ldm4(b0, b1, b2, b3, b + Q_W + (p * 4 + k) * 512);
    UNROLL for (int m = 0; m < M; ++m) { if (k == 0) { mmaq(d[m][0], aq[m][k], b0, b1, mg); mmaq(d[m][1], aq[m][k], b2, b3, mg); } else { mmaq(d[m][0], aq[m][k], b0, b1, d[m][0]); mmaq(d[m][1], aq[m][k], b2, b3, d[m][1]); } }
  }
}
// bias + ReLU of hidden pair p (bias row q of the section bb), z += V h;  Z0: z starts from the constants at b2 (gate)
template <int M, bool Z0>
DFI void q_second(const int (&d)[M][2][4], u32 b, u32 bb, int p, int q, float (&z)[M][8][4], u32 b2_) {
  const float4 v = lds4f(bb + q * 64); u32 a[M][4];
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hf = 0; hf < 2; ++hf) {
    a[m][hf] = pk(fsat(asf(d[m][0][2 * hf]), QK, v.x), fsat(asf(d[m][0][2 * hf + 1]), QK, v.y)); a[m][2 + hf] = pk(fsat(asf(d[m][1][2 * hf]), QK, v.z), fsat(asf(d[m][1][2 * hf + 1]), QK, v.w));
  }
  UNROLL for (int n = 0; n < 4; ++n) {
    u32 b0, b1, b2, b3; ldm4(b0, b1, b2, b3, b + Q_V + (p * 4 + n) * 512);
    if (Z0) {
      const float4 c = lds4f(b2_ + n * 64); const float c0[4] = {c.x, c.y, c.x, c.y}, c1[4] = {c.z, c.w, c.z, c.w};
      UNROLL for (int m = 0; m < M; ++m) { mmac(z[m][2 * n], a[m], b0, b1, c0); mmac(z[m][2 * n + 1], a[m], b2, b3, c1); }
    } else UNROLL for (int m = 0; m < M; ++m) { mma(z[m][2 * n], a[m], b0, b1); mma(z[m][2 * n + 1], a[m], b2, b3); }
  }
}
DFI u32 q4u(float a, float b, float c, float d) {                          // values already in units of 1 / 255 with the offset 128: saturate, round, two's complement
  auto r = [](float x) { return asu(fmaf(x, 255.f, 8388736.f)); };
  return prmt<0x5410>(prmt<0x0040>(r(a), r(b)), prmt<0x0040>(r(c), r(d)));
}
// the cache lines a warp's NEXT pass reads (fine and coarse input): from memory into the second-level cache while this pass computes (board: 612 -> 238 clocks per dependent load).  QPF = 0: off, 1: one address per 128 bytes, 2: one per 32 bytes
#ifndef QPF
#define QPF 1
#endif
template <int M, int R, int H, int W>
DFI void q_ahead(const void* z0, const void* tl, int u, int total) {
  constexpr int HW = H * W, WR = W / (16 * M), WL = W / R, HL = H / 2, LC = 16 * M / R;      // LC: coarse cells of a pass (16 bytes each and plane)
  if (u >= total) return;
  const int t = threadIdx.x & 31, img = static_cast<u32>(u) / (H * WR), q = static_cast<u32>(u) % (H * WR), row = q / WR, x = (q % WR) * 16 * M, y0 = max((row - 1) >> 1, 0);
  const char* a = static_cast<const char*>(z0) + (static_cast<size_t>(img * 2) * HW + row * W + x) * 32; const char* c = static_cast<const char*>(tl) + (static_cast<size_t>(img * 8) * (HL * WL) + y0 * WL + x / R) * 16;
  const int dy = (row > 0 && row < H - 1) ? WL * 16 : 0;                                    // the second coarse row
  if (QPF == 1) { prefetch(a + ((t >> 3) & 1) * (HW * 32) + (t & 7) * 128 + (t >> 4) * 64); prefetch(c + (t & 7) * (HL * WL * 16) + ((t >> 3) & 1) * dy + (t >> 4) * (LC * 8)); }
  else {
    UNROLL for (int G = 0; G < 2; ++G) prefetch(a + G * (HW * 32) + t * 32);
    UNROLL for (int i = 0; i < LC / 2; i += 2) prefetch(c + (t & 7) * (HL * WL * 16) + ((t >> 3) & 1) * dy + (i + (t >> 4)) * 32);
  }
}
#ifndef QREG
#define QREG __launch_bounds__(32 * QW, 1)
#endif
template <int FO, int R, int H, int W>
__global__ QREG void q_fuse(const void* z0, const void* tl, const float* rng, void* out, float s0, float so, const uint4* wt, int N, int nr) {
  constexpr int M = QM, CB = 8, HW = H * W, WR = W / (16 * M), WL = W / R, HL = H / 2;
  extern __shared__ __align__(16) u32 sh[]; const u32 b = sha(sh); const int t = threadIdx.x & 31, w = threadIdx.x >> 5, r = t >> 2, j = t & 3; const float U = FO == I8 ? so * (1.f / 255.f) : 1.f;
  const int total = N * H * WR, step = gridDim.x * (blockDim.x >> 5); if (QPF) q_ahead<M, R, H, W>(z0, tl, blockIdx.x * (blockDim.x >> 5) + w, total);      // inputs of the first pass: during the set-up
#if QNI
  const float sy = q_begin<FO == I8>(b, wt, rng, nr, s0, U), kx = s0 * U, ox = -32896.f * kx, iq = 1.f / sy; const u32 kq = pk(iq, iq), k1536 = 0x66006600u;
#else
  QLd ld; if (QS == 2 && QW == 8) q_load(wt, ld);
  float mx = 0.f; for (int k = t; k < nr; k += 32) mx = fmaxf(mx, rng[k]);
  UNROLL for (int d = 1; d < 32; d *= 2) mx = fmaxf(mx, sx(mx, d));
  const float sy = fmaxf(mx, 1e-6f) * (1.f / 127.f), kx = s0 * U, ox = -32896.f * kx, iq = 1.f / sy; const u32 kq = pk(iq, iq), k1536 = 0x66006600u;
  if (QS == 2 && QW == 8) q_setup2<FO == I8>(b, wt, ld, s0, sy / U, U); else q_setup(b, wt, s0, sy / U, U, FO == I8);
#endif
  const u32 bt = b + 16 * t, bj = b + 16 * j; int mg[4]; UNROLL for (int i = 0; i < 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(mg[i]) : "n"(QMAGIC));
  const u32 zero = static_cast<u32>(N) >> 24;                              // 0, unknown to the compiler: makes the operand quads real values (otherwise it copies them before every product)
  for (int u = blockIdx.x * (blockDim.x >> 5) + w; u < total; u += step) {
    // rows r and r + 8 of a product are the two neighbouring cells that share their coarse cells: x = 2 k + hf - (R == 2), k = 8 m + r + ..  (around the row's end for the first one)
    const u32 img = static_cast<u32>(u) / (H * WR), q = static_cast<u32>(u) % (H * WR); const int row = q / WR, k0 = (q % WR) * 8 * M + r;
    u32 aq[M][4][4], y[M][CB][2]; float z[M][CB][4]; int d[2][M][2][4]; int cell[M][2];
    UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hf = 0; hf < 2; ++hf) cell[m][hf] = row * W + ((2 * (k0 + 8 * m) + hf - (R == 2 ? 1 : 0)) & (W - 1));
    const uint2* p = reinterpret_cast<const uint2*>(z0) + (static_cast<size_t>(img) * 2 * HW) * 4 + j;
    UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int G = 0; G < 2; ++G) { const uint2 v = ldw2(p + (G * HW + cell[m][hf]) * 4); aq[m][G][hf] = v.x ^ zero; aq[m][G][2 + hf] = v.y ^ zero; }
    const int y0 = max((row - 1) >> 1, 0), y1 = min((row + 1) >> 1, HL - 1); const u32 wy = (row & 1) ? 0x3a003a00u : 0x34003400u, wy1 = (row & 1) ? 0x34003400u : 0x3a003a00u;      // weights of the rows y0, y1: .75 / .25
    const uint4* c = static_cast<const uint4*>(tl) + (static_cast<size_t>(img) * CB + j) * (HL * WL); uint4 tv[M][2][4];
    UNROLL for (int m = 0; m < M; ++m) {
      const int k = k0 + 8 * m, xf = ((k + 1) >> 1) - 1, xa = R == 2 ? (k - 1) & (WL - 1) : max(xf, 0), xb = R == 2 ? k : min(xf + 1, WL - 1);
      UNROLL for (int G = 0; G < 2; ++G) { const uint4* g = c + 4 * G * (HL * WL); tv[m][G][0] = ldw(g + y0 * WL + xa); tv[m][G][1] = ldw(g + y0 * WL + xb); tv[m][G][2] = ldw(g + y1 * WL + xa); tv[m][G][3] = ldw(g + y1 * WL + xb); }
    }
    if (QPF) q_ahead<M, R, H, W>(z0, tl, u + step, total);
    q_first<M, 0, 2>(aq, bt, 0, d[0], mg);
    q_first<M, 0, 2>(aq, bt, 1, d[1], mg);
    UNROLL for (int m = 0; m < M; ++m) {
      const int k = k0 + 8 * m; u32 f0, f1;                                // the two cells = l + f0 (h - l) and, R = 2: h - f1 (h - l), R = 4: l + f1 (h - l)
      if (R == 2) f0 = f1 = k == 0 ? 0u : 0x34003400u;                     // .25; the first pair = the row's last cell and its first one: no neighbour, factor 0
      else { f0 = (k & 1) ? 0x30003000u : 0x39003900u; f1 = (k & 1) ? 0x36003600u : 0x3b003b00u; }       // 1/8, 3/8 | 5/8, 7/8
      const u32 f1n = f1 ^ 0x80008000u;
      UNROLL for (int G = 0; G < 2; ++G) {
        const uint4 &a = tv[m][G][0], &e = tv[m][G][1], &g = tv[m][G][2], &f = tv[m][G][3];
#define Q_UP(i, n) { const u32 l = hfma(g.i, wy1, hmul(a.i, wy)), h = hfma(f.i, wy1, hmul(e.i, wy)), dl = hsub(h, l); y[m][4 * G + n][0] = hfma(dl, f0, l); y[m][4 * G + n][1] = R == 2 ? hfma(dl, f1n, h) : hfma(dl, f1, l); }
        Q_UP(x, 0) Q_UP(y, 1) Q_UP(z, 2) Q_UP(w, 3)
#undef Q_UP
        UNROLL for (int hf = 0; hf < 2; ++hf) UNROLL for (int e2 = 0; e2 < 2; ++e2) aq[m][2 + G][2 * e2 + hf] = prmt<0x6420>(hfma(y[m][4 * G + 2 * e2][hf], kq, k1536), hfma(y[m][4 * G + 2 * e2 + 1][hf], kq, k1536));
      }
    }
    q_first<M, 2, 4>(aq, bt, 0, d[0], mg);
    q_first<M, 2, 4>(aq, bt, 1, d[1], mg);
    q_second<M, true>(d[0], bt, bj + Q_B1, 0, 0, z, bj + Q_B2);
    UNROLL for (int i = 1; i < 4; ++i) { q_first<M, 0, 4>(aq, bt, i + 1, d[(i + 1) & 1], mg); q_second<M, false>(d[i & 1], bt, bj + Q_B1, i, i, z, 0u); }
    q_first<M, 0, 4>(aq, bt, 5, d[1], mg);                                // the fusion's first products run while the gate is computed
    UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < CB; ++n) UNROLL for (int hf = 0; hf < 2; ++hf) {
      const u32 v = aq[m][n >> 2][2 * ((n >> 1) & 1) + hf] ^ 0x80808080u, k = 0x47000000u; float ya, yb; upk(y[m][n][hf], ya, yb);
      const float xa = fmaf(asf((n & 1) ? prmt<0x7424>(v, k) : prmt<0x7404>(v, k)), kx, ox), xb = fmaf(asf((n & 1) ? prmt<0x7434>(v, k) : prmt<0x7414>(v, k)), kx, ox);
      const float ga = fmaf(fsat(tanh_(z[m][n][2 * hf]), 0.5f / 0.98f, 0.5f), 0.98f, 0.01f), gb = fmaf(fsat(tanh_(z[m][n][2 * hf + 1]), 0.5f / 0.98f, 0.5f), 0.98f, 0.01f);
      z[m][n][2 * hf] = fmaf(ga, xa - ya, ya); z[m][n][2 * hf + 1] = fmaf(gb, xb - yb, yb);
    }
    UNROLL for (int i = 4; i < 12; ++i) { q_second<M, false>(d[i & 1], bt, bj + Q_B3, i, i - 4, z, 0u); if (i + 2 < 12) q_first<M, 0, 4>(aq, bt, i + 2, d[i & 1], mg); }
    UNROLL for (int G = 0; G < 2; ++G) {
      const float4 v0 = lds4f(bj + Q_B4 + (2 * G) * 64), v1 = lds4f(bj + Q_B4 + (2 * G + 1) * 64); const float o[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hf = 0; hf < 2; ++hf) {
        float f[8]; UNROLL for (int e = 0; e < 8; ++e) { const float a = z[m][4 * G + (e >> 1)][2 * hf + (e & 1)]; f[e] = FO == I8 ? asat(a, o[e]) : a + o[e]; }
        if constexpr (FO == I8) reinterpret_cast<uint2*>(out)[((static_cast<size_t>(img) * 2 + G) * HW + cell[m][hf]) * 4 + j] = make_uint2(q4u(f[0], f[1], f[2], f[3]), q4u(f[4], f[5], f[6], f[7]));
        else static_cast<uint4*>(out)[(static_cast<size_t>(img) * HW + cell[m][hf]) * CB + 4 * G + j] = make_uint4(pk(f[0], f[1]), pk(f[2], f[3]), pk(f[4], f[5]), pk(f[6], f[7]));
      }
    }
  }
}
// 1 x 1 convolution of the coarse level: t = (W x + b) U and the range of every warp -> rng[4 block + warp]
template <int FI, int M, int CI, int CO>
__global__ __launch_bounds__(128) void q_lin(const void* in, void* out, float* rng, float si, float U, const uint4* wt, int H, int W) {
  const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), HW = H * W, img = u / (HW / (16 * M)), pos = (u % (HW / (16 * M))) * 16 * M;
  u32 a[M][CI / 2][4]; load_mean<FI, M, CI, 1, 1>(in, img, H, W, 0, pos, t, si, a); WS s{wt + t, t}; float o[M][CO][4]; linear<M, CI / 2, CO>(a, s, o);
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < CO; ++n) UNROLL for (int i = 0; i < 4; ++i) o[m][n][i] *= U;
  store<F16, M, CO>(out, img, HW, pos, t, 1.f, o); const float mx = warp_range<M, CO>(o); if (t == 0) rng[u] = mx;
}
}  // namespace sf
