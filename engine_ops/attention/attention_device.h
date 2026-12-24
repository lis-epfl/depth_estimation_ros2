// Device building blocks for the attention parts of the depth network, full and half column width.
//
// ONE WARP OWNS M x 16 TOKENS WITH ALL THEIR CHANNELS. In the operand layouts of the tensor-core instruction mma.sync.m16n8k16 the A operand
// (16 rows x 16 columns, fp16) and the result (16 rows x 8 columns, fp32) put row r and column pair (2j, 2j+1) of every 8 x 8 block into the
// same thread (r = tid / 4, j = tid % 4), so a chain  layer norm -> product -> ReLU -> product -> residual  stays in the warp's registers.
// Organisation:
//   * M = 2: one weight group (512 bytes, one vector load) serves 32 tokens = 4 products (the load unit is as busy as the tensor cores with M = 1);
//   * rolled loops over chunks and over cross / self attention: short code, bounded register use, no split vector loads;
//   * registers kept as quads (the hardware's operand units);
//   * the network's feature channels are PERMUTED inside the kernels: internal channel 32 G + 8 c + 2 j + b = tensor channel 32 G + 8 j + 2 c + b
//     (c, j = 0..3, b = 0..1), so that thread j reads / writes 4 channel pairs with one vector access in both tensor formats
//     (fp16 HWC8: a whole cell of plane 4 G + j; int8 CHW32: 8 bytes). The weights are permuted once by the tool that prepares the graph.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "../rows.h"

#define DFI __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define ROLL _Pragma("unroll 1")

namespace sf {
using u32 = uint32_t;
DFI void kstart(bool) {}

// ------------------------------------------------------------------------------------------------ instructions
DFI void mma(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DFI u32 pk(float x, float y) { half2 h = __floats2half2_rn(x, y); return *reinterpret_cast<u32*>(&h); }
DFI void upk(u32 h, float& x, float& y) { half2 v = *reinterpret_cast<half2*>(&h); x = __low2float(v); y = __high2float(v); }
// weights and inputs are constant while a kernel runs
DFI uint4 ldw(const uint4* p) { uint4 r; asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
DFI float4 ldwf(const uint4* p) { float4 r; asm("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p)); return r; }
DFI uint2 ldw2(const uint2* p) { uint2 r; asm("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
DFI u32 sha(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
DFI uint4 lds4(u32 a) { uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a)); return r; }
DFI void sts4(u32 a, u32 x, u32 y, u32 z, u32 w) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w)); }
DFI void sts1(u32 a, u32 x) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(x)); }
DFI void ldm4t(u32& r0, u32& r1, u32& r2, u32& r3, u32 a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DFI float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI float rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI float rsqrt_(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI float sx(float x, int m) { return __shfl_xor_sync(0xffffffffu, x, m); }
DFI float quad_sum(float x) { x += sx(x, 1); x += sx(x, 2); return x; }
DFI float quad_max(float x) { x = fmaxf(x, sx(x, 1)); x = fmaxf(x, sx(x, 2)); return x; }

// ------------------------------------------------------------------------------------------------ registers of a warp
// features: float z[M][CB][4], CB = channels / 8:  z[m][c][0..1] = token 16 m + tid / 4,     internal channels 8 c + 2 (tid % 4) + {0, 1}
//                                                 z[m][c][2..3] = token 16 m + tid / 4 + 8, the same channels
// operands: u32 a[M][CB / 2][4]: the A operands of the products, a[m][k] = {rows 0-7 of block 2k, rows 8-15 of 2k, rows 0-7 of 2k+1, rows 8-15 of 2k+1}
template <int M, int NB>
DFI void zero(float (&f)[M][NB][4]) { UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < NB; ++n) { f[m][n][0] = f[m][n][1] = f[m][n][2] = f[m][n][3] = 0.f; } }
template <int M, int NB, int K>
DFI void pack(const float (&f)[M][NB][4], u32 (&a)[M][K][4], int k0 = 0) {
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < NB; ++n) { a[m][k0 + (n >> 1)][2 * (n & 1)] = pk(f[m][n][0], f[m][n][1]); a[m][k0 + (n >> 1)][2 * (n & 1) + 1] = pk(f[m][n][2], f[m][n][3]); }
}
template <int M, int NB>
DFI void relu_pack(const float (&f)[M][NB][4], u32 (&a)[M][NB / 2][4]) {
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < NB; ++n) {
    a[m][n >> 1][2 * (n & 1)] = pk(fmaxf(f[m][n][0], 0.f), fmaxf(f[m][n][1], 0.f)); a[m][n >> 1][2 * (n & 1) + 1] = pk(fmaxf(f[m][n][2], 0.f), fmaxf(f[m][n][3], 0.f));
  }
}
// layer norm without weights (eps 1e-5) over the channels of every token -> A operands.  Variance = E[x^2] - E[x]^2 in fp32 (clamped at 0)
template <int M, int CB>
DFI void ln_pack(const float (&z)[M][CB][4], u32 (&a)[M][CB / 2][4]) {
  constexpr float ic = 1.f / (8 * CB);
  UNROLL for (int m = 0; m < M; ++m) {
    float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
    UNROLL for (int c = 0; c < CB; ++c) {
      const float (&x)[4] = z[m][c];
      s0 += x[0]; s0 += x[1]; s1 += x[2]; s1 += x[3]; q0 = fmaf(x[0], x[0], q0); q0 = fmaf(x[1], x[1], q0); q1 = fmaf(x[2], x[2], q1); q1 = fmaf(x[3], x[3], q1);
    }
    const float m0 = quad_sum(s0) * ic, m1 = quad_sum(s1) * ic;
    const float r0 = rsqrt_(fmaxf(fmaf(-m0, m0, quad_sum(q0) * ic), 0.f) + 1e-5f), r1 = rsqrt_(fmaxf(fmaf(-m1, m1, quad_sum(q1) * ic), 0.f) + 1e-5f), b0 = -m0 * r0, b1 = -m1 * r1;
    UNROLL for (int c = 0; c < CB; ++c) {
      const float (&x)[4] = z[m][c];
      a[m][c >> 1][2 * (c & 1)] = pk(fmaf(x[0], r0, b0), fmaf(x[1], r0, b0)); a[m][c >> 1][2 * (c & 1) + 1] = pk(fmaf(x[2], r1, b1), fmaf(x[3], r1, b1));
    }
  }
}

// ------------------------------------------------------------------------------------------------ weight stream
// groups of 512 bytes = 32 threads x 16 bytes = the B operands of 16 input channels x 16 output channels; w is already offset by the thread.
struct WS {
  const uint4* w; int t;
  // start of a bias section (64 bytes per 16 values: 4 x 16 bytes, read by thread j = tid % 4), g groups long
  DFI const uint4* bias(int g) { const uint4* b = w - (t & ~3); w += 32 * g; return b; }
};
// acc[m][n] += a * W^T,  K steps of 16 input channels, NB output blocks of 8; group order [k][n / 2]
template <int M, int K, int NB>
DFI void lin(const u32 (&a)[M][K][4], const uint4* w, float (&acc)[M][NB][4]) {
  UNROLL for (int k = 0; k < K; ++k) UNROLL for (int n = 0; n < NB; n += 2) {
    const uint4 b = ldw(w + (k * (NB / 2) + n / 2) * 32);
    UNROLL for (int m = 0; m < M; ++m) { mma(acc[m][n], a[m][k], b.x, b.y); mma(acc[m][n + 1], a[m][k], b.z, b.w); }
  }
}
template <int M, int NB>
DFI void set_bias(const uint4* b, float (&f)[M][NB][4]) {
  UNROLL for (int n = 0; n < NB; n += 2) {
    const float4 v = ldwf(b + 2 * n);
    UNROLL for (int m = 0; m < M; ++m) { f[m][n][0] = f[m][n][2] = v.x; f[m][n][1] = f[m][n][3] = v.y; f[m][n + 1][0] = f[m][n + 1][2] = v.z; f[m][n + 1][1] = f[m][n + 1][3] = v.w; }
  }
}
template <int M, int NB>
DFI void add_bias(const uint4* b, float (&f)[M][NB][4]) {
  UNROLL for (int n = 0; n < NB; n += 2) {
    const float4 v = ldwf(b + 2 * n);
    UNROLL for (int m = 0; m < M; ++m) { f[m][n][0] += v.x; f[m][n][2] += v.x; f[m][n][1] += v.y; f[m][n][3] += v.y; f[m][n + 1][0] += v.z; f[m][n + 1][2] += v.z; f[m][n + 1][1] += v.w; f[m][n + 1][3] += v.w; }
  }
}
__host__ __device__ constexpr int grp(int blocks) { return (blocks + 15) / 16; }                          // 512-byte groups of a bias section of that many blocks (32 bytes each)

// bytes of the sections of the stream (channels)
__host__ __device__ constexpr int sz_lin(int ci, int co) { return (grp(co / 8) + (ci / 16) * (co / 16)) * 512; }
__host__ __device__ constexpr int sz_mlp(int i, int h, int o) { return (grp((o + h) / 8) + (i / 16) * (h / 16) + (h / 16) * (o / 16)) * 512; }
__host__ __device__ constexpr int sz_fus(int c) { return sz_mlp(2 * c, c, c) + sz_mlp(2 * c, 2 * c, c); }
__host__ __device__ constexpr int sz_kv(int c) { return (grp(c / 8) + 2 * (c / 16) * (c / 16)) * 512; }
__host__ __device__ constexpr int sz_blk(int c) { return 2 * (sz_kv(c) + 2 * (c / 16) * (c / 16) * 512 + sz_mlp(c, c, c)); }
// A dependent load costs 78 clocks from the first-level cache, 238 from the second, 612 from memory (measured on the board).  prefetch.global.L1 (CCTL.PF1: no register, no dependency) brings a line
// into the second-level cache there.  The first warps of a kernel fetch its whole weight section at once (32 lines of 128 bytes per instruction), so that the first round does not wait for memory at every group.
#ifndef WPF
#define WPF 1
#endif
DFI void prefetch(const void* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }
DFI void fetch_weights(const uint4* wt, int bytes) {
#if WPF
  const int wb = blockDim.x >> 5, nw = min(64, static_cast<int>(gridDim.x) * wb), w = blockIdx.x * wb + (threadIdx.x >> 5);
  if (w < nw) ROLL for (int l = w * 32 + (threadIdx.x & 31); l < bytes / 128; l += nw * 32) prefetch(reinterpret_cast<const char*>(wt) + static_cast<size_t>(l) * 128);
#endif
}
// z += W2 relu(W1 a + b1) + b2, hidden layer of HT blocks in chunks of HB blocks.   Stream: [b2 | b1] in one bias section, then per chunk W1 [k][n], W2 [k][n]
template <int M, int K, int HT, int HB, int CB>
DFI void mlp(const u32 (&a)[M][K][4], WS& s, float (&z)[M][CB][4], bool set) {
  const uint4* b = s.bias(grp(CB + HT)); if (set) set_bias<M, CB>(b, z); else add_bias<M, CB>(b, z);
  b += 2 * CB;
  ROLL for (int c = 0; c < HT / HB; ++c) {
    float h[M][HB][4]; set_bias<M, HB>(b, h); b += 2 * HB;
    lin<M, K, HB>(a, s.w, h); s.w += K * (HB / 2) * 32;
    u32 p[M][HB / 2][4]; relu_pack<M, HB>(h, p);
    lin<M, HB / 2, CB>(p, s.w, z); s.w += (HB / 2) * (CB / 2) * 32;
  }
}
template <int M, int CB, int HB>
DFI void ffn(float (&z)[M][CB][4], WS& s) { u32 a[M][CB / 2][4]; ln_pack<M, CB>(z, a); mlp<M, CB / 2, CB, HB, CB>(a, s, z, false); }

// plain linear layer: f = W a + b.   Stream: b, W [k][n]
template <int M, int K, int NB>
DFI void linear(const u32 (&a)[M][K][4], WS& s, float (&f)[M][NB][4]) { set_bias<M, NB>(s.bias(grp(NB)), f); lin<M, K, NB>(a, s.w, f); s.w += K * (NB / 2) * 32; }

// gated fusion of c = (z0 | z1):  z = W4 relu(W3 c + b3) + b4 + g z0 + (1 - g) z1,  g = clamp(sigmoid(W2 relu(W1 c + b1) + b2), 0.01, 0.99)
template <int M, int CB, int HB>
DFI void fusion(const u32 (&c)[M][CB][4], WS& s, float (&z)[M][CB][4]) {
  mlp<M, CB, CB, HB, CB>(c, s, z, true);
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < CB; ++n) UNROLL for (int hf = 0; hf < 2; ++hf) {
    float x[2], y[2]; upk(c[m][n >> 1][2 * (n & 1) + hf], x[0], x[1]); upk(c[m][(CB + n) >> 1][2 * (n & 1) + hf], y[0], y[1]);
    UNROLL for (int i = 0; i < 2; ++i) {
      const float g = fminf(fmaxf(rcp(1.f + ex2(z[m][n][2 * hf + i] * -1.4426950408889634f)), 0.01f), 0.99f); z[m][n][2 * hf + i] = fmaf(g, x[i] - y[i], y[i]);
    }
  }
  mlp<M, CB, 2 * CB, HB, CB>(c, s, z, false);
}

// ------------------------------------------------------------------------------------------------ attention
// keys and values of one view, TP token groups of 16 (dummies included): per group keys [CB / 2][32] x 16 bytes (B operands of the lower and the upper 8 tokens),
// values [CB][2][8 rows][16 bytes] (one 8 x 8 matrix per 8 tokens and block, read transposed)
__host__ __device__ constexpr int kv_bytes(int CB, int TP) { return 2 * TP * CB * 256; }
// keys and values of the warp's tokens (groups tp .. tp + M - 1).   Stream: bv, then per chunk of HB blocks Wk, Wv
template <int M, int CB, int HB, class MEM>
DFI void put_kv(const u32 (&a)[M][CB / 2][4], WS& s, const MEM& mem, int tp) {
  const uint4* b = s.bias(grp(CB)); int o = 0;
  ROLL for (int c = 0; c < CB / HB; ++c) {
    float h[M][HB][4]; zero<M, HB>(h); lin<M, CB / 2, HB>(a, s.w, h); s.w += (CB / 2) * (HB / 2) * 32;
    UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < HB; n += 2)
      mem.k(((tp + m) * (CB / 2) + n / 2) * 512 + o, pk(h[m][n][0], h[m][n][1]), pk(h[m][n + 1][0], h[m][n + 1][1]), pk(h[m][n][2], h[m][n][3]), pk(h[m][n + 1][2], h[m][n + 1][3]));
    set_bias<M, HB>(b, h); b += 2 * HB; lin<M, CB / 2, HB>(a, s.w, h); s.w += (CB / 2) * (HB / 2) * 32;
    UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < HB; ++n) mem.v(((tp + m) * CB + n) * 256 + o, pk(h[m][n][0], h[m][n][1]), pk(h[m][n][2], h[m][n][3]));
    o += HB * 256;
  }
}
struct ShMem {                                                       // shared memory: kb, vb = addresses of the view's keys / values + thread offsets
  u32 kb, vb;
  DFI ShMem(u32 base, int CB, int TP, int t) : kb(base + 16 * t), vb(base + TP * CB * 256 + 4 * t) {}
  DFI void k(int o, u32 x, u32 y, u32 z, u32 w) const { sts4(kb + o, x, y, z, w); }
  DFI void v(int o, u32 x, u32 y) const { sts1(vb + o, x); sts1(vb + o + 128, y); }
};
struct GlMem {                                                       // the same in global memory
  char* kb; char* vb;
  DFI GlMem(void* base, int CB, int TP, int t) : kb(static_cast<char*>(base) + 16 * t), vb(static_cast<char*>(base) + TP * CB * 256 + 4 * t) {}
  DFI void k(int o, u32 x, u32 y, u32 z, u32 w) const { *reinterpret_cast<uint4*>(kb + o) = make_uint4(x, y, z, w); }
  DFI void v(int o, u32 x, u32 y) const { *reinterpret_cast<u32*>(vb + o) = x; *reinterpret_cast<u32*>(vb + o + 128) = y; }
};
struct NoPE { static constexpr bool on = false; };

// softmax of the scores e (in place): powers of two relative to the maximum, packed into p; returns 1 / sum for the two row halves
template <int NB, int HD>
DFI void softmax(float (&e)[NB][4], u32 (&p)[(NB + 1) / 2][4]) {
  constexpr float sc = (HD == 4 ? 0.17677669529663687f : HD == 2 ? 0.25f : 0.125f) * 1.4426950408889634f;       // 1 / sqrt(head dimension) * log2(e)
  float m0 = -3e38f, m1 = -3e38f;
  UNROLL for (int n = 0; n < NB; ++n) { m0 = fmaxf(m0, e[n][0]); m0 = fmaxf(m0, e[n][1]); m1 = fmaxf(m1, e[n][2]); m1 = fmaxf(m1, e[n][3]); }
  m0 = quad_max(m0) * -sc; m1 = quad_max(m1) * -sc;
  UNROLL for (int n = 0; n < NB; ++n) {
    e[n][0] = ex2(fmaf(e[n][0], sc, m0)); e[n][1] = ex2(fmaf(e[n][1], sc, m0)); e[n][2] = ex2(fmaf(e[n][2], sc, m1)); e[n][3] = ex2(fmaf(e[n][3], sc, m1));
    p[n >> 1][2 * (n & 1)] = pk(e[n][0], e[n][1]); p[n >> 1][2 * (n & 1) + 1] = pk(e[n][2], e[n][3]);
  }
  if (NB & 1) p[NB >> 1][2] = p[NB >> 1][3] = 0u;
}
// z += proj(softmax(q k^T / sqrt(d)) v): heads of HD blocks, chunks of CH blocks (CH / HD heads), NB token blocks of 8 keys, TP token groups in memory.
// Stream: per chunk Wq [k][n], Wproj [k][n]
template <int M, int CB, int HD, int CH, int NB, int TP, class PE>
DFI void attend(const u32 (&a)[M][CB / 2][4], WS& s, u32 base, float (&z)[M][CB][4], const PE& pe) {
  u32 kb = base + 16 * s.t, vb = base + TP * CB * 256 + 16 * s.t;
  ROLL for (int c = 0; c < CB / CH; ++c) {
    u32 q[M][CH / 2][4];
    { float h[M][CH][4]; zero<M, CH>(h); lin<M, CB / 2, CH>(a, s.w, h); s.w += (CB / 2) * (CH / 2) * 32; pack<M, CH, CH / 2>(h, q); }
    UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hd = 0; hd < CH / HD; ++hd) {
      constexpr int HK = HD / 2;
      float e[NB][4]; UNROLL for (int n = 0; n < NB; ++n) e[n][0] = e[n][1] = e[n][2] = e[n][3] = 0.f;
      UNROLL for (int k = 0; k < HK; ++k) UNROLL for (int n = 0; n < NB; n += 2) {
        const uint4 b = lds4(kb + ((n / 2) * (CB / 2) + hd * HK + k) * 512); mma(e[n], q[m][hd * HK + k], b.x, b.y); if (n + 1 < NB) mma(e[n + 1 < NB ? n + 1 : n], q[m][hd * HK + k], b.z, b.w);
      }
      u32 p[(NB + 1) / 2][4]; softmax<NB, HD>(e, p);
      float f[HD][4], s0 = 0.f, s1 = 0.f; UNROLL for (int n = 0; n < HD; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.f;
      if constexpr (PE::on) pe.add(e, f, s0, s1);
      else { UNROLL for (int n = 0; n < NB; ++n) { s0 += e[n][0]; s0 += e[n][1]; s1 += e[n][2]; s1 += e[n][3]; } s0 = quad_sum(s0); s1 = quad_sum(s1); }
      s0 = rcp(s0); s1 = rcp(s1);
      UNROLL for (int k = 0; k < (NB + 1) / 2; ++k) UNROLL for (int n = 0; n < HD; n += 2) {
        u32 b0, b1, b2, b3; ldm4t(b0, b1, b2, b3, vb + (k * CB + hd * HD + n) * 256); mma(f[n], p[k], b0, b1); mma(f[n + 1], p[k], b2, b3);
      }
      UNROLL for (int n = 0; n < HD; ++n) { q[m][(hd * HD + n) >> 1][2 * (n & 1)] = pk(f[n][0] * s0, f[n][1] * s0); q[m][(hd * HD + n) >> 1][2 * (n & 1) + 1] = pk(f[n][2] * s1, f[n][3] * s1); }
    }
    kb += (CH / 2) * 512; vb += CH * 256;
    lin<M, CH / 2, CB>(q, s.w, z); s.w += (CH / 2) * (CB / 2) * 32;
  }
}

// contextual relative position term of the pyramid's level 3 (grid rows of GW cells): sum_j P_ij R[i - j], R = Rx[xi - xj] + Ry[yi - yj] (the projection of the separable encoding,
// its bias inside Rx), from the marginals of the unnormalised attention P over the grid's rows and columns. Tables: 16 channels as 4 x 16 bytes, thread j reads
// the internal channels {2j, 2j+1, 8+2j, 8+2j+1};  rx [2 GW - 1][64 bytes] (padded to 2 GW), ry [2 GH - 1][64 bytes] (GH = 7 or 9 rows)
template <int GW>
struct PE7 {
  static constexpr bool on = true;
  const uint4* rx; const uint4* ry;                                  // offset by tid % 4
  int t, tok;                                                        // first token of the warp
  template <int NB>
  DFI void add(const float (&e)[NB][4], float (&f)[2][4], float& s0, float& s1) const {
    constexpr int GB = GW / 8;                                       // token blocks per grid row
    const int u = t & 3;
    UNROLL for (int hf = 0; hf < 2; ++hf) {
      const int i = tok + (t >> 2) + 8 * hf, yi = i / GW, xi = i % GW;
      float ac[4] = {0.f, 0.f, 0.f, 0.f}, tot = 0.f, px[GB][2]; UNROLL for (int g = 0; g < GB; ++g) px[g][0] = px[g][1] = 0.f;
      UNROLL for (int y = 0; y < NB / GB; ++y) {
        float r = 0.f; UNROLL for (int g = 0; g < GB; ++g) { const float l0 = e[y * GB + g][2 * hf], l1 = e[y * GB + g][2 * hf + 1]; px[g][0] += l0; px[g][1] += l1; r += l0 + l1; }
        r = quad_sum(r); tot += r; const float4 v = ldwf(ry + (yi - y + ROWS3 - 1) * 4);
        ac[0] = fmaf(r, v.x, ac[0]); ac[1] = fmaf(r, v.y, ac[1]); ac[2] = fmaf(r, v.z, ac[2]); ac[3] = fmaf(r, v.w, ac[3]);
      }
      UNROLL for (int g = 0; g < GB; ++g) UNROLL for (int d = 0; d < 4; ++d) UNROLL for (int l = 0; l < 2; ++l) {
        const float r = d ? sx(px[g][l], d) : px[g][l]; const float4 v = ldwf(rx + (xi - (8 * g + 2 * (u ^ d) + l) + GW - 1) * 4);
        ac[0] = fmaf(r, v.x, ac[0]); ac[1] = fmaf(r, v.y, ac[1]); ac[2] = fmaf(r, v.z, ac[2]); ac[3] = fmaf(r, v.w, ac[3]);
      }
      f[0][2 * hf] = ac[0]; f[0][2 * hf + 1] = ac[1]; f[1][2 * hf] = ac[2]; f[1][2 * hf + 1] = ac[3];
      if (hf) s1 = tot; else s0 = tot;
    }
  }
};

// attention + feed-forward inside shared memory: keys / values of the warp's tokens go to `own`, the queries look at `src`
template <int M, int CB, int HD, int CH, int HB, int NB, int TP>
DFI void att_ffn(float (&z)[M][CB][4], WS& s, u32 own, u32 src, int tp) {
  {
    u32 a[M][CB / 2][4]; ln_pack<M, CB>(z, a);
    put_kv<M, CB, HB>(a, s, ShMem(own, CB, TP, s.t), tp);
    __syncthreads();
    attend<M, CB, HD, CH, NB, TP>(a, s, src, z, NoPE{});
    __syncthreads();
  }
  ffn<M, CB, HB>(z, s);
}
// one attention block of the transformer inside one thread block (both views): cross attention + ffn, self attention + ffn
template <int M, int CB, int HD, int CH, int HB, int NB, int TP>
DFI void block_cs(float (&z)[M][CB][4], WS& s, u32 sh, int v, int tp) {
  constexpr int KV = kv_bytes(CB, TP);
  ROLL for (int h = 0; h < 2; ++h) att_ffn<M, CB, HD, CH, HB, NB, TP>(z, s, sh + v * KV, sh + (h ? v : 1 - v) * KV, tp);
}

// ------------------------------------------------------------------------------------------------ tensors
// F16: [N][C/8][H][W][8] fp16, only between the kernels of this library;  I8: [N][C/32][H][W][32] int8, value = q * scale (TensorRT kCHW32);  F16H: [N][H][W][C] fp16 (TensorRT kHWC8, C % 8 = 0)
enum Fmt { F16 = 0, I8 = 1, F16H = 2 };
// sums of PY x PX cells: 4 channel pairs (internal blocks 4 G .. 4 G + 3, pair j) of one cell of the coarse grid as 8 floats
template <int FMT, int CB, int PY, int PX>
DFI void cell_mean(const void* p, int img, int G, int HW, int W, int cell, int j, float g, float (&f)[8]) {
  if constexpr (FMT != I8) {
    constexpr int ST = FMT == F16H ? CB : 1; const uint4* q = static_cast<const uint4*>(p) + (FMT == F16H ? (static_cast<long long>(img) * HW + cell) * CB + 4 * G + j : (static_cast<long long>(img) * CB + 4 * G + j) * HW + cell);
    UNROLL for (int i = 0; i < 8; ++i) f[i] = 0.f;
    UNROLL for (int y = 0; y < PY; ++y) UNROLL for (int x = 0; x < PX; ++x) {
      const uint4 u = ldw(q + (y * W + x) * ST); float a, b;
      upk(u.x, a, b); f[0] += a; f[1] += b; upk(u.y, a, b); f[2] += a; f[3] += b; upk(u.z, a, b); f[4] += a; f[5] += b; upk(u.w, a, b); f[6] += a; f[7] += b;
    }
    UNROLL for (int i = 0; i < 8; ++i) f[i] *= g;
  } else {
    const uint2* q = reinterpret_cast<const uint2*>(static_cast<const char*>(p) + (static_cast<long long>(img * (CB / 4) + G) * HW + cell) * 32 + 8 * j);
    u32 l[4] = {0u, 0u, 0u, 0u};                                     // 16-bit lanes of offset bytes (value + 128): channels {0,2}, {1,3}, {4,6}, {5,7}
    UNROLL for (int y = 0; y < PY; ++y) UNROLL for (int x = 0; x < PX; ++x) {
      const uint2 u = ldw2(q + (y * W + x) * 4); const u32 a = u.x ^ 0x80808080u, b = u.y ^ 0x80808080u;
      l[0] += a & 0x00ff00ffu; l[1] += (a >> 8) & 0x00ff00ffu; l[2] += b & 0x00ff00ffu; l[3] += (b >> 8) & 0x00ff00ffu;
    }
    UNROLL for (int i = 0; i < 4; ++i) { const int k = (i >> 1) * 4 + (i & 1); f[k] = static_cast<float>(static_cast<int>(l[i] & 0xffffu) - 128 * PY * PX) * g; f[k + 2] = static_cast<float>(static_cast<int>(l[i] >> 16) - 128 * PY * PX) * g; }
  }
}
// tokens (ty, tx + 0 .. 16 M - 1) of the grid coarser by PY x PX -> packed operands c[m][k0 ..] (CB blocks); s = scale of the tensor (int8)
template <int FMT, int M, int CB, int PY, int PX, int K>
DFI void load_mean(const void* p, int img, int H, int W, int ty, int tx, int t, float s, u32 (&c)[M][K][4], int k0 = 0, bool half_last = false) {
  const int HW = H * W, j = t & 3; const float g = (FMT == I8 ? s : 1.f) / (PY * PX);
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hf = 0; hf < 2; ++hf) {
    // token number -> cell of the coarse grid (rows of W / PX cells; tx may run over several rows at level 3)
    const int tk = tx + 16 * m + 8 * hf + (t >> 2), cw = W / PX, cell = (ty + tk / cw) * PY * W + (tk % cw) * PX;
    if (hf == 1 && m == M - 1 && half_last) { UNROLL for (int k = 0; k < CB / 2; ++k) c[m][k0 + k][1] = c[m][k0 + k][3] = 0u; continue; }
    UNROLL for (int G = 0; G < CB / 4; ++G) {
      if constexpr (FMT != I8 && PY == 1 && PX == 1) {
        const uint4 u = ldw(static_cast<const uint4*>(p) + (FMT == F16H ? (static_cast<long long>(img) * HW + cell) * CB + 4 * G + j : (static_cast<long long>(img) * CB + 4 * G + j) * HW + cell));
        c[m][k0 + 2 * G][hf] = u.x; c[m][k0 + 2 * G][2 + hf] = u.y; c[m][k0 + 2 * G + 1][hf] = u.z; c[m][k0 + 2 * G + 1][2 + hf] = u.w;
      } else {
        float f[8]; cell_mean<FMT, CB, PY, PX>(p, img, G, HW, W, cell, j, g, f);
        c[m][k0 + 2 * G][hf] = pk(f[0], f[1]); c[m][k0 + 2 * G][2 + hf] = pk(f[2], f[3]); c[m][k0 + 2 * G + 1][hf] = pk(f[4], f[5]); c[m][k0 + 2 * G + 1][2 + hf] = pk(f[6], f[7]);
      }
    }
  }
}
// bilinear x (2, R) (align_corners = false) of an fp16 tensor [N, 8 CB, H, W]: tokens (ty, tx ..) of the fine grid -> packed operands
template <int M, int CB, int R, int K>
DFI void load_up(const void* p, int img, int H, int W, int ty, int tx, int t, u32 (&c)[M][K][4], int k0) {
  const int HW = H * W, y0 = max((ty - 1) >> 1, 0), y1 = min((ty + 1) >> 1, H - 1); const float fy = (ty & 1) ? 0.25f : 0.75f;
  const uint4* q = static_cast<const uint4*>(p) + (static_cast<long long>(img) * CB + (t & 3)) * HW; const int r0 = y0 * W, r1 = y1 * W;
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hf = 0; hf < 2; ++hf) {
    const int x = tx + 16 * m + 8 * hf + (t >> 2), num = 2 * x + 1 - R, xf = num >> (R == 4 ? 3 : 2);       // source position (x + 0.5) / R - 0.5 = num / (2 R)
    const float fx = (num - xf * 2 * R) * (1.f / (2 * R)); const int x0 = max(xf, 0), x1 = min(xf + 1, W - 1);
    const float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
    UNROLL for (int G = 0; G < CB / 4; ++G) {
      const uint4* g = q + 4 * G * HW; const uint4 a = ldw(g + r0 + x0), b = ldw(g + r0 + x1), d = ldw(g + r1 + x0), e = ldw(g + r1 + x1);
      const u32 av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w}, dv[4] = {d.x, d.y, d.z, d.w}, ev[4] = {e.x, e.y, e.z, e.w};
      UNROLL for (int i = 0; i < 4; ++i) {
        float u, v, f0, f1; upk(av[i], u, v); f0 = w00 * u; f1 = w00 * v; upk(bv[i], u, v); f0 = fmaf(w01, u, f0); f1 = fmaf(w01, v, f1);
        upk(dv[i], u, v); f0 = fmaf(w10, u, f0); f1 = fmaf(w10, v, f1); upk(ev[i], u, v); f0 = fmaf(w11, u, f0); f1 = fmaf(w11, v, f1);
        c[m][k0 + 2 * G + (i >> 1)][2 * (i & 1) + hf] = pk(f0, f1);
      }
    }
  }
}
// four values -> four int8 (rounded to nearest, saturated); s = 1 / scale
DFI u32 q4(float a, float b, float c, float d, float s) {
  auto r = [s](float x) { const float y = fminf(fmaxf(x * s, -128.f), 127.f) + 12582912.f; return *reinterpret_cast<const u32*>(&y); };
  return (r(a) & 0xffu) | ((r(b) & 0xffu) << 8) | ((r(c) & 0xffu) << 16) | (r(d) << 24);
}
// tokens at cells pos .. pos + 16 M - 1 (last m: only the lower 8 if half_last)
template <int FMT, int M, int CB>
DFI void store(void* p, int img, int HW, int pos, int t, float s, const float (&z)[M][CB][4], bool half_last = false) {
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int hf = 0; hf < 2; ++hf) {
    if (hf == 1 && m == M - 1 && half_last) continue;
    const int cell = pos + 16 * m + 8 * hf + (t >> 2);
    UNROLL for (int G = 0; G < CB / 4; ++G) {
      const float (&a)[4] = z[m][4 * G], (&b)[4] = z[m][4 * G + 1], (&c)[4] = z[m][4 * G + 2], (&d)[4] = z[m][4 * G + 3]; const int i = 2 * hf;
      if constexpr (FMT != I8) static_cast<uint4*>(p)[FMT == F16H ? (static_cast<long long>(img) * HW + cell) * CB + 4 * G + (t & 3) : (static_cast<long long>(img) * CB + 4 * G + (t & 3)) * HW + cell] = make_uint4(pk(a[i], a[i + 1]), pk(b[i], b[i + 1]), pk(c[i], c[i + 1]), pk(d[i], d[i + 1]));
      else reinterpret_cast<uint2*>(p)[((static_cast<long long>(img) * (CB / 4) + G) * HW + cell) * 4 + (t & 3)] = make_uint2(q4(a[i], a[i + 1], b[i], b[i + 1], s), q4(c[i], c[i + 1], d[i], d[i + 1], s));
    }
  }
}
// fp32 state between two launches (level 3): 4 x 16 bytes per 8 channels .. one 16-byte access per block and thread
template <int M, int CB> DFI void save_z(void* p, int warp, int t, const float (&z)[M][CB][4]) {
  float4* q = static_cast<float4*>(p) + static_cast<long long>(warp) * M * CB * 32 + t; UNROLL for (int m = 0; m < M; ++m) UNROLL for (int c = 0; c < CB; ++c) q[(m * CB + c) * 32] = make_float4(z[m][c][0], z[m][c][1], z[m][c][2], z[m][c][3]);
}
template <int M, int CB> DFI void load_z(const void* p, int warp, int t, float (&z)[M][CB][4]) {
  const uint4* q = static_cast<const uint4*>(p) + static_cast<long long>(warp) * M * CB * 32 + t;
  UNROLL for (int m = 0; m < M; ++m) UNROLL for (int c = 0; c < CB; ++c) { const float4 v = ldwf(q + (m * CB + c) * 32); z[m][c][0] = v.x; z[m][c][1] = v.y; z[m][c][2] = v.z; z[m][c][3] = v.w; }
}

// range of a tensor a kernel writes: every warp leaves the largest |value| it wrote
template <int M, int CB> DFI float warp_range(const float (&z)[M][CB][4]) {
  float m = 0.f; UNROLL for (int a = 0; a < M; ++a) UNROLL for (int c = 0; c < CB; ++c) UNROLL for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(z[a][c][i]));
  UNROLL for (int d = 1; d < 32; d *= 2) m = fmaxf(m, sx(m, d));
  return m;
}
}  // namespace sf
