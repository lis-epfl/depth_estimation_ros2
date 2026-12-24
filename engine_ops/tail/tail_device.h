// Device building blocks for the fusion parts of the depth network
//
// Principle: ONE WARP OWNS TG x 16 TOKENS WITH ALL THEIR CHANNELS. In the operand layouts of the tensor-core instruction
// mma.sync.m16n8k16 the A operand (16 rows x 16 columns, fp16) and the result (16 rows x 8 columns, fp32) put row r and column pair
// (2j, 2j+1) of every 8 x 8 block into the same thread (r = tid / 4, j = tid % 4). So a chain
//     matrix product -> ReLU -> matrix product -> residual
// never leaves the registers of the warp. Weights are read from global memory in the B-operand layout (prepared with the graph), 512 bytes
// per warp and load; with TG = 2 every loaded operand serves two groups of 16 tokens.
//
// Layouts: float z[TG][CB][4]    : CB = channels / 8; z[g][c][0..1] = token row 16 g + tid/4,     channels 8c + 2(tid%4) + {0,1}
//                                                   z[g][c][2..3] = token row 16 g + tid/4 + 8, the same channels
//          uint32_t a[TG][CB][2] : the same as packed fp16 pairs (a[g][c][0]: rows 0-7, a[g][c][1]: rows 8-15) = the A operand
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "../rows.h"

#define DFI __device__ __forceinline__
#define UNROLL _Pragma("unroll")
// loops over chunks of hidden / output channels stay loops: the code of a kernel has to come from the L2 cache or the DRAM once per launch
// (16 bytes per instruction)
#ifdef SPH_FLAT
#define CHUNKS _Pragma("unroll")
#else
#define CHUNKS _Pragma("unroll 1")
#endif
#ifndef SPH_AHEAD
#define SPH_AHEAD 0          // prefetch distance of the weight stream in groups of 512 bytes (0 = none)
#endif

namespace sa {

DFI void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DFI uint32_t pk(float x, float y) { half2 h = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t*>(&h); }
DFI void upk(uint32_t h, float& x, float& y) { half2 v = *reinterpret_cast<half2*>(&h); x = __low2float(v); y = __high2float(v); }
// weights are constant while a kernel runs: forced vector loads (the compiler splits them into four 32-bit loads in large kernels)
DFI uint4 ldw(const uint4* p) { uint4 r; asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
DFI void stw(uint4* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) { asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory"); }
DFI void pf1(const uint4* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }
DFI float2 ldb(const float2* p) { float2 r; asm("ld.global.nc.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p)); return r; }
DFI float rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI float sx(float x, int m) { return __shfl_xor_sync(0xffffffffu, x, m); }
DFI uint32_t sx(uint32_t x, int m) { return __shfl_xor_sync(0xffffffffu, x, m); }

// acc[g][n] += A_g * W^T for K16 * 16 input channels and NB * 8 output channels. w = weights + tid; group order [k][n / 2], one group =
// 32 threads x 16 bytes = the B operands of two output blocks. Advances w.
template <int K16, int NB, int TG, int KA, int NA>
DFI void lin(const uint32_t (&a)[TG][KA][2], const uint4*& w, float (&acc)[TG][NA][4]) {
  static_assert(2 * K16 <= KA && NB <= NA, "sizes");
  UNROLL for (int k = 0; k < K16; ++k) {
    UNROLL for (int n = 0; n < NB; n += 2) {
      const uint4 b = ldw(w + (k * (NB / 2) + n / 2) * 32);
      if (SPH_AHEAD > 0) pf1(w + (k * (NB / 2) + n / 2 + SPH_AHEAD) * 32);
      UNROLL for (int g = 0; g < TG; ++g) {
        mma(acc[g][n], a[g][2 * k][0], a[g][2 * k][1], a[g][2 * k + 1][0], a[g][2 * k + 1][1], b.x, b.y);
        mma(acc[g][n + 1], a[g][2 * k][0], a[g][2 * k][1], a[g][2 * k + 1][0], a[g][2 * k + 1][1], b.z, b.w);
      }
    }
  }
  w += K16 * (NB / 2) * 32;
}

// bias vectors: float [NB * 8]; padded to groups of 512 bytes. bw = pointer to the vector (not offset by the thread)
template <int TG, int NB>
DFI void set_bias(const float* bw, int t, float (&acc)[TG][NB][4]) {
  const float2* p = reinterpret_cast<const float2*>(bw) + (t & 3);
  UNROLL for (int n = 0; n < NB; ++n) { const float2 b = ldb(p + n * 4); UNROLL for (int g = 0; g < TG; ++g) { acc[g][n][0] = acc[g][n][2] = b.x; acc[g][n][1] = acc[g][n][3] = b.y; } }
}

// the weight stream of a warp: w = position (uint4, offset by the thread). rot: every warp starts the loops over chunks at another chunk, so
// that the warps of an SM fetch different parts of a matrix at the same time (the first touch of a group costs the latency of the L2 cache)
struct WS {
  const uint4* w; int t; int rot;
  DFI const float* bias(int groups = 1) { const float* b = reinterpret_cast<const float*>(w - t); w += 32 * groups; return b; }
};

// acc = W a + b, all outputs at once.   Stream: b, W [k][n]
template <int CI, int CO, int TG>
DFI void linear(const uint32_t (&a)[TG][CI][2], WS& s, float (&acc)[TG][CO][4]) { set_bias<TG, CO>(s.bias(), s.t, acc); lin<CI / 2, CO>(a, s.w, acc); }

}  // namespace sa
