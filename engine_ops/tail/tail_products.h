// 8-bit matrix products with ONE ACTIVATION STEP PER CELL FOUND AT RUN TIME (no calibration ranges, nothing clips).
//   first layers : inputs (x | y) of a cell -> s8 with step max / 127; hidden values after the ReLU -> u8 with step max / 255; weights s8, one step per output
//   Every sum is an exact int32 started at 1.5 * 2^23 (read back as a float without a conversion); the tool that prepares the graph keeps |sum| < 2^22.
// Channel order of the tokens and of the hidden layers: tail_tokens.h
#pragma once
#include "tail_io.h"

namespace sa {

DFI void mmau(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// address of a weight group (512 bytes, + 16 t). Board: all weights lie in shared memory. ST_STAGE (desktop GPUs, too little shared memory): the weights stay in
// global memory and every group passes through a staging area of the warp (for correctness tests, not for speed)
#ifdef ST_STAGE
struct WA { const char* p; uint32_t st; };
DFI WA operator+(WA a, int o) { return WA{a.p + o, a.st}; }
DFI void ldg4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, WA a) {
  const uint4 v = ldw(reinterpret_cast<const uint4*>(a.p)); __syncwarp();
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a.st), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); __syncwarp(); ldm4(r0, r1, r2, r3, a.st); __syncwarp();
}
#define ST_SHARED_GROUPS(NCONST, NALL) (NCONST)
#define ST_WADDR(wt, sh, NCONST) (WA{reinterpret_cast<const char*>((wt) + (threadIdx.x & 31)), static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + ((NCONST) + (threadIdx.x >> 5)) * 512 + 16 * (threadIdx.x & 31)})
#else
typedef uint32_t WA;
DFI void ldg4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, WA a) { ldm4(r0, r1, r2, r3, a); }
#define ST_SHARED_GROUPS(NCONST, NALL) (NALL)
#define ST_WADDR(wt, sh, NCONST) (static_cast<uint32_t>(__cvta_generic_to_shared(sh)) + 16 * (threadIdx.x & 31))
#endif
// the two token rows a thread owns (r and r + 8 of a group): step s of the 8-bit values, c = -1.5 2^23 s, inv = 1 / s as fp16
// (s is stored divided by 64, the tool that prepares the graph multiplies the constants k by 64: sum x s has to fit into fp16)
struct Rows { half2 inv[2]; float s[2], c[2]; };
constexpr float ST_SC = 1.f / 64.f;
DFI Rows row_steps(half2 m0, half2 m1, float lev) {
  half2 m = __hmax2(h2(__byte_perm(u2(m0), u2(m1), 0x5410u)), h2(__byte_perm(u2(m0), u2(m1), 0x7632u)));
  m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2)));
  const float a[2] = {__low2float(m), __high2float(m)}; Rows r;
  UNROLL for (int i = 0; i < 2; ++i) { const half v = __float2half(lev * rcp(fmaxf(a[i], 0.004f))); r.inv[i] = __half2half2(v); r.s[i] = rcp(__half2float(v)) * ST_SC; r.c[i] = r.s[i] * -12582912.f; }
  return r;
}
DFI uint32_t q_s8(uint32_t a, uint32_t b, half2 inv) { const half2 m = hc2(1536.f); return __byte_perm(u2(__hfma2(h2(a), inv, m)), u2(__hfma2(h2(b), inv, m)), 0x6420u); }
DFI uint32_t q_u8(uint32_t a, uint32_t b, half2 inv) { const half2 m = hc2(1024.f); return __byte_perm(u2(__hmax2(__hfma2(h2(a), inv, m), m)), u2(__hmax2(__hfma2(h2(b), inv, m), m)), 0x6420u); }      // with the ReLU
DFI half2 habs2(uint32_t v) { return h2(v & 0x7fff7fffu); }
// sums for NC output blocks n0 .. of KQ operands (32 inputs each); w = shared address of the matrix + 16 t, ST = output groups (of 16) per k
template <bool U, int KQ, int NC, int ST, int TG, int KA>
DFI void prod8(const uint32_t (&a)[TG][KA][4], WA w, int n0, int (&d)[TG][NC][4]) {
  static_assert(KQ <= KA && NC % 2 == 0, "sizes");
  UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int n = 0; n < NC; ++n) d[g][n][0] = d[g][n][1] = d[g][n][2] = d[g][n][3] = MAGIC;
  UNROLL for (int k = 0; k < KQ; ++k) UNROLL for (int n = 0; n < NC; n += 2) {
    uint32_t c0, c1, c2, c3; ldg4(c0, c1, c2, c3, w + (k * ST + (n0 + n) / 2) * 512);
    UNROLL for (int g = 0; g < TG; ++g) {
      if constexpr (U) { mmau(d[g][n], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], c0, c1); mmau(d[g][n + 1], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], c2, c3); }
      else { mmaq(d[g][n], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], c0, c1); mmaq(d[g][n + 1], a[g][k][0], a[g][k][1], a[g][k][2], a[g][k][3], c2, c3); }
    }
  }
}
// fp16 products of KH operands with 16 inputs each: acc[g][n][0..3] += , n < NC output blocks; ST = output groups per k
template <int KH, int NC, int ST, int TG, int KA>
DFI void prodh(const uint32_t (&a)[TG][KA][2], WA w, float (&acc)[TG][NC][4]) {
  UNROLL for (int k = 0; k < KH; ++k) UNROLL for (int n = 0; n < NC; n += 2) {
    uint32_t b0, b1, b2, b3; ldg4(b0, b1, b2, b3, w + (k * ST + n / 2) * 512);
    UNROLL for (int g = 0; g < TG; ++g) { mma(acc[g][n], a[g][2 * k][0], a[g][2 * k][1], a[g][2 * k + 1][0], a[g][2 * k + 1][1], b0, b1); mma(acc[g][n + 1], a[g][2 * k][0], a[g][2 * k][1], a[g][2 * k + 1][0], a[g][2 * k + 1][1], b2, b3); }
  }
}
// constants of an output block {k, b} as fp16 pairs, read where they are used (plain loads are moved to the front of the loop by the compiler and eat the registers)
struct KB { half2 k, b; };
DFI KB ldk(uint32_t a) { uint32_t x, y; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(x), "=r"(y) : "r"(a)); return KB{h2(x), h2(y)}; }
// k (sum x step) + b of two neighbouring output channels as fp16; d, e = sums, row hf
DFI half2 fin2(int d, int e, const Rows& r, int hf, const KB& v) { return __hfma2(h2(pk(fmaf(__int_as_float(d), r.s[hf], r.c[hf]), fmaf(__int_as_float(e), r.s[hf], r.c[hf]))), v.k, v.b); }
// hidden layer: h[g][n][hf] = k (sum) step + b as fp16 pairs (before the ReLU), NC output blocks at a time; kb = shared address of {k, b} per output block, thread j
template <int KQ, int HB, int NC, int TG, int KA>
DFI void hidden8(const uint32_t (&a)[TG][KA][4], const Rows (&rs)[TG], WA w, uint32_t kb, uint32_t (&h)[TG][HB][2]) {
  UNROLL for (int n0 = 0; n0 < HB; n0 += NC) {
    int d[TG][NC][4]; prod8<false, KQ, NC, HB / 2>(a, w, n0, d);
    UNROLL for (int n = 0; n < NC; ++n) {
      const KB v = ldk(kb + (n0 + n) * 32);
      UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) h[g][n0 + n][hf] = u2(fin2(d[g][n][2 * hf], d[g][n][2 * hf + 1], rs[g], hf, v));
    }
  }
}
// hidden values -> ReLU -> u8 operands with one step per cell over all HB blocks
template <int HB, int TG>
DFI void quant8(const uint32_t (&h)[TG][HB][2], uint32_t (&q)[TG][HB / 4][4], Rows (&rh)[TG]) {
  UNROLL for (int g = 0; g < TG; ++g) {
    half2 m[2] = {h2(h[g][0][0]), h2(h[g][0][1])};
    UNROLL for (int n = 1; n < HB; ++n) UNROLL for (int hf = 0; hf < 2; ++hf) m[hf] = __hmax2(m[hf], h2(h[g][n][hf]));
    rh[g] = row_steps(m[0], m[1], 255.f);
    UNROLL for (int n = 0; n < HB; n += 2) UNROLL for (int hf = 0; hf < 2; ++hf) q[g][n >> 2][(n & 2) + hf] = q_u8(h[g][n][hf], h[g][n + 1][hf], rh[g].inv[hf]);
  }
}
// z += W2 relu(W1 a + b1) with the hidden channels in chunks of HC blocks, each chunk in u8 with its own step per cell (z = fp16 pairs, OB output blocks; b2 is in z already)
//   w1 [k][HB / 2], w2 [k][OB / 2] groups; kb1, kb2 = shared addresses of {k, b} per output block, thread j; OC = output blocks at a time
template <int KQ, int HB, int HC, int OB, int OC, int TG, int KA>
DFI void mlp8(const uint32_t (&a)[TG][KA][4], const Rows (&rs)[TG], WA w1, WA w2, uint32_t kb1, uint32_t kb2, uint32_t (&z)[TG][OB][2]) {
  static_assert(HC % 4 == 0 && HB % HC == 0, "sizes");
  CHUNKS for (int ch = 0; ch < HB / HC; ++ch) {
    uint32_t q[TG][HC / 4][4]; Rows rh[TG];
    {
      int d[TG][HC][4]; prod8<false, KQ, HC, HB / 2>(a, w1, ch * HC, d);
      uint32_t h[TG][HC][2]; half2 m[TG][2];
      UNROLL for (int n = 0; n < HC; ++n) {
        const KB v = ldk(kb1 + (ch * HC + n) * 32);
        UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { const half2 x = fin2(d[g][n][2 * hf], d[g][n][2 * hf + 1], rs[g], hf, v); h[g][n][hf] = u2(x); m[g][hf] = n ? __hmax2(m[g][hf], x) : x; }
      }
      UNROLL for (int g = 0; g < TG; ++g) {
        rh[g] = row_steps(m[g][0], m[g][1], 255.f);
        UNROLL for (int n = 0; n < HC; n += 2) UNROLL for (int hf = 0; hf < 2; ++hf) q[g][n >> 2][(n & 2) + hf] = q_u8(h[g][n][hf], h[g][n + 1][hf], rh[g].inv[hf]);
      }
    }
    UNROLL for (int n0 = 0; n0 < OB; n0 += OC) {
      int d[TG][OC][4]; prod8<true, HC / 4, OC, OB / 2>(q, w2 + ch * (HC / 4) * (OB / 2) * 512, n0, d);
      UNROLL for (int n = 0; n < OC; ++n) {
        KB v = ldk(kb2 + (n0 + n) * 32);
        UNROLL for (int g = 0; g < TG; ++g) UNROLL for (int hf = 0; hf < 2; ++hf) { v.b = h2(z[g][n0 + n][hf]); z[g][n0 + n][hf] = u2(fin2(d[g][n][2 * hf], d[g][n][2 * hf + 1], rh[g], hf, v)); }
      }
    }
  }
}
// internal tensor Q8S: 8-bit values in TensorRT's order C/32 HW32 [N][4][H][W][32], then one fp32 step per cell [N][H][W]
enum { Q8S = 5 };
template <typename F>
DFI void store_q8s(F h, char* p, float* st, int HW, int j) {          // h(n) = fp16 pair of block n = 0 .. 15 of the thread; p = address of the thread's first word of the cell
  half2 m = h2(0u); UNROLL for (int n = 0; n < 16; ++n) m = __hmax2(m, habs2(h(n)));
  m = __hmax2(m, h2(sx(u2(m), 1))); m = __hmax2(m, h2(sx(u2(m), 2))); const half v = __float2half(127.f * rcp(fmaxf(fmaxf(__low2float(m), __high2float(m)), 0.004f))); const half2 inv = __half2half2(v);
  UNROLL for (int k = 0; k < 8; ++k) *reinterpret_cast<uint32_t*>(p + Word<I8C32>::off(k, HW)) = q_s8(h(2 * k), h(2 * k + 1), inv);
  if (!j) *st = rcp(__half2float(v));
}
template <int OB, int TG>
DFI void bias8(uint32_t kb, uint32_t (&z)[TG][OB][2]) { UNROLL for (int n = 0; n < OB; ++n) { const KB v = ldk(kb + n * 32); UNROLL for (int g = 0; g < TG; ++g) z[g][n][0] = z[g][n][1] = u2(v.b); } }

}  // namespace sa
