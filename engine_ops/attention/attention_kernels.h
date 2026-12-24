// The multi-resolution transformer of the trunk (levels 1-3) as kernels, full and half column width.
//   inputs  z0 [N,64,56,128] (pyramid level 0), z1 [N,64,28,64] (level 1), z2 [N,128,14,W2], z3 [N,128,7,W3];  level 1 of the transformer has W1 columns
//           full form (shipped network): W1 = 64, W2 = 32, W3 = 16;   half-column form (T1S1): 32, 16, 8;   (OTS1): 64, 16, 8
//   E1: z1 <- fusion(mean of z1's column pairs (half form), conv(mean of z0)); attention block enc_attn1                  -> t1e [N,64,28,W1]
//   E2: z2 <- fusion(z2, conv(mean of t1e)); enc_attn2                                                                     -> t2e [N,128,14,W2]
//   G0: z3 <- fusion(z3, conv(mean 2 x 2 of t2e)); keys + values of the first cross attention                              -> state, kv
//   G1..G4: one block of level 3 each (cross attention, ffn, self attention, ffn), keys + values of the next cross attention; the last one: conv of up_conv2 -> t3u
//   D2: z2 <- fusion(t2e, up (t3u)); dec_attn2; conv of up_conv1                                                           -> t2u [N,64,14,W2]
//   D1: z1 <- fusion(t1e, up (t2u)); dec_attn1; conv of up_conv0                                                           -> t1u [N,64,28,W1]
//   TOP: fusion(z0, up (t1u))  (up_concat0)  -> the transformer's output [N,64,56,128]     or  U0: up (t1u) -> the second input of up_concat0
// (a 1 x 1 convolution and the bilinear upsampling commute: the weights of the upsampling sum to 1)
// Level 3 uses one thread block per VIEW (8 views on the 8 SMs of the board); the views exchange keys / values through global memory between launches.
#pragma once
#include "attention_device.h"
#ifndef M1
#define M1 2            // level 1: 16 M1 tokens per warp
#endif
#ifndef HB1
#define HB1 4           // blocks of hidden channels per chunk: feed-forward / keys / values of level 1
#endif
#ifndef HF1
#define HF1 2           // ... of the fusions with 64 channels
#endif
#ifndef HB2
#define HB2 4           // level 2
#endif
#ifndef HF2
#define HF2 4
#endif
#ifndef HB3
#define HB3 8           // level 3
#endif
#ifndef CH3
#define CH3 4
#endif
#ifndef MT
#define MT 2            // tokens / 16 per warp of the fusion at level 0
#endif
#ifndef HT0
#define HT0 2
#endif
// register limits: __maxnreg__(n) if a number is given (RE1, RE2, RD2, RD1, RL3, RFU, RLI), else launch bounds only
#define LB_(n) __launch_bounds__(n)
#define REG_E1(n) LB_(n)
#define REG_E2(n) LB_(n)
#define REG_D2(n) LB_(n)
#define REG_D1(n) LB_(n)
#define REG_L3(n) __launch_bounds__(n, 1)
#define REG_FU(n) LB_(n)
#define REG_LI(n) LB_(n)
namespace sf {

template <int F0, int F1, int W>
__global__ REG_E1(4 * W / M1) void k_e1(const void* p0, const void* p1, void* out, float s0, float s1, const uint4* wt, int pairs) {
  constexpr int CB = 8, M = M1, H = ROWS1, WPV = W / (16 * M), TP = W / 16;
  extern __shared__ __align__(16) u32 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, v = w / WPV, tp = (w % WPV) * M, row = blockIdx.x % H, img = blockIdx.x / H + v * pairs;
  kstart(blockIdx.x >= 8 && blockIdx.x < 16);
  fetch_weights(wt, sz_lin(64, 64) + sz_fus(64) + sz_blk(64)); WS s{wt + t, t}; float z[M][CB][4];
  {
    u32 c[M][CB][4];
    { u32 a[M][CB / 2][4]; load_mean<F0, M, CB, 2, 128 / W>(p0, img, ROWS0, 128, row, 16 * tp, t, s0, a); float d[M][CB][4]; linear<M, CB / 2, CB>(a, s, d); pack<M, CB, CB>(d, c, CB / 2); }
    load_mean<F1, M, CB, 1, 64 / W>(p1, img, H, 64, row, 16 * tp, t, s1, c);
    fusion<M, CB, HF1>(c, s, z);
  }
  block_cs<M, CB, 4, 4, HB1, W / 8, TP>(z, s, sha(sh), v, tp);
  store<F16, M, CB>(out, img, H * W, row * W + 16 * tp, t, 1.f, z);
}

template <int F2, int W1, int W>
__global__ REG_E2(4 * W) void k_e2(const void* t1e, const void* p2, void* out, float s2, const uint4* wt, int pairs) {
  constexpr int CB = 16, M = 1, H = ROWS2, WPV = W / 16, TP = W / 16;
  extern __shared__ __align__(16) u32 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, v = w / WPV, tp = w % WPV, row = blockIdx.x % H, img = blockIdx.x / H + v * pairs;
  kstart(blockIdx.x >= 8 && blockIdx.x < 16);
  fetch_weights(wt, sz_lin(64, 128) + sz_fus(128) + sz_blk(128)); WS s{wt + t, t}; float z[M][CB][4];
  {
    u32 c[M][CB][4];
    { u32 a[M][CB / 4][4]; load_mean<F16, M, CB / 2, 2, W1 / W>(t1e, img, ROWS1, W1, row, 16 * tp, t, 1.f, a); linear<M, CB / 4, CB>(a, s, z); pack<M, CB, CB>(z, c, CB / 2); }
    load_mean<F2, M, CB, 1, 1>(p2, img, H, W, row, 16 * tp, t, s2, c);
    fusion<M, CB, HF2>(c, s, z);
  }
  block_cs<M, CB, 4, 4, HB2, W / 8, TP>(z, s, sha(sh), v, tp);
  store<F16, M, CB>(out, img, H * W, row * W + 16 * tp, t, 1.f, z);
}

// level 3: T = 7 W tokens per view (9 W with 72 rows, rows.h), WPV warps (the last one half empty for 7 rows and W = 8)
__host__ __device__ constexpr int wpv3(int W) { return (ROWS3 * W + 15) / 16; }
template <int F3, int W>
__global__ REG_L3(32 * wpv3(W)) void k_g0(const void* t2e, const void* p3, void* state, void* kv, float s3, const uint4* wt) {
  constexpr int CB = 16, M = 1, WPV = wpv3(W);
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, img = blockIdx.x; const bool half = ROWS3 * W % 16 && w == WPV - 1;
  fetch_weights(wt, sz_lin(128, 128) + sz_fus(128) + sz_kv(128)); WS s{wt + t, t}; float z[M][CB][4];
  {
    u32 c[M][CB][4];
    { u32 a[M][CB / 2][4]; load_mean<F16, M, CB, 2, 2>(t2e, img, ROWS2, 2 * W, 0, 16 * w, t, 1.f, a, 0, half); linear<M, CB / 2, CB>(a, s, z); pack<M, CB, CB>(z, c, CB / 2); }
    load_mean<F3, M, CB, 1, 1>(p3, img, ROWS3, W, 0, 16 * w, t, s3, c, 0, half);
    fusion<M, CB, HF2>(c, s, z);
  }
  save_z<M, CB>(state, img * WPV + w, t, z);
  u32 a[M][CB / 2][4]; ln_pack<M, CB>(z, a);
  put_kv<M, CB, HB3>(a, s, GlMem(static_cast<char*>(kv) + static_cast<size_t>(img) * kv_bytes(CB, WPV), CB, WPV, t), w);
}
template <int W, bool LAST>
__global__ REG_L3(32 * wpv3(W)) void k_g1(const void* state, const void* kv, void* state_out, void* kv_out, const uint4* wt, int pairs) {
  constexpr int CB = 16, M = 1, WPV = wpv3(W), NB = ROWS3 * W / 8, KG = kv_bytes(CB, 1) / 512;
  extern __shared__ __align__(16) u32 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, img = blockIdx.x, other = (img + pairs) % (2 * pairs); const u32 b = sha(sh);
  fetch_weights(wt, LAST ? sz_blk(128) - sz_kv(128) + sz_lin(128, 128) : sz_blk(128));
  // keys / values of the other view -> shared memory
  { const uint4* q = reinterpret_cast<const uint4*>(static_cast<const char*>(kv) + static_cast<size_t>(other) * kv_bytes(CB, WPV)) + w * KG * 32 + t; ROLL for (int i = 0; i < KG; i += 4) { UNROLL for (int j = 0; j < 4; ++j) { const uint4 x = ldw(q + (i + j) * 32); sts4(b + (w * KG + i + j) * 512 + 16 * t, x.x, x.y, x.z, x.w); } } }
  float z[M][CB][4]; load_z<M, CB>(state, img * WPV + w, t, z); WS s{wt + t, t};
  __syncthreads();
  { u32 a[M][CB / 2][4]; ln_pack<M, CB>(z, a); attend<M, CB, 2, CH3, NB, WPV>(a, s, b, z, NoPE{}); }
  __syncthreads();
  ffn<M, CB, HB3>(z, s);
  { u32 a[M][CB / 2][4]; ln_pack<M, CB>(z, a); put_kv<M, CB, HB3>(a, s, ShMem(b, CB, WPV, t), w); __syncthreads(); attend<M, CB, 2, CH3, NB, WPV>(a, s, b, z, NoPE{}); }
  ffn<M, CB, HB3>(z, s);
  if (!LAST) {
    save_z<M, CB>(state_out, img * WPV + w, t, z);
    u32 a[M][CB / 2][4]; ln_pack<M, CB>(z, a); put_kv<M, CB, HB3>(a, s, GlMem(static_cast<char*>(kv_out) + static_cast<size_t>(img) * kv_bytes(CB, WPV), CB, WPV, t), w);
  } else {
    u32 a[M][CB / 2][4]; pack<M, CB, CB / 2>(z, a); linear<M, CB / 2, CB>(a, s, z); store<F16, M, CB>(state_out, img, ROWS3 * W, 16 * w, t, 1.f, z, ROWS3 * W % 16 && w == WPV - 1);
  }
}

template <int W3, int W>
__global__ REG_D2(4 * W) void k_d2(const void* t2e, const void* t3u, void* out, const uint4* wt, int pairs) {
  constexpr int CB = 16, M = 1, H = ROWS2, WPV = W / 16, TP = W / 16;
  extern __shared__ __align__(16) u32 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, v = w / WPV, tp = w % WPV, row = blockIdx.x % H, img = blockIdx.x / H + v * pairs;
  kstart(blockIdx.x >= 8 && blockIdx.x < 16);
  fetch_weights(wt, sz_fus(128) + sz_blk(128) + sz_lin(128, 64)); WS s{wt + t, t}; float z[M][CB][4];
  { u32 c[M][CB][4]; load_mean<F16, M, CB, 1, 1>(t2e, img, H, W, row, 16 * tp, t, 1.f, c); load_up<M, CB, W / W3>(t3u, img, ROWS3, W3, row, 16 * tp, t, c, CB / 2); fusion<M, CB, HF2>(c, s, z); }
  block_cs<M, CB, 4, 4, HB2, W / 8, TP>(z, s, sha(sh), v, tp);
  u32 a[M][CB / 2][4]; pack<M, CB, CB / 2>(z, a); float d[M][CB / 2][4]; linear<M, CB / 2, CB / 2>(a, s, d); store<F16, M, CB / 2>(out, img, H * W, row * W + 16 * tp, t, 1.f, d);
}
template <int W2, int W>
__global__ REG_D1(4 * W / M1) void k_d1(const void* t1e, const void* t2u, void* out, const uint4* wt, int pairs, float* rng, float U) {      // rng != 0: output times U, largest |value| of every warp -> rng
  constexpr int CB = 8, M = M1, H = ROWS1, WPV = W / (16 * M), TP = W / 16;
  extern __shared__ __align__(16) u32 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, v = w / WPV, tp = (w % WPV) * M, row = blockIdx.x % H, img = blockIdx.x / H + v * pairs;
  kstart(blockIdx.x >= 8 && blockIdx.x < 16);
  fetch_weights(wt, sz_fus(64) + sz_blk(64) + sz_lin(64, 64)); WS s{wt + t, t}; float z[M][CB][4];
  { u32 c[M][CB][4]; load_mean<F16, M, CB, 1, 1>(t1e, img, H, W, row, 16 * tp, t, 1.f, c); load_up<M, CB, W / W2>(t2u, img, ROWS2, W2, row, 16 * tp, t, c, CB / 2); fusion<M, CB, HF1>(c, s, z); }
  block_cs<M, CB, 4, 4, HB1, W / 8, TP>(z, s, sha(sh), v, tp);
  u32 a[M][CB / 2][4]; pack<M, CB, CB / 2>(z, a); linear<M, CB / 2, CB>(a, s, z);
  if (rng) { UNROLL for (int m = 0; m < M; ++m) UNROLL for (int n = 0; n < CB; ++n) UNROLL for (int i = 0; i < 4; ++i) z[m][n][i] *= U; const float mx = warp_range<M, CB>(z); if (t == 0) rng[blockIdx.x * (blockDim.x >> 5) + w] = mx; }
  store<F16, M, CB>(out, img, H * W, row * W + 16 * tp, t, 1.f, z);
}

// fusion(z0, up x (2, R) (t)) of the fine grid H x W: warps of 16 M consecutive cells of a row, 4 warps per thread block
template <int F0, int FO, int M, int CB, int HB, int R>
__global__ REG_FU(128) void k_fuse(const void* z0, const void* tl, void* out, float s0, float so, const uint4* wt, int H, int W) {
  const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), WR = W / (16 * M), row = u / WR, img = row / H, y = row % H, x = (u % WR) * 16 * M;
  u32 c[M][CB][4]; float z[M][CB][4]; fetch_weights(wt, sz_fus(8 * CB)); WS s{wt + t, t};
  load_mean<F0, M, CB, 1, 1>(z0, img, H, W, y, x, t, s0, c); load_up<M, CB, R>(tl, img, H / 2, W / R, y, x, t, c, CB / 2);
  fusion<M, CB, HB>(c, s, z);
  store<FO, M, CB>(out, img, H * W, y * W + x, t, so, z);
}
// 1 x 1 convolution at the coarse level (the projection of an upsampling): warps of 16 M consecutive cells
template <int FI, int M, int CI, int CO>
__global__ REG_LI(128) void k_lin(const void* in, void* out, float si, const uint4* wt, int H, int W) {
  const int t = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), HW = H * W, img = u / (HW / (16 * M)), pos = (u % (HW / (16 * M))) * 16 * M;
  u32 a[M][CI / 2][4]; load_mean<FI, M, CI, 1, 1>(in, img, H, W, 0, pos, t, si, a); WS s{wt + t, t}; float o[M][CO][4]; linear<M, CI / 2, CO>(a, s, o); store<F16, M, CO>(out, img, HW, pos, t, 1.f, o);
}

// ------------------------------------------------------------------------------------------------ pyramid, level 3 (7 x W cells, self attention, the first two blocks with the position term)
// x = the output of enc2 [N,128,14,2 W]: mean 2 x 2 + conv (down_conv2) -> 4 blocks -> level-3 output z3; conv (up_conv2) of it -> t3 (fp16, for the fusion of level 2)
// FULLP = false: x = the output of down_conv2 [N,128,7,W], z3 only.      Stream: [down_conv2], blocks (position tables first), [up_conv2]
constexpr int PE_G = ROWS3 > 8 ? 7 : 6;                                              // groups of the position tables of a block: rx [32][64 bytes] (2 W - 1 used), ry [16][64 bytes] (13 used), [24] with 9 rows (17 used)
template <int FI, int FO, int W, bool FULLP>
__global__ REG_L3(32 * wpv3(W)) void k_pyr3(const void* in, void* z3, void* t3, float si, float so, const uint4* wt) {
  constexpr int CB = 16, M = 1, WPV = wpv3(W), NB = ROWS3 * W / 8;
  extern __shared__ __align__(16) u32 sh[];
  const int t = threadIdx.x & 31, w = threadIdx.x >> 5, img = blockIdx.x; const bool half = ROWS3 * W % 16 && w == WPV - 1; const u32 b = sha(sh);
  fetch_weights(wt, 2 * PE_G * 512 + 2 * sz_blk(128) + (FULLP ? 2 * sz_lin(128, 128) : 0)); WS s{wt + t, t}; float z[M][CB][4];
  if constexpr (FULLP) { u32 a[M][CB / 2][4]; load_mean<FI, M, CB, 2, 2>(in, img, ROWS2, 2 * W, 0, 16 * w, t, si, a, 0, half); linear<M, CB / 2, CB>(a, s, z); }
  else { u32 a[M][CB / 2][4]; load_mean<FI, M, CB, 1, 1>(in, img, ROWS3, W, 0, 16 * w, t, si, a, 0, half); UNROLL for (int n = 0; n < CB; ++n) { upk(a[0][n >> 1][2 * (n & 1)], z[0][n][0], z[0][n][1]); upk(a[0][n >> 1][2 * (n & 1) + 1], z[0][n][2], z[0][n][3]); } }
  ROLL for (int bl = 0; bl < 2; ++bl) {
    const uint4* pt = s.bias(PE_G);
    { u32 a[M][CB / 2][4]; ln_pack<M, CB>(z, a); put_kv<M, CB, HB3>(a, s, ShMem(b, CB, WPV, t), w); __syncthreads(); attend<M, CB, 2, CH3, NB, WPV>(a, s, b, z, PE7<W>{pt, pt + 32 * 4, t, 16 * w}); __syncthreads(); }
    ffn<M, CB, HB3>(z, s);
  }
  ROLL for (int bl = 0; bl < 2; ++bl) att_ffn<M, CB, 2, CH3, HB3, NB, WPV>(z, s, b, b, w);
  store<FO, M, CB>(z3, img, ROWS3 * W, 16 * w, t, so, z, half);
  if constexpr (FULLP) { u32 a[M][CB / 2][4]; pack<M, CB, CB / 2>(z, a); linear<M, CB / 2, CB>(a, s, z); store<F16, M, CB>(t3, img, ROWS3 * W, 16 * w, t, 1.f, z, half); }
}

}  // namespace sf
