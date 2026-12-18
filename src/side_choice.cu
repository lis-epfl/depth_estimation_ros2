// Refinement 4's learned side choice at F7's d2s up-head (round 33 "C7"; see include/depth_estimation_ros2/side_choice.h). Port of
// design_r33/learn/plugin_ls33z.py (form R33LS2_a, clf, margin 0.4, wide gate 1.3, directional veto v8t0.5b0, soft nearer margin 0.85)
// with design_r33/learn/side33.py / side33b.py: the formulas follow those files (float32; image features from the fp16 engine input;
// encoder features stored as fp16; the MLP's input standardisation folded into its first layer).
// Kernels per set (all on the caller's stream, CUDA-graph safe):
//   sc_head_kernel    every run pixel: C5 head output; lists the wide-gated valid pixels; marks the detector tiles the veto reads
//   (frf_detect: the protection detector on the tiles with a rule candidate or a mark)
//   sc_mark_kernel       listed pixels: side values (record), marks the 32 x 8 tiles whose encoder features the cues read
//   sc_encode_kernel     marked tiles of both views: the stage's encoder (weights and the tile's input in shared memory)
//   sc_cells_kernel      every coarse cell: mean colour of its 8 x 8 fine block
//   sc_feat_*_kernel     listed pixels: the 55 classifier inputs (head + colour, ASW costs, encoder cosines; feature-major buffer)
//   (sc_features: the steps above; the protection detector can run on another stream meanwhile)
//   sc_sat_row_kernel    row prefix sums of the detector's veto mask (window tests by row differences)
//   sc_decide_kernel     listed pixels: MLP 55 -> 32 -> 32 -> 3 (weights in shared memory), margin rule, directional veto, new head output
// S2M2-derived pipeline: CC BY-NC 4.0.
#include "depth_estimation_ros2/side_choice.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

thread_local std::string g_err;
int Fail(const std::string& m) {
  g_err = m;
  return -1;
}

constexpr int kK = 55, kHid = 32, kOut = 3;
constexpr int kNW = 2 * kK + kHid * kK + kHid + kHid * kHid + kHid + kOut * kHid + kOut;   // 3057 floats in the file
constexpr int kEncC = 16, kEncW = kEncC * 4 * 9 + kEncC + kEncC * kEncC + kEncC;          // 864 floats (grey encoder, C 16)
constexpr int kFeat = kK + 1;                                                              // debug record: 55 features + argmax gain
constexpr int kRec = 10;                                                                   // per listed pixel: values of bg / fg / mix
constexpr int kTY = 16, kTX = 32;                                                          // the protection detector's tiles (fine_refine.cu)
constexpr int kEX = 32, kEY = 8;                                                           // encoder tiles

// Device weights (sc_create; read into shared memory by the kernels, float4-aligned rows):
//   encoder: W0 [16][36] (input s 9 + dy 3 + dx), b0 [16], W2 [16][16], b2 [16]
//   MLP:     W0 [32][56] (55 inputs + a zero column; the input standardisation folded in), b0 [32], W1 [32][32], b1 [32], W2 transposed
//            [32][4] (3 classes + a zero column), b2 [4]
constexpr int kEW0 = 0, kEB0 = kEW0 + 16 * 36, kEW2 = kEB0 + 16, kEB2 = kEW2 + 256, kEncS = kEB2 + 16;            // 864 floats
constexpr int kKP = 56;
constexpr int kMW0 = 0, kMB0 = kMW0 + kHid * kKP, kMW1 = kMB0 + kHid, kMB1 = kMW1 + kHid * kHid, kMW2 = kMB1 + kHid, kMB2 = kMW2 + 4 * kHid,
              kMlpS = kMB2 + 4;                                                                                    // 3076 floats

struct ScCfg {
  float gate_ratio, gate_diff, live, wratio, wdiff, mg[3], veto_thr, soft_nearer, mask_thr;
  int veto_r, veto_rb;
};

struct ScHandle {
  int runs = 0, H = 0, W = 0, np = 0, nb = 0;
  ScCfg cfg{};
  int* list = nullptr;        // [1 + np] count, run pixel indices (wide-gated valid)
  uint8_t* need = nullptr;    // [2][runs][TEY][TEX] encoder tiles (32 x 8 run pixels) the cues read (cleared by sc_encode_kernel)
  __half* fl = nullptr;       // [np][16]
  __half* fr = nullptr;       // [np][16] (x vr)
  float* cc = nullptr;        // [runs][H/4][W/4][3]
  int* sat = nullptr;         // [runs][H + 1][W + 1]
  float* rec = nullptr;       // [kRec][np]: dbg, dfg, dmx, obg, ofg, omx, cbg, cfg, cmx, default
  float* feat = nullptr;      // [kK][np]
  uint8_t* code = nullptr;    // [np]
  uint8_t* vtile = nullptr;   // [runs][TY][TX] detector tiles the veto reads
  float* enc = nullptr;       // [kEncS] encoder weights
  float* mlp = nullptr;       // [kMlpS] MLP weights
  float* dbg = nullptr;       // [np][kFeat] (sc_keep_features)
  bool keep = false;
  std::string desc;
};

__device__ __forceinline__ float lratio(float a, float b) {   // side33's lr(a, b) = clamp(log(max(a, 1e-3) / max(b, 1e-3)), -3, 3)
  return fminf(fmaxf(logf(fmaxf(a, 1e-3f) / fmaxf(b, 1e-3f)), -3.f), 3.f);
}

// One sub-pixel of the deployed head (4 live taps; tap t = 2 ta + tb = cell (i + qa + ta - 1, j + qb + tb - 1), replicate border).
struct Px4 {
  float e[4], d[4], o[4], c[4];
  float dmax, dmin;
  bool gate, wgate;
  int T0;                    // research 9-tap index of tap 0 (taps 0..3 -> T0, T0 + 1, T0 + 3, T0 + 4)
};
__device__ __forceinline__ void head4(int RH, int RW, const float* __restrict__ lg, const float* __restrict__ x3, int n, int y, int x,
                                      const ScCfg& cf, Px4& P) {
  const int h = RH >> 2, w = RW >> 2, i = y >> 2, j = x >> 2, a = y & 3, b = x & 3;
  const int qa = a >> 1, ra = a & 1, qb = b >> 1, rb = b & 1, q = 2 * qa + qb, r = 2 * ra + rb;
  const size_t hw = static_cast<size_t>(h) * w;
  const float* L = lg + static_cast<size_t>(n) * 64 * hw + static_cast<size_t>(i) * w + j;
  const float* X = x3 + static_cast<size_t>(n) * 3 * hw;
  float l[4], mx = -1e30f;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    l[t] = L[static_cast<size_t>((t * 4 + r) * 4 + q) * hw]; mx = fmaxf(mx, l[t]);
    const int ci = min(max(i + qa + (t >> 1) - 1, 0), h - 1), cj = min(max(j + qb + (t & 1) - 1, 0), w - 1);
    const size_t o = static_cast<size_t>(ci) * w + cj;
    P.d[t] = X[o]; P.o[t] = X[hw + o]; P.c[t] = X[2 * hw + o];
  }
  float se = 0.f;
#pragma unroll
  for (int t = 0; t < 4; ++t) { P.e[t] = expf(l[t] - mx); se += P.e[t]; }
#pragma unroll
  for (int t = 0; t < 4; ++t) P.e[t] /= se;
  float dmax = -1e9f, dmin = 1e9f;
#pragma unroll
  for (int t = 0; t < 4; ++t)
    if (P.e[t] > cf.live) { dmax = fmaxf(dmax, P.d[t]); dmin = fminf(dmin, P.d[t]); }
  P.dmax = dmax; P.dmin = dmin;
  P.gate = (dmax - dmin > cf.gate_diff) && (dmax >= cf.gate_ratio * fmaxf(dmin, 1e-3f));
  P.wgate = (dmax - dmin > cf.wdiff) && (dmax >= cf.wratio * fmaxf(dmin, 1e-3f)) && isfinite(dmax) && isfinite(dmin);
  P.T0 = 3 * qa + qb;
}
// the side split on the 4 live taps (dead taps: weight 0)
struct Side4 {
  float mid, mf, mb, wf[4], wb[4];
};
__device__ __forceinline__ void sides4(const Px4& P, Side4& S) {
  S.mid = sqrtf(fmaxf(P.dmax, 1e-3f) * fmaxf(P.dmin, 1e-3f));
  float mf = 0.f, mb = 0.f;
#pragma unroll
  for (int t = 0; t < 4; ++t) { if (P.d[t] >= S.mid) mf += P.e[t]; else mb += P.e[t]; }
  S.mf = mf; S.mb = mb;
  const float df = fmaxf(mf, 1e-12f), db = fmaxf(mb, 1e-12f);
#pragma unroll
  for (int t = 0; t < 4; ++t) { const bool fg = P.d[t] >= S.mid; S.wf[t] = fg ? P.e[t] / df : 0.f; S.wb[t] = fg ? 0.f : P.e[t] / db; }
}

__device__ __forceinline__ void append(bool take, int idx, int* __restrict__ list) {   // warp-aggregated list append (all lanes call it)
  const unsigned m = __ballot_sync(0xffffffffu, take);
  if (!m) return;
  const int lane = threadIdx.x & 31;
  int base = 0;
  if (lane == __ffs(m) - 1) base = atomicAdd(list, __popc(m));
  base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
  if (take) list[1 + base + __popc(m & ((1u << lane) - 1u))] = idx;
}

// ---------------------------------------------------------------------------------------------------------------- step 1 --
__global__ void __launch_bounds__(256) sc_head_kernel(int RH, int RW, const float* __restrict__ lg, const float* __restrict__ x3,
                                                      const uint8_t* __restrict__ vl, const ScCfg cf, float doff, float* __restrict__ disp,
                                                      float* __restrict__ occ, float* __restrict__ conf, int* __restrict__ list,
                                                      uint8_t* __restrict__ code, uint8_t* __restrict__ vtile, int TY, int TX) {
  const int x = blockIdx.x * 32 + (threadIdx.x & 31), y = blockIdx.y * 8 + (threadIdx.x >> 5), n = blockIdx.z;
  const bool in = x < RW && y < RH;
  const size_t po = static_cast<size_t>(n) * RH * RW + static_cast<size_t>(y) * RW + x;
  bool take = false;
  if (in) {
    Px4 P;
    head4(RH, RW, lg, x3, n, y, x, cf, P);
    float w[4] = {P.e[0], P.e[1], P.e[2], P.e[3]};
    const bool valid = vl[po] != 0;
    if (P.gate) {
      if (valid) {                                                      // C1: the side with the larger mass, renormalised inside it
        Side4 S;
        sides4(P, S);
        const bool mass_fg = S.mf >= S.mb;
#pragma unroll
        for (int t = 0; t < 4; ++t) w[t] = mass_fg ? S.wf[t] : S.wb[t];
      } else {                                                          // as deployed (sph_d2s): one-hot on the heaviest (ties share)
        const float emax = fmaxf(fmaxf(P.e[0], P.e[1]), fmaxf(P.e[2], P.e[3]));
        float cnt = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { w[t] = P.e[t] >= emax ? 1.f : 0.f; cnt += w[t]; }
#pragma unroll
        for (int t = 0; t < 4; ++t) w[t] /= cnt;
      }
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t)
      if (w[t] != 0.f) { s0 += w[t] * P.d[t]; s1 += w[t] * P.o[t]; s2 += w[t] * P.c[t]; }
    disp[po] = (doff != 0.f && s0 > 0.f) ? s0 + doff : s0;
    occ[po] = s1; conf[po] = s2;
    code[po] = 255;
    take = valid && P.wgate;
    if (take) {                                                         // the detector tiles the veto window reads
      const int R = max(cf.veto_r, cf.veto_rb);
      const int ty0 = max(y - R, 0) / kTY, ty1 = min(y + R, RH - 1) / kTY, tx0 = max(x - R, 0) / kTX, tx1 = min(x + R, RW - 1) / kTX;
      for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx) vtile[(n * TY + ty) * TX + tx] = 1;
    }
  }
  append(take, static_cast<int>(po), list);
}

// ------------------------------------------------------------------------------------------------- image helpers --
// lr: [2 runs][H2 / 4][W2 / 4][48] fp16 HWC8, channel = colour * 16 + (fy % 4) * 4 + (fx % 4), value = v * 2 / 255 - 1 (fine grid H2 x W2).
__device__ __forceinline__ void lr_rgb(const __half* __restrict__ lr, int view, int H2, int W2, int fy, int fx, float* c) {
  const __half* p = lr + ((static_cast<size_t>(view) * (H2 >> 2) + (fy >> 2)) * (W2 >> 2) + (fx >> 2)) * 48 + (fy & 3) * 4 + (fx & 3);
  c[0] = __half2float(p[0]); c[1] = __half2float(p[16]); c[2] = __half2float(p[32]);
}

// listed pixels: side values (record) and the encoder pixels the learned-feature cues read
__global__ void sc_mark_kernel(int RH, int RW, const float* __restrict__ lg, const float* __restrict__ x3, const ScCfg cf,
                               const int* __restrict__ list, int np, float* __restrict__ rec, uint8_t* __restrict__ need) {
  const int cnt = list[0];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += gridDim.x * blockDim.x) {
    const int po = list[1 + i], n = po / (RH * RW), rem = po - n * RH * RW, y = rem / RW, x = rem - y * RW;
    Px4 P;
    head4(RH, RW, lg, x3, n, y, x, cf, P);
    Side4 S;
    sides4(P, S);
    float v[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};          // dbg, dfg, dmx, obg, ofg, omx, cbg, cfg, cmx
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      v[0] += S.wb[t] * P.d[t]; v[1] += S.wf[t] * P.d[t]; v[2] += P.e[t] * P.d[t];
      v[3] += S.wb[t] * P.o[t]; v[4] += S.wf[t] * P.o[t]; v[5] += P.e[t] * P.o[t];
      v[6] += S.wb[t] * P.c[t]; v[7] += S.wf[t] * P.c[t]; v[8] += P.e[t] * P.c[t];
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) rec[static_cast<size_t>(k) * np + i] = v[k];
    rec[static_cast<size_t>(9) * np + i] = P.gate ? (S.mf >= S.mb ? 1.f : 0.f) : 2.f;
    const int TEX = (RW + kEX - 1) / kEX, TEY = (RH + kEY - 1) / kEY;
    uint8_t* nl_ = need + static_cast<size_t>(n) * TEY * TEX;                                  // left view tiles
    uint8_t* nr_ = need + (static_cast<size_t>(np / (RH * RW)) + n) * TEY * TEX;              // right view tiles
    auto mark = [&](uint8_t* t, int yy, int xx) { if (xx >= 0 && xx <= RW - 1) t[(yy / kEY) * TEX + xx / kEX] = 1; };
    for (int dy = -1; dy <= 1; ++dy) {
      const int yy = min(max(y + dy, 0), RH - 1);
      for (int dx = -1; dx <= 1; ++dx) {
        const int xx = min(max(x + dx, 0), RW - 1);
        mark(nl_, yy, xx);
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
          const int x0 = static_cast<int>(floorf(static_cast<float>(xx) - (s2 ? v[1] : v[0])));
          mark(nr_, yy, x0); mark(nr_, yy, x0 + 1);
        }
      }
    }
    const int x0 = static_cast<int>(floorf(static_cast<float>(x) - v[2]));
    mark(nr_, y, x0); mark(nr_, y, x0 + 1);
  }
}

// The refinement stage's encoder (FineRefine2.features, grey) on every pixel of the marked 32 x 8 tiles of both views (the tile's grey
// 2 x 2 space-to-depth input + a 1-pixel halo in shared memory): g = mean of the 3 colours of the fine image, channel 2 iy + ix, 3x3 conv
// (4 -> 16, zero padding at the grid border) + ReLU, 1x1 conv (16 -> 16); right features x vr. float32, fp16 storage. Clears the mark.
__global__ void __launch_bounds__(kEX * kEY) sc_encode_kernel(int runs, int RH, int RW, const __half* __restrict__ lr, const uint8_t* __restrict__ vr,
                                                              uint8_t* __restrict__ need, const float* __restrict__ ew, __half* __restrict__ fl,
                                                              __half* __restrict__ fr) {
  const int TEX = gridDim.x, TEY = gridDim.y, view = blockIdx.z / runs, n = blockIdx.z - view * runs;
  uint8_t* flag = need + (static_cast<size_t>(blockIdx.z) * TEY + blockIdx.y) * TEX + blockIdx.x;
  if (!*flag) return;                                                    // (uniform per block)
  __shared__ __align__(16) float sW[kEncS];
  __shared__ float sG[kEY + 2][kEX + 2][4];
  const int x0 = blockIdx.x * kEX, y0 = blockIdx.y * kEY, H2 = 2 * RH, W2 = 2 * RW;
  for (int k = threadIdx.x; k < kEncS; k += blockDim.x) sW[k] = ew[k];
  for (int k = threadIdx.x; k < (kEY + 2) * (kEX + 2) * 4; k += blockDim.x) {
    const int s4 = k & 3, q = k >> 2, ry = q / (kEX + 2), rx = q - ry * (kEX + 2), y = y0 - 1 + ry, x = x0 - 1 + rx;
    float g = 0.f;
    if (y >= 0 && y < RH && x >= 0 && x < RW) {
      float c[3];
      lr_rgb(lr, n + view * runs, H2, W2, 2 * y + (s4 >> 1), 2 * x + (s4 & 1), c);
      g = (c[0] + c[1] + c[2]) / 3.f;
    }
    sG[ry][rx][s4] = g;
  }
  __syncthreads();
  if (threadIdx.x == 0) *flag = 0;
  const int tx = threadIdx.x % kEX, ty = threadIdx.x / kEX, x = x0 + tx, y = y0 + ty;
  if (x >= RW || y >= RH) return;
  float g[36];                                                          // index s 9 + dy 3 + dx
#pragma unroll
  for (int dy = 0; dy < 3; ++dy)
#pragma unroll
    for (int dx = 0; dx < 3; ++dx)
#pragma unroll
      for (int s4 = 0; s4 < 4; ++s4) g[s4 * 9 + dy * 3 + dx] = sG[ty + dy][tx + dx][s4];
  float hd[kEncC];
#pragma unroll
  for (int c = 0; c < kEncC; ++c) {
    const float4* w4 = reinterpret_cast<const float4*>(sW + kEW0 + c * 36);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int q = 0; q < 9; ++q) {
      const float4 w = w4[q];
      a0 = fmaf(w.x, g[4 * q], a0); a1 = fmaf(w.y, g[4 * q + 1], a1); a2 = fmaf(w.z, g[4 * q + 2], a2); a3 = fmaf(w.w, g[4 * q + 3], a3);
    }
    hd[c] = fmaxf(((a0 + a1) + (a2 + a3)) + sW[kEB0 + c], 0.f);
    asm volatile("" ::: "memory");
  }
  const size_t po = (static_cast<size_t>(n) * RH + y) * RW + x;
  const float vm = view ? (vr[po] ? 1.f : 0.f) : 1.f;
  __align__(16) __half out[kEncC];
#pragma unroll
  for (int c = 0; c < kEncC; ++c) {
    const float4* w4 = reinterpret_cast<const float4*>(sW + kEW2 + c * 16);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 w = w4[q];
      a0 = fmaf(w.x, hd[4 * q], a0); a1 = fmaf(w.y, hd[4 * q + 1], a1); a2 = fmaf(w.z, hd[4 * q + 2], a2); a3 = fmaf(w.w, hd[4 * q + 3], a3);
    }
    out[c] = __float2half_rn((((a0 + a1) + (a2 + a3)) + sW[kEB2 + c]) * vm);
    asm volatile("" ::: "memory");
  }
  uint4* dst = reinterpret_cast<uint4*>((view ? fr : fl) + po * kEncC);
  dst[0] = reinterpret_cast<const uint4*>(out)[0];
  dst[1] = reinterpret_cast<const uint4*>(out)[1];
}

// Coarse cell colours (avg_pool2d(fine_l, 8)): one warp per cell (each lane two of the 8 x 8 fine pixels), 8 cells per block.
__global__ void __launch_bounds__(256) sc_cells_kernel(int RH, int RW, const __half* __restrict__ lr, float* __restrict__ cc) {
  const int h = RH >> 2, w = RW >> 2, lane = threadIdx.x & 31, cell = blockIdx.x * 8 + (threadIdx.x >> 5), n = blockIdx.y;
  if (cell >= h * w) return;                                             // (whole warps)
  const int i = cell / w, j = cell - i * w;
  float c[3], d[3];
  lr_rgb(lr, n, 2 * RH, 2 * RW, 8 * i + (lane >> 3), 8 * j + (lane & 7), c);
  lr_rgb(lr, n, 2 * RH, 2 * RW, 8 * i + 4 + (lane >> 3), 8 * j + (lane & 7), d);
#pragma unroll
  for (int k = 0; k < 3; ++k) c[k] += d[k];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int k = 0; k < 3; ++k) c[k] += __shfl_xor_sync(0xffffffffu, c[k], o);
  if (lane < 3) cc[(static_cast<size_t>(n) * h * w + cell) * 3 + lane] = (lane == 0 ? c[0] : lane == 1 ? c[1] : c[2]) / 64.f;
}

// Row prefix sums of the detector's veto mask (bit 1): S[n][y][x + 1] = sum over columns <= x of row y (column 0 = 0); a window test
// sums 2 R + 1 row differences.
__global__ void __launch_bounds__(32) sc_sat_row_kernel(int RH, int RW, const uint8_t* __restrict__ m2, int* __restrict__ sat) {
  const int y = blockIdx.x, n = blockIdx.y, lane = threadIdx.x;
  const uint8_t* row = m2 + (static_cast<size_t>(n) * RH + y) * RW;
  int* out = sat + (static_cast<size_t>(n) * RH + y) * (RW + 1) + 1;
  int carry = 0;
  for (int x0 = 0; x0 < RW; x0 += 32) {
    const int x = x0 + lane;
    int v = (x < RW && (row[x] & 2)) ? 1 : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += u; }
    if (x < RW) out[x] = carry + v;
    carry += __shfl_sync(0xffffffffu, v, 31);
  }
}
__device__ __forceinline__ bool sat_any(const int* __restrict__ S, int RH, int RW, int y, int x, int R) {
  const int y1 = max(y - R, 0), y2 = min(y + R, RH - 1), x1 = max(x - R, 0), x2 = min(x + R, RW - 1);
  const int P = RW + 1;
  for (int yy = y1; yy <= y2; ++yy)
    if (S[yy * P + x2 + 1] - S[yy * P + x1] > 0) return true;
  return false;
}

// Symmetric ASW costs (side33.asw_cost, R 3, gc 0.08, gp 3, T 0.4) of TWO disparities (run px) at run pixel (y, x) in one pass over
// the 6 x 6 fine window (offsets -2..3 around (2y, 2x)); +inf where the right window leaves the valid area.
__device__ void asw2(const __half* __restrict__ lr, int vL, int vR, const uint8_t* __restrict__ vrf, int H2, int W2, int y, int x, float dA,
                     float dB, float& cA, float& cB) {
  const float gc = 0.08f, gp = 3.f, T = 0.4f;
  const int cy = 2 * y, cx = 2 * x;
  // the right sample at fine column rx is the linear mix of columns floor(rx - 2 d) and + 1 with the same fraction for every rx of
  // the window (rx - 2 d steps by 1): along a row, the right column x1 of one tap is the left column x0 of the next
  const float xa = static_cast<float>(cx - 2) - 2.f * dA, xb = static_cast<float>(cx - 2) - 2.f * dB;
  const float fa0 = floorf(xa), fb0 = floorf(xb), ta = xa - fa0, tb = xb - fb0;
  const int a0 = static_cast<int>(fa0), b0 = static_cast<int>(fb0);
  float Lc[3] = {0.f, 0.f, 0.f}, RA[3] = {0.f, 0.f, 0.f}, RB[3] = {0.f, 0.f, 0.f};
  bool okA = true, okB = true;
  // pass 1: the centre 2 x 2 (window offsets 0..1 = tap columns 2..3 of rows 2..3)
#pragma unroll
  for (int gy = 0; gy < 2; ++gy) {
    const int ry = min(max(cy + gy, 0), H2 - 1);
    const uint8_t* vrow = vrf + static_cast<size_t>(ry) * W2;
#pragma unroll
    for (int gx = 0; gx < 2; ++gx) {
      const int rx = cx + gx, k = gx + 2;
      float L[3], P0[3], P1[3], Q0[3], Q1[3];
      lr_rgb(lr, vL, H2, W2, ry, min(max(rx, 0), W2 - 1), L);
      const int pa = a0 + k, pb = b0 + k;
      lr_rgb(lr, vR, H2, W2, ry, min(max(pa, 0), W2 - 1), P0); lr_rgb(lr, vR, H2, W2, ry, min(max(pa + 1, 0), W2 - 1), P1);
      lr_rgb(lr, vR, H2, W2, ry, min(max(pb, 0), W2 - 1), Q0); lr_rgb(lr, vR, H2, W2, ry, min(max(pb + 1, 0), W2 - 1), Q1);
      const bool inl = rx >= 0 && rx < W2;
      okA = okA && inl && pa >= 0 && pa + 1 < W2 && vrow[min(max(pa, 0), W2 - 1)] && vrow[min(max(pa + 1, 0), W2 - 1)];
      okB = okB && inl && pb >= 0 && pb + 1 < W2 && vrow[min(max(pb, 0), W2 - 1)] && vrow[min(max(pb + 1, 0), W2 - 1)];
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        Lc[ch] += L[ch]; RA[ch] += P0[ch] * (1.f - ta) + P1[ch] * ta; RB[ch] += Q0[ch] * (1.f - tb) + Q1[ch] * tb;
      }
    }
  }
#pragma unroll
  for (int ch = 0; ch < 3; ++ch) { Lc[ch] /= 4.f; RA[ch] /= 4.f; RB[ch] /= 4.f; }
  float swA = 0.f, sweA = 0.f, swB = 0.f, sweB = 0.f;
  int nA = 0, nB = 0;
  for (int gy = -2; gy <= 3; ++gy) {
    const int ry = min(max(cy + gy, 0), H2 - 1);
    const uint8_t* vrow = vrf + static_cast<size_t>(ry) * W2;
    float PA[3], PB[3];                                                  // the previous tap's right column (= this tap's left one)
    bool vA, vB;
    {
      const int pa = min(max(a0, 0), W2 - 1), pb = min(max(b0, 0), W2 - 1);
      lr_rgb(lr, vR, H2, W2, ry, pa, PA); lr_rgb(lr, vR, H2, W2, ry, pb, PB);
      vA = vrow[pa] != 0; vB = vrow[pb] != 0;
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const int rx = cx - 2 + k, pa = a0 + k, pb = b0 + k;
      float L[3], NA[3], NB[3];
      lr_rgb(lr, vL, H2, W2, ry, min(max(rx, 0), W2 - 1), L);
      const int na = min(max(pa + 1, 0), W2 - 1), nb = min(max(pb + 1, 0), W2 - 1);
      lr_rgb(lr, vR, H2, W2, ry, na, NA); lr_rgb(lr, vR, H2, W2, ry, nb, NB);
      const bool wA = vrow[na] != 0, wB = vrow[nb] != 0, inl = rx >= 0 && rx < W2;
      const bool oa = inl && pa >= 0 && pa + 1 < W2 && vA && wA, ob = inl && pb >= 0 && pb + 1 < W2 && vB && wB;
      float dl = 0.f, da = 0.f, db = 0.f, ea = 0.f, eb = 0.f;
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const float ra = PA[ch] * (1.f - ta) + NA[ch] * ta, rb = PB[ch] * (1.f - tb) + NB[ch] * tb;
        dl += fabsf(L[ch] - Lc[ch]); da += fabsf(ra - RA[ch]); db += fabsf(rb - RB[ch]);
        ea += fabsf(L[ch] - ra); eb += fabsf(L[ch] - rb);
        PA[ch] = NA[ch]; PB[ch] = NB[ch];
      }
      vA = wA; vB = wB;
      const float fy = static_cast<float>(gy) - 0.5f, fx = static_cast<float>(k - 2) - 0.5f, dist = sqrtf(fy * fy + fx * fx);
      const float wl = expf(-dl / gc - dist / gp);
      const float wa = wl * expf(-da / gc - dist / gp) * (oa ? 1.f : 0.f), wb = wl * expf(-db / gc - dist / gp) * (ob ? 1.f : 0.f);
      swA += wa; sweA += wa * fminf(ea, T); nA += oa ? 1 : 0;
      swB += wb; sweB += wb * fminf(eb, T); nB += ob ? 1 : 0;
    }
  }
  cA = (okA && nA * 4 > 3 * 36) ? sweA / fmaxf(swA, 1e-12f) : INFINITY;
  cB = (okB && nB * 4 > 3 * 36) ? sweB / fmaxf(swB, 1e-12f) : INFINITY;
}

__device__ __forceinline__ void ld16(const __half* __restrict__ p, float* v) {   // 16 fp16 values (32-byte aligned) -> float
  const uint4 a = reinterpret_cast<const uint4*>(p)[0], b = reinterpret_cast<const uint4*>(p)[1];
  const __half2* ha = reinterpret_cast<const __half2*>(&a);
  const __half2* hb = reinterpret_cast<const __half2*>(&b);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 u = __half22float2(ha[k]), w = __half22float2(hb[k]);
    v[2 * k] = u.x; v[2 * k + 1] = u.y; v[8 + 2 * k] = w.x; v[8 + 2 * k + 1] = w.y;
  }
}
// cosine of the left feature vector lv (norm^2 nl) with the right features of row `row` sampled at x - d (linear, outside = 0)
__device__ __forceinline__ float cos_at(const float* lv, float nl, const __half* __restrict__ frow, int RW, int x, float d) {
  const float xr = static_cast<float>(x) - d;
  const float x0f = floorf(xr), t = xr - x0f;
  const int x0 = static_cast<int>(x0f), x1 = x0 + 1;
  const bool i0 = x0 >= 0 && x0 <= RW - 1, i1 = x1 >= 0 && x1 <= RW - 1;
  float A[kEncC], B[kEncC];
  ld16(frow + static_cast<size_t>(min(max(x0, 0), RW - 1)) * kEncC, A);
  ld16(frow + static_cast<size_t>(min(max(x1, 0), RW - 1)) * kEncC, B);
  float dot = 0.f, ng = 0.f;
#pragma unroll
  for (int c = 0; c < kEncC; ++c) {
    const float g = (1.f - t) * (i0 ? A[c] : 0.f) + t * (i1 ? B[c] : 0.f);
    dot += lv[c] * g; ng += g * g;
  }
  return dot / (sqrtf(fmaxf(nl * ng, 1e-12f)) + 1e-6f);
}

// --------------------------------------------------------------------------------------------------------------- step 3 --
// features 0..44: head (42) and colour (3)
__global__ void __launch_bounds__(128) sc_feat_head_kernel(int RH, int RW, int np, const float* __restrict__ lg, const float* __restrict__ x3,
                                                           const __half* __restrict__ lr, const float* __restrict__ cc, const ScCfg cf,
                                                           const int* __restrict__ list, const float* __restrict__ rec, float* __restrict__ feat) {
  const int cnt = list[0];
  const int H2 = 2 * RH, W2 = 2 * RW, h = RH >> 2, w = RW >> 2;
  for (int it = blockIdx.x * blockDim.x + threadIdx.x; it < cnt; it += gridDim.x * blockDim.x) {
    const int po = list[1 + it];
    const int n = po / (RH * RW), rem = po - n * RH * RW, y = rem / RW, x = rem - y * RW;
    Px4 P;
    head4(RH, RW, lg, x3, n, y, x, cf, P);
    Side4 S;
    sides4(P, S);
    float m9[9], d9[9];
    const int i = y >> 2, j = x >> 2;
    {
      const float* X = x3 + static_cast<size_t>(n) * 3 * h * w;
#pragma unroll
      for (int T = 0; T < 9; ++T) {
        m9[T] = 0.f;
        d9[T] = X[static_cast<size_t>(min(max(i + T / 3 - 1, 0), h - 1)) * w + min(max(j + T % 3 - 1, 0), w - 1)];
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) m9[P.T0 + (t >> 1) * 3 + (t & 1)] = P.e[t];
    }
    const float dbg = rec[it], dfg = rec[static_cast<size_t>(np) + it], dmx = rec[static_cast<size_t>(2) * np + it];
    float* F = feat + it;
    const size_t st = static_cast<size_t>(np);
    int am = 0;
    float top = -1.f, nlv = 0.f;
#pragma unroll
    for (int T = 0; T < 9; ++T) { if (m9[T] > top) { top = m9[T]; am = T; } nlv += m9[T] > cf.live ? 1.f : 0.f; }
    F[0] = S.mf; F[st] = d9[am] >= S.mid ? 1.f : 0.f; F[2 * st] = top; F[3 * st] = lratio(dfg, dbg); F[4 * st] = lratio(P.dmax, P.dmin);
    F[5 * st] = lratio(dfg, dmx); F[6 * st] = lratio(dmx, dbg);
#pragma unroll
    for (int T = 0; T < 9; ++T) {
      F[(7 + T) * st] = m9[T]; F[(16 + T) * st] = d9[T] >= S.mid ? 1.f : 0.f; F[(25 + T) * st] = lratio(d9[T], S.mid);
    }
    F[34 * st] = rec[static_cast<size_t>(4) * np + it]; F[35 * st] = rec[static_cast<size_t>(3) * np + it];
    F[36 * st] = rec[static_cast<size_t>(7) * np + it]; F[37 * st] = rec[static_cast<size_t>(6) * np + it];
    F[38 * st] = (static_cast<float>(y & 3) - 1.5f) / 2.f; F[39 * st] = (static_cast<float>(x & 3) - 1.5f) / 2.f;
    F[40 * st] = nlv / 9.f; F[41 * st] = P.gate ? 1.f : 0.f;
    float cp[3] = {0.f, 0.f, 0.f}, cfc[3] = {0.f, 0.f, 0.f}, cbc[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {
      float c[3];
      lr_rgb(lr, n, H2, W2, 2 * y + (s4 >> 1), 2 * x + (s4 & 1), c);
      cp[0] += c[0]; cp[1] += c[1]; cp[2] += c[2];
    }
    const int qa = P.T0 / 3, qb = P.T0 % 3;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int ci = min(max(i + qa + (t >> 1) - 1, 0), h - 1), cj = min(max(j + qb + (t & 1) - 1, 0), w - 1);
      const float* q = cc + ((static_cast<size_t>(n) * h + ci) * w + cj) * 3;
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) { cfc[ch] += S.wf[t] * q[ch]; cbc[ch] += S.wb[t] * q[ch]; }
    }
    float df_ = 0.f, db_ = 0.f;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) { const float c = cp[ch] / 4.f; df_ += fabsf(c - cfc[ch]); db_ += fabsf(c - cbc[ch]); }
    F[42 * st] = df_; F[43 * st] = db_; F[44 * st] = df_ - db_;
  }
}
// features 45..48: ASW costs of the two side values
__global__ void __launch_bounds__(128) sc_feat_asw_kernel(int runs, int RH, int RW, int np, const __half* __restrict__ lr,
                                                          const uint8_t* __restrict__ vrf, const int* __restrict__ list,
                                                          const float* __restrict__ rec, float* __restrict__ feat) {
  const int cnt = list[0], H2 = 2 * RH, W2 = 2 * RW;
  for (int it = blockIdx.x * blockDim.x + threadIdx.x; it < cnt; it += gridDim.x * blockDim.x) {
    const int po = list[1 + it];
    const int n = po / (RH * RW), rem = po - n * RH * RW, y = rem / RW, x = rem - y * RW;
    float af, ab;
    asw2(lr, n, n + runs, vrf + static_cast<size_t>(n) * H2 * W2, H2, W2, y, x, rec[static_cast<size_t>(np) + it], rec[it], af, ab);
    const bool okf = isfinite(af), okb = isfinite(ab);
    const float a = okf ? af : 0.4f, b = okb ? ab : 0.4f;
    const size_t st = static_cast<size_t>(np);
    feat[45 * st + it] = a; feat[46 * st + it] = b; feat[47 * st + it] = a - b; feat[48 * st + it] = (okf && okb) ? 1.f : 0.f;
  }
}
// features 49..54: cosines of the stage's encoder features
__global__ void __launch_bounds__(128) sc_feat_cos_kernel(int RH, int RW, int np, const __half* __restrict__ fl, const __half* __restrict__ fr,
                                                          const int* __restrict__ list, const float* __restrict__ rec, float* __restrict__ feat) {
  const int cnt = list[0];
  for (int it = blockIdx.x * blockDim.x + threadIdx.x; it < cnt; it += gridDim.x * blockDim.x) {
    const int po = list[1 + it];
    const int n = po / (RH * RW), rem = po - n * RH * RW, y = rem / RW, x = rem - y * RW;
    const float dbg = rec[it], dfg = rec[static_cast<size_t>(np) + it], dmx = rec[static_cast<size_t>(2) * np + it];
    float sf = 0.f, sb = 0.f, c0 = 0.f, c1 = 0.f, c2 = 0.f;
    for (int dy = -1; dy <= 1; ++dy) {
      const int yy = min(max(y + dy, 0), RH - 1);
      const __half* frow = fr + (static_cast<size_t>(n) * RH + yy) * RW * kEncC;
      for (int dx = -1; dx <= 1; ++dx) {
        const int xx = min(max(x + dx, 0), RW - 1);
        float lv[kEncC];
        ld16(fl + ((static_cast<size_t>(n) * RH + yy) * RW + xx) * kEncC, lv);
        float nl = 0.f;
#pragma unroll
        for (int c = 0; c < kEncC; ++c) nl += lv[c] * lv[c];
        const float cfv = cos_at(lv, nl, frow, RW, xx, dfg), cbv = cos_at(lv, nl, frow, RW, xx, dbg);
        sf += cfv; sb += cbv;
        if (dy == 0 && dx == 0) { c0 = cfv; c1 = cbv; c2 = cos_at(lv, nl, frow, RW, xx, dmx); }
      }
    }
    const size_t st = static_cast<size_t>(np);
    feat[49 * st + it] = c0; feat[50 * st + it] = c1; feat[51 * st + it] = c2;
    feat[52 * st + it] = sf / 9.f; feat[53 * st + it] = sb / 9.f; feat[54 * st + it] = sf / 9.f - sb / 9.f;
  }
}

__global__ void __launch_bounds__(128) sc_decide_kernel(int RH, int RW, int np, const ScCfg cf, float doff, const int* __restrict__ list,
                                                        const float* __restrict__ rec, const float* __restrict__ feat,
                                                        const uint8_t* __restrict__ m2, const int* __restrict__ sat, const float* __restrict__ mw,
                                                        float* __restrict__ disp, float* __restrict__ occ, float* __restrict__ conf,
                                                        uint8_t* __restrict__ code, float* __restrict__ dbgf) {
  __shared__ __align__(16) float sM[kMlpS];
  for (int k = threadIdx.x; k < kMlpS; k += blockDim.x) sM[k] = mw[k];
  __syncthreads();
  const int cnt = list[0];
  for (int it = blockIdx.x * blockDim.x + threadIdx.x; it < cnt; it += gridDim.x * blockDim.x) {
    float f[kKP];
#pragma unroll
    for (int k = 0; k < kK; ++k) f[k] = feat[static_cast<size_t>(k) * np + it];
    f[kK] = 0.f;
    float h1[kHid];
#pragma unroll
    for (int o = 0; o < kHid; ++o) {
      const float4* w4 = reinterpret_cast<const float4*>(sM + kMW0 + o * kKP);
      float a0 = sM[kMB0 + o], a1 = 0.f, a2 = 0.f, a3 = 0.f;           // 4 partial sums (latency)
#pragma unroll
      for (int q = 0; q < kKP / 4; ++q) {
        const float4 w = w4[q];
        a0 = fmaf(w.x, f[4 * q], a0); a1 = fmaf(w.y, f[4 * q + 1], a1); a2 = fmaf(w.z, f[4 * q + 2], a2); a3 = fmaf(w.w, f[4 * q + 3], a3);
      }
      h1[o] = fmaxf((a0 + a1) + (a2 + a3), 0.f);
      asm volatile("" ::: "memory");                                  // (no hoisting of the next rows' loads: registers)
    }
    float lo[kOut] = {sM[kMB2], sM[kMB2 + 1], sM[kMB2 + 2]};         // layers 2 and 3 together (h2 is not stored)
#pragma unroll
    for (int o = 0; o < kHid; ++o) {
      const float4* w4 = reinterpret_cast<const float4*>(sM + kMW1 + o * kHid);
      float a0 = sM[kMB1 + o], a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int q = 0; q < kHid / 4; ++q) {
        const float4 w = w4[q];
        a0 = fmaf(w.x, h1[4 * q], a0); a1 = fmaf(w.y, h1[4 * q + 1], a1); a2 = fmaf(w.z, h1[4 * q + 2], a2); a3 = fmaf(w.w, h1[4 * q + 3], a3);
      }
      const float h2 = fmaxf((a0 + a1) + (a2 + a3), 0.f);
      const float4 v = reinterpret_cast<const float4*>(sM + kMW2)[o];  // W2 transposed: [o][class]
      lo[0] = fmaf(v.x, h2, lo[0]); lo[1] = fmaf(v.y, h2, lo[1]); lo[2] = fmaf(v.z, h2, lo[2]);
      asm volatile("" ::: "memory");
    }
    const float lmax = fmaxf(fmaxf(lo[0], lo[1]), lo[2]);
    float pr[kOut], ps = 0.f;
#pragma unroll
    for (int o = 0; o < kOut; ++o) { pr[o] = expf(lo[o] - lmax); ps += pr[o]; }
#pragma unroll
    for (int o = 0; o < kOut; ++o) pr[o] /= ps;
    int c = 0;
    float pc = pr[0];
#pragma unroll
    for (int o = 1; o < kOut; ++o) if (pr[o] > pc) { c = o; pc = pr[o]; }   // argmax: the first maximum
    const int dflt = static_cast<int>(rec[static_cast<size_t>(9) * np + it]);
    const float pd = dflt == 0 ? pr[0] : (dflt == 1 ? pr[1] : pr[2]);
    const float gain = pc - pd;
    const float mgc = c == 0 ? cf.mg[0] : (c == 1 ? cf.mg[1] : cf.mg[2]);
    if (!(gain > mgc)) c = dflt;
    const int po = list[1 + it];
    const int n = po / (RH * RW), rem = po - n * RH * RW, y = rem / RW, x = rem - y * RW;
    int fl_bits = (c != dflt) ? 16 : 0;
    if (c != dflt) {                                                    // the directional thin veto (soft for nearer changes)
      const bool nearer = rec[static_cast<size_t>(c) * np + it] > rec[static_cast<size_t>(dflt) * np + it];
      const int* S = sat + static_cast<size_t>(n) * RH * (RW + 1);
      bool vv = nearer ? sat_any(S, RH, RW, y, x, cf.veto_r)
                       : (cf.veto_rb > 0 ? sat_any(S, RH, RW, y, x, cf.veto_rb) : (m2[po] & 2) != 0);
      if (vv && nearer && gain > cf.soft_nearer) { vv = false; fl_bits |= 64; }
      if (vv) { c = dflt; fl_bits |= 32; }
    }
    code[po] = static_cast<uint8_t>(dflt | (c << 2) | fl_bits);
    if (dbgf) {
      float* fo = dbgf + static_cast<size_t>(po) * kFeat;
#pragma unroll
      for (int k = 0; k < kK; ++k) fo[k] = f[k];
      fo[kK] = gain;
    }
    if (c != dflt) {                                                    // the chosen side's values: 0 background, 1 foreground, 2 soft mix
      const float d = rec[static_cast<size_t>(c) * np + it];
      disp[po] = (doff != 0.f && d > 0.f) ? d + doff : d;
      occ[po] = rec[static_cast<size_t>(3 + c) * np + it];
      conf[po] = rec[static_cast<size_t>(6 + c) * np + it];
    }
  }
}

}  // namespace

extern "C" {

const char* sc_last_error(void) { return g_err.c_str(); }

int sc_create(const void* fsc, size_t fsc_bytes, const void* frf, size_t frf_bytes, int runs, int H, int W, void** handle) {
  if (!fsc || !frf || !handle) return Fail("sc_create: null argument");
  *handle = nullptr;
  if (runs < 1 || H < 4 || W < 4 || (H & 3) || (W & 3)) return Fail("sc_create: the grid must be a multiple of 4 in both directions");
  const size_t need = 128 + 4 * static_cast<size_t>(kNW);
  if (fsc_bytes != need) return Fail("sc_create: the side-choice file has " + std::to_string(fsc_bytes) + " bytes, expected " + std::to_string(need));
  const unsigned char* b = static_cast<const unsigned char*>(fsc);
  int32_t hi[8];
  float hf[16];
  std::memcpy(hi, b, 32);
  std::memcpy(hf, b + 32, 64);
  if (hi[0] != 0x31435346 || hi[1] != 1) return Fail("sc_create: not a side-choice file (FSC1 version 1)");
  if (hi[2] != kK || hi[3] != kHid || hi[4] != kOut) return Fail("sc_create: only the 55 -> 32 -> 32 -> 3 classifier is supported");
  ScCfg c{};
  c.gate_ratio = hf[0]; c.gate_diff = hf[1]; c.live = hf[2]; c.wratio = hf[3]; c.wdiff = hf[4];
  c.mg[0] = hf[5]; c.mg[1] = hf[6]; c.mg[2] = hf[7]; c.veto_thr = hf[8]; c.soft_nearer = hf[9]; c.mask_thr = hf[10];
  c.veto_r = hi[5]; c.veto_rb = hi[6];
  if (!(c.wratio >= 1.f && c.wratio <= c.gate_ratio && c.wdiff >= 0.f && c.wdiff <= c.gate_diff && c.live > 0.f))
    return Fail("sc_create: the wide gate must lie inside the deployed one");
  if (!(c.veto_thr > 0.f && c.veto_thr < 1.f && c.mask_thr > 0.f && c.mask_thr < 1.f) || c.veto_r < 0 || c.veto_r > 16 || c.veto_rb < 0 ||
      c.veto_rb > 16)
    return Fail("sc_create: veto / mask settings out of range");
  std::vector<float> wv(kNW);
  std::memcpy(wv.data(), b + 128, 4 * static_cast<size_t>(kNW));
  for (int k = 0; k < kNW; ++k)
    if (!std::isfinite(wv[k])) return Fail("sc_create: the side-choice file holds non-finite weights");
  for (int k = 0; k < kK; ++k)
    if (!(wv[kK + k] > 0.f)) return Fail("sc_create: the side-choice file's sd must be > 0");
  // the stage's encoder (checksum against the .fsc)
  const unsigned char* fb = static_cast<const unsigned char*>(frf);
  if (frf_bytes < 200 || std::memcmp(fb, "F7RFINE1", 8) != 0) return Fail("sc_create: the refinement file is not a weights file");
  int32_t fi[16];
  std::memcpy(fi, fb + 8, 64);
  if (fi[1] != 1 || fi[2] != kEncC) return Fail("sc_create: the side choice needs the refinement stage's grey encoder with C 16");
  const size_t off = 168 + (fi[0] >= 3 ? 32 : 0);
  if (frf_bytes < off + 4 * static_cast<size_t>(kEncW)) return Fail("sc_create: the refinement file is too short");
  std::vector<float> ev(kEncW);
  std::memcpy(ev.data(), fb + off, 4 * static_cast<size_t>(kEncW));
  double s = 0.0, sa = 0.0;
  for (float v : ev) { s += v; sa += std::fabs(v); }
  if (std::fabs(s - hf[11]) > 1e-5 * (1.0 + std::fabs(hf[11])) || std::fabs(sa - hf[12]) > 1e-5 * (1.0 + std::fabs(hf[12]))) {
    char m[300];
    snprintf(m, sizeof(m), "sc_create: the side choice was trained with another refinement stage's encoder (checksum %.6g / %.6g, this "
             "stage file %.6g / %.6g): use the refine_model it belongs to", hf[11], hf[12], s, sa);
    return Fail(m);
  }
  // the MLP with its input standardisation folded into the first layer: W0' = W0 / sd, b0' = b0 - W0' mu
  const float* mu = wv.data();
  const float* sd = mu + kK;
  const float* W0 = sd + kK;
  const float* b0 = W0 + kHid * kK;
  const float* W1 = b0 + kHid;
  const float* b1 = W1 + kHid * kHid;
  const float* W2 = b1 + kHid;
  const float* b2 = W2 + kOut * kHid;
  std::vector<float> w0f(kHid * kK), b0f(kHid);
  for (int o = 0; o < kHid; ++o) {
    double acc = b0[o];
    for (int k = 0; k < kK; ++k) {
      w0f[o * kK + k] = static_cast<float>(static_cast<double>(W0[o * kK + k]) / sd[k]);
      acc -= static_cast<double>(W0[o * kK + k]) * mu[k] / sd[k];
    }
    b0f[o] = static_cast<float>(acc);
  }
  std::vector<float> encs(kEncS, 0.f), mlps(kMlpS, 0.f);
  for (int c2 = 0; c2 < 16; ++c2)
    for (int s2 = 0; s2 < 4; ++s2)
      for (int q = 0; q < 9; ++q) encs[kEW0 + c2 * 36 + s2 * 9 + q] = ev[(c2 * 4 + s2) * 9 + q];   // [c][s][dy][dx] = PyTorch order
  for (int k = 0; k < 16; ++k) encs[kEB0 + k] = ev[16 * 36 + k];
  for (int k = 0; k < 256; ++k) encs[kEW2 + k] = ev[16 * 37 + k];
  for (int k = 0; k < 16; ++k) encs[kEB2 + k] = ev[16 * 37 + 256 + k];
  for (int o = 0; o < kHid; ++o) {
    for (int k = 0; k < kK; ++k) mlps[kMW0 + o * kKP + k] = w0f[o * kK + k];
    mlps[kMB0 + o] = b0f[o];
    for (int k = 0; k < kHid; ++k) mlps[kMW1 + o * kHid + k] = W1[o * kHid + k];
    mlps[kMB1 + o] = b1[o];
  }
  for (int o = 0; o < kOut; ++o) {
    for (int k = 0; k < kHid; ++k) mlps[kMW2 + k * 4 + o] = W2[o * kHid + k];   // transposed [32][4] (4th column 0)
    mlps[kMB2 + o] = b2[o];
  }
  ScHandle* h = new ScHandle();
  h->runs = runs; h->H = H; h->W = W; h->cfg = c;
  const size_t np = static_cast<size_t>(runs) * H * W, nc = static_cast<size_t>(runs) * (H / 4) * (W / 4);
  h->np = static_cast<int>(np);
  const int TY = (H + kTY - 1) / kTY, TX = (W + kTX - 1) / kTX;
  cudaError_t e = cudaMalloc(&h->list, 4 * (np + 1));
  if (e == cudaSuccess) e = cudaMalloc(&h->enc, 4 * static_cast<size_t>(kEncS));
  if (e == cudaSuccess) e = cudaMalloc(&h->mlp, 4 * static_cast<size_t>(kMlpS));
  if (e == cudaSuccess) e = cudaMemcpy(h->enc, encs.data(), 4 * static_cast<size_t>(kEncS), cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaMemcpy(h->mlp, mlps.data(), 4 * static_cast<size_t>(kMlpS), cudaMemcpyHostToDevice);
  const size_t ntile = 2 * static_cast<size_t>(runs) * ((H + kEY - 1) / kEY) * ((W + kEX - 1) / kEX);
  if (e == cudaSuccess) e = cudaMalloc(&h->need, ntile);
  if (e == cudaSuccess) e = cudaMalloc(&h->fl, 2 * kEncC * np);
  if (e == cudaSuccess) e = cudaMalloc(&h->fr, 2 * kEncC * np);
  if (e == cudaSuccess) e = cudaMalloc(&h->cc, 12 * nc);
  if (e == cudaSuccess) e = cudaMalloc(&h->sat, 4 * static_cast<size_t>(runs) * H * (W + 1));
  if (e == cudaSuccess) e = cudaMalloc(&h->rec, 4 * static_cast<size_t>(kRec) * np);
  if (e == cudaSuccess) e = cudaMalloc(&h->feat, 4 * static_cast<size_t>(kK) * np);
  if (e == cudaSuccess) e = cudaMalloc(&h->code, np);
  if (e == cudaSuccess) e = cudaMalloc(&h->vtile, static_cast<size_t>(runs) * TY * TX);
  if (e == cudaSuccess) e = cudaMemset(h->list, 0, 4 * (np + 1));
  if (e == cudaSuccess) e = cudaMemset(h->need, 0, ntile);
  if (e == cudaSuccess) e = cudaMemset(h->fl, 0, 2 * kEncC * np);
  if (e == cudaSuccess) e = cudaMemset(h->fr, 0, 2 * kEncC * np);
  if (e == cudaSuccess) e = cudaMemset(h->sat, 0, 4 * static_cast<size_t>(runs) * H * (W + 1));
  if (e == cudaSuccess) e = cudaMemset(h->code, 255, np);
  if (e == cudaSuccess) e = cudaMemset(h->vtile, 0, static_cast<size_t>(runs) * TY * TX);
  int dev = 0, nsm = 0;
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    sc_destroy(h);
    return Fail(std::string("sc_create: ") + cudaGetErrorString(e));
  }
  h->nb = (nsm > 0 ? nsm : 8) * 8;
  char d[300];
  snprintf(d, sizeof(d), "side choice MLP %d-%d-%d-%d, wide gate %.2f, margins %.2f/%.2f/%.2f, veto p > %.2f within %d / %d px (soft nearer %.2f), "
           "stage mask p > %.2f", kK, kHid, kHid, kOut, c.wratio, c.mg[0], c.mg[1], c.mg[2], c.veto_thr, c.veto_r, c.veto_rb, c.soft_nearer,
           c.mask_thr);
  h->desc = d;
  *handle = h;
  return 0;
}

void sc_destroy(void* hv) {
  ScHandle* h = static_cast<ScHandle*>(hv);
  if (!h) return;
  cudaFree(h->list); cudaFree(h->need); cudaFree(h->fl); cudaFree(h->fr); cudaFree(h->cc); cudaFree(h->sat);
  cudaFree(h->rec); cudaFree(h->feat); cudaFree(h->code); cudaFree(h->vtile); cudaFree(h->dbg); cudaFree(h->enc); cudaFree(h->mlp);
  delete h;
}

const char* sc_describe(void* hv) { return hv ? static_cast<ScHandle*>(hv)->desc.c_str() : ""; }

int sc_settings(void* hv, float* gate_ratio, float* gate_diff, float* live, float* mask_thr, float* veto_thr) {
  if (!hv) return Fail("sc_settings: null handle");
  const ScCfg& c = static_cast<ScHandle*>(hv)->cfg;
  if (gate_ratio) *gate_ratio = c.gate_ratio;
  if (gate_diff) *gate_diff = c.gate_diff;
  if (live) *live = c.live;
  if (mask_thr) *mask_thr = c.mask_thr;
  if (veto_thr) *veto_thr = c.veto_thr;
  return 0;
}

int sc_head(void* hv, const void* lg, const void* x3, const void* vl, float doff, void* disp, void* occ, void* conf, void* stream) {
  ScHandle* h = static_cast<ScHandle*>(hv);
  if (!h || !lg || !x3 || !vl || !disp || !occ || !conf) return Fail("sc_head: null argument");
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int TY = (h->H + kTY - 1) / kTY, TX = (h->W + kTX - 1) / kTX;
  if (cudaMemsetAsync(h->list, 0, sizeof(int), st) != cudaSuccess ||
      cudaMemsetAsync(h->vtile, 0, static_cast<size_t>(h->runs) * TY * TX, st) != cudaSuccess)
    return Fail("sc_head: cudaMemsetAsync");
  const dim3 grd((h->W + 31) / 32, (h->H + 7) / 8, h->runs);
  sc_head_kernel<<<grd, 256, 0, st>>>(h->H, h->W, static_cast<const float*>(lg), static_cast<const float*>(x3), static_cast<const uint8_t*>(vl),
                                      h->cfg, doff, static_cast<float*>(disp), static_cast<float*>(occ), static_cast<float*>(conf), h->list,
                                      h->code, h->vtile, TY, TX);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(std::string("sc_head: ") + cudaGetErrorString(e));
}

const void* sc_detector_tiles(void* hv) { return hv ? static_cast<ScHandle*>(hv)->vtile : nullptr; }

int sc_features(void* hv, const void* lg, const void* x3, const void* lr, const void* vr, const void* vr_fine, void* stream) {
  ScHandle* h = static_cast<ScHandle*>(hv);
  if (!h || !lg || !x3 || !lr || !vr || !vr_fine) return Fail("sc_features: null argument");
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const __half* L = static_cast<const __half*>(lr);
  const float* LG = static_cast<const float*>(lg);
  const float* X3 = static_cast<const float*>(x3);
  const int np = h->np;
  sc_mark_kernel<<<h->nb, 128, 0, st>>>(h->H, h->W, LG, X3, h->cfg, h->list, np, h->rec, h->need);
  sc_encode_kernel<<<dim3((h->W + kEX - 1) / kEX, (h->H + kEY - 1) / kEY, 2 * h->runs), kEX * kEY, 0, st>>>(
      h->runs, h->H, h->W, L, static_cast<const uint8_t*>(vr), h->need, h->enc, h->fl, h->fr);
  sc_cells_kernel<<<dim3((h->H / 4 * (h->W / 4) + 7) / 8, h->runs), 256, 0, st>>>(h->H, h->W, L, h->cc);
  sc_feat_head_kernel<<<h->nb, 128, 0, st>>>(h->H, h->W, np, LG, X3, L, h->cc, h->cfg, h->list, h->rec, h->feat);
  sc_feat_asw_kernel<<<h->nb, 128, 0, st>>>(h->runs, h->H, h->W, np, L, static_cast<const uint8_t*>(vr_fine), h->list, h->rec, h->feat);
  sc_feat_cos_kernel<<<h->nb, 128, 0, st>>>(h->H, h->W, np, h->fl, h->fr, h->list, h->rec, h->feat);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(std::string("sc_features: ") + cudaGetErrorString(e));
}

int sc_decide(void* hv, const void* mask2, float doff, void* disp, void* occ, void* conf, void* stream) {
  ScHandle* h = static_cast<ScHandle*>(hv);
  if (!h || !mask2 || !disp || !occ || !conf) return Fail("sc_decide: null argument");
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  sc_sat_row_kernel<<<dim3(h->H, h->runs), 32, 0, st>>>(h->H, h->W, static_cast<const uint8_t*>(mask2), h->sat);
  sc_decide_kernel<<<h->nb, 128, 0, st>>>(h->H, h->W, h->np, h->cfg, doff, h->list, h->rec, h->feat, static_cast<const uint8_t*>(mask2), h->sat,
                                          h->mlp, static_cast<float*>(disp), static_cast<float*>(occ), static_cast<float*>(conf), h->code,
                                          h->keep ? h->dbg : nullptr);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(std::string("sc_decide: ") + cudaGetErrorString(e));
}

int sc_choose(void* hv, const void* lg, const void* x3, const void* lr, const void* vl, const void* vr, const void* vr_fine, const void* mask2,
              float doff, void* disp, void* occ, void* conf, void* stream) {
  (void)vl;
  if (sc_features(hv, lg, x3, lr, vr, vr_fine, stream) != 0) return -1;
  return sc_decide(hv, mask2, doff, disp, occ, conf, stream);
}

int sc_keep_features(void* hv, int on) {
  ScHandle* h = static_cast<ScHandle*>(hv);
  if (!h) return Fail("sc_keep_features: null handle");
  if (on && !h->dbg) {
    const size_t nb = 4 * static_cast<size_t>(kFeat) * h->np;
    if (cudaMalloc(&h->dbg, nb) != cudaSuccess) return Fail("sc_keep_features: cudaMalloc");
    if (cudaMemset(h->dbg, 0, nb) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return Fail("sc_keep_features: cudaMemset");
  }
  h->keep = on != 0;
  return 0;
}

const void* sc_debug(void* hv, const char* name, size_t* bytes) {
  ScHandle* h = static_cast<ScHandle*>(hv);
  if (!h || !name) return nullptr;
  const size_t np = static_cast<size_t>(h->np);
  size_t nb = 0;
  const void* p = nullptr;
  if (!std::strcmp(name, "code")) { p = h->code; nb = np; }
  else if (!std::strcmp(name, "fl")) { p = h->fl; nb = 2 * kEncC * np; }
  else if (!std::strcmp(name, "fr")) { p = h->fr; nb = 2 * kEncC * np; }
  else if (!std::strcmp(name, "cc")) { p = h->cc; nb = 12 * static_cast<size_t>(h->runs) * (h->H / 4) * (h->W / 4); }
  else if (!std::strcmp(name, "feat") && h->dbg) { p = h->dbg; nb = 4 * static_cast<size_t>(kFeat) * np; }
  if (bytes) *bytes = nb;
  return p;
}

}  // extern "C"
