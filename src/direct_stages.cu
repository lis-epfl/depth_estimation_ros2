// See include/depth_estimation_ros2/direct_stages.h.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <cstdio>
#include <cstring>

#include "depth_estimation_ros2/direct_stages.h"

namespace {
char g_err[256] = "";
int Fail(const char* m) { snprintf(g_err, sizeof g_err, "%s", m); return -1; }
int Status(const char* w) {
  const cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return 0;
  snprintf(g_err, sizeof g_err, "%s: %s", w, cudaGetErrorString(e));
  return -1;
}

// ------------------------------------------------------------------------------------------------------ sampling --
struct Tex4 { cudaTextureObject_t t[4]; };
struct Cam8 { unsigned code; };             // the camera of view v in bits 4 v, 4 v + 1

__device__ __forceinline__ uint32_t pk(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// A colour value s = 2 v - 1 (v = 0 .. 1) as the grey level 127.5 (s + 1), rounded to a whole number and kept within 0 .. 255. Adding 1.5 x 2^23
// leaves a float32 without fraction bits, so its lowest byte is the level. The sum has to be a step of its own: 127.5f + 12582912.f is no
// float32 number, and one fused operation with it gave 256, that is black, for white. SelfTest() compares the two ends of the range.
__device__ __forceinline__ uint32_t level(float s) { return __float_as_uint(fminf(fmaxf(fmaf(s, 127.5f, 127.5f), 0.f), 255.f) + 12582912.f) & 255u; }

constexpr int kBX = 32, kBY = 8;       // cells per block
constexpr int kTaps = 4;
// a rotated 2 x 2 pattern (fisheye pixels): with the bilinear kernel the variance of the piece chain (blur sigma 0.7 + two bilinear resamplings)
__host__ __device__ __forceinline__ void tap(int k, float ta, float tb, float& a, float& b) {
  const float s = (k & 1) ? -1.f : 1.f;
  a = (k & 2) ? -tb * s : ta * s;
  b = (k & 2) ? ta * s : tb * s;
}
constexpr float g_ta = 1.053f, g_tb = 0.491f;

// One thread per cell (4 rows x 2 native columns). FORM 24: the native pixels; 32: the same as s8 (v - 128, 24 bytes + 8 zero bytes: the stem
// kernel's records); 48: the pair at twice the column rate; 0: grey only.
// Staged through shared memory so that the global stores are whole 32-byte sectors.
template <int FORM, bool GREY>
__global__ void __launch_bounds__(kBX * kBY) ds_sample_kernel(const float2* __restrict__ ctl, const uint32_t* __restrict__ mask, Tex4 tex, Cam8 cam,
                                                             int NCY, int NCX, int gap, uint4* __restrict__ out, uint2* __restrict__ grey, float ta, float tb) {
  constexpr int CW = FORM == 48 ? 4 : 2;                                    // sampled columns per cell
  constexpr int NC = FORM == 32 ? 2 : FORM / 8, NO = NC ? NC : 1;           // 16-byte chunks per cell (FORM 0: none)
  __shared__ uint4 sO[NC ? kBX * kBY * NO : 1];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * kBX + tx, cx0 = blockIdx.x * kBX, cy0 = blockIdx.y * kBY, cx = cx0 + tx, cy = cy0 + ty, v = blockIdx.z;
  const float2* C = ctl + (static_cast<size_t>(v) * (NCY + 1) + cy) * (NCX + 1) + cx;
  const float2 a0 = C[0], a1 = C[1], b0 = C[NCX + 1], b1 = C[NCX + 2];
  const uint32_t m = mask[(static_cast<size_t>(v) * NCY + cy) * NCX + cx];
  const int k4 = (cam.code >> (4 * v)) & 3;
  const cudaTextureObject_t t = k4 == 0 ? tex.t[0] : k4 == 1 ? tex.t[1] : k4 == 2 ? tex.t[2] : tex.t[3];   // (no run-time index: it would spill)
  float r[4][CW], g[4][CW], b[4][CW];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float fy = (i + 0.5f) * 0.25f;
    const float lu = fmaf(fy, b0.x - a0.x, a0.x), lv = fmaf(fy, b0.y - a0.y, a0.y), ru = fmaf(fy, b1.x - a1.x, a1.x), rv = fmaf(fy, b1.y - a1.y, a1.y);
#pragma unroll
    for (int j = 0; j < CW; ++j) {
      const float fx = (j + 0.5f) / CW, u = fmaf(fx, ru - lu, lu) + 0.5f, w = fmaf(fx, rv - lv, lv) + 0.5f;
      float sr = 0.f, sg = 0.f, sb = 0.f;
#pragma unroll
      for (int k = 0; k < kTaps; ++k) {
        float da, db;
        tap(k, ta, tb, da, db);
        const float4 q = tex2D<float4>(t, u + da, w + db);
        sr += q.z; sg += q.y; sb += q.x;                                    // BGRA
      }
      const bool ok = CW == 4 ? (m >> (8 + i * 4 + j)) & 1u : (m >> (i * 2 + j)) & 1u;
      r[i][j] = ok ? fmaf(sr, 2.f / kTaps, -1.f) : -1.f;
      g[i][j] = ok ? fmaf(sg, 2.f / kTaps, -1.f) : -1.f;
      b[i][j] = ok ? fmaf(sb, 2.f / kTaps, -1.f) : -1.f;
    }
  }
  if (GREY) {                                                               // the grey native pair, SpaceToDepth(2)
    float q[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (CW == 2) {
          q[i][j] = (r[i][j] + g[i][j] + b[i][j]) * (1.f / 3.f);
        } else {
          const int e = 2 * j < CW - 1 ? 2 * j : 0;                         // (a native pixel = the mean of its two fine columns)
          q[i][j] = ((m >> (i * 2 + j)) & 1u) ? (r[i][e] + g[i][e] + b[i][e] + r[i][e + 1] + g[i][e + 1] + b[i][e + 1]) * (1.f / 6.f) : -1.f;
        }
      }
    uint2* o = grey + (static_cast<size_t>(v) * 2 * NCY + 2 * cy) * NCX + cx;
    o[0] = make_uint2(pk(q[0][0], q[0][1]), pk(q[1][0], q[1][1]));
    o[NCX] = make_uint2(pk(q[2][0], q[2][1]), pk(q[3][0], q[3][1]));
  }
  if (NC) {
    if (FORM == 32) {                                                       // v = 127.5 (x + 1), rounded; v - 128 in two's complement
      uint32_t w[6];
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const float(&s)[4][CW] = c == 0 ? r : c == 1 ? g : b;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t u = 0u;
#pragma unroll
          for (int k = 0; k < 4; ++k) u |= level(s[2 * e + (k >> 1)][k & 1]) << (8 * k);
          w[2 * c + e] = u ^ 0x80808080u;
        }
      }
      sO[tid * NO] = make_uint4(w[0], w[1], w[2], w[3]);
      sO[tid * NO + NO - 1] = make_uint4(w[4], w[5], 0u, 0u);
    } else
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float(&s)[4][CW] = c == 0 ? r : c == 1 ? g : b;
      if (CW == 2) {
        sO[tid * NO + c % NO] = make_uint4(pk(s[0][0], s[0][1]), pk(s[1][0], s[1][1]), pk(s[2][0], s[2][1]), pk(s[3][0], s[3][1]));
      } else {
        constexpr int J2 = CW == 4 ? 2 : 0, J3 = CW == 4 ? 3 : 0;
        sO[tid * NO + (2 * c) % NO] = make_uint4(pk(s[0][0], s[0][1]), pk(s[0][J2], s[0][J3]), pk(s[1][0], s[1][1]), pk(s[1][J2], s[1][J3]));
        sO[tid * NO + (2 * c + 1) % NO] = make_uint4(pk(s[2][0], s[2][1]), pk(s[2][J2], s[2][J3]), pk(s[3][0], s[3][1]), pk(s[3][J2], s[3][J3]));
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NO; ++i) {
      const int q = tid + i * kBX * kBY, yy = q / (NO * kBX), xx = q - yy * NO * kBX;
      out[((static_cast<size_t>(v < 4 ? v : v + gap) * NCY + cy0 + yy) * NCX + cx0) * NO + xx] = sO[q];
    }
  }
}

// ----------------------------------------------------------------------------------------------------------- head --
// One thread per quarter-resolution cell: its 4 x 4 fine-column sub-pixels (sph_d2s_kernel's operations in their order), then per output
// pixel the nearest trusted of its two columns (hx_pool_kernel's rule, ratio 2).
// The softmax's exponentials and quotients are the hardware's approximate ones (denominators 1 .. 4): the results differ from the old chain's by
// rounding (relative 1e-6), the kernel is limited by memory instead of by 128 IEEE divisions per cell.
__device__ __forceinline__ float Ex(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * 1.4426950409f)); return r; }
__device__ __forceinline__ float Rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
template <int FMT>
__global__ void __launch_bounds__(256) ds_head_kernel(int h, int w, const void* __restrict__ lgv, const float* __restrict__ x3, float ratio, float diff,
                                                      float live, int gate, float tmin, float* __restrict__ disp, float* __restrict__ occ,
                                                      float* __restrict__ conf, int* __restrict__ bad) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y, n = blockIdx.z;
  if (j >= w || i >= h) return;
  const size_t hw = static_cast<size_t>(h) * w;
  const float* X = x3 + static_cast<size_t>(n) * 3 * hw;
  float v0[3][3], v1[3][3], v2[3][3];                                       // disp, occ, conf of the 3 x 3 cells (replicated border)
#pragma unroll
  for (int a = 0; a < 3; ++a)
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      const size_t o = static_cast<size_t>(min(max(i + a - 1, 0), h - 1)) * w + min(max(j + b - 1, 0), w - 1);
      v0[a][b] = X[o]; v1[a][b] = X[hw + o]; v2[a][b] = X[2 * hw + o];
    }
  bool sound = true;                                                        // every number is finite (a comparison with "not a number" is false)
  float L[64];
  if (FMT == 1) {
    const uint4* p = reinterpret_cast<const uint4*>(static_cast<const __half*>(lgv) + ((static_cast<size_t>(n) * h + i) * w + j) * 64);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint4 u = p[c];
      const uint32_t e[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&e[k]));
        L[8 * c + 2 * k] = f.x; L[8 * c + 2 * k + 1] = f.y;
      }
    }
  } else {
    const float* p = static_cast<const float*>(lgv) + static_cast<size_t>(n) * 64 * hw + static_cast<size_t>(i) * w + j;
#pragma unroll
    for (int c = 0; c < 64; ++c) L[c] = p[c * hw];
  }
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    float pd[2], po[2], pc[2];
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      float sd[2], so[2], sc[2];
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int b = 2 * x + e2, qa = a >> 1, ra = a & 1, qb = b >> 1, rb = b & 1, q = 2 * qa + qb, r = 2 * ra + rb;
        float l[4], m = -1e30f, e[4], se = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { l[t] = L[(t * 4 + r) * 4 + q]; m = fmaxf(m, l[t]); }
#pragma unroll
        for (int t = 0; t < 4; ++t) { e[t] = Ex(l[t] - m); se += e[t]; }
        const float rs = Rcp(se);
#pragma unroll
        for (int t = 0; t < 4; ++t) e[t] *= rs;
        const float d4[4] = {v0[qa][qb], v0[qa][qb + 1], v0[qa + 1][qb], v0[qa + 1][qb + 1]};
        if (gate) {
          float dmax = -1e4f, dmin = 1e4f, emax = 0.f;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            if (e[t] > live) { dmax = fmaxf(dmax, d4[t]); dmin = fminf(dmin, d4[t]); }
            emax = fmaxf(emax, e[t]);
          }
          if (dmax - dmin > diff && dmax >= ratio * fmaxf(dmin, 1e-3f)) {
            float cnt = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) { e[t] = e[t] >= emax ? 1.f : 0.f; cnt += e[t]; }
            const float rc = Rcp(cnt);
#pragma unroll
            for (int t = 0; t < 4; ++t) e[t] *= rc;
          }
        }
        const float o4[4] = {v1[qa][qb], v1[qa][qb + 1], v1[qa + 1][qb], v1[qa + 1][qb + 1]};
        const float c4[4] = {v2[qa][qb], v2[qa][qb + 1], v2[qa + 1][qb], v2[qa + 1][qb + 1]};
        float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { s0 += e[t] * d4[t]; s1 += e[t] * o4[t]; s2 += e[t] * c4[t]; }
        sd[e2] = s0; so[e2] = s1; sc[e2] = s2;
      }
      sound = sound && fabsf(sd[0]) + fabsf(so[0]) + fabsf(sc[0]) < 1e6f && fabsf(sd[1]) + fabsf(so[1]) + fabsf(sc[1]) < 1e6f;
      const float t0 = so[0] * sc[0], t1 = so[1] * sc[1], k0 = t0 >= tmin ? 1000.f + sd[0] : t0, k1 = t1 >= tmin ? 1000.f + sd[1] : t1;
      const bool a0 = k0 > -1.f, second = a0 ? k1 > k0 : k1 > -1.f;         // (a NaN key never wins; both NaN: no value, no trust)
      pd[x] = second ? sd[1] * .5f : a0 ? sd[0] * .5f : 0.f; po[x] = second ? so[1] : a0 ? so[0] : 0.f; pc[x] = second ? sc[1] : a0 ? sc[0] : 0.f;
      if (!(fabsf(pd[x]) + fabsf(po[x]) + fabsf(pc[x]) < 1e6f)) pd[x] = po[x] = pc[x] = 0.f;      // nothing that is not finite leaves the head
    }
    const size_t o = (static_cast<size_t>(n) * 4 * h + 4 * i + a) * 2 * w + 2 * j;
    *reinterpret_cast<float2*>(disp + o) = make_float2(pd[0], pd[1]);
    *reinterpret_cast<float2*>(occ + o) = make_float2(po[0], po[1]);
    *reinterpret_cast<float2*>(conf + o) = make_float2(pc[0], pc[1]);
  }
  if (bad && !sound) bad[(n * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = 1;
}

// The same step for a network with TWO VALUES PER CELL (C = 144 channels of logits, 160 with a trust for every output pixel, 176 with the comparison of the pictures, whose result `moves` is applied first: pair_align.h; tail_plugin.cpp): every sub-pixel chooses among the answers of its 2 x 2 cells and their other
// hypotheses. Values within 10 % + 1/2 px of each other belong to one SURFACE (fading out at twice that); given out is the surface with the largest share, blended within itself. two [n][4][h][w]: the disparity in front of the verification stage, the other hypothesis of the matching, its weight, the answer
// (all in cells). The other hypothesis is d1 + d2 - answer (what the verification stage did not take) where the matching has a second one, else d1; plus a small correction of the network.
// safe > 0: every pixel has a SAFE VALUE, up to which its ray is free with probability 1 - safe: 1 + safe value = (1 + n0) x exp(z), n0 = the nearest surface at which the shares, summed up from the near side, reach `safe`,
// z = what the network has learned to add (channels 131 + 4 level .. + 3: four values per cell, 2 x 2 output pixels each; quantile loss on exact distances; level 0 / 1 / 2: safe = 5 / 10 / 25 %, -1: nothing learned, z = 0).
// SURE is a pixel whose trust (visibility x confidence) reaches tmin and whose way is free: its safe value is not nearer than its reading (kWayRel, kWayAbs). The trust of every other pixel is replaced by
// Code(fair or not, its disparity / the disparity of the nearest safe value) of the columns (ds_rows: rows, ds_merge: looks) that it stands for (a reading more than 1 / kFar times as far as that
// safe value, open sky above all, is given out at 1 / kFar times: the safe value must not get lost with it). The map's ray may end there whatever the pixel
// shows; fair = its trust reaches at least `fair`: together with its neighbours it may mark an obstacle (sure_or_safe.hpp)
constexpr float kStep = 0.345f, kFair = 0.346f, kFar = 0.02f;               // = sure_or_safe.hpp
constexpr float kWayRel = 1.25f, kWayAbs = 0.5f;                            // the disparity of the safe value may exceed that of a sure reading by 1/4 (4/5 of the distance) + 1/2 px
constexpr float kLevels[3] = {0.05f, 0.1f, 0.25f};
__device__ __forceinline__ float Code(bool fair, float ratio) { return kStep * ((fair ? 1.f : 0.f) + fminf(fmaxf(ratio, kFar), 1.f)); }
__device__ __forceinline__ float Ratio(float t) { return fminf(fmaxf((t > kFair ? t - kStep : t) * (1.f / kStep), kFar), 1.f); }

template <int C>
__global__ void __launch_bounds__(256) ds_head2_kernel(int h, int w, const __half* __restrict__ lg, const float* __restrict__ x3, const float* __restrict__ two, const float4* __restrict__ moves, int gate, float tmin, float safe, int level, float fair, float* __restrict__ disp, float* __restrict__ occ, float* __restrict__ conf, int* __restrict__ bad) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y, n = blockIdx.z;
  if (j >= w || i >= h) return;
  const size_t hw = static_cast<size_t>(h) * w;
  const float *X = x3 + static_cast<size_t>(n) * 3 * hw, *Y = two + static_cast<size_t>(n) * 4 * hw;
  const __half* G = lg + static_cast<size_t>(n) * hw * C;
  float V[2][3][3], O[2][3][3], K[2][3][3];                                 // disparity, visibility, confidence of both values of the 3 x 3 cells (replicated border)
  float F[2][3][3];                                                         // additions to the logits of their shares
#pragma unroll
  for (int a = 0; a < 3; ++a)
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      const int jj = min(max(j + b - 1, 0), w - 1);
      const size_t o = static_cast<size_t>(min(max(i + a - 1, 0), h - 1)) * w + jj;
      V[0][a][b] = X[o]; O[0][a][b] = X[hw + o]; K[0][a][b] = X[2 * hw + o];
      const uint2 u = *reinterpret_cast<const uint2*>(G + o * C + 128);
      const float2 e = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), f = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      const float d1 = Y[o], base = Y[2 * hw + o] > 0.02f ? d1 + Y[hw + o] - Y[3 * hw + o] : d1, d = fmaxf(base + 0.1f * f.x, 0.f);
      V[1][a][b] = 4.f * d; O[1][a][b] = static_cast<float>(jj) >= d ? Rcp(1.f + Ex(-e.y)) : 0.f; K[1][a][b] = Rcp(1.f + Ex(-e.x));
      if (C == 176) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          const float4 t = moves[(static_cast<size_t>(n) * 2 + v) * hw + o];
          const float q = K[v][a][b] * t.y;
          V[v][a][b] = fmaxf(V[v][a][b] + t.x, 0.f); K[v][a][b] = q / fmaxf(q + 1.f - K[v][a][b], 1e-6f); F[v][a][b] = t.z;
        }
      }
    }
  float T[4][4];                                                            // what the odds of each pixel's confidence are multiplied with
  if (C >= 160) {
    const uint4* q = reinterpret_cast<const uint4*>(G + (static_cast<size_t>(i) * w + j) * C + 144);
    const uint4 z[2] = {q[0], q[1]};
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const uint32_t v[2] = {a & 1 ? z[a >> 1].z : z[a >> 1].x, a & 1 ? z[a >> 1].w : z[a >> 1].y};
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v[b]));
        T[a][2 * b] = Ex(fminf(fmaxf(f.x, -10.f), 10.f)); T[a][2 * b + 1] = Ex(fminf(fmaxf(f.y, -10.f), 10.f));
      }
    }
  }
  float way[4] = {1.f, 1.f, 1.f, 1.f};                                      // exp(z)
  if (level >= 0)
#pragma unroll
    for (int k = 0; k < 4; ++k) way[k] = Ex(fminf(fmaxf(__half2float(G[(static_cast<size_t>(i) * w + j) * C + 131 + 4 * level + k]), -4.f), 4.f));
  uint4 P[16];                                                              // the logits, two per word
#pragma unroll
  for (int c = 0; c < 16; ++c) P[c] = reinterpret_cast<const uint4*>(G + (static_cast<size_t>(i) * w + j) * C)[c];
  bool sound = true;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    float pd[2], po[2], pc[2];
#pragma unroll
    for (int x = 0; x < 2; ++x) {
      float sd[2], so[2], sc[2], sn[2] = {0.f, 0.f};                        // sn: the safe values of the two columns
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        const int b = 2 * x + e2, qa = a >> 1, ra = a & 1, qb = b >> 1, rb = b & 1, r = 2 * ra + rb;
        float e[8], m = -1e30f, se = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {                                       // k = 4 value + cell: channel 64 value + 16 cell + 4 r + 2 qa + qb
          const uint4& q = P[2 * k + (r >> 1)];
          const uint32_t v = (r & 1) ? (qa ? q.w : q.z) : (qa ? q.y : q.x);
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
          e[k] = qb ? f.y : f.x;
          if (C == 176) e[k] += F[k >> 2][qa + ((k >> 1) & 1)][qb + (k & 1)];
          m = fmaxf(m, e[k]);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) { e[k] = Ex(e[k] - m); se += e[k]; }
        float v[8], dmax = -1e4f, dmin = 1e4f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { v[k] = V[k >> 2][qa + ((k >> 1) & 1)][qb + (k & 1)]; dmax = fmaxf(dmax, v[k]); dmin = fminf(dmin, v[k]); }
        float all[8];                                                       // the shares before the choice of a surface
        const float least = safe * se;
#pragma unroll
        for (int k = 0; k < 8; ++k) all[k] = e[k];
        if (gate && dmax - dmin > 0.1f * dmin + 0.5f) {                     // (else all eight belong together)
          float best = -1.f, vb = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const float g = Rcp(0.1f * v[k] + 0.5f);
            float mass = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) mass += e[q] * __saturatef(2.f - fabsf(v[q] - v[k]) * g);
            if (mass > best) { best = mass; vb = v[k]; }
          }
          const float g = Rcp(0.1f * vb + 0.5f);
          se = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) { e[k] *= __saturatef(2.f - fabsf(v[k] - vb) * g); se += e[k]; }
        }
        const float rs = Rcp(se);
#pragma unroll
        for (int k = 0; k < 8; ++k) e[k] *= rs;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int A = qa + ((k >> 1) & 1), B = qb + (k & 1);
          s0 += e[k] * V[k >> 2][A][B]; s1 += e[k] * O[k >> 2][A][B]; s2 += e[k] * K[k >> 2][A][B];
        }
        if (C >= 160) { const float q = s2 * T[a][b]; s2 = q / fmaxf(q + 1.f - s2, 1e-6f); }
        if (safe > 0.f) {
          float n0 = s0;                                                    // (all eight belong together: the blend of all)
          if (dmax - dmin > 0.1f * dmin + 0.5f) {
          n0 = -1.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            float sum = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) sum += v[q] >= v[k] ? all[q] : 0.f;
            if (sum >= least) n0 = fmaxf(n0, v[k]);
          }
          const float g = Rcp(0.1f * n0 + 0.5f);
          float mass = 0.f, mean = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) { const float t = all[k] * __saturatef(2.f - fabsf(v[k] - n0) * g); mass += t; mean += t * v[k]; }
          n0 = mean * Rcp(mass);
          }
          sn[e2] = fmaxf((1.f + fmaxf(n0, 0.f)) * way[2 * (a >> 1) + x] - 1.f, 0.f);
        }
        sd[e2] = s0; so[e2] = s1; sc[e2] = s2;
      }
      sound = sound && fabsf(sd[0]) + fabsf(so[0]) + fabsf(sc[0]) < 1e6f && fabsf(sd[1]) + fabsf(so[1]) + fabsf(sc[1]) < 1e6f;
      const float t0 = so[0] * sc[0], t1 = so[1] * sc[1];
      const bool sure0 = t0 >= tmin && (!(safe > 0.f) || sn[0] <= kWayRel * sd[0] + kWayAbs), sure1 = t1 >= tmin && (!(safe > 0.f) || sn[1] <= kWayRel * sd[1] + kWayAbs);
      const float k0 = sure0 ? 1000.f + sd[0] : t0, k1 = sure1 ? 1000.f + sd[1] : t1;
      const bool a0 = k0 > -1.f, second = a0 ? k1 > k0 : k1 > -1.f;         // (as in ds_head_kernel)
      pd[x] = second ? sd[1] * .5f : a0 ? sd[0] * .5f : 0.f; po[x] = second ? so[1] : a0 ? so[0] : 0.f; pc[x] = second ? sc[1] : a0 ? sc[0] : 0.f;
      if (!(fabsf(pd[x]) + fabsf(po[x]) + fabsf(pc[x]) < 1e6f)) pd[x] = po[x] = pc[x] = 0.f;
      else if (safe > 0.f && !(second ? sure1 : sure0)) {                  // (neither is sure)
        const float near = fmaxf(sn[0], sn[1]);
        pd[x] = fmaxf(pd[x], 0.5f * kFar * near); pc[x] = Code(po[x] * pc[x] >= fair, 2.f * pd[x] / fmaxf(near, 1e-3f)); po[x] = 1.f;
      }
    }
    const size_t o = (static_cast<size_t>(n) * 4 * h + 4 * i + a) * 2 * w + 2 * j;
    *reinterpret_cast<float2*>(disp + o) = make_float2(pd[0], pd[1]);
    *reinterpret_cast<float2*>(occ + o) = make_float2(po[0], po[1]);
    *reinterpret_cast<float2*>(conf + o) = make_float2(pc[0], pc[1]);
  }
  if (bad && !sound) bad[(n * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = 1;
}

// The rows of a finer network grid -> the pipeline's: input row i belongs to output row floor((2 i + 1) h_out / (2 h_in))
// (coded: the trust of the uncertain ones carries their safe values, ds_head2 with safe > 0: the nearest of them stays)
__global__ void ds_rows_kernel(const float* __restrict__ d, const float* __restrict__ o, const float* __restrict__ c, int hi, int ho, int w, float tmin, int coded,
                               float* __restrict__ disp, float* __restrict__ occ, float* __restrict__ conf) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, n = blockIdx.z;
  if (x >= w || y >= ho) return;
  const int i0 = (2 * y * hi + ho - 1) / (2 * ho), i1 = (2 * (y + 1) * hi + ho - 1) / (2 * ho);
  float best = -1.f, a[3] = {0.f, 0.f, 0.f}, sn = 0.f;
  for (int i = i0; i < i1; ++i) {
    const size_t k = (static_cast<size_t>(n) * hi + i) * w + x;
    const float t = o[k] * c[k], key = t >= tmin ? 1000.f + d[k] : t;
    if (key > best) { best = key; a[0] = d[k]; a[1] = o[k]; a[2] = c[k]; }
    if (coded && t < tmin) sn = fmaxf(sn, d[k] / Ratio(t));
  }
  if (coded && best > 0.f && best < tmin) { a[0] = fmaxf(a[0], kFar * sn); a[1] = 1.f; a[2] = Code(best > kFair, a[0] / fmaxf(sn, 1e-3f)); }
  const size_t k = (static_cast<size_t>(n) * ho + y) * w + x;
  disp[k] = a[0]; occ[k] = a[1]; conf[k] = a[2];
}

// ---------------------------------------------------------------------------------------------------------- merge --
struct PairGeo { int cam[2]; float b; float daz; float E[2][9]; float e[9]; };   // = sph_fused.cu SphPairGeo / SphGeo (a change there has to be made here too)
struct Geo { PairGeo pg[4]; int nrun[4]; int runs[4][8]; };
static_assert(sizeof(PairGeo) == 124 && sizeof(Geo) == 640, "the copy of SphPairGeo / SphGeo (sph_fused.cu) has another size");

// setup: per window pixel and run the nearest grid cell (sph_fuse_blend_kernel's lookup, same operations)
__global__ void ds_tab_kernel(ds_sph_view c, const uint8_t* __restrict__ vl, const uint8_t* __restrict__ vr, uint16_t* __restrict__ tab, uint8_t* __restrict__ st) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y, k = blockIdx.z;
  if (col >= c.WIN || r >= c.H) return;
  const Geo* G = static_cast<const Geo*>(c.geo);
  const float2 er = static_cast<const float2*>(c.wrow)[r], ec = static_cast<const float2*>(c.wcol)[col];
  const float u0 = er.x * ec.x, u1 = er.x * ec.y, u2 = er.y;
  const int plane = c.RH * c.RW, o = (k * c.H + r) * c.WIN + col;
  const float cxg = 0.5f * static_cast<float>(c.RW - 1), cyg = 0.5f * static_cast<float>(c.RH - 1);
  bool any = false;
  for (int n = 0; n < 2; ++n) {
    tab[2 * o + n] = 0xFFFFu;
    if (n >= G->nrun[k]) continue;
    const int i = G->runs[k][n], p = i >> 1, role = i & 1;
    const float* E = G->pg[p].E[role];
    const float d1 = u0 * E[0] + u1 * E[1] + u2 * E[2], d2 = u0 * E[3] + u1 * E[4] + u2 * E[5], d3 = u0 * E[6] + u1 * E[7] + u2 * E[8];
    const float phi = asinf(fminf(fmaxf(d1, -1.f), 1.f)), alpha = atan2f(d3, d2);
    const float xi = rintf(fmaf(phi, c.rpxr, cxg)), yi = rintf(fmaf(-alpha, c.rpxr_a, cyg));
    if (!(xi >= 0.f && xi < static_cast<float>(c.RW) && yi >= 0.f && yi < static_cast<float>(c.RH))) continue;
    const int gi = static_cast<int>(yi) * c.RW + static_cast<int>(xi);
    if (!(role ? vr : vl)[p * plane + gi]) continue;
    tab[2 * o + n] = static_cast<uint16_t>(gi);
    any = true;
  }
  st[o] = any ? 1 : 0;
}
// setup: the coverage fill's source (sph_fill_kernel's order: squared distance, then row, then column offset)
__global__ void ds_fill_kernel(int H, int WIN, int R, uint8_t* st) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y, k = blockIdx.z;
  if (col >= WIN || r >= H) return;
  const int o = (k * H + r) * WIN + col;
  if (st[o] != 0) return;
  int best = 0x7fffffff, code = 0;
  for (int dy = -R; dy <= R; ++dy)
    for (int dx = -R; dx <= R; ++dx) {
      const int y = r + dy, x = col + dx;
      if (y < 0 || y >= H || x < 0 || x >= WIN || st[(k * H + y) * WIN + x] != 1) continue;
      const int key = ((dy * dy + dx * dx) << 8) | ((dy + R) << 4) | (dx + R);
      if (key < best) { best = key; code = 3 + (dy + 3) * 7 + (dx + 3); }
    }
  if (code) st[o] = static_cast<uint8_t>(code);
}

__global__ void __launch_bounds__(256) ds_merge_kernel(ds_sph_view c, const uint16_t* __restrict__ tab, const uint8_t* __restrict__ st, const float* __restrict__ disp,
                                                       const float* __restrict__ dr, const uint8_t* __restrict__ wr, const float* __restrict__ occ,
                                                       const float* __restrict__ conf, int coded, float* __restrict__ q, float* __restrict__ tr) {
  __shared__ float sE[2][4];                                                // per run: E row 0 (sin phi of the ray), the baseline
  __shared__ int sR[2];                                                     // per run: 2 p + role, -1 = none
  const int col = blockIdx.x * 32 + threadIdx.x, r = blockIdx.y * 8 + threadIdx.y, k = blockIdx.z, tid = threadIdx.y * 32 + threadIdx.x;
  if (tid < 2) {
    const Geo* G = static_cast<const Geo*>(c.geo);
    const int i = tid < G->nrun[k] ? G->runs[k][tid] : -1;
    sR[tid] = i;
    if (i >= 0) {
      const PairGeo* g = &G->pg[i >> 1];
      sE[tid][0] = g->E[i & 1][0]; sE[tid][1] = g->E[i & 1][1]; sE[tid][2] = g->E[i & 1][2]; sE[tid][3] = g->b;
    }
  }
  const bool in0 = col < c.WIN && r < c.H;
  const int o = in0 ? (k * c.H + r) * c.WIN + col : 0;
  const int s = in0 ? st[o] : 0;
  __syncthreads();
  if (!in0) return;
  if (s == 0) {
    q[o] = 0.f; tr[o] = 0.f;
    return;
  }
  const int dy = s > 1 ? (s - 3) / 7 - 3 : 0, dx = s > 1 ? (s - 3) % 7 - 3 : 0, rr = r + dy, cc = col + dx, oo = o + dy * c.WIN + dx;
  const float2 er = static_cast<const float2*>(c.wrow)[rr], ec = static_cast<const float2*>(c.wcol)[cc];
  const float u0 = er.x * ec.x, u1 = er.x * ec.y, u2 = er.y;
  const uint32_t t2 = *reinterpret_cast<const uint32_t*>(tab + 2 * oo);
  const int plane = c.RH * c.RW;
  bool in[2] = {false, false};
  float qc[2] = {0.f, 0.f}, tc[2] = {0.f, 0.f}, wc[2] = {0.f, 0.f};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int g0 = n ? t2 >> 16 : t2 & 0xFFFFu;
    if (g0 == 0xFFFF) continue;
    const int i = sR[n], p = i >> 1, role = i & 1, gi = p * plane + g0, X = g0 % c.RW;
    const float d1 = u0 * sE[n][0] + u1 * sE[n][1] + u2 * sE[n][2], s1 = fminf(fmaxf(d1, -1.f), 1.f);
    const float d = role ? dr[gi] : disp[gi], dd = d * c.irpxr;
    float sdd, cdd;
    sincosf(dd, &sdd, &cdd);
    const float2 pc = static_cast<const float2*>(c.col)[X];
    const float cs = role ? fmaf(pc.x, cdd, -pc.y * sdd) : fmaf(pc.x, cdd, pc.y * sdd);
    float t = 0.f;
    if (!role) t = __fmul_rn(conf[gi], occ[gi]);
    else if (wr[gi]) {
      const int xs = static_cast<int>(fminf(fmaxf(rintf(__fadd_rn(static_cast<float>(X), d)), 0.f), static_cast<float>(c.RW - 1)));
      const int gs = gi - X + xs;
      t = __fmul_rn(conf[gs], occ[gs]);
    }
    in[n] = true;
    qc[n] = c.K * __fdividef(sdd, fmaxf(sE[n][3] * cs, 1e-6f));
    tc[n] = t;
    wc[n] = __fadd_rn(__fmul_rn(t, fmaf(-s1, s1, 1.f)), 1e-6f);
  }
  float qq, tt;
  if (in[0] && in[1] && fabsf(__fsub_rn(qc[0], qc[1])) <= fmaxf(0.5f, __fmul_rn(0.10f, fminf(qc[0], qc[1])))) {
    const float ws = fmaxf(__fadd_rn(wc[0], wc[1]), 1e-12f);
    qq = __fdiv_rn(__fadd_rn(__fmul_rn(wc[0], qc[0]), __fmul_rn(wc[1], qc[1])), ws);
    tt = __fdiv_rn(__fadd_rn(__fmul_rn(wc[0], tc[0]), __fmul_rn(wc[1], tc[1])), ws);
  } else {
    const bool first = wc[0] >= wc[1];
    qq = first ? qc[0] : qc[1]; tt = first ? tc[0] : tc[1];
  }
  if (coded) {                                                              // the trust of uncertain looks carries their safe values (ds_head2): a trusted look wins over an uncertain one, the nearest safe value of two uncertain ones stays
    const bool a = in[0] && tc[0] >= 0.7f, b = in[1] && tc[1] >= 0.7f;
    if (a != b) { qq = a ? qc[0] : qc[1]; tt = a ? tc[0] : tc[1]; }
    else if (!a) {
      const float n0 = in[0] && tc[0] > 0.f ? qc[0] / Ratio(tc[0]) : 0.f, n1 = in[1] && tc[1] > 0.f ? qc[1] / Ratio(tc[1]) : 0.f, near = fmaxf(n0, n1);
      qq = fmaxf(qq, kFar * near);
      tt = near > 0.f ? Code((n0 > 0.f && tc[0] > kFair) || (n1 > 0.f && tc[1] > kFair), qq / near) : qq == 0.f ? fmaxf(tc[0], tc[1]) : 0.f;   // (nothing up to infinity: a measurement as well, not a missing number, F7Pipeline::Count)
    }
  }
  if (coded && s > 1 && tt > 0.f && tt < 0.7f) qq /= Ratio(tt);             // a filled pixel carries no trust: of an uncertain one it gets the safe value
  q[o] = qq;
  tr[o] = s > 1 ? 0.f : tt;
}
}  // namespace

extern "C" {

const char* ds_last_error(void) { return g_err; }

void ds_taps(float xy[8]) { for (int k = 0; k < 4; ++k) tap(k, g_ta, g_tb, xy[2 * k], xy[2 * k + 1]); }

unsigned long long ds_make_texture(const void* p, int W, int H, int pitch) {
  cudaResourceDesc rd;
  memset(&rd, 0, sizeof rd);
  rd.resType = cudaResourceTypePitch2D;
  rd.res.pitch2D.devPtr = const_cast<void*>(p);
  rd.res.pitch2D.desc = cudaCreateChannelDesc<uchar4>();
  rd.res.pitch2D.width = W; rd.res.pitch2D.height = H; rd.res.pitch2D.pitchInBytes = pitch;
  cudaTextureDesc td;
  memset(&td, 0, sizeof td);
  td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
  td.filterMode = cudaFilterModeLinear;
  td.readMode = cudaReadModeNormalizedFloat;
  cudaTextureObject_t t = 0;
  if (cudaCreateTextureObject(&t, &rd, &td, nullptr) != cudaSuccess) { Status("cudaCreateTextureObject"); return 0; }
  return t;
}
void ds_free_texture(unsigned long long t) { if (t) cudaDestroyTextureObject(t); }

int ds_sample(const void* ctl, const void* mask, const unsigned long long tex[4], const int cam[8], int NCY, int NCX, int form, int pairs, void* out_lr,
              void* out_grey, void* stream) {
  if (!ctl || !mask || !tex || !cam || (form != 0 && !out_lr) || (form == 0 && !out_grey)) return Fail("ds_sample: null argument");
  if (NCX % kBX != 0 || NCY % kBY != 0) return Fail("ds_sample: the cell grid must be a multiple of 32 x 8");
  if (pairs < 4) return Fail("ds_sample: at least four pairs");
  const int gap = pairs - 4;
  Tex4 T; Cam8 C;
  for (int i = 0; i < 4; ++i) T.t[i] = tex[i];
  C.code = 0u;
  for (int i = 0; i < 8; ++i) C.code |= static_cast<unsigned>(cam[i] & 3) << (4 * i);
  const dim3 blk(kBX, kBY), grd(NCX / kBX, NCY / kBY, 8);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const float2* c = static_cast<const float2*>(ctl); const uint32_t* m = static_cast<const uint32_t*>(mask);
  uint4* o = static_cast<uint4*>(out_lr); uint2* g = static_cast<uint2*>(out_grey);
  if (form == 24 && g) ds_sample_kernel<24, true><<<grd, blk, 0, st>>>(c, m, T, C, NCY, NCX, gap, o, g, g_ta, g_tb);
  else if (form == 24) ds_sample_kernel<24, false><<<grd, blk, 0, st>>>(c, m, T, C, NCY, NCX, gap, o, g, g_ta, g_tb);
  else if (form == 48 && g) ds_sample_kernel<48, true><<<grd, blk, 0, st>>>(c, m, T, C, NCY, NCX, gap, o, g, g_ta, g_tb);
  else if (form == 48) ds_sample_kernel<48, false><<<grd, blk, 0, st>>>(c, m, T, C, NCY, NCX, gap, o, g, g_ta, g_tb);
  else if (form == 32 && g) ds_sample_kernel<32, true><<<grd, blk, 0, st>>>(c, m, T, C, NCY, NCX, gap, o, g, g_ta, g_tb);
  else if (form == 32) ds_sample_kernel<32, false><<<grd, blk, 0, st>>>(c, m, T, C, NCY, NCX, gap, o, g, g_ta, g_tb);
  else if (form == 0) ds_sample_kernel<0, true><<<grd, blk, 0, st>>>(c, m, T, C, NCY, NCX, gap, o, g, g_ta, g_tb);
  else return Fail("ds_sample: form must be 0, 24, 32 or 48");
  return Status("ds_sample_kernel");
}

int ds_head_blocks(int h, int w) { return ((w + 31) / 32) * ((h + 7) / 8); }

int ds_rows(const void* d_in, const void* o_in, const void* c_in, int n, int h_in, int h_out, int w, float trust_min, int coded, void* disp, void* occ, void* conf, void* stream) {
  if (!d_in || !o_in || !c_in || !disp || !occ || !conf) return Fail("ds_rows: null argument");
  if (h_out < 1 || h_in < h_out || h_in > 2 * h_out) return Fail("ds_rows: the network's grid must have between one and two rows per output row");
  ds_rows_kernel<<<dim3((w + 31) / 32, (h_out + 7) / 8, n), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(d_in), static_cast<const float*>(o_in), static_cast<const float*>(c_in), h_in, h_out, w, trust_min, coded, static_cast<float*>(disp), static_cast<float*>(occ), static_cast<float*>(conf));
  return Status("ds_rows_kernel");
}

int ds_head(const void* lg, int fmt, const void* x3, int n, int h, int w, float ratio, float diff, float live, int gate, float trust_min, void* disp, void* occ,
            void* conf, void* bad, void* stream) {
  if (!lg || !x3 || !disp || !occ || !conf) return Fail("ds_head: null argument");
  const dim3 blk(32, 8), grd((w + 31) / 32, (h + 7) / 8, n);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (fmt == 1) ds_head_kernel<1><<<grd, blk, 0, st>>>(h, w, lg, static_cast<const float*>(x3), ratio, diff, live, gate, trust_min, static_cast<float*>(disp), static_cast<float*>(occ), static_cast<float*>(conf), static_cast<int*>(bad));
  else ds_head_kernel<0><<<grd, blk, 0, st>>>(h, w, lg, static_cast<const float*>(x3), ratio, diff, live, gate, trust_min, static_cast<float*>(disp), static_cast<float*>(occ), static_cast<float*>(conf), static_cast<int*>(bad));
  return Status("ds_head_kernel");
}

int ds_head2(const void* lg, int channels, const void* x3, const void* two, const void* moves, int n, int h, int w, int gate, float trust_min, float safe, float fair, void* disp, void* occ, void* conf, void* bad, void* stream) {
  if (!lg || !x3 || !two || !disp || !occ || !conf) return Fail("ds_head2: null argument");
  if (channels != 144 && channels != 160 && channels != 176) return Fail("ds_head2: the logits have 144, 160 or 176 channels");
  if (channels == 176 && !moves) return Fail("ds_head2: this network needs the result of da_run");
  int level = -1;
  for (int k = 0; k < 3; ++k) if (fabsf(safe - kLevels[k]) < 1e-3f) level = k;
  (channels == 176 ? ds_head2_kernel<176> : channels == 160 ? ds_head2_kernel<160> : ds_head2_kernel<144>)<<<dim3((w + 31) / 32, (h + 7) / 8, n), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
      h, w, static_cast<const __half*>(lg), static_cast<const float*>(x3), static_cast<const float*>(two), static_cast<const float4*>(moves), gate, trust_min, safe, level, fair, static_cast<float*>(disp), static_cast<float*>(occ),
      static_cast<float*>(conf), static_cast<int*>(bad));
  return Status("ds_head2_kernel");
}

int ds_merge_tables(void* hv, const void* vl, const void* vr, int fill_r, void* tab, void* state) {
  ds_sph_view c;
  if (!vl || !vr || !tab || !state || sph_view(hv, &c) != 0) return Fail("ds_merge_tables: bad argument");
  if (fill_r < 0 || fill_r > 3) return Fail("ds_merge_tables: fill radius 0..3");
  if (c.RH * c.RW >= 0xFFFF) return Fail("ds_merge_tables: the grid has too many pixels for 16-bit indices");
  const dim3 blk(32, 8), grd((c.WIN + 31) / 32, (c.H + 7) / 8, 4);
  ds_tab_kernel<<<grd, blk>>>(c, static_cast<const uint8_t*>(vl), static_cast<const uint8_t*>(vr), static_cast<uint16_t*>(tab), static_cast<uint8_t*>(state));
  if (fill_r > 0) ds_fill_kernel<<<grd, blk>>>(c.H, c.WIN, fill_r, static_cast<uint8_t*>(state));
  if (cudaDeviceSynchronize() != cudaSuccess) return Status("ds_merge_tables");
  return Status("ds_merge_tables");
}

int ds_merge(void* hv, const void* tab, const void* state, const void* disp, const void* dr, const void* wr, const void* occ, const void* conf, int coded, void* q, void* tr,
             void* stream) {
  ds_sph_view c;
  if (!tab || !state || !disp || !dr || !wr || !occ || !conf || !q || !tr || sph_view(hv, &c) != 0) return Fail("ds_merge: bad argument");
  const dim3 blk(32, 8), grd((c.WIN + 31) / 32, (c.H + 7) / 8, 4);
  ds_merge_kernel<<<grd, blk, 0, static_cast<cudaStream_t>(stream)>>>(c, static_cast<const uint16_t*>(tab), static_cast<const uint8_t*>(state), static_cast<const float*>(disp),
                                                                      static_cast<const float*>(dr), static_cast<const uint8_t*>(wr), static_cast<const float*>(occ),
                                                                      static_cast<const float*>(conf), coded, static_cast<float*>(q), static_cast<float*>(tr));
  return Status("ds_merge_kernel");
}

}  // extern "C"
