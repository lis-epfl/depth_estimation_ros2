// See include/depth_estimation_ros2/pair_align.h.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <cstdio>
#include <cstring>

#include "depth_estimation_ros2/pair_align.h"

namespace {
char g_err[256] = "";
int Fail(const char* m) { snprintf(g_err, sizeof g_err, "%s", m); return -1; }
int Status(const char* w) {
  const cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return 0;
  snprintf(g_err, sizeof g_err, "%s: %s", w, cudaGetErrorString(e));
  return -1;
}
#define UNROLL _Pragma("unroll")
#define DFI __device__ __forceinline__

constexpr int kPad = 16;                    // repeated columns on both sides of the right picture
constexpr int kC = 176;                     // channels of the logits
constexpr int kShifts = 7, kIn = 31, kHidden = 32, kOut = 4;
constexpr int kPlanes = 24;                 // 16-byte planes of the sums of a dual cell: 3 per candidate
constexpr float kSig = 4e-5f;               // variance of the noise in the correlation's denominator
constexpr float kLive = 0.03f;              // the second surface of a pixel counts from this share on

DFI __half2 h2(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
DFI uint32_t u2(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
DFI float2 f2(uint32_t v) { return __half22float2(h2(v)); }
DFI __half2 hh(float a) { return __float2half2_rn(a); }
DFI __half2 lo2(__half2 a, __half2 b) { return h2(__byte_perm(u2(a), u2(b), 0x5410)); }      // (a.x, b.x)
DFI __half2 hi2(__half2 a, __half2 b) { return h2(__byte_perm(u2(a), u2(b), 0x7632)); }      // (a.y, b.y)
DFI float Ex(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * 1.4426950409f)); return r; }
DFI float Rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DFI float Rsq(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__host__ __device__ __forceinline__ int Stride(int h, int w) { return ((h + 1) * (w + 1) + 7) & ~7; }

// ------------------------------------------------------------------------------------------------------- pictures --
// left: the mean of the two fine columns of an output pixel, right: the fine columns; both follow from the native columns with the cubic kernel of the training (a = -0.75), rows in pairs
__global__ void __launch_bounds__(128) da_prepare_kernel(const uint2* __restrict__ grey, int n, int H, int W, uint32_t* __restrict__ L, uint32_t* __restrict__ R) {
  const int q = blockIdx.x * 128 + threadIdx.x, y = q / W, x = q - y * W, v = blockIdx.y;           // one thread per native column and pair of rows
  if (y >= H) return;
  const bool right = v >= n;
  const uint2* p = grey + (static_cast<size_t>(v) * H + y) * (W / 2);
  __half2 a[5];
  UNROLL for (int k = 0; k < 5; ++k) {
    const int c = min(max(x + k - 2, 0), W - 1);
    const uint2 t = p[c >> 1];
    a[k] = h2(__byte_perm(t.x, t.y, c & 1 ? 0x7632 : 0x5410));                                      // (upper row, lower row) of the column
  }
  if (!right) {
    const __half2 m = __hfma2(__hadd2(a[1], a[3]), hh(0.078125f), __hmul2(__hadd2(a[0], a[4]), hh(-0.017578125f)));
    L[(static_cast<size_t>(v) * H + y) * W + x] = u2(__hfma2(a[2], hh(0.87890625f), m));
    return;
  }
  auto cub = [&](__half2 b, __half2 c, __half2 d, __half2 e) { return u2(__hfma2(b, hh(-0.03515625f), __hfma2(c, hh(0.26171875f), __hfma2(d, hh(0.87890625f), __hmul2(e, hh(-0.10546875f)))))); };
  uint32_t* o = R + (static_cast<size_t>(v - n) * H + y) * (2 * W + 2 * kPad) + kPad + 2 * x;
  const uint2 f = make_uint2(cub(a[0], a[1], a[2], a[3]), cub(a[4], a[3], a[2], a[1]));
  *reinterpret_cast<uint2*>(o) = f;
  if (x == 0) for (int k = 1; k <= kPad; ++k) o[-k] = f.x;
  if (x == W - 1) for (int k = 2; k < 2 + kPad; ++k) o[k] = f.y;
}

// ----------------------------------------------------------------------------------------------------------- sums --
// One DUAL CELL (i, j) = the 4 x 4 output pixels between the centres of the cells (i - 1 .. i, j - 1 .. j): they share the same eight candidates k = 4 value + corner (0: i - 1, j - 1; 1: i - 1, j; 2: i, j - 1; 3: i, j).
// Two threads work on it. First each of them finds the surfaces of eight of the pixels (thread 0: the upper half): weights of the eight candidates and place in the right picture, left in shared memory;
// then both go through all these records (only one pixel in seven has a second surface), thread 0 for the shifts 0 .. 3, thread 1 for the shifts 4 .. 6 and the sums of the left picture.
// All sums in fp32: a thin thing may be far darker or brighter than what is behind it, sums in fp16 lose its contrast. The loops are real ones: unrolled the code does not fit into the instruction cache (4.7 instead of 3.4 ms).
// out: planes of 16 bytes [n][24][dual cells], 3 per candidate, fp16: means of the right picture (seven shifts, descending; the weight), variances (seven; of the left picture), covariances (seven; mean of the left picture); variances x 64
DFI float Value(const float* X, const float* Y, const __half* G, size_t hw, int o, int v) {
  if (!v) return X[o];
  const float d1 = Y[o], base = Y[2 * hw + o] > 0.02f ? d1 + Y[hw + o] - Y[3 * hw + o] : d1;
  return 4.f * fmaxf(base + 0.1f * f2(*reinterpret_cast<const uint32_t*>(G + static_cast<size_t>(o) * kC + 130)).x, 0.f);
}

constexpr int kDual = 32;                   // dual cells per block
struct Spot { float x; uint32_t l; };       // place in the right picture (fine column; + 8192 for the lower one of the half's two rows), both rows of the left picture

__global__ void __launch_bounds__(2 * kDual) da_sums_kernel(int h, int w, const __half* __restrict__ lg, const float* __restrict__ x3, const float* __restrict__ two, const uint32_t* __restrict__ Lp,
                                                           const uint32_t* __restrict__ Rp, uint4* __restrict__ out) {
  __shared__ uint4 shA[kDual][32];          // the records: weights of the eight candidates (fp16) ..
  __shared__ Spot shP[kDual][32];           // .. and the place; those of thread 0 from the front, those of thread 1 from the end
  __shared__ int shC[kDual][2];             // how many
  __shared__ float2 shN[kDual][8];          // per candidate: 1 / weight, mean of the left picture
  const int all = (h + 1) * (w + 1), t0 = threadIdx.x, role = t0 & 1, c = t0 >> 1, q0 = min(static_cast<int>(blockIdx.x) * kDual + c, all - 1), id = q0 / (w + 1), jd = q0 - id * (w + 1), n = blockIdx.y, H = 4 * h, W = 4 * w;
  const size_t hw = static_cast<size_t>(h) * w;
  const uint32_t* R = Rp + static_cast<size_t>(n) * H * (2 * W + 2 * kPad) + kPad;
  auto row = [&](int A, int ra) { return min(max(4 * id - 2 + 2 * A + ra, 0), H - 1); };
  {
    const float *X = x3 + n * 3 * hw, *Y = two + n * 4 * hw;
    const __half* G = lg + n * hw * kC;
    const uint32_t* L = Lp + static_cast<size_t>(n) * H * W;
    int o[4];
    float V[8];
    UNROLL for (int k = 0; k < 4; ++k) o[k] = min(max(id - 1 + (k >> 1), 0), h - 1) * w + min(max(jd - 1 + (k & 1), 0), w - 1);
    UNROLL for (int k = 0; k < 8; ++k) V[k] = Value(X, Y, G, hw, o[k & 3], k >> 2);
    __half2 M[8][4];                                                        // how much candidate q belongs to the surface of candidate k
    UNROLL for (int k = 0; k < 8; ++k) {
      const float g = Rcp(0.1f * V[k] + 0.5f);
      UNROLL for (int q = 0; q < 4; ++q) M[k][q] = __floats2half2_rn(__saturatef(2.f - fabsf(V[2 * q] - V[k]) * g), __saturatef(2.f - fabsf(V[2 * q + 1] - V[k]) * g));
    }
    const int A = role;
    int cnt = 0;
    _Pragma("unroll 1") for (int u = 0; u < 4; ++u) {
      const int B = u >> 1, ra = u & 1, y = row(A, ra);
      const bool in = (A ? id < h : id > 0) && (B ? jd < w : jd > 0);
      const uint4* p = reinterpret_cast<const uint4*>(G + static_cast<size_t>(A ? (B ? o[3] : o[2]) : (B ? o[1] : o[0])) * kC) + ra;
      uint32_t lw[8][2];                                                    // the logits of the row's two pixels: both halves of the words belong to the two neighbouring quadrants
      UNROLL for (int k = 0; k < 8; ++k) { const uint4 t = p[2 * k]; lw[k][0] = A ? t.x : t.y; lw[k][1] = A ? t.z : t.w; }
      UNROLL for (int rb = 0; rb < 2; ++rb) {
        const int col = min(max(4 * jd - 2 + 2 * B + rb, 0), W - 1);
        float e[8], m = -1e30f, se = 0.f;
        UNROLL for (int k = 0; k < 8; ++k) { const uint32_t v = B ? lw[k][rb] : lw[k][rb] >> 16; e[k] = f2(v).x; m = fmaxf(m, e[k]); }
        UNROLL for (int k = 0; k < 8; ++k) { e[k] = Ex(e[k] - m); se += e[k]; }
        const float rc = in ? Rcp(se) : 0.f;
        __half2 E[4];                                                       // the shares
        UNROLL for (int q = 0; q < 4; ++q) E[q] = __floats2half2_rn(e[2 * q] * rc, e[2 * q + 1] * rc);
        const uint32_t l = L[y * W + col];
        UNROLL for (int s = 0; s < 2; ++s) {                                // the surface with the largest share of what is left
          float best = -1.f; uint32_t bm[4] = {0u, 0u, 0u, 0u};
          UNROLL for (int k = 0; k < 8; ++k) {
            const float2 z = __half22float2(__hfma2(M[k][0], E[0], __hfma2(M[k][1], E[1], __hfma2(M[k][2], E[2], __hmul2(M[k][3], E[3])))));
            const float g = z.x + z.y; const bool t = g > best;
            best = t ? g : best;
            UNROLL for (int q = 0; q < 4; ++q) bm[q] = t ? u2(M[k][q]) : bm[q];
          }
          __half2 a[4]; float w1 = 0.f, P = 0.f;
          UNROLL for (int q = 0; q < 4; ++q) {
            a[q] = __hmul2(h2(bm[q]), E[q]); E[q] = __hsub2(E[q], a[q]);
            const float2 z = __half22float2(a[q]); w1 += z.x + z.y; P = fmaf(z.x, V[2 * q], fmaf(z.y, V[2 * q + 1], P));
          }
          if (!(w1 > kLive)) continue;
          const int i = role ? 31 - cnt : cnt;
          ++cnt;
          const float x = fminf(fmaxf(2.f * col + 0.5f - 2.f * P * Rcp(w1), -6.f), 2.f * W + 5.f);      // (outside of the right picture its border is repeated)
          shA[c][i] = make_uint4(u2(a[0]), u2(a[1]), u2(a[2]), u2(a[3]));
          shP[c][i] = {x + 8192.f * ra, l};
        }
      }
    }
    shC[c][role] = cnt;
  }
  __syncthreads();
  float S[8][12];                                                           // per candidate and column of the four shifts: sums of the right picture, of its squares, of the products with the left one
  UNROLL for (int k = 0; k < 8; ++k) UNROLL for (int t = 0; t < 12; ++t) S[k][t] = 0.f;
  const int c0 = shC[c][0], c1 = shC[c][1];
  _Pragma("unroll 1") for (int i = 0; i < c0 + c1; ++i) {
    const int e = i < c0 ? i : 31 + c0 - i;
    const uint4 aw = shA[c][e]; const Spot sp = shP[c][e];
    const bool low = sp.x > 4096.f;
    const float x = low ? sp.x - 8192.f : sp.x, fl = floorf(x); const __half2 fr = hh(x - fl); const float2 l = f2(sp.l);
    const uint32_t* r = R + row(i >= c0, low) * (2 * W + 2 * kPad) + static_cast<int>(fl) - 3 + 4 * role;
    uint32_t v[5]; float Q[12];
    UNROLL for (int t = 0; t < 5; ++t) v[t] = r[t];
    UNROLL for (int t = 0; t < 4; ++t) {
      float2 z = __half22float2(__hfma2(__hsub2(h2(v[t + 1]), h2(v[t])), fr, h2(v[t])));
      if (t == 3 && role) z = l;                                            // (thread 1 has three shifts: its fourth column is the left picture)
      Q[t] = z.x + z.y; Q[4 + t] = fmaf(z.x, z.x, z.y * z.y); Q[8 + t] = t == 3 && role ? 2.f : fmaf(z.x, l.x, z.y * l.y);
    }
    const float2 z[4] = {f2(aw.x), f2(aw.y), f2(aw.z), f2(aw.w)};
    UNROLL for (int k = 0; k < 8; ++k) { const float g = k & 1 ? z[k >> 1].y : z[k >> 1].x; UNROLL for (int t = 0; t < 12; ++t) S[k][t] = fmaf(Q[t], g, S[k][t]); }
  }
  if (role) UNROLL for (int k = 0; k < 8; ++k) { const float rn = Rcp(fmaxf(S[k][11], 1e-6f)); shN[c][k] = make_float2(rn, S[k][3] * rn); }
  __syncthreads();
  if (blockIdx.x * kDual + c >= all) return;
  const int D = Stride(h, w);
  uint2* O = reinterpret_cast<uint2*>(out + static_cast<size_t>(n) * kPlanes * D + q0) + role;
  UNROLL for (int k = 0; k < 8; ++k) {
    const float2 nm = shN[c][k]; const float rn = nm.x, ml = nm.y;
    float z[12];
    UNROLL for (int t = 0; t < 4; ++t) { const float mr = S[k][t] * rn; z[t] = mr; z[4 + t] = 64.f * fmaf(S[k][4 + t], rn, -mr * mr); z[8 + t] = 64.f * fmaf(S[k][8 + t], rn, -ml * mr); }
    if (role) { z[3] = S[k][11]; z[11] = ml; }                              // (thread 1: the weight, the left picture's variance, its mean)
    UNROLL for (int t = 0; t < 3; ++t) O[static_cast<size_t>(3 * k + t) * 2 * D] = make_uint2(u2(__floats2half2_rn(z[4 * t], z[4 * t + 1])), u2(__floats2half2_rn(z[4 * t + 2], z[4 * t + 3])));
  }
}

// ---------------------------------------------------------------------------------------------------------- moves --
// The small layer, as kernel parameters (= constant memory). w: hidden values in pairs
struct Layer { uint32_t w[kHidden / 2][kIn], b[kHidden / 2], o[kOut / 2][kHidden]; float ob[kOut], g[4]; };

__global__ void __launch_bounds__(128) da_move_kernel(int h, int w, const __half* __restrict__ lg, const uint4* __restrict__ in, Layer A, float4* __restrict__ out) {
  const int q0 = blockIdx.x * 128 + threadIdx.x, i = q0 / w, j = q0 - i * w, n = blockIdx.y, D = Stride(h, w);
  if (i >= h) return;
  const uint4* I = in + static_cast<size_t>(n) * kPlanes * D;
  const int dual[4] = {i * (w + 1) + j, i * (w + 1) + j + 1, (i + 1) * (w + 1) + j, (i + 1) * (w + 1) + j + 1};       // this cell is their corner 3, 2, 1, 0
  float C[2][kShifts], sd[2], cnt[2];
  UNROLL for (int v = 0; v < 2; ++v) {
    float N = 0.f, sl = 0.f, sll = 0.f, sr[7], srr[7], slr[7];
    UNROLL for (int t = 0; t < 7; ++t) sr[t] = srr[t] = slr[t] = 0.f;
    UNROLL for (int t = 0; t < 4; ++t) {                                    // the four dual cells' parts
      const int k = 4 * v + 3 - t;
      const uint4 a = I[static_cast<size_t>(3 * k) * D + dual[t]], b = I[static_cast<size_t>(3 * k + 1) * D + dual[t]], c = I[static_cast<size_t>(3 * k + 2) * D + dual[t]];
      const float2 z[12] = {f2(a.x), f2(a.y), f2(a.z), f2(a.w), f2(b.x), f2(b.y), f2(b.z), f2(b.w), f2(c.x), f2(c.y), f2(c.z), f2(c.w)};
      const float nn = z[3].y, n64 = nn * (1.f / 64.f), m1 = nn * z[11].y;
      N += nn; sl += m1; sll += fmaf(n64, z[7].y, m1 * z[11].y);
      UNROLL for (int e = 0; e < 7; ++e) {
        const float r = e & 1 ? z[e >> 1].y : z[e >> 1].x, rr = e & 1 ? z[4 + (e >> 1)].y : z[4 + (e >> 1)].x, lr = e & 1 ? z[8 + (e >> 1)].y : z[8 + (e >> 1)].x, r1 = nn * r;
        sr[e] += r1; srr[e] += fmaf(n64, rr, r1 * r); slr[e] += fmaf(n64, lr, m1 * r);
      }
    }
    const float rn = Rcp(fmaxf(N, 1e-3f)), ml = sl * rn, vl0 = fmaf(sll, rn, -ml * ml), vl = vl0 > 1e-7f ? vl0 : 0.f, on = vl > 0.f ? 1.f : 0.f;       // (a picture without any contrast: no curve, not the rounding's)
    UNROLL for (int e = 0; e < 7; ++e) {
      const float mr = sr[e] * rn, vr = fmaxf(fmaf(srr[e], rn, -mr * mr), 0.f);
      C[v][6 - e] = on * fmaf(slr[e], rn, -ml * mr) * Rsq((vl + kSig) * (vr + kSig));
    }
    sd[v] = sqrtf(vl); cnt[v] = 0.5f * N;
  }
  float best[2], hi[2], drop[2], peak[2];
  UNROLL for (int v = 0; v < 2; ++v) {
    float b = C[v][0], a = b, c = C[v][1]; int m = 0;
    UNROLL for (int e = 1; e < 7; ++e) if (C[v][e] > b) { m = e; b = C[v][e]; a = C[v][e - 1]; c = e < 6 ? C[v][e < 6 ? e + 1 : 6] : b; }
    const bool in_ = m > 0 && m < 6;
    const float p = in_ ? fminf(fmaxf(0.5f * (a - c) * Rcp(fminf(a - 2.f * b + c, -1e-6f)), -0.5f), 0.5f) : 0.f;
    best[v] = (m + p) * 0.5f - 1.5f; hi[v] = b; drop[v] = in_ ? (b - fminf(a, c)) * (1.f / 3.5f) : 0.f; peak[v] = in_ ? 1.f : 0.f;
  }
  const uint4* p = reinterpret_cast<const uint4*>(lg + ((static_cast<size_t>(n) * h + i) * w + j) * kC + 160);
  const uint4 z0 = p[0], z1 = p[1];
  const uint32_t zw[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
  UNROLL for (int v = 0; v < 2; ++v) {
    __half2 u[kHidden / 2];
    UNROLL for (int k = 0; k < kHidden / 2; ++k) u[k] = h2(A.b[k]);
    auto add = [&](int x, __half2 f) { UNROLL for (int k = 0; k < kHidden / 2; ++k) u[k] = __hfma2(h2(A.w[k][x]), f, u[k]); };
    UNROLL for (int e = 0; e < 7; ++e) add(e, hh(C[v][e]));
    const float ln = logf((sd[v] + 1e-3f) * (1.f / 0.03f)) * 0.5f;
    add(7, hh(best[v])); add(8, hh(hi[v])); add(9, hh(10.f * fminf(drop[v], 0.3f))); add(10, hh(ln)); add(11, hh(cnt[v] * (1.f / 32.f) - 1.f)); add(12, hh(peak[v])); add(13, hh(hi[1 - v])); add(14, hh(cnt[1 - v] * (1.f / 32.f) - 1.f));
    UNROLL for (int e = 0; e < 8; ++e) { const __half2 f = h2(zw[e]); add(15 + 2 * e, lo2(f, f)); add(16 + 2 * e, hi2(f, f)); }
    __half2 y[kOut / 2];
    UNROLL for (int k = 0; k < kOut / 2; ++k) y[k] = hh(0.f);
    UNROLL for (int e = 0; e < kHidden / 2; ++e) {
      const __half2 r = __hmax2(u[e], hh(0.f)), a = lo2(r, r), b = hi2(r, r);
      UNROLL for (int k = 0; k < kOut / 2; ++k) y[k] = __hfma2(h2(A.o[k][2 * e + 1]), b, __hfma2(h2(A.o[k][2 * e]), a, y[k]));
    }
    const float2 y0 = __half22float2(y[0]), y1 = __half22float2(y[1]);
    const float ld = fminf(fmaxf(logf((drop[v] + 1e-3f) * 50.f), -3.f), 3.f);
    const float g = 10.f * A.g[0] * (hi[v] - A.g[1]) + 1.5f * A.g[2] * ld - 8.f * A.g[3] * (1.f - peak[v]) - fminf(fmaxf(4.f - cnt[v], 0.f), 4.f) + y0.x + A.ob[0];
    const float d = best[v] * Rcp(1.f + Ex(-g)) + 0.25f * tanhf(y0.y + A.ob[1]), f = Ex(fminf(fmaxf(y1.x + A.ob[2], -10.f), 10.f));
    out[(static_cast<size_t>(n) * 2 + v) * h * w + q0] = make_float4(d, f, y1.y + A.ob[3], 0.f);
  }
}

struct Sizes { size_t left, right, sums; };
Sizes Parts(int n, int h, int w) {
  auto up = [](size_t b) { return (b + 255) & ~static_cast<size_t>(255); };
  return {up(static_cast<size_t>(n) * 4 * h * 4 * w * 4), up(static_cast<size_t>(n) * 4 * h * (8 * w + 2 * kPad) * 4), up(static_cast<size_t>(n) * kPlanes * Stride(h, w) * 16)};
}
}  // namespace

extern "C" {
const char* da_last_error(void) { return g_err; }

void* da_layer(const void* bytes, size_t size) {
  const unsigned char* b = static_cast<const unsigned char*>(bytes);
  const size_t want = 24 + 4 * static_cast<size_t>(kHidden * kIn + kHidden + kOut * kHidden + kOut + 4);
  int d[4]; float step;
  if (!b || (size != want && size != want + 4) || memcmp(b, "ALN1", 4) != 0) { Fail("da_layer: not a file of the comparison stage (.aln)"); return nullptr; }
  memcpy(d, b + 4, 16); memcpy(&step, b + 20, 4);
  if (d[0] != kIn || d[1] != kHidden || d[2] != kOut || d[3] != kShifts || step != 0.5f) { Fail("da_layer: a comparison stage of another form"); return nullptr; }
  float v[kHidden * kIn + kHidden + kOut * kHidden + kOut + 4];
  memcpy(v, b + 24, sizeof v);
  for (float x : v) if (!(fabsf(x) < 1e4f)) { Fail("da_layer: a weight is not a number of this stage"); return nullptr; }
  const float *W = v, *b1 = W + kHidden * kIn, *O = b1 + kHidden, *ob = O + kOut * kHidden, *g = ob + kOut;
  auto two = [](float x, float y) { const __half2 t = __floats2half2_rn(x, y); uint32_t r; memcpy(&r, &t, 4); return r; };
  Layer* L = new Layer;
  for (int k = 0; k < kHidden / 2; ++k) { for (int i = 0; i < kIn; ++i) L->w[k][i] = two(W[2 * k * kIn + i], W[(2 * k + 1) * kIn + i]); L->b[k] = two(b1[2 * k], b1[2 * k + 1]); }
  for (int k = 0; k < kOut / 2; ++k) for (int i = 0; i < kHidden; ++i) L->o[k][i] = two(O[2 * k * kHidden + i], O[(2 * k + 1) * kHidden + i]);
  memcpy(L->ob, ob, sizeof L->ob); memcpy(L->g, g, sizeof L->g);
  return L;
}
void da_layer_free(void* layer) { delete static_cast<Layer*>(layer); }

size_t da_workspace_bytes(int n, int h, int w) { const Sizes s = Parts(n, h, w); return s.left + s.right + s.sums; }
size_t da_result_bytes(int n, int h, int w) { return static_cast<size_t>(n) * 2 * h * w * 16; }

int da_prepare(const void* grey, int n, int h, int w, void* left, void* right, void* stream) {
  if (!grey || !left || !right) return Fail("da_prepare: null argument");
  da_prepare_kernel<<<dim3((16 * h * w + 127) / 128, 2 * n), 128, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const uint2*>(grey), n, 4 * h, 4 * w, static_cast<uint32_t*>(left), static_cast<uint32_t*>(right));
  return Status("da_prepare_kernel");
}

int da_run_prepared(void* layer, const void* left, const void* right, const void* logits, const void* x3, const void* two, int n, int h, int w, void* work, void* result, void* stream) {
  if (!layer || !left || !right || !logits || !x3 || !two || !work || !result) return Fail("da_run: null argument");
  const Sizes s = Parts(n, h, w);
  uint4* sums = reinterpret_cast<uint4*>(static_cast<char*>(work) + s.left + s.right);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  da_sums_kernel<<<dim3(((h + 1) * (w + 1) + kDual - 1) / kDual, n), 2 * kDual, 0, st>>>(h, w, static_cast<const __half*>(logits), static_cast<const float*>(x3), static_cast<const float*>(two), static_cast<const uint32_t*>(left), static_cast<const uint32_t*>(right), sums);
  da_move_kernel<<<dim3((h * w + 127) / 128, n), 128, 0, st>>>(h, w, static_cast<const __half*>(logits), sums, *static_cast<const Layer*>(layer), static_cast<float4*>(result));
  return Status("da_run");
}

int da_run(void* layer, const void* grey, const void* logits, const void* x3, const void* two, int n, int h, int w, void* work, void* result, void* stream) {
  if (!work) return Fail("da_run: null argument");
  const Sizes s = Parts(n, h, w);
  char* p = static_cast<char*>(work);
  if (da_prepare(grey, n, h, w, p, p + s.left, stream) != 0) return -1;
  return da_run_prepared(layer, p, p + s.left, logits, x3, two, n, h, w, work, result, stream);
}
}  // extern "C"
