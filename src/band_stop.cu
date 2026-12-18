// Refinement 4's band-stop of the refinement correction (round 31; see include/depth_estimation_ros2/band_stop.h). Port of
// design_r31/learn/plugin_lp31v.py lowpass_p (pr 0, un 0): every step below follows that function (float32). S2M2-derived pipeline:
// CC BY-NC 4.0.
#include "depth_estimation_ros2/band_stop.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

thread_local std::string g_err;
int Fail(const std::string& m) {
  g_err = m;
  return -1;
}

constexpr float kBig = 1e9f;
constexpr int kMaxLev = 6;

struct Level {
  int f, sc, Hb, Wb, fi;   // fi = index of the block statistics of f
  uint8_t* mc;             // [runs][Hb][Wb]
  float* clc;              // [runs][Hb][Wb]
};
struct Blk {
  int f, Hb, Wb;
  float *nv, *cm, *bhi, *blo;
  uint8_t* eb;
};

struct BsHandle {
  int runs = 0, H = 0, W = 0, hb = 0, nlev = 0, nblk = 0;
  float te = 0.f, ws = 0.f;
  uint8_t* v = nullptr;
  float* chi = nullptr;
  Level lev[kMaxLev]{};
  Blk blk[kMaxLev]{};
};

// Per tile of 32 x 8 run pixels (+ a 2-pixel halo in shared memory): v = valid & both finite & > 0, d0 = d (valid) else 0, c = d0 - b0;
// e = invalid or a relative jump > te to a 4-neighbour; chi = c - binomial(c v) / binomial(v) (separable, zero padding at the grid
// border), 0 where invalid; then the block statistics of every f x f block of the tile (f in fs[], dividing 8 and 32): mean validity,
// valid-weighted mean of c, any edge pixel, max d0 / max -d0 over the valid pixels. Writes v, chi and the statistics.
constexpr int kBX = 32, kBY = 8, kBH = 2;
struct FSet {
  int n, f[kMaxLev];
  float *nv[kMaxLev], *cm[kMaxLev], *bhi[kMaxLev], *blo[kMaxLev];
  uint8_t* eb[kMaxLev];
};
template <int HB>
__global__ void __launch_bounds__(kBX * kBY) bs_px_kernel(int H, int W, float te, const float* __restrict__ b, const uint8_t* __restrict__ vl,
                                                          const float* __restrict__ d, uint8_t* __restrict__ vout, float* __restrict__ chi,
                                                          const FSet fs) {
  __shared__ float sD[kBY + 2 * kBH][kBX + 2 * kBH], sC[kBY + 2 * kBH][kBX + 2 * kBH];
  __shared__ uint8_t sV[kBY + 2 * kBH][kBX + 2 * kBH], sE[kBY][kBX];
  __shared__ float sCh[kBY][kBX];
  const int tx = threadIdx.x % kBX, ty = threadIdx.x / kBX, x0 = blockIdx.x * kBX, y0 = blockIdx.y * kBY, n = blockIdx.z;
  const size_t base = static_cast<size_t>(n) * H * W;
  for (int k = threadIdx.x; k < (kBY + 2 * kBH) * (kBX + 2 * kBH); k += kBX * kBY) {
    const int ry = k / (kBX + 2 * kBH), rx = k - ry * (kBX + 2 * kBH), y = y0 - kBH + ry, x = x0 - kBH + rx;
    float dd = 0.f, cc = 0.f;
    uint8_t vv = 0;
    if (y >= 0 && y < H && x >= 0 && x < W) {
      const size_t i = base + static_cast<size_t>(y) * W + x;
      const float bi = b[i], di = d[i];
      const bool ok = vl[i] != 0 && isfinite(bi) && isfinite(di) && di > 0.f && bi > 0.f;
      vv = ok ? 1 : 0; dd = ok ? di : 0.f; cc = dd - (ok ? bi : 0.f);
    }
    sD[ry][rx] = dd; sC[ry][rx] = cc; sV[ry][rx] = vv;
  }
  __syncthreads();
  const int x = x0 + tx, y = y0 + ty, cy = ty + kBH, cx = tx + kBH;
  const bool in = x < W && y < H;
  auto jump = [&](int ay, int ax) {
    return sV[cy][cx] && sV[ay][ax] && fabsf(sD[cy][cx] - sD[ay][ax]) > te * fminf(sD[cy][cx], sD[ay][ax]);
  };
  bool ee = !sV[cy][cx];
  if (x + 1 < W) ee = ee || jump(cy, cx + 1);
  if (x > 0) ee = ee || jump(cy, cx - 1);
  if (y + 1 < H) ee = ee || jump(cy + 1, cx);
  if (y > 0) ee = ee || jump(cy - 1, cx);
  float ch = 0.f;
  if (HB > 1 && sV[cy][cx]) {
    constexpr int h2 = HB / 2;
    auto kk = [](int i) { return HB == 3 ? (i == 1 ? 0.5f : 0.25f) : (i == 2 ? 6.f / 16.f : (i == 1 || i == 3) ? 4.f / 16.f : 1.f / 16.f); };
    float num = 0.f, den = 0.f;
#pragma unroll
    for (int dy = -h2; dy <= h2; ++dy) {                               // conv along x (zero padding), then along y
      if (y + dy < 0 || y + dy >= H) continue;
      float rn = 0.f, rd = 0.f;
#pragma unroll
      for (int dx = -h2; dx <= h2; ++dx) {
        if (x + dx < 0 || x + dx >= W) continue;
        const float vf = sV[cy + dy][cx + dx] ? 1.f : 0.f;
        rn += kk(dx + h2) * (sC[cy + dy][cx + dx] * vf); rd += kk(dx + h2) * vf;
      }
      num += kk(dy + h2) * rn; den += kk(dy + h2) * rd;
    }
    ch = sC[cy][cx] - num / fmaxf(den, 1e-6f);
  }
  sE[ty][tx] = ee ? 1 : 0;
  sCh[ty][tx] = ch;
  if (in) {
    const size_t i = base + static_cast<size_t>(y) * W + x;
    vout[i] = sV[cy][cx]; chi[i] = ch;
  }
  __syncthreads();
  for (int q = 0; q < fs.n; ++q) {                                       // block statistics (the tile holds whole f x f blocks)
    const int f = fs.f[q], nbx = kBX / f, nby = kBY / f;
    if (threadIdx.x >= nbx * nby) continue;
    const int bxl = threadIdx.x % nbx, byl = threadIdx.x / nbx, Hb = H / f, Wb = W / f;
    const int by = blockIdx.y * nby + byl, bx = blockIdx.x * nbx + bxl;
    if (by >= Hb || bx >= Wb) continue;
    float sv = 0.f, sc = 0.f, hi = -kBig, lo = -kBig;
    uint8_t any = 0;
    for (int dy = 0; dy < f; ++dy)
      for (int dx = 0; dx < f; ++dx) {
        const int py = byl * f + dy + kBH, px = bxl * f + dx + kBH;
        const float vf = sV[py][px] ? 1.f : 0.f;
        sv += vf; sc += sC[py][px] * vf;
        any |= sE[py - kBH][px - kBH];
        if (sV[py][px]) { hi = fmaxf(hi, sD[py][px]); lo = fmaxf(lo, -sD[py][px]); }
      }
    const float ff = static_cast<float>(f * f), nvv = sv / ff;
    const size_t o = (static_cast<size_t>(n) * Hb + by) * Wb + bx;
    fs.nv[q][o] = nvv; fs.cm[q][o] = (sc / ff) / fmaxf(nvv, 1e-6f); fs.eb[q][o] = any; fs.bhi[q][o] = hi; fs.blo[q][o] = lo;
  }
}

// per level: the (2 sc + 1)^2-block window (clipped): smooth = no edge block and max - min <= ws min; window mean of c (count_include_pad).
// Tile of 32 x 8 blocks + an sc halo in shared memory (sc <= 8).
constexpr int kWX = 32, kWY = 8, kWH = 8;
__global__ void __launch_bounds__(kWX * kWY) bs_win_kernel(int Hb, int Wb, int sc, float ws, const float* __restrict__ nv, const float* __restrict__ cm,
                                                           const uint8_t* __restrict__ eb, const float* __restrict__ bhi, const float* __restrict__ blo,
                                                           uint8_t* __restrict__ mc, float* __restrict__ clc) {
  __shared__ float sH[kWY + 2 * kWH][kWX + 2 * kWH], sL[kWY + 2 * kWH][kWX + 2 * kWH], sS1[kWY + 2 * kWH][kWX + 2 * kWH],
      sS2[kWY + 2 * kWH][kWX + 2 * kWH];
  __shared__ uint8_t sE[kWY + 2 * kWH][kWX + 2 * kWH];
  const int tx = threadIdx.x % kWX, ty = threadIdx.x / kWX, x0 = blockIdx.x * kWX, y0 = blockIdx.y * kWY, n = blockIdx.z;
  const size_t base = static_cast<size_t>(n) * Hb * Wb;
  const int RW_ = kWX + 2 * sc, RH_ = kWY + 2 * sc;
  for (int k = threadIdx.x; k < RW_ * RH_; k += kWX * kWY) {
    const int ry = k / RW_, rx = k - ry * RW_, y = y0 - sc + ry, x = x0 - sc + rx;
    float h = -INFINITY, l = -INFINITY, s1 = 0.f, s2 = 0.f;
    uint8_t e = 0;
    if (y >= 0 && y < Hb && x >= 0 && x < Wb) {
      const size_t j = base + static_cast<size_t>(y) * Wb + x;
      h = bhi[j]; l = blo[j]; s1 = cm[j] * nv[j]; s2 = nv[j]; e = eb[j];
    }
    sH[ry][rx] = h; sL[ry][rx] = l; sS1[ry][rx] = s1; sS2[ry][rx] = s2; sE[ry][rx] = e;
  }
  __syncthreads();
  // row pass (in place: each thread its rows x one output column; the column's window over 2 sc + 1 columns of the halo region)
  __shared__ float rH[kWY + 2 * kWH][kWX], rL[kWY + 2 * kWH][kWX], rS1[kWY + 2 * kWH][kWX], rS2[kWY + 2 * kWH][kWX];
  __shared__ uint8_t rE[kWY + 2 * kWH][kWX];
  for (int k = threadIdx.x; k < RH_ * kWX; k += kWX * kWY) {
    const int ry = k / kWX, cx = k - ry * kWX;
    bool e = false;
    float h = -INFINITY, l = -INFINITY, a1 = 0.f, a2 = 0.f;
    for (int dx = 0; dx <= 2 * sc; ++dx) {
      e = e || sE[ry][cx + dx] != 0; h = fmaxf(h, sH[ry][cx + dx]); l = fmaxf(l, sL[ry][cx + dx]); a1 += sS1[ry][cx + dx]; a2 += sS2[ry][cx + dx];
    }
    rE[ry][cx] = e ? 1 : 0; rH[ry][cx] = h; rL[ry][cx] = l; rS1[ry][cx] = a1; rS2[ry][cx] = a2;
  }
  __syncthreads();
  const int bx = x0 + tx, by = y0 + ty;
  if (bx >= Wb || by >= Hb) return;
  bool anye = false;
  float hi = -INFINITY, lo = -INFINITY, s1 = 0.f, s2 = 0.f;
  for (int dy = 0; dy <= 2 * sc; ++dy) {
    anye = anye || rE[ty + dy][tx] != 0; hi = fmaxf(hi, rH[ty + dy][tx]); lo = fmaxf(lo, rL[ty + dy][tx]);
    s1 += rS1[ty + dy][tx]; s2 += rS2[ty + dy][tx];
  }
  const float k2 = static_cast<float>((2 * sc + 1) * (2 * sc + 1));
  const float dmax = hi, dmin = -lo;
  const bool sp = (dmax - dmin) <= ws * fmaxf(dmin, 1e-6f);
  const size_t o = base + static_cast<size_t>(by) * Wb + bx;
  mc[o] = (!anye && sp) ? 1 : 0;
  clc[o] = (s1 / k2) / fmaxf(s2 / k2, 1e-6f);
}

struct LevDev {
  int f, Hb, Wb;
  const uint8_t* mc;
  const float* clc;
};
struct LevSet {
  LevDev l[kMaxLev];
  int n;
};

__device__ __forceinline__ float bilin(const float* g, int Hb, int Wb, int f, int y, int x) {   // F.interpolate bilinear, align_corners off
  const float sc = 1.f / static_cast<float>(f);
  float sy = sc * (static_cast<float>(y) + 0.5f) - 0.5f, sx = sc * (static_cast<float>(x) + 0.5f) - 0.5f;
  sy = sy < 0.f ? 0.f : sy; sx = sx < 0.f ? 0.f : sx;
  const int h1 = static_cast<int>(sy), w1 = static_cast<int>(sx);
  const int h1p = h1 < Hb - 1 ? 1 : 0, w1p = w1 < Wb - 1 ? 1 : 0;
  const float h1l = sy - static_cast<float>(h1), h0l = 1.f - h1l, w1l = sx - static_cast<float>(w1), w0l = 1.f - w1l;
  const float* r0 = g + static_cast<size_t>(h1) * Wb;
  const float* r1 = g + static_cast<size_t>(h1 + h1p) * Wb;
  return h0l * (w0l * r0[w1] + w1l * r0[w1 + w1p]) + h1l * (w0l * r1[w1] + w1l * r1[w1 + w1p]);
}

__global__ void __launch_bounds__(256) bs_out_kernel(int runs, int H, int W, LevSet L, const float* __restrict__ b, const uint8_t* __restrict__ v,
                                                     const float* __restrict__ chi, float* __restrict__ d) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, n = blockIdx.z;
  if (x >= W) return;
  const size_t i = (static_cast<size_t>(n) * H + y) * W + x;
  if (!v[i]) return;
  for (int k = 0; k < L.n; ++k) {
    const LevDev& l = L.l[k];
    const size_t bo = static_cast<size_t>(n) * l.Hb * l.Wb;
    if (!l.mc[bo + static_cast<size_t>(y / l.f) * l.Wb + x / l.f]) continue;
    const float cl = bilin(l.clc + bo, l.Hb, l.Wb, l.f, y, x);
    d[i] = (b[i] + cl) + chi[i];
    return;
  }
}

}  // namespace

extern "C" {

const char* bs_last_error(void) { return g_err.c_str(); }

void bs_destroy(void* hv) {
  BsHandle* h = static_cast<BsHandle*>(hv);
  if (!h) return;
  cudaFree(h->v); cudaFree(h->chi);
  for (int k = 0; k < h->nlev; ++k) { cudaFree(h->lev[k].mc); cudaFree(h->lev[k].clc); }
  for (int k = 0; k < h->nblk; ++k) { cudaFree(h->blk[k].nv); cudaFree(h->blk[k].cm); cudaFree(h->blk[k].bhi); cudaFree(h->blk[k].blo); cudaFree(h->blk[k].eb); }
  delete h;
}

int bs_create(int runs, int H, int W, float te, float ws, int hb, const int* levels, int nlev, void** handle) {
  if (!handle || !levels) return Fail("bs_create: null argument");
  *handle = nullptr;
  if (runs < 1 || H < 1 || W < 1 || nlev < 1 || nlev > kMaxLev) return Fail("bs_create: bad grid or level count");
  if (!(te > 0.f && ws > 0.f) || (hb != 0 && hb != 3 && hb != 5)) return Fail("bs_create: te, ws > 0 and hb 0, 3 or 5");
  int prev = 1 << 30;
  for (int k = 0; k < nlev; ++k) {
    const int f = levels[2 * k], sc = levels[2 * k + 1];
    if (!(f == 2 || f == 4 || f == 8) || H % 8 || W % 32 || sc < 0 || sc > 8)
      return Fail("bs_create: level f must be 2, 4 or 8, sc <= 8, and the grid a multiple of 8 x 32");
    if (f * (2 * sc + 1) >= prev) return Fail("bs_create: the supports f (2 sc + 1) must decrease");
    prev = f * (2 * sc + 1);
  }
  BsHandle* h = new BsHandle();
  h->runs = runs; h->H = H; h->W = W; h->te = te; h->ws = ws; h->hb = hb; h->nlev = nlev;
  const size_t np = static_cast<size_t>(runs) * H * W;
  cudaError_t e = cudaMalloc(&h->v, np);
  if (e == cudaSuccess) e = cudaMalloc(&h->chi, 4 * np);
  for (int k = 0; k < nlev && e == cudaSuccess; ++k) {
    const int f = levels[2 * k];
    int fi = -1;
    for (int j = 0; j < h->nblk; ++j)
      if (h->blk[j].f == f) fi = j;
    if (fi < 0) {
      fi = h->nblk++;
      Blk& B = h->blk[fi];
      B.f = f; B.Hb = H / f; B.Wb = W / f;
      const size_t nb = static_cast<size_t>(runs) * B.Hb * B.Wb;
      e = cudaMalloc(&B.nv, 4 * nb);
      if (e == cudaSuccess) e = cudaMalloc(&B.cm, 4 * nb);
      if (e == cudaSuccess) e = cudaMalloc(&B.bhi, 4 * nb);
      if (e == cudaSuccess) e = cudaMalloc(&B.blo, 4 * nb);
      if (e == cudaSuccess) e = cudaMalloc(&B.eb, nb);
    }
    Level& L = h->lev[k];
    L.f = f; L.sc = levels[2 * k + 1]; L.Hb = H / f; L.Wb = W / f; L.fi = fi;
    const size_t nb = static_cast<size_t>(runs) * L.Hb * L.Wb;
    if (e == cudaSuccess) e = cudaMalloc(&L.mc, nb);
    if (e == cudaSuccess) e = cudaMalloc(&L.clc, 4 * nb);
  }
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    bs_destroy(h);
    return Fail(std::string("bs_create: ") + cudaGetErrorString(e));
  }
  *handle = h;
  return 0;
}

int bs_run(void* hv, const float* b, const unsigned char* vl, float* d, void* stream) {
  BsHandle* h = static_cast<BsHandle*>(hv);
  if (!h || !b || !vl || !d) return Fail("bs_run: null argument");
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  FSet fs{};
  fs.n = h->nblk;
  for (int k = 0; k < h->nblk; ++k) {
    Blk& B = h->blk[k];
    fs.f[k] = B.f; fs.nv[k] = B.nv; fs.cm[k] = B.cm; fs.bhi[k] = B.bhi; fs.blo[k] = B.blo; fs.eb[k] = B.eb;
  }
  const dim3 pg(h->W / kBX, h->H / kBY, h->runs);
  if (h->hb == 3) bs_px_kernel<3><<<pg, kBX * kBY, 0, st>>>(h->H, h->W, h->te, b, vl, d, h->v, h->chi, fs);
  else if (h->hb == 5) bs_px_kernel<5><<<pg, kBX * kBY, 0, st>>>(h->H, h->W, h->te, b, vl, d, h->v, h->chi, fs);
  else bs_px_kernel<0><<<pg, kBX * kBY, 0, st>>>(h->H, h->W, h->te, b, vl, d, h->v, h->chi, fs);
  LevSet ls{};
  ls.n = h->nlev;
  for (int k = 0; k < h->nlev; ++k) {
    Level& L = h->lev[k];
    const Blk& B = h->blk[L.fi];
    const dim3 bg((L.Wb + kWX - 1) / kWX, (L.Hb + kWY - 1) / kWY, h->runs);
    bs_win_kernel<<<bg, kWX * kWY, 0, st>>>(L.Hb, L.Wb, L.sc, h->ws, B.nv, B.cm, B.eb, B.bhi, B.blo, L.mc, L.clc);
    ls.l[k] = LevDev{L.f, L.Hb, L.Wb, L.mc, L.clc};
  }
  const dim3 rb(256), rg((h->W + 255) / 256, h->H, h->runs);
  bs_out_kernel<<<rg, rb, 0, st>>>(h->runs, h->H, h->W, ls, b, h->v, h->chi, d);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(std::string("bs_run: ") + cudaGetErrorString(e));
}

}  // extern "C"
