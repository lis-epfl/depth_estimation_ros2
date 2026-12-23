// depth_estimation_ros2: this file is the kernel library of the research code, unchanged. The package calls sph_create, sph_set_body,
// sph_geometry, sph_rectify_tex_s2d, sph_minpool2, sph_d2s, sph_warp and sph_fuse2 (include/depth_estimation_ros2/sph_fused.h); the other
// entry points are kept for reference. Comments mentioning work/..., rounds (R14, R19, ...) or Python modules refer to that research code.
//
// sph_fused.cu - fused CUDA kernels around the spherical S2M2 engine in the 4-run + warp deployment (Orin NX sm_87).
//
// Per four-camera set, all on one stream (capturable in one CUDA graph together with the TensorRT engine):
//   sph_rectify  pair frames from the rig (one tiny kernel; no host round trip), then every pair's spherical epipolar grid
//                sampled from both cameras' levelled sphere pieces in one launch -> the engine inputs input_left /
//                input_right uint8 [4,3,RH,RW] (left = the pair's left camera = reference) and both cameras' validity on
//                the grid [4,RH,RW]  (= sph_rect.rectify's flip=False runs L[2p], R[2p], V[2p], and V[2p+1] unmirrored)
//   (engine)     disparity / occlusion / confidence of the 4 left-reference runs [4,1,RH,RW] fp32
//   sph_warp     the second direction of every pair: each left-reference disparity row forward-warped (= sph_warp._warp_rows)
//                -> right-reference disparity on the unmirrored grid [4,RH,RW] + written mask
//   sph_fuse     inverse range of the 8 runs -> every camera's window q [4,H,WIN] + coverage (+ trust)
//                (= sph_rect.to_windows(run_rho(...), unmirror(V), unmirror(conf * occ), geo, rig))
//
// Reference semantics replicated (work/code/sph_rect.py, sph_warp.py; the reference's cv2 is 5.1 on x86 with AVX2):
//   - sample_piece: cv2.remap INTER_LINEAR on float maps, which that OpenCV computes in float with FMA lerps
//     (v0 = fma(a, p01 - p00, p00), v1 = fma(a, p11 - p10, p10), v = fma(b, v1 - v0, v0); uint8: round half even),
//     BORDER_CONSTANT 0; valid = remapped lens mask > 0.99f and the map inside [0, W-1] x [0, H-1]; invalid pixels zeroed.
//     (checked bit-exact against cv2.remap on millions of random samples; BLUR must be <= 0.1, i.e. no pre-blur)
//   - rows_area (coarser rows): cv2.resize INTER_AREA along rows only: float accumulation in cv2's tap order with cv2's
//     weights (computeResizeAreaTab, built on the host), or cv2's integer-scale fast path; masks ANDed over the fine rows
//     [lo, hi) that overlap each coarse row; invalid pixels zeroed.
//   - _warp_rows: point splats + 1-D mesh segments between same-surface neighbours (|d1 - d0| < 1), z-buffer = max of the
//     disparity (order-preserving float keys, shared-memory atomicMax, sentinel -1e9 included), holes filled with the
//     farther (smaller) of the nearest written neighbours; every float op rounded as torch computes it (no FMA contraction).
//   - to_windows: per window ray and run whose reference is the window's camera, the nearest grid cell (round half even),
//     valid there; the smaller |phi| wins (strict, runs in order 0..7); q = K sin(d) / max(b cos(phi -+ d), 1e-6) with
//     d = disp / RPXR at the cell's column phi (flip = right-reference run); trust = conf * occ (warped runs: looked up at
//     round(x + d) when written, else 0, as warp_runs does).
// The geometry runs in float32 (grid / window angle tables built in double on the host): a grid or piece coordinate can land on
// the other side of a rounding boundary from the float64 reference in rare cases (window rays within ~1e-5 px of a grid-cell
// boundary; image values within ~3e-3 of a round-half tie off by one level).
//
// ROUND 3 (work/design_r3/fuse/kernel; a COPY of onnx_bench/fused/sph_fused.cu, everything above unchanged): sph_fuse2 adds
//   - the blend merge rule (sph_rect._to_windows_blend, SPH_FUSE=blend): both runs of a camera, weight = trust x cos^2(phi) + 1e-6;
//     where both cover the ray and agree within max(0.5, 10 % of the smaller q) their weighted mean (trust likewise), otherwise
//     the run with the larger weight (ties: the first in run order); one covering run: that run.   (sph_fuse_blend_kernel)
//   - the coverage fill (design_r3/fuse/code/fuse_ref.py fill): a window pixel no run covers takes q of the nearest covered pixel
//     of its window inside the (2R+1)^2 neighbourhood (squared distance, then row offset, then column offset); trust stays 0 and
//     ok = 2 marks it (0 uncovered, 1 covered). No covered pixel in the neighbourhood: stays uncovered.   (sph_fill_kernel)
// sph_fuse itself is untouched; sph_fuse2(blend = 0, fill_r = 0) launches the same kernel as sph_fuse.
//
// Build: see build.sh  (nvcc -O3 -shared -Xcompiler -fPIC -gencode arch=compute_87,code=sm_87 ...; never --use_fast_math)
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <float.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <cuda_fp16.h>
#include "depth_estimation_ros2/direct_stages.h"   // round 37: ds_sph_view

#define SPH_MAXW 1024     // max grid columns RW (sph_warp: one thread per column, one block per row)
#define SPH_MAXT 8        // max fine rows averaged into one coarse row (RHF / RH up to 7)
#define RT_X 32           // rectify / fuse block: 32 columns x 8 rows
#define RT_Y 8
#define RT_FINE (2 * RT_Y * SPH_MAXT + 2)   // fine rows one rectify block may touch (up to 2 coarse rows per thread)

struct SphCfg {
    int PH, PW;           // sphere piece rows, columns (264 x 464 at 2.2 px/deg)
    int H, WIN;           // window rows, columns (264 x 264)
    int RH, RW, RHF;      // grid rows, columns, rendered (fine) rows
    float pxr;            // piece px/rad (sweep_student.PXR)
    float rpxr;           // grid columns px/rad (sph_rect.RPXR)
    float rpxr_a;         // grid rows px/rad (RPXR_A)
    float irpxr;          // 1 / RPXR
    float K;              // q = K rho
    int area_mode;        // 0: RHF == RH; 1: cv2 INTER_AREA (generic); 2: cv2 INTER_AREA integer-scale fast path
    float fast_scale;     // mode 2: 1.f / (RHF / RH)
    float el_c;           // R19 FINAL body-fixed view: elevation (rad) of the piece / window row centre (0 = levelled pieces as before)
    float alpha_c;        // R19 FINAL: each pair's frame turned about its baseline by alpha_c (rad): grid row alpha' = epipolar plane alpha' + alpha_c
};

struct SphRowTap {        // one coarse row of the rendered grid
    int lo, hi;           // fine rows [lo, hi) whose masks are ANDed (sph_rect._ROW_LO / _ROW_HI)
    int t0, nt;           // fine rows t0 .. t0 + nt - 1 averaged by cv2 INTER_AREA (in cv2's order)
    float al[SPH_MAXT];   // their weights (mode 1)
};

struct SphPairGeo {       // pair p = runs 2p (reference cam[0], flip False) and 2p + 1 (reference cam[1], flip True)
    int cam[2];           // left, right camera
    float b;              // baseline
    float daz;            // A[cam[0]] - A[cam[1]] wrapped to [-pi, pi): right camera's azimuth = left camera's + daz
    float E[2][9];        // e1, e2, e3 rotated by -A[cam[role]] about z: the camera's piece / window azimuth frame
    float e[9];           // e1, e2, e3 in the levelled frame (for checks)
};

struct SphGeo {           // the workspace's geometry block (rewritten by sph_geometry every set)
    SphPairGeo pg[4];
    int nrun[4];          // runs whose reference is camera k, in run order (2p + role)
    int runs[4][8];
};
static_assert(sizeof(SphPairGeo) == 124 && sizeof(SphGeo) == 640, "direct_stages.cu holds a copy of these two (PairGeo, Geo): change both");

// workspace (caller-owned device memory): pair geometry, row-area table, angle tables (cos, sin) built once on the host
struct SphLayout {
    size_t geo, taps, col, frow, wrow, wcol, total;
};
static size_t al16(size_t x) { return (x + 15) & ~(size_t)15; }
static SphLayout layout(int RH, int RW, int RHF, int H, int WIN) {
    SphLayout L;
    L.geo = 0;
    L.taps = 1024;                                            // SphGeo = 640 bytes
    L.col = al16(L.taps + (size_t)RH * sizeof(SphRowTap));    // grid columns: phi = (x - (RW-1)/2) / RPXR
    L.frow = al16(L.col + (size_t)RW * sizeof(float2));       // rendered rows: alpha = ((RHF-1)/2 - r) / RPXR_F
    L.wrow = al16(L.frow + (size_t)RHF * sizeof(float2));     // window rows: elevation ((H-1)/2 - r) / PXR
    L.wcol = al16(L.wrow + (size_t)H * sizeof(float2));       // window columns: azimuth - A = ((WIN-1)/2 - c) / PXR
    L.total = al16(L.wcol + (size_t)WIN * sizeof(float2));
    return L;
}

struct SphTex4 { cudaTextureObject_t t[4]; };   // R19 hr2: the four RGBA pieces as linear-filtered textures

struct SphHandle {
    SphCfg cfg;
    SphLayout L;
    char* ws;
    const void* tex_ptr;  // R19 hr2: pieces buffer the cached texture objects read (NULL: none)
    SphTex4 tex;
    float disp_offset;    // R23: constant added to the head's disparity where it is > 0 (engine correction; 0 = output unchanged)
};

static char g_err[512] = "";
static int fail(const char* msg) { snprintf(g_err, sizeof g_err, "%s", msg); return -1; }
static int cuda_status(const char* where) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { snprintf(g_err, sizeof g_err, "%s: %s", where, cudaGetErrorString(e)); return (int)e; }
    return 0;
}

// ------------------------------------------------------------------------------------------------------------ geometry --
// sph_rect.pairs + frame: the four neighbouring pairs (k, k+1), swapped so that e2 = e3 x e1 points outward from the ring
// centre; e1 = baseline direction left -> right, e3 = up (z) orthogonalised against e1. One thread per pair, float32 with IEEE
// sqrt / division (double precision is 1/64 rate on these GPUs: a few hundred dependent FP64 ops cost ~20 us at 612 MHz)
__device__ static void frame_f(const float* CL, const float* CR, float* e1, float* e2, float* e3, float* b) {
    for (int j = 0; j < 3; ++j) e1[j] = __fsub_rn(CR[j], CL[j]);
    *b = __fsqrt_rn(fmaf(e1[0], e1[0], fmaf(e1[1], e1[1], __fmul_rn(e1[2], e1[2]))));
    for (int j = 0; j < 3; ++j) e1[j] = __fdiv_rn(e1[j], *b);
    const float s = e1[2];                                    // z . e1
    e3[0] = -s * e1[0]; e3[1] = -s * e1[1]; e3[2] = fmaf(-s, e1[2], 1.f);
    const float n = __fsqrt_rn(fmaf(e3[0], e3[0], fmaf(e3[1], e3[1], __fmul_rn(e3[2], e3[2]))));
    for (int j = 0; j < 3; ++j) e3[j] = __fdiv_rn(e3[j], n);
    e2[0] = fmaf(e3[1], e1[2], -e3[2] * e1[1]); e2[1] = fmaf(e3[2], e1[0], -e3[0] * e1[2]); e2[2] = fmaf(e3[0], e1[1], -e3[1] * e1[0]);
}

__global__ void sph_geo_kernel(const float* __restrict__ rig, SphGeo* __restrict__ geo, float alpha_c) {
    __shared__ int scam[4][2];
    const int p = threadIdx.x;
    if (p < 4) {
        float C[4][3], c0[3];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 3; ++j) C[i][j] = rig[i * 4 + j];
        for (int j = 0; j < 3; ++j) c0[j] = (((C[0][j] + C[1][j]) + C[2][j]) + C[3][j]) * 0.25f;
        int a = p, bb = (p + 1) & 3;
        float e1[3], e2[3], e3[3], b;
        frame_f(C[a], C[bb], e1, e2, e3, &b);
        float s = 0.f;
        for (int j = 0; j < 3; ++j) s = fmaf(e2[j], (C[a][j] + C[bb][j]) * 0.5f - c0[j], s);
        if (s < 0.f) {                                        // swapped pair: frame(C[b], C[a]) = (-e1, -e2, e3)
            const int t = a; a = bb; bb = t;
            for (int j = 0; j < 3; ++j) { e1[j] = -e1[j]; e2[j] = -e2[j]; }
        }
        if (alpha_c != 0.f) {                                 // R19 FINAL (bfgeo.frame): (e2, e3) turned about e1 by alpha_c
            float sa, ca; sincosf(alpha_c, &sa, &ca);
            for (int j = 0; j < 3; ++j) { const float u2 = e2[j], u3 = e3[j]; e2[j] = fmaf(ca, u2, sa * u3); e3[j] = fmaf(-sa, u2, ca * u3); }
        }
        SphPairGeo& g = geo->pg[p];
        scam[p][0] = a; scam[p][1] = bb;
        g.cam[0] = a; g.cam[1] = bb; g.b = b;
        // A[left] - A[right] wrapped to [-pi, pi) for ANY azimuths (sph_rect wraps az - A_c with S.wrap; rig files carry
        // azimuths outside [-pi, pi), e.g. 3.48 in the TartanAir rig): the float difference is exact in double, then
        // d - 2 pi floor(d / 2 pi + 1/2) in double (no FP64 division; 4 threads, a handful of FP64 ops), rounded to float once.
        // (A single +-2 pi step left d off by 4 pi when neighbouring azimuths differ by >= 3 pi: right camera sampled wrongly.)
        double dd = (double)rig[a * 4 + 3] - (double)rig[bb * 4 + 3];
        dd = fma(-6.283185307179586476925, floor(fma(dd, 0.1591549430918953357689, 0.5)), dd);
        g.daz = (float)dd;
        const float* ev[3] = {e1, e2, e3};
        for (int v = 0; v < 3; ++v)
            for (int j = 0; j < 3; ++j) g.e[v * 3 + j] = ev[v][j];
        for (int role = 0; role < 2; ++role) {                // Rz(-A) v = (cA v0 + sA v1, -sA v0 + cA v1, v2)
            float sA, cA;
            sincosf(rig[(role ? bb : a) * 4 + 3], &sA, &cA);
            for (int v = 0; v < 3; ++v) {
                g.E[role][v * 3 + 0] = fmaf(cA, ev[v][0], sA * ev[v][1]);
                g.E[role][v * 3 + 1] = fmaf(-sA, ev[v][0], cA * ev[v][1]);
                g.E[role][v * 3 + 2] = ev[v][2];
            }
        }
    }
    __syncthreads();
    if (p < 4) {                                              // camera p's runs in run order (to_windows' loop order)
        int n = 0;
        for (int i = 0; i < 8; ++i)
            if (scam[i >> 1][i & 1] == p) geo->runs[p][n++] = i;
        for (int i = n; i < 8; ++i) geo->runs[p][i] = 0;
        geo->nrun[p] = n;
    }
}

// ------------------------------------------------------------------------------------------------------------- rectify --
#define MAGIC 8388608.f   // 2^23: for x in (-0.25, 2^22), x + 2^23 rounds x half to even and holds it in the low mantissa bits
__device__ __forceinline__ float mg(unsigned byte) { return __uint_as_float(0x4B000000u | byte); }   // 2^23 + byte, exact

// one piece sample = cv2.remap(INTER_LINEAR, borderValue 0) of the image and of the lens mask at (px, py), then sample_piece's
// validity. Returns the 3 rounded channel values as 2^23 + value (2^23 where invalid: im[~m] = 0). Byte -> float and the final
// rounding go through 2^23 (full-rate FADD instead of quarter-rate conversions); q01 - q00 = p01 - p00 exactly. Branch-free
// (loads from a safe in-piece position when invalid, result selected at the end) so both cameras' samples overlap.
__device__ __forceinline__ bool sample_px(const uint8_t* __restrict__ img, const uint8_t* __restrict__ msk, int PH, int PW,
                                          float px, float py, float* v) {
    const bool inr = px >= 0.f && px <= (float)(PW - 1) && py >= 0.f && py <= (float)(PH - 1);
    const float cx = inr ? px : 0.f, cy = inr ? py : 0.f;
    const float fx = floorf(cx), fy = floorf(cy);
    const bool last = fx == (float)(PW - 1);                  // px == W-1: fma(1, p[W-1] - p[W-2], p[W-2]) = p[W-1] exactly (cv2: tap W, weight 0)
    const float a = last ? 1.f : cx - fx, b = cy - fy;        // exact
    const int x0 = (int)fx - (last ? 1 : 0), y0 = (int)fy;
    const int dy = y0 + 1 < PH ? PW : 0;                      // py == H-1 (b == 0): second row = first row, exact as cv2's weight-0 taps
    const uint8_t* m0 = msk + (y0 * PW + x0);
    const uint8_t* p0 = img + 3 * (y0 * PW + x0);
    const uint8_t* p1 = p0 + 3 * dy;
    const float k00 = mg(__ldg(m0)), k01 = mg(__ldg(m0 + 1)), k10 = mg(__ldg(m0 + dy)), k11 = mg(__ldg(m0 + dy + 1));
    float q[3][4];
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        q[ch][0] = mg(__ldg(p0 + ch)); q[ch][1] = mg(__ldg(p0 + 3 + ch)); q[ch][2] = mg(__ldg(p1 + ch)); q[ch][3] = mg(__ldg(p1 + 3 + ch));
    }
    const float mt = fmaf(a, __fsub_rn(k01, k00), __fsub_rn(k00, MAGIC)), mb = fmaf(a, __fsub_rn(k11, k10), __fsub_rn(k10, MAGIC));
    const bool ok = inr && fmaf(b, __fsub_rn(mb, mt), mt) > 0.99f;   // numpy: float32 array > 0.99 compares in float32
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        const float t = fmaf(a, __fsub_rn(q[ch][1], q[ch][0]), __fsub_rn(q[ch][0], MAGIC));
        const float u = fmaf(a, __fsub_rn(q[ch][3], q[ch][2]), __fsub_rn(q[ch][2], MAGIC));
        v[ch] = ok ? __fadd_rn(fmaf(b, __fsub_rn(u, t), t), MAGIC) : MAGIC;   // round half to even (the lerps stay inside (-0.25, 255.25))
    }
    return ok;
}

// one thread per output column x and NY consecutive coarse rows (pair p = blockIdx.z), both cameras of the pair, every fine row of
// those coarse rows once (NY = 2 with area averaging: neighbouring coarse rows share a fine row); writes the left / right images
// (NCHW) and both validity masks. The grid direction is computed once per fine row in the left camera's azimuth frame (E[0]): its
// elevation is the same for both cameras and the right camera's azimuth is the left one's + daz. Per block: the fine rows'
// cos(alpha) e2 + sin(alpha) e3 in shared memory; per thread: sin(phi) e1 of the column.
template <int MODE, int NY>
__global__ void __launch_bounds__(RT_X * RT_Y) sph_rectify_kernel(SphCfg c, const SphPairGeo* __restrict__ geo, const SphRowTap* __restrict__ taps,
                                                                  const float2* __restrict__ colcs, const float2* __restrict__ frowcs,
                                                                  const uint8_t* __restrict__ pieces, const uint8_t* __restrict__ masks,
                                                                  uint8_t* __restrict__ left, uint8_t* __restrict__ right,
                                                                  uint8_t* __restrict__ vl, uint8_t* __restrict__ vr) {
    __shared__ float sF[RT_FINE][3];
    __shared__ float sE1[3];
    __shared__ int scam[2];
    const int p = blockIdx.z, tid = threadIdx.y * RT_X + threadIdx.x;
    const int yb = blockIdx.y * (RT_Y * NY), ye = min(yb + RT_Y * NY, c.RH) - 1;
    int fr0, fr1;                                             // fine rows [fr0, fr1) of this block's coarse rows
    if (MODE == 0) { fr0 = yb; fr1 = ye + 1; }
    else { fr0 = min(taps[yb].lo, taps[yb].t0); fr1 = max(taps[ye].hi, taps[ye].t0 + taps[ye].nt); }
    const SphPairGeo* G = geo + p;
    if (tid < 3) sE1[tid] = G->E[0][tid];
    if (tid < 2) scam[tid] = G->cam[tid];
    for (int fi = tid; fi < fr1 - fr0; fi += RT_X * RT_Y) {
        const float2 cs = frowcs[fr0 + fi];
        const float* E = G->E[0];
#pragma unroll
        for (int j = 0; j < 3; ++j) sF[fi][j] = cs.x * E[3 + j] + cs.y * E[6 + j];
    }
    __syncthreads();
    const int x = blockIdx.x * RT_X + threadIdx.x, y0 = yb + threadIdx.y * NY;
    if (x >= c.RW || y0 >= c.RH) return;
    const int ny = min(NY, c.RH - y0);
    const float2 pc = colcs[x];                               // cos, sin of the column's phi
    const float s10 = pc.y * sE1[0], s11 = pc.y * sE1[1], s12 = pc.y * sE1[2], daz = G->daz;
    int lo[NY], hi[NY], t0[NY], nt[NY];
    const float* al[NY];
#pragma unroll
    for (int j = 0; j < NY; ++j) {
        if (MODE == 0) { lo[j] = t0[j] = y0 + j; hi[j] = y0 + j + 1; nt[j] = 1; al[j] = nullptr; }
        else if (j < ny) { const SphRowTap* T = taps + y0 + j; lo[j] = T->lo; hi[j] = T->hi; t0[j] = T->t0; nt[j] = T->nt; al[j] = T->al; }
        else { lo[j] = hi[j] = t0[j] = nt[j] = 0; al[j] = nullptr; }
    }
    const int rb = min(lo[0], t0[0]);                         // rows' ranges grow with y
    int re = 0;
#pragma unroll
    for (int j = 0; j < NY; ++j)
        if (j < ny) re = max(re, max(hi[j], t0[j] + nt[j]));   // (no runtime index into the register arrays)
    const int piece = c.PH * c.PW;
    const float cxp = 0.5f * (float)(c.PW - 1), cyp = 0.5f * (float)(c.PH - 1);
    const float PIF = 3.14159265358979f, TWOPIF = 6.28318530717959f;
    bool okall[NY][2];
    float acc[NY][2][3];
#pragma unroll
    for (int j = 0; j < NY; ++j)
#pragma unroll
        for (int role = 0; role < 2; ++role) {
            okall[j][role] = true;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) acc[j][role][ch] = MODE == 0 ? MAGIC : 0.f;
        }
    for (int r = rb; r < re; ++r) {
        const float* f = sF[r - fr0];
        const float u0 = fmaf(pc.x, f[0], s10), u1 = fmaf(pc.x, f[1], s11), u2 = fmaf(pc.x, f[2], s12);
        const float az0 = atan2f(u1, u0), py = fmaf(-(asinf(fminf(fmaxf(u2, -1.f), 1.f)) - c.el_c), c.pxr, cyp);   // R19: rows centred on el_c
        float az1 = __fadd_rn(az0, daz);                       // the right camera's relative azimuth, wrapped to [-pi, pi)
        az1 = az1 >= PIF ? az1 - TWOPIF : (az1 < -PIF ? az1 + TWOPIF : az1);
#pragma unroll
        for (int role = 0; role < 2; ++role) {
            const int cam = scam[role];
            float v[3];
            const bool ok = sample_px(pieces + cam * piece * 3, masks + cam * piece, c.PH, c.PW, fmaf(-(role ? az1 : az0), c.pxr, cxp), py, v);
#pragma unroll
            for (int j = 0; j < NY; ++j) {
                if (r >= lo[j] && r < hi[j]) okall[j][role] = okall[j][role] && ok;
                const int ti = r - t0[j];
                if (ti >= 0 && ti < nt[j]) {
#pragma unroll
                    for (int ch = 0; ch < 3; ++ch) {
                        if (MODE == 0) { acc[j][role][ch] = v[ch]; continue; }
                        const float n = __fsub_rn(v[ch], MAGIC);                         // the fine pixel (exact integer)
                        const float t = MODE == 1 ? __fmul_rn(al[j][ti], n) : n;          // cv2 area: alpha * pixel, in tap order
                        acc[j][role][ch] = ti == 0 ? t : __fadd_rn(acc[j][role][ch], t);
                    }
                }
            }
        }
    }
    const int plane = c.RH * c.RW;
#pragma unroll
    for (int j = 0; j < NY; ++j) {
        if (j >= ny) break;
        const int pix = (y0 + j) * c.RW + x;
#pragma unroll
        for (int role = 0; role < 2; ++role) {
            uint8_t* out = (role ? right : left) + p * 3 * plane + pix;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                const float a = acc[j][role][ch];
                const float m = MODE == 0 ? a : __fadd_rn(MODE == 1 ? a : __fmul_rn(a, c.fast_scale), MAGIC);   // round half to even
                out[ch * plane] = okall[j][role] ? (uint8_t)(__float_as_uint(m) - 0x4B000000u) : (uint8_t)0;
            }
            (role ? vr : vl)[p * plane + pix] = okall[j][role] ? 1 : 0;
        }
    }
}

// ------------------------------------------------------------------------------------------------- R19 hr2: texture rectify --
// sph_rectify_kernel with the piece samples taken by the texture unit: RGBA pieces (alpha = 255 x lens mask), bilinear filtering in
// hardware (8-bit fractional weights instead of cv2's), border 0; valid = inside the piece and filtered alpha > 0.99. Everything else
// (grid directions, area averaging, rounding, outputs) as sph_rectify_kernel.
__device__ __forceinline__ bool sample_tex(cudaTextureObject_t t, int PH, int PW, float px, float py, float* v) {
    const bool inr = px >= 0.f && px <= (float)(PW - 1) && py >= 0.f && py <= (float)(PH - 1);
    const float4 q = tex2D<float4>(t, px + 0.5f, py + 0.5f);
    const bool ok = inr && q.w > 0.99f;
    v[0] = ok ? __fadd_rn(__fmul_rn(q.x, 255.f), MAGIC) : MAGIC;
    v[1] = ok ? __fadd_rn(__fmul_rn(q.y, 255.f), MAGIC) : MAGIC;
    v[2] = ok ? __fadd_rn(__fmul_rn(q.z, 255.f), MAGIC) : MAGIC;
    return ok;
}

// OUTF 0: left / right uint8 NCHW [4,3,RH,RW]; OUTF 1 (S2D): ONE fp16 buffer `left` = [8, RH/4, RW/4, 48] NHWC (= TensorRT HWC8), runs 0-3 the left
// images, 4-7 the right images, channel ch*16 + (y%4)*4 + (x%4), value (v / 255 - 0.5) * 2 (the network's own normalisation); `right` unused
template <int MODE, int NY, int OUTF>
__global__ void __launch_bounds__(RT_X * RT_Y) sph_rectify_tex_kernel(SphCfg c, const SphPairGeo* __restrict__ geo, const SphRowTap* __restrict__ taps,
                                                                      const float2* __restrict__ colcs, const float2* __restrict__ frowcs, SphTex4 tex,
                                                                      uint8_t* __restrict__ left, uint8_t* __restrict__ right,
                                                                      uint8_t* __restrict__ vl, uint8_t* __restrict__ vr) {
    __shared__ float sF[RT_FINE][3];
    __shared__ float sE1[3];
    __shared__ int scam[2];
    __shared__ __align__(16) __half sS2D[OUTF == 2 ? 2 : 1][OUTF == 2 ? 4 : 1][OUTF == 2 ? 8 * 48 : 8];   // OUTF 2: staged S2D output
    const int p = blockIdx.z, tid = threadIdx.y * RT_X + threadIdx.x;
    const int yb = blockIdx.y * (RT_Y * NY), ye = min(yb + RT_Y * NY, c.RH) - 1;
    int fr0, fr1;
    if (MODE == 0) { fr0 = yb; fr1 = ye + 1; }
    else { fr0 = min(taps[yb].lo, taps[yb].t0); fr1 = max(taps[ye].hi, taps[ye].t0 + taps[ye].nt); }
    const SphPairGeo* G = geo + p;
    if (tid < 3) sE1[tid] = G->E[0][tid];
    if (tid < 2) scam[tid] = G->cam[tid];
    for (int fi = tid; fi < fr1 - fr0; fi += RT_X * RT_Y) {
        const float2 cs = frowcs[fr0 + fi];
        const float* E = G->E[0];
#pragma unroll
        for (int j = 0; j < 3; ++j) sF[fi][j] = cs.x * E[3 + j] + cs.y * E[6 + j];
    }
    __syncthreads();
    const int x = blockIdx.x * RT_X + threadIdx.x, y0 = yb + threadIdx.y * NY;
    if (OUTF != 2 && (x >= c.RW || y0 >= c.RH)) return;          // OUTF 2: the launcher guarantees full blocks (RW % 32, RH % 16 == 0)
    const int ny = min(NY, c.RH - y0);
    const float2 pc = colcs[x];
    const float s10 = pc.y * sE1[0], s11 = pc.y * sE1[1], s12 = pc.y * sE1[2], daz = G->daz;
    const cudaTextureObject_t t0c = tex.t[scam[0]], t1c = tex.t[scam[1]];
    int lo[NY], hi[NY], t0[NY], nt[NY];
    const float* al[NY];
#pragma unroll
    for (int j = 0; j < NY; ++j) {
        if (MODE == 0) { lo[j] = t0[j] = y0 + j; hi[j] = y0 + j + 1; nt[j] = 1; al[j] = nullptr; }
        else if (j < ny) { const SphRowTap* T = taps + y0 + j; lo[j] = T->lo; hi[j] = T->hi; t0[j] = T->t0; nt[j] = T->nt; al[j] = T->al; }
        else { lo[j] = hi[j] = t0[j] = nt[j] = 0; al[j] = nullptr; }
    }
    const int rb = min(lo[0], t0[0]);
    int re = 0;
#pragma unroll
    for (int j = 0; j < NY; ++j)
        if (j < ny) re = max(re, max(hi[j], t0[j] + nt[j]));
    const float cxp = 0.5f * (float)(c.PW - 1), cyp = 0.5f * (float)(c.PH - 1);
    const float PIF = 3.14159265358979f, TWOPIF = 6.28318530717959f;
    bool okall[NY][2];
    float acc[NY][2][3];
#pragma unroll
    for (int j = 0; j < NY; ++j)
#pragma unroll
        for (int role = 0; role < 2; ++role) {
            okall[j][role] = true;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) acc[j][role][ch] = MODE == 0 ? MAGIC : 0.f;
        }
    for (int r = rb; r < re; ++r) {
        const float* f = sF[r - fr0];
        const float u0 = fmaf(pc.x, f[0], s10), u1 = fmaf(pc.x, f[1], s11), u2 = fmaf(pc.x, f[2], s12);
        const float az0 = atan2f(u1, u0), py = fmaf(-(asinf(fminf(fmaxf(u2, -1.f), 1.f)) - c.el_c), c.pxr, cyp);   // R19: rows centred on el_c
        float az1 = __fadd_rn(az0, daz);
        az1 = az1 >= PIF ? az1 - TWOPIF : (az1 < -PIF ? az1 + TWOPIF : az1);
#pragma unroll
        for (int role = 0; role < 2; ++role) {
            float v[3];
            const bool ok = sample_tex(role ? t1c : t0c, c.PH, c.PW, fmaf(-(role ? az1 : az0), c.pxr, cxp), py, v);
#pragma unroll
            for (int j = 0; j < NY; ++j) {
                if (r >= lo[j] && r < hi[j]) okall[j][role] = okall[j][role] && ok;
                const int ti = r - t0[j];
                if (ti >= 0 && ti < nt[j]) {
#pragma unroll
                    for (int ch = 0; ch < 3; ++ch) {
                        if (MODE == 0) { acc[j][role][ch] = v[ch]; continue; }
                        const float n = __fsub_rn(v[ch], MAGIC);
                        const float t = MODE == 1 ? __fmul_rn(al[j][ti], n) : n;
                        acc[j][role][ch] = ti == 0 ? t : __fadd_rn(acc[j][role][ch], t);
                    }
                }
            }
        }
    }
    const int plane = c.RH * c.RW;
#pragma unroll
    for (int j = 0; j < NY; ++j) {
        if (j >= ny) break;
        const int pix = (y0 + j) * c.RW + x;
#pragma unroll
        for (int role = 0; role < 2; ++role) {
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                const float a = acc[j][role][ch];
                const float m = MODE == 0 ? a : __fadd_rn(MODE == 1 ? a : __fmul_rn(a, c.fast_scale), MAGIC);
                const unsigned val = okall[j][role] ? (__float_as_uint(m) - 0x4B000000u) : 0u;
                if (OUTF == 0) {
                    ((role ? right : left) + p * 3 * plane + pix)[ch * plane] = (uint8_t)val;
                } else if (OUTF == 2) {                          // staged: [role][cell row][8 cells x 48 channels]
                    const int y = y0 + j;
                    sS2D[role][(y - yb) >> 2][(threadIdx.x >> 2) * 48 + ch * 16 + (y & 3) * 4 + (threadIdx.x & 3)] = __float2half_rn(fmaf((float)val, 2.f / 255.f, -1.f));
                } else {
                    const int y = y0 + j, r = role * 4 + p;
                    const size_t off = (((size_t)r * (c.RH >> 2) + (y >> 2)) * (c.RW >> 2) + (x >> 2)) * 48 + ch * 16 + (y & 3) * 4 + (x & 3);
                    ((__half*)left)[off] = __float2half_rn(fmaf((float)val, 2.f / 255.f, -1.f));
                }
            }
            (role ? vr : vl)[p * plane + pix] = okall[j][role] ? 1 : 0;
        }
    }
    if (OUTF == 2) {                                              // coalesced copy-out: 2 roles x 4 cell rows x 768 contiguous bytes
        __syncthreads();
        const int cy0 = yb >> 2, cx0 = (blockIdx.x * RT_X) >> 2;
        for (int idx = tid; idx < 2 * 4 * 48; idx += RT_X * RT_Y) {
            const int role = idx / 192, rem = idx - role * 192, cyl = rem / 48, q = rem - cyl * 48, r = role * 4 + p;
            const size_t off = (((size_t)r * (c.RH >> 2) + cy0 + cyl) * (c.RW >> 2) + cx0) * 48 + q * 8;
            ((uint4*)((__half*)left + off))[0] = ((const uint4*)&sS2D[role][cyl][q * 8])[0];
        }
    }
}

// R19 hr2: validity masks of the fine grid -> the output grid (all four fine pixels valid); in [n, 2H, 2W] -> out [n, H, W] uint8 0/1
__global__ void sph_minpool2_kernel(int n, int H, int W, const uint8_t* __restrict__ in, uint8_t* __restrict__ out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, k = blockIdx.z;
    if (x >= W || y >= H || k >= n) return;
    const uint8_t* a = in + ((size_t)k * 2 * H + 2 * y) * (2 * W) + 2 * x;
    out[((size_t)k * H + y) * W + x] = (a[0] & a[1] & a[2 * W] & a[2 * W + 1]) ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------- warp --
__device__ __forceinline__ unsigned fkey(float f) {          // order-preserving float -> uint (negatives and -1e9 included)
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float funkey(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// one block per row (pair p, row y): D = left-reference disparity row, Vs = left camera validity; out = right-reference
// disparity row (unmirrored) and the written mask, exactly as sph_warp._warp_rows
#ifndef SPH_SNAP1
#define SPH_SNAP1 1      // R14 fa (PRIVATE COPY of onnx_bench/fused/sph_fused.cu): row snap at radius 1 before the warp, written back to disp
#endif
__global__ void __launch_bounds__(SPH_MAXW) sph_warp_kernel(int W, float* __restrict__ disp, const uint8_t* __restrict__ valid,
                                                             float* __restrict__ dr, uint8_t* __restrict__ wr) {
    __shared__ unsigned zb[SPH_MAXW + 1];
    __shared__ float sd[SPH_MAXW];
    __shared__ uint8_t sv[SPH_MAXW];
    __shared__ int wmax[32], wmin[32], wpre[32], wsuf[32];
    const int row = blockIdx.x, s = threadIdx.x, base = row * W;
    float d = 0.f;
    bool v = false;
    if (s < W) { d = disp[base + s]; v = valid[base + s] != 0; sd[s] = d; sv[s] = v ? 1 : 0; }
    const unsigned empty = fkey(-1e9f);
    for (int k = s; k <= W; k += blockDim.x) zb[k] = empty;
    __syncthreads();
#if SPH_SNAP1
    {   // R14 fa: = design_r14/fa/code/fa_anat.py mixed_rows(d, 1): a pixel strictly between its row neighbours, more than a quarter of their
        // step from both, when the step exceeds max(1 px, 10 %), takes the nearer neighbour's value; the fuse then reads the snapped map too
        float dn = d;
        if (s >= 1 && s + 1 < W) {
            const float a = sd[s - 1], b = sd[s + 1], lo = fminf(a, b), hi = fmaxf(a, b), st = __fsub_rn(hi, lo), q4 = __fmul_rn(0.25f, st);
            if (st > fmaxf(1.0f, __fmul_rn(0.1f, hi)) && d > __fadd_rn(lo, q4) && d < __fsub_rn(hi, q4))
                dn = (fabsf(__fsub_rn(d, a)) < fabsf(__fsub_rn(d, b))) ? a : b;
        }
        __syncthreads();
        if (s < W) { sd[s] = dn; disp[base + s] = dn; }
        d = dn;
        __syncthreads();
    }
#endif
    if (s < W && v) {
        const float t0 = __fsub_rn((float)s, d);              // t = s - D
        const float k = rintf(t0);                            // torch.round: half to even
        if (k >= 0.f && k < (float)W) atomicMax(&zb[(int)k], fkey(d));
        if (s + 1 < W && sv[s + 1]) {                         // segment s -> s + 1 between same-surface neighbours
            const float d1 = sd[s + 1], dd = __fsub_rn(d1, d);
            if (fabsf(dd) < 1.0f) {
                const float t1 = __fsub_rn((float)(s + 1), d1);
                const float b0 = ceilf(t0), den = fmaxf(__fsub_rn(t1, t0), 1e-6f);
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const float kk = __fadd_rn(b0, (float)j);
                    if (kk <= t1 && kk >= 0.f && kk <= (float)(W - 1)) {
                        float w = __fdiv_rn(__fsub_rn(kk, t0), den);
                        w = fminf(fmaxf(w, 0.f), 1.f);
                        atomicMax(&zb[(int)kk], fkey(__fadd_rn(d, __fmul_rn(w, dd))));
                    }
                }
            }
        }
    }
    __syncthreads();
    float o = 0.f;
    bool wtn = false;
    if (s < W) { o = funkey(zb[s]); wtn = o > -1e8f; }
    // nearest written index at or left of s (prefix max) and at or right of s (suffix min); neutral -1 / W elsewhere
    int li = wtn ? s : -1, ri = wtn ? s : W;
    const int lane = s & 31, wid = s >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, li, off), b = __shfl_down_sync(0xffffffffu, ri, off);
        if (lane >= off) li = max(li, a);
        if (lane + off < 32) ri = min(ri, b);
    }
    if (lane == 31) wmax[wid] = li;
    if (lane == 0) wmin[wid] = ri;
    __syncthreads();
    if (wid == 0) {                                           // exclusive prefix max / suffix min over the warps
        int a = lane < nw ? wmax[lane] : -1, b = lane < nw ? wmin[lane] : W;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int ua = __shfl_up_sync(0xffffffffu, a, off), db = __shfl_down_sync(0xffffffffu, b, off);
            if (lane >= off) a = max(a, ua);
            if (lane + off < 32) b = min(b, db);
        }
        const int ea = __shfl_up_sync(0xffffffffu, a, 1), eb = __shfl_down_sync(0xffffffffu, b, 1);
        wpre[lane] = lane > 0 ? ea : -1; wsuf[lane] = lane < 31 ? eb : W;
    }
    __syncthreads();
    li = max(li, wpre[wid]); ri = min(ri, wsuf[wid]);
    if (s < W) {
        float res = o;
        if (!wtn) {
            const float lv = li >= 0 ? funkey(zb[li]) : 1e9f, rv = ri < W ? funkey(zb[ri]) : 1e9f;
            const float f = fminf(lv, rv);
            res = f > 1e8f ? 0.f : f;
        }
        dr[base + s] = res;
        wr[base + s] = wtn ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------------------------------------------- fuse --
// one thread per window pixel (camera k = blockIdx.z, row r, column col)
__global__ void __launch_bounds__(RT_X * RT_Y) sph_fuse_kernel(SphCfg c, const SphGeo* __restrict__ geo, const float2* __restrict__ colcs,
                                                               const float2* __restrict__ wrowcs, const float2* __restrict__ wcolcs,
                                                               const float* __restrict__ disp, const float* __restrict__ dr,
                                                               const uint8_t* __restrict__ vl, const uint8_t* __restrict__ vr,
                                                               const uint8_t* __restrict__ wr, const float* __restrict__ occ, const float* __restrict__ conf,
                                                               float* __restrict__ q, uint8_t* __restrict__ ok, float* __restrict__ tr) {
    __shared__ SphGeo G;
    const int tid = threadIdx.y * RT_X + threadIdx.x;
    const int nwords = (int)(sizeof(SphGeo) / 4);
    for (int i = tid; i < nwords; i += RT_X * RT_Y) ((int*)&G)[i] = ((const int*)geo)[i];
    __syncthreads();
    const SphPairGeo* g = G.pg;
    const int col = blockIdx.x * RT_X + threadIdx.x, r = blockIdx.y * RT_Y + threadIdx.y, k = blockIdx.z;
    if (col >= c.WIN || r >= c.H) return;
    // sphere_scenes.piece_dirs(A[k], WIN) in the camera's azimuth frame (az - A[k] = ((WIN-1)/2 - col) / PXR)
    const float2 er = wrowcs[r], ec = wcolcs[col];
    const float u0 = er.x * ec.x, u1 = er.x * ec.y, u2 = er.y;
    float best = INFINITY;
    int sel = -1, sx = 0, sy = 0;
    const int plane = c.RH * c.RW;
    const float cxg = 0.5f * (float)(c.RW - 1), cyg = 0.5f * (float)(c.RH - 1);
    for (int n = 0; n < G.nrun[k]; ++n) {
        const int i = G.runs[k][n], p = i >> 1, role = i & 1;
        const float* E = g[p].E[role];
        const float d1 = u0 * E[0] + u1 * E[1] + u2 * E[2];
        const float d2 = u0 * E[3] + u1 * E[4] + u2 * E[5];
        const float d3 = u0 * E[6] + u1 * E[7] + u2 * E[8];
        const float phi = asinf(fminf(fmaxf(d1, -1.f), 1.f)), alpha = atan2f(d3, d2);
        const float xi = rintf(fmaf(phi, c.rpxr, cxg)), yi = rintf(fmaf(-alpha, c.rpxr_a, cyg));
        if (!(xi >= 0.f && xi < (float)c.RW && yi >= 0.f && yi < (float)c.RH)) continue;
        const int X = (int)xi, Y = (int)yi;
        if (!(role ? vr : vl)[p * plane + Y * c.RW + X]) continue;
        const float ap = fabsf(phi);
        if (ap < best) { best = ap; sel = i; sx = X; sy = Y; }
    }
    const int o = (k * c.H + r) * c.WIN + col;
    if (sel < 0) {
        q[o] = 0.f; ok[o] = 0;
        if (tr) tr[o] = 0.f;
        return;
    }
    const int p = sel >> 1, role = sel & 1, gi = p * plane + sy * c.RW + sx;
    const float d = role ? dr[gi] : disp[gi];
    const float dd = d * c.irpxr;                             // run_rho: d = disp / RPXR
    float sdd, cdd;
    sincosf(dd, &sdd, &cdd);
    const float2 pc = colcs[sx];                              // cos, sin of the cell's column phi
    const float cs = role ? fmaf(pc.x, cdd, -pc.y * sdd) : fmaf(pc.x, cdd, pc.y * sdd);   // cos(phi + d) / cos(phi - d)
    q[o] = c.K * __fdividef(sdd, fmaxf(g[p].b * cs, 1e-6f));
    ok[o] = 1;
    if (tr) {
        float t = 0.f;
        if (!role) t = __fmul_rn(conf[gi], occ[gi]);
        else if (wr[gi]) {
            const int xs = (int)fminf(fmaxf(rintf(__fadd_rn((float)sx, d)), 0.f), (float)(c.RW - 1));   // clamp before the int cast
            const int gs = p * plane + sy * c.RW + xs;
            t = __fmul_rn(conf[gs], occ[gs]);
        }
        tr[o] = t;
    }
}

// ------------------------------------------------------------------------------------------------- fuse, round 3 --
// the blend rule: one thread per window pixel (camera k = blockIdx.z, row r, column col); the camera's two runs in run order
// (sph_rect._to_windows_blend asserts exactly two; a camera with fewer is handled as "the other run does not cover")
__global__ void __launch_bounds__(RT_X * RT_Y) sph_fuse_blend_kernel(SphCfg c, const SphGeo* __restrict__ geo, const float2* __restrict__ colcs,
                                                                     const float2* __restrict__ wrowcs, const float2* __restrict__ wcolcs,
                                                                     const float* __restrict__ disp, const float* __restrict__ dr,
                                                                     const uint8_t* __restrict__ vl, const uint8_t* __restrict__ vr,
                                                                     const uint8_t* __restrict__ wr, const float* __restrict__ occ, const float* __restrict__ conf,
                                                                     float* __restrict__ q, uint8_t* __restrict__ ok, float* __restrict__ tr) {
    __shared__ SphGeo G;
    const int tid = threadIdx.y * RT_X + threadIdx.x;
    const int nwords = (int)(sizeof(SphGeo) / 4);
    for (int i = tid; i < nwords; i += RT_X * RT_Y) ((int*)&G)[i] = ((const int*)geo)[i];
    __syncthreads();
    const SphPairGeo* g = G.pg;
    const int col = blockIdx.x * RT_X + threadIdx.x, r = blockIdx.y * RT_Y + threadIdx.y, k = blockIdx.z;
    if (col >= c.WIN || r >= c.H) return;
    const float2 er = wrowcs[r], ec = wcolcs[col];
    const float u0 = er.x * ec.x, u1 = er.x * ec.y, u2 = er.y;
    const int plane = c.RH * c.RW;
    const float cxg = 0.5f * (float)(c.RW - 1), cyg = 0.5f * (float)(c.RH - 1);
    bool in[2] = {false, false};
    float qc[2] = {0.f, 0.f}, tc[2] = {0.f, 0.f}, wc[2] = {0.f, 0.f};
    const int nr = min(G.nrun[k], 2);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        if (n >= nr) continue;
        const int i = G.runs[k][n], p = i >> 1, role = i & 1;
        const float* E = g[p].E[role];
        const float d1 = u0 * E[0] + u1 * E[1] + u2 * E[2];
        const float d2 = u0 * E[3] + u1 * E[4] + u2 * E[5];
        const float d3 = u0 * E[6] + u1 * E[7] + u2 * E[8];
        const float s1 = fminf(fmaxf(d1, -1.f), 1.f);
        const float phi = asinf(s1), alpha = atan2f(d3, d2);
        const float xi = rintf(fmaf(phi, c.rpxr, cxg)), yi = rintf(fmaf(-alpha, c.rpxr_a, cyg));
        if (!(xi >= 0.f && xi < (float)c.RW && yi >= 0.f && yi < (float)c.RH)) continue;
        const int X = (int)xi, Y = (int)yi, gi = p * plane + Y * c.RW + X;
        if (!(role ? vr : vl)[gi]) continue;
        const float d = role ? dr[gi] : disp[gi];
        const float dd = d * c.irpxr;                         // run_rho: d = disp / RPXR
        float sdd, cdd;
        sincosf(dd, &sdd, &cdd);
        const float2 pc = colcs[X];                           // cos, sin of the cell's column phi
        const float cs = role ? fmaf(pc.x, cdd, -pc.y * sdd) : fmaf(pc.x, cdd, pc.y * sdd);   // cos(phi + d) / cos(phi - d)
        float t = 0.f;                                        // trust = conf * occ (warped runs: at the source pixel when written, else 0)
        if (!role) t = __fmul_rn(conf[gi], occ[gi]);
        else if (wr[gi]) {
            const int xs = (int)fminf(fmaxf(rintf(__fadd_rn((float)X, d)), 0.f), (float)(c.RW - 1));
            const int gs = p * plane + Y * c.RW + xs;
            t = __fmul_rn(conf[gs], occ[gs]);
        }
        in[n] = true;
        qc[n] = c.K * __fdividef(sdd, fmaxf(g[p].b * cs, 1e-6f));
        tc[n] = t;
        wc[n] = __fadd_rn(__fmul_rn(t, fmaf(-s1, s1, 1.f)), 1e-6f);   // trust x cos^2(phi) + 1e-6 (cos^2 = 1 - sin^2, sin(phi) = d1)
    }
    const int o = (k * c.H + r) * c.WIN + col;
    if (!in[0] && !in[1]) {
        q[o] = 0.f; ok[o] = 0;
        if (tr) tr[o] = 0.f;
        return;
    }
    float qq, tt;
    if (in[0] && in[1] && fabsf(__fsub_rn(qc[0], qc[1])) <= fmaxf(0.5f, __fmul_rn(0.10f, fminf(qc[0], qc[1])))) {
        const float ws = fmaxf(__fadd_rn(wc[0], wc[1]), 1e-12f);
        qq = __fdiv_rn(__fadd_rn(__fmul_rn(wc[0], qc[0]), __fmul_rn(wc[1], qc[1])), ws);
        tt = __fdiv_rn(__fadd_rn(__fmul_rn(wc[0], tc[0]), __fmul_rn(wc[1], tc[1])), ws);
    } else {
        const bool first = wc[0] >= wc[1];                    // a run that does not cover has weight 0, a covering one >= 1e-6
        qq = first ? qc[0] : qc[1]; tt = first ? tc[0] : tc[1];
    }
    q[o] = qq; ok[o] = 1;
    if (tr) tr[o] = tt;
}

// Round 34 (refinement 4: round 23 / 32 "seg+peak:<ratio>:near", design_r23/probe_merge/merge_variants.py via design_r32/learn/
// plugin_mrg32.py): sph_fuse_blend_kernel with a different per-run value. The nearest run pixel N decides coverage, trust and weight as
// deployed; the value is the bilinear mix of the 2 x 2 run pixels around the ray restricted to the SAME SURFACE (valid in-grid taps
// whose inverse range lies within the ratio of N's, N always), used when at least two taps qualify and N is not a local maximum of
// the inverse range (some valid 8-neighbour of N is strictly nearer: a tie keeps the nearest value); otherwise N's value. Two light
// passes first: the inverse range of every run pixel (the deployed formula, so N's value is bit-identical to sph_fuse_blend_kernel's)
// and the "not a local maximum" flag of every valid run pixel; the lookup then reads them. The same-surface test in float64.
__device__ __forceinline__ float sph_rho(const SphCfg& c, float b, const float2* colcs, float d, int role, int X) {
    const float dd = d * c.irpxr;
    float sdd, cdd;
    sincosf(dd, &sdd, &cdd);
    const float2 pc = colcs[X];
    const float cs = role ? fmaf(pc.x, cdd, -pc.y * sdd) : fmaf(pc.x, cdd, pc.y * sdd);
    return __fdividef(sdd, fmaxf(b * cs, 1e-6f));
}

// rho [8 runs][RH][RW] (run i = 2 p + role: role 0 = the left run p (disp), 1 = the warped right run p (dr)) and up [8 runs][RH][RW] = 1
// where the pixel is valid and some valid in-grid 8-neighbour has a strictly larger inverse range; one tile of 32 x 8 pixels + a
// 1-pixel halo in shared memory per block.
__global__ void __launch_bounds__(256) sph_rhopeak_kernel(SphCfg c, const SphGeo* __restrict__ geo, const float2* __restrict__ colcs,
                                                          const float* __restrict__ disp, const float* __restrict__ dr, const uint8_t* __restrict__ vl,
                                                          const uint8_t* __restrict__ vr, float* __restrict__ rho, uint8_t* __restrict__ up) {
    __shared__ float sR[10][34];
    __shared__ uint8_t sV[10][34];
    const int i = blockIdx.z, p = i >> 1, role = i & 1, x0 = blockIdx.x * 32, y0 = blockIdx.y * 8;
    const int plane = c.RH * c.RW;
    const float* D = (role ? dr : disp) + p * plane;
    const uint8_t* V = (role ? vr : vl) + p * plane;
    const float b = geo->pg[p].b;
    for (int k = threadIdx.x; k < 340; k += 256) {
        const int ry = k / 34, rx = k - ry * 34, y = y0 - 1 + ry, x = x0 - 1 + rx;
        float r = 0.f;
        uint8_t v = 0;
        if (y >= 0 && y < c.RH && x >= 0 && x < c.RW) { r = sph_rho(c, b, colcs, D[y * c.RW + x], role, x); v = V[y * c.RW + x]; }
        sR[ry][rx] = r; sV[ry][rx] = v;
    }
    __syncthreads();
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5, x = x0 + tx, y = y0 + ty;
    if (x >= c.RW || y >= c.RH) return;
    const float r0 = sR[ty + 1][tx + 1];
    uint8_t u = 0;
    if (sV[ty + 1][tx + 1]) {
#pragma unroll
        for (int dy = 0; dy < 3; ++dy)
#pragma unroll
            for (int dx = 0; dx < 3; ++dx)
                if ((dy != 1 || dx != 1) && sV[ty + dy][tx + dx] && sR[ty + dy][tx + dx] > r0) u = 1;   // (outside the grid: sV = 0)
    }
    rho[i * plane + y * c.RW + x] = r0;
    up[i * plane + y * c.RW + x] = u;
}
// max(a, b) <= ratio x min(a, b) in float64 (the research rule), decided in float32 except within 1e-6 of the bound
__device__ __forceinline__ bool same_surface(float a, float b, float ratio_f, double ratio) {
    const float hi = fmaxf(a, b), lo = fminf(a, b), bound = ratio_f * lo;
    const float tol = 1e-6f * fabsf(bound);
    if (hi < bound - tol) return true;
    if (hi > bound + tol) return false;
    return (double)hi <= ratio * (double)lo;
}

__global__ void __launch_bounds__(RT_X * RT_Y) sph_fuse_seg_kernel(SphCfg c, const SphGeo* __restrict__ geo, const float2* __restrict__ wrowcs,
                                                                   const float2* __restrict__ wcolcs, const float* __restrict__ rho,
                                                                   const uint8_t* __restrict__ up, const float* __restrict__ dr,
                                                                   const uint8_t* __restrict__ vl, const uint8_t* __restrict__ vr,
                                                                   const uint8_t* __restrict__ wr, const float* __restrict__ occ,
                                                                   const float* __restrict__ conf, double ratio, float* __restrict__ q,
                                                                   uint8_t* __restrict__ ok, float* __restrict__ tr) {
    __shared__ SphGeo G;
    const int tid = threadIdx.y * RT_X + threadIdx.x;
    const int nwords = (int)(sizeof(SphGeo) / 4);
    for (int i = tid; i < nwords; i += RT_X * RT_Y) ((int*)&G)[i] = ((const int*)geo)[i];
    __syncthreads();
    const SphPairGeo* g = G.pg;
    const int col = blockIdx.x * RT_X + threadIdx.x, r = blockIdx.y * RT_Y + threadIdx.y, k = blockIdx.z;
    if (col >= c.WIN || r >= c.H) return;
    const float2 er = wrowcs[r], ec = wcolcs[col];
    const float u0 = er.x * ec.x, u1 = er.x * ec.y, u2 = er.y;
    const int plane = c.RH * c.RW;
    const float cxg = 0.5f * (float)(c.RW - 1), cyg = 0.5f * (float)(c.RH - 1);
    bool in[2] = {false, false};
    float qc[2] = {0.f, 0.f}, tc[2] = {0.f, 0.f}, wc[2] = {0.f, 0.f};
    const int nr = min(G.nrun[k], 2);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        if (n >= nr) continue;
        const int i = G.runs[k][n], p = i >> 1, role = i & 1;
        const float* E = g[p].E[role];
        const float d1 = u0 * E[0] + u1 * E[1] + u2 * E[2];
        const float d2 = u0 * E[3] + u1 * E[4] + u2 * E[5];
        const float d3 = u0 * E[6] + u1 * E[7] + u2 * E[8];
        const float s1 = fminf(fmaxf(d1, -1.f), 1.f);
        const float phi = asinf(s1), alpha = atan2f(d3, d2);
        const float xf = fmaf(phi, c.rpxr, cxg), yf = fmaf(-alpha, c.rpxr_a, cyg);
        const float xi = rintf(xf), yi = rintf(yf);
        if (!(xi >= 0.f && xi < (float)c.RW && yi >= 0.f && yi < (float)c.RH)) continue;
        const int X = (int)xi, Y = (int)yi, gi = p * plane + Y * c.RW + X;
        const uint8_t* V = (role ? vr : vl) + p * plane;
        if (!V[Y * c.RW + X]) continue;
        const float* R = rho + i * plane;
        const float rn = R[Y * c.RW + X];
        float t = 0.f;
        if (!role) t = __fmul_rn(conf[gi], occ[gi]);
        else if (wr[gi]) {
            const float d = dr[gi];
            const int xs = (int)fminf(fmaxf(rintf(__fadd_rn((float)X, d)), 0.f), (float)(c.RW - 1));
            const int gs = p * plane + Y * c.RW + xs;
            t = __fmul_rn(conf[gs], occ[gs]);
        }
        float qv = c.K * rn;
        if (up[i * plane + Y * c.RW + X]) {                  // N is not a local maximum: the same-surface bilinear value
            const float fx0 = floorf(xf), fy0 = floorf(yf);
            const int x0 = (int)fx0, y0 = (int)fy0;
            const float fx = xf - fx0, fy = yf - fy0;
            int nuse = 0;
            float wsum = 0.f, rsum = 0.f;
#pragma unroll
            for (int tp = 0; tp < 4; ++tp) {
                const int a = tp >> 1, b = tp & 1, yy = y0 + a, xx = x0 + b;
                const float w = (a ? fy : 1.f - fy) * (b ? fx : 1.f - fx);
                float rv = rn;
                if (!(xx == X && yy == Y)) {
                    if (!(xx >= 0 && xx < c.RW && yy >= 0 && yy < c.RH) || !V[yy * c.RW + xx]) continue;
                    rv = R[yy * c.RW + xx];
                    if (!same_surface(rv, rn, (float)ratio, ratio)) continue;
                }
                ++nuse; wsum += w; rsum += w * rv;
            }
            if (nuse >= 2 && wsum > 0.f) qv = c.K * (rsum / wsum);
        }
        in[n] = true;
        qc[n] = qv;
        tc[n] = t;
        wc[n] = __fadd_rn(__fmul_rn(t, fmaf(-s1, s1, 1.f)), 1e-6f);
    }
    const int o = (k * c.H + r) * c.WIN + col;
    if (!in[0] && !in[1]) {
        q[o] = 0.f; ok[o] = 0;
        if (tr) tr[o] = 0.f;
        return;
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
    q[o] = qq; ok[o] = 1;
    if (tr) tr[o] = tt;
}

// the coverage fill, in place after a fuse kernel (ok is 0 / 1 everywhere): one thread per window pixel. Reads q only of covered
// pixels (ok == 1), which no thread of this kernel writes; an uncovered neighbour reads as 0 or, once filled, 2: never as 1.
__global__ void __launch_bounds__(RT_X * RT_Y) sph_fill_kernel(int H, int WIN, int R, float* q, uint8_t* ok) {
    const int col = blockIdx.x * RT_X + threadIdx.x, r = blockIdx.y * RT_Y + threadIdx.y, k = blockIdx.z;
    if (col >= WIN || r >= H) return;
    const int o = (k * H + r) * WIN + col;
    if (ok[o] != 0) return;
    int best = 0x7fffffff, bo = -1;
    const int y0 = max(r - R, 0), y1 = min(r + R, H - 1), x0 = max(col - R, 0), x1 = min(col + R, WIN - 1);
    for (int yy = y0; yy <= y1; ++yy) {
        const int dy = yy - r, row = (k * H + yy) * WIN;
        for (int xx = x0; xx <= x1; ++xx) {
            const int dx = xx - col;
            if (ok[row + xx] == 1) {
                const int key = ((dy * dy + dx * dx) << 8) | ((dy + R) << 4) | (dx + R);   // squared distance, then dy, then dx
                if (key < best) { best = key; bo = row + xx; }
            }
        }
    }
    if (bo >= 0) { q[o] = q[bo]; ok[o] = 2; }
}

// --------------------------------------------------------------------------------------------------------------- host --
// cv::computeResizeAreaTab (cn = 1) for one axis, grouped per destination index; -1 if a row is not one run of <= SPH_MAXT taps
static int area_table(int ssize, int dsize, double scale, std::vector<SphRowTap>& rows) {
    rows.assign(dsize, SphRowTap());
    for (int dx = 0; dx < dsize; dx++) {
        const double fsx1 = dx * scale, fsx2 = fsx1 + scale, cellWidth = std::min(scale, ssize - fsx1);
        int sx1 = (int)ceil(fsx1), sx2 = (int)floor(fsx2);
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        std::vector<std::pair<int, float> > t;
        if (sx1 - fsx1 > 1e-3) t.push_back(std::make_pair(sx1 - 1, (float)((sx1 - fsx1) / cellWidth)));
        for (int sx = sx1; sx < sx2; sx++) t.push_back(std::make_pair(sx, (float)(1.0 / cellWidth)));
        if (fsx2 - sx2 > 1e-3) t.push_back(std::make_pair(sx2, (float)(std::min(std::min(fsx2 - sx2, 1.), cellWidth) / cellWidth)));
        if (t.empty() || (int)t.size() > SPH_MAXT) return -1;
        SphRowTap& R = rows[dx];
        memset(&R, 0, sizeof R);
        R.t0 = t[0].first; R.nt = (int)t.size();
        for (int i = 0; i < R.nt; ++i) {
            if (t[i].first != R.t0 + i) return -1;
            R.al[i] = t[i].second;
        }
    }
    return 0;
}

static void cs_table(std::vector<float2>& out, int n, double c0, double scale) {   // (cos, sin) of (c0 - i) * scale, in double
    out.resize(n);
    for (int i = 0; i < n; ++i) { const double a = (c0 - i) * scale; out[i] = make_float2((float)cos(a), (float)sin(a)); }
}


// ---------------------------------------------------------------------------------------------------------------- edge --
// R14 fa: apply step of the edge filter (design_r14/fa/code/fa_arch.py Edge.forward, kinds H / M) on the engine's half-resolution logits:
// lg [4, 4*NT, RH/2, RW/2] fp32 (channel = tap * 4 + (y & 1) * 2 + (x & 1)), din [4, RH, RW] fp32 -> dout: softmax over the NT taps,
// taps 0..8 = the 3 x 3 full-resolution neighbours (replicate border), NT = 11 adds the min and the max of the 5 x 5 neighbourhood.
__global__ void sph_edge_kernel(int RH, int RW, int NT, const float* __restrict__ lg, const float* __restrict__ din, float* __restrict__ dout) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, n = blockIdx.z;
    if (x >= RW || y >= RH) return;
    const int h2 = RH >> 1, w2 = RW >> 1, sub = ((y & 1) << 1) | (x & 1);
    const float* L = lg + ((size_t)n * 4 * NT + sub) * h2 * w2 + (size_t)(y >> 1) * w2 + (x >> 1);
    const float* D = din + (size_t)n * RH * RW;
    float l[11], m = -1e30f;
#pragma unroll
    for (int t = 0; t < 11; ++t) { l[t] = t < NT ? L[(size_t)t * 4 * h2 * w2] : -1e30f; m = fmaxf(m, l[t]); }
    float se = 0.f, acc = 0.f;
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int yy = min(max(y + t / 3 - 1, 0), RH - 1), xx = min(max(x + t % 3 - 1, 0), RW - 1);
        const float e = expf(l[t] - m); se += e; acc += e * D[yy * RW + xx];
    }
    if (NT == 11) {
        float lo = 1e30f, hi = -1e30f;
        for (int dy = -2; dy <= 2; ++dy) {
            const int yy = min(max(y + dy, 0), RH - 1);
#pragma unroll
            for (int dx = -2; dx <= 2; ++dx) { const float v = D[yy * RW + min(max(x + dx, 0), RW - 1)]; lo = fminf(lo, v); hi = fmaxf(hi, v); }
        }
        const float e9 = expf(l[9] - m), e10 = expf(l[10] - m); se += e9 + e10; acc += e9 * lo + e10 * hi;
    }
    dout[(size_t)n * RH * RW + (size_t)y * RW + x] = acc / se;
}

// ---------------------------------------------------------------------------------------------------------------- d2s --
// R19: apply step of the deployed d2s head (hs_rewrites2.UpHeadD2S4v 'tapsum') + the gated hard selection (design_r19/code/deploy_hard.py)
// on the engine's quarter-resolution outputs: lg [4, 64, h, w] fp32 (channel = (tap * 4 + r) * 4 + q; tap t = 2 ta + tb, fine offset
// r = 2 ra + rb, quadrant q = 2 qa + qb; sub-pixel row a = 2 qa + ra, column b = 2 qb + rb; tap cell (i + qa + ta - 1, j + qb + tb - 1),
// replicate border), x3 [4, 3, h, w] fp32 = [disp * 4, occ, conf] -> disp / occ / conf [4, RH, RW] fp32. Softmax over the 4 taps; where the
// live taps (weight > live) span a discontinuity (max >= ratio x max(min, 1e-3) and max - min > diff) the weights become a one-hot on the
// heaviest tap (exact ties share); gate = 0 skips the gate (plain soft mixing).
__global__ void sph_d2s_kernel(int RH, int RW, const float* __restrict__ lg, const float* __restrict__ x3, float ratio, float diff, float live,
                               int gate, float* __restrict__ disp, float* __restrict__ occ, float* __restrict__ conf, float doff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, n = blockIdx.z;
    if (x >= RW || y >= RH) return;
    const int h = RH >> 2, w = RW >> 2, i = y >> 2, j = x >> 2, a = y & 3, b = x & 3;
    const int qa = a >> 1, ra = a & 1, qb = b >> 1, rb = b & 1, q = 2 * qa + qb, r = 2 * ra + rb;
    const size_t hw = (size_t)h * w;
    const float* L = lg + (size_t)n * 64 * hw + (size_t)i * w + j;
    const float* X = x3 + (size_t)n * 3 * hw;
    float l[4], v0[4], v1[4], v2[4], m = -1e30f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        l[t] = L[(size_t)((t * 4 + r) * 4 + q) * hw]; m = fmaxf(m, l[t]);
        const int ci = min(max(i + qa + (t >> 1) - 1, 0), h - 1), cj = min(max(j + qb + (t & 1) - 1, 0), w - 1);
        const size_t o = (size_t)ci * w + cj;
        v0[t] = X[o]; v1[t] = X[hw + o]; v2[t] = X[2 * hw + o];
    }
    float e[4], se = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) { e[t] = expf(l[t] - m); se += e[t]; }
#pragma unroll
    for (int t = 0; t < 4; ++t) e[t] /= se;
    if (gate) {
        float dmax = -1e4f, dmin = 1e4f, emax = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) { if (e[t] > live) { dmax = fmaxf(dmax, v0[t]); dmin = fminf(dmin, v0[t]); } emax = fmaxf(emax, e[t]); }
        if (dmax - dmin > diff && dmax >= ratio * fmaxf(dmin, 1e-3f)) {
            float cnt = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) { e[t] = e[t] >= emax ? 1.f : 0.f; cnt += e[t]; }
#pragma unroll
            for (int t = 0; t < 4; ++t) e[t] /= cnt;
        }
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) { s0 += e[t] * v0[t]; s1 += e[t] * v1[t]; s2 += e[t] * v2[t]; }
    const size_t po = (size_t)n * RH * RW + (size_t)y * RW + x;
    disp[po] = (doff != 0.f && s0 > 0.f) ? s0 + doff : s0;    // R23 engine offset (doff 0: s0 exactly)
    occ[po] = s1; conf[po] = s2;
}

// R19 h9: the d2s apply step with ALL 9 taps (3 x 3 cells) per sub-pixel: logits [4, 144, h, w] in UpHeadD2S order (channel t * 16 + s,
// tap t = 3 * ti + tj = cell (i + ti - 1, j + tj - 1) with replicate clamping, sub-pixel s = 4 a + b); softmax over the 9 taps, the same hard
// gate (live taps spanning a discontinuity -> one-hot on the heaviest), mixing of [disp*4, occ, conf]
__global__ void sph_d2s9_kernel(int RH, int RW, const float* __restrict__ lg, const float* __restrict__ x3, float ratio, float diff, float live,
                                int gate, float* __restrict__ disp, float* __restrict__ occ, float* __restrict__ conf) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, n = blockIdx.z;
    if (x >= RW || y >= RH) return;
    const int h = RH >> 2, w = RW >> 2, i = y >> 2, j = x >> 2, sp = (y & 3) * 4 + (x & 3);
    const size_t hw = (size_t)h * w;
    const float* L = lg + (size_t)n * 144 * hw + (size_t)i * w + j;
    const float* X = x3 + (size_t)n * 3 * hw;
    float l[9], v0[9], v1[9], v2[9], m = -1e30f;
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        l[t] = L[(size_t)(t * 16 + sp) * hw]; m = fmaxf(m, l[t]);
        const int ci = min(max(i + t / 3 - 1, 0), h - 1), cj = min(max(j + t % 3 - 1, 0), w - 1);
        const size_t o = (size_t)ci * w + cj;
        v0[t] = X[o]; v1[t] = X[hw + o]; v2[t] = X[2 * hw + o];
    }
    float e[9], se = 0.f;
#pragma unroll
    for (int t = 0; t < 9; ++t) { e[t] = expf(l[t] - m); se += e[t]; }
#pragma unroll
    for (int t = 0; t < 9; ++t) e[t] /= se;
    if (gate) {
        float dmax = -1e4f, dmin = 1e4f, emax = 0.f;
#pragma unroll
        for (int t = 0; t < 9; ++t) { if (e[t] > live) { dmax = fmaxf(dmax, v0[t]); dmin = fminf(dmin, v0[t]); } emax = fmaxf(emax, e[t]); }
        if (dmax - dmin > diff && dmax >= ratio * fmaxf(dmin, 1e-3f)) {
            float cnt = 0.f;
#pragma unroll
            for (int t = 0; t < 9; ++t) { e[t] = e[t] >= emax ? 1.f : 0.f; cnt += e[t]; }
#pragma unroll
            for (int t = 0; t < 9; ++t) e[t] /= cnt;
        }
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int t = 0; t < 9; ++t) { s0 += e[t] * v0[t]; s1 += e[t] * v1[t]; s2 += e[t] * v2[t]; }
    const size_t po = (size_t)n * RH * RW + (size_t)y * RW + x;
    disp[po] = s0; occ[po] = s1; conf[po] = s2;
}

extern "C" {

const char* sph_last_error(void) { return g_err; }

size_t sph_workspace_bytes(int RH, int RW, int RHF, int H, int WIN) {
    return layout(std::max(RH, 0), std::max(RW, 0), std::max(RHF, 0), std::max(H, 0), std::max(WIN, 0)).total;
}

int sph_geo_bytes(void) { return (int)sizeof(SphPairGeo); }

int sph_geo_block_bytes(void) { return (int)sizeof(SphGeo); }

// grid / piece constants (sph_rect, sweep_student) and a caller-owned device workspace of sph_workspace_bytes(...) bytes.
// Builds the area and angle tables on the host and uploads them (synchronous: call once at setup, outside any graph capture).
// Returns a host handle, NULL on error (sph_last_error()).
void* sph_create(void* ws, size_t ws_bytes, int PH, int PW, int H, int WIN, int RH, int RW, int RHF,
                 double pxr, double rpxr, double rpxr_a, double rpxr_f, double K) {
    if (PH < 2 || PW < 2 || H < 1 || WIN < 1 || RH < 1 || RW < 2 || RW > SPH_MAXW || RHF < RH) {
        fail("bad sizes (need RW <= 1024 and RHF >= RH)"); return NULL;
    }
    const SphLayout L = layout(RH, RW, RHF, H, WIN);
    if (!ws || ws_bytes < L.total) { fail("workspace missing or smaller than sph_workspace_bytes()"); return NULL; }
    const double blur = 0.5 * sqrt(std::max((pxr / rpxr) * (pxr / rpxr) - 1.0, 0.0));   // sph_rect.BLUR
    if (blur > 0.1) { fail("BLUR > 0.1: the grid is coarser than the pieces (pre-blur not implemented)"); return NULL; }
    SphCfg c;
    memset(&c, 0, sizeof c);
    c.PH = PH; c.PW = PW; c.H = H; c.WIN = WIN; c.RH = RH; c.RW = RW; c.RHF = RHF;
    c.pxr = (float)pxr; c.rpxr = (float)rpxr; c.rpxr_a = (float)rpxr_a; c.irpxr = (float)(1.0 / rpxr); c.K = (float)K;
    std::vector<SphRowTap> rows(RH);
    if (RHF == RH) {
        c.area_mode = 0;
        for (int y = 0; y < RH; ++y) { memset(&rows[y], 0, sizeof(SphRowTap)); rows[y].lo = rows[y].t0 = y; rows[y].hi = y + 1; rows[y].nt = 1; rows[y].al[0] = 1.f; }
    } else {
        const double inv = (double)RH / (double)RHF, scale = 1.0 / inv;   // cv::resize: inv_scale_y = dst / src, scale_y = 1 / inv
        const int iscale = (int)lrint(scale);
        if (fabs(scale - iscale) < DBL_EPSILON) {                        // cv2's is_area_fast (scale_x = 1)
            if (iscale > SPH_MAXT) { fail("RHF / RH > 8"); return NULL; }
            c.area_mode = 2; c.fast_scale = 1.f / (float)iscale;
            for (int y = 0; y < RH; ++y) { memset(&rows[y], 0, sizeof(SphRowTap)); rows[y].t0 = y * iscale; rows[y].nt = iscale; }
        } else {
            c.area_mode = 1;
            if (area_table(RHF, RH, scale, rows)) { fail("area table: more than 8 taps per row or non-consecutive taps"); return NULL; }
        }
        for (int y = 0; y < RH; ++y) {                                   // sph_rect._ROW_LO / _ROW_HI
            rows[y].lo = (int)(((long long)y * RHF) / RH);
            rows[y].hi = (int)(((long long)(y + 1) * RHF + RH - 1) / RH);
        }
    }
    const int rows_per_block = RT_Y * 2;
    for (int yb = 0; yb < RH; yb += rows_per_block) {                    // fine rows of one rectify block fit the shared table
        const int ye = std::min(yb + rows_per_block, RH) - 1;
        const int f0 = std::min(rows[yb].lo, rows[yb].t0), f1 = std::max(rows[ye].hi, rows[ye].t0 + rows[ye].nt);
        if (f1 - f0 > RT_FINE || f0 < 0 || f1 > RHF) { fail("fine rows of a rectify block exceed the shared table"); return NULL; }
    }
    std::vector<float2> col, frow, wrow, wcol;
    cs_table(col, RW, 0.5 * (RW - 1), -1.0 / rpxr);        // phi = (x - (RW-1)/2) / RPXR
    cs_table(frow, RHF, 0.5 * (RHF - 1), 1.0 / rpxr_f);    // alpha = ((RHF-1)/2 - r) / RPXR_F
    cs_table(wrow, H, 0.5 * (H - 1), 1.0 / pxr);           // elevation = ((H-1)/2 - r) / PXR
    cs_table(wcol, WIN, 0.5 * (WIN - 1), 1.0 / pxr);       // azimuth - A = ((WIN-1)/2 - c) / PXR
    char* w = (char*)ws;
    // Device-wide syncs around the uploads: the workspace may have just been allocated / zeroed on a non-blocking stream (e.g.
    // torch inside `with torch.cuda.stream(s)`), which the legacy-stream cudaMemset / cudaMemcpy below do not wait for, and a
    // pageable cudaMemcpy may return before its DMA lands, while the first kernels may run on a non-blocking stream.
    if (cudaDeviceSynchronize() != cudaSuccess) { cuda_status("sph_create sync"); return NULL; }
    if (cudaMemset(ws, 0, L.taps) != cudaSuccess ||
        cudaMemcpy(w + L.taps, rows.data(), RH * sizeof(SphRowTap), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w + L.col, col.data(), RW * sizeof(float2), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w + L.frow, frow.data(), RHF * sizeof(float2), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w + L.wrow, wrow.data(), H * sizeof(float2), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w + L.wcol, wcol.data(), WIN * sizeof(float2), cudaMemcpyHostToDevice) != cudaSuccess) {
        cuda_status("sph_create upload"); return NULL;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { cuda_status("sph_create sync"); return NULL; }
    SphHandle* h = new SphHandle;
    h->cfg = c; h->L = L; h->ws = w; h->tex_ptr = NULL; h->disp_offset = 0.f;
    return h;
}

static void tex_free(SphHandle* h) {
    if (h && h->tex_ptr) { for (int k = 0; k < 4; ++k) cudaDestroyTextureObject(h->tex.t[k]); h->tex_ptr = NULL; }
}

void sph_destroy(void* h) { tex_free((SphHandle*)h); delete (SphHandle*)h; }

int sph_area_mode(void* h) { return h ? ((SphHandle*)h)->cfg.area_mode : -1; }

// Round 37 (src/direct_stages.cu): the grid, the q constants and the device tables of a handle
int sph_view(void* hv, struct ds_sph_view* o) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !o) return fail("sph_view: null argument");
    const SphCfg& c = h->cfg;
    o->H = c.H; o->WIN = c.WIN; o->RH = c.RH; o->RW = c.RW; o->rpxr = c.rpxr; o->rpxr_a = c.rpxr_a; o->irpxr = c.irpxr; o->K = c.K;
    o->geo = h->ws + h->L.geo; o->col = h->ws + h->L.col; o->wrow = h->ws + h->L.wrow; o->wcol = h->ws + h->L.wcol;
    return 0;
}

// R19 FINAL body-fixed view (code/bfgeo.py): piece / window rows centred on elevation el_c, pair frames turned about their baselines by
// alpha_c (both rad; 0, 0 = the levelled geometry as before). Re-uploads the window-row table (synchronous: call at setup, outside graphs).
int sph_set_body(void* hv, float el_c, float alpha_c) {
    SphHandle* h = (SphHandle*)hv;
    if (!h) return fail("sph_set_body: null handle");
    h->cfg.el_c = el_c; h->cfg.alpha_c = alpha_c;
    const SphCfg& c = h->cfg; std::vector<float2> wrow(c.H);
    for (int i = 0; i < c.H; ++i) { const double a = (double)el_c + (0.5 * (c.H - 1) - i) / (double)c.pxr; wrow[i] = make_float2((float)cos(a), (float)sin(a)); }
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(h->ws + h->L.wrow, wrow.data(), c.H * sizeof(float2), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) return cuda_status("sph_set_body upload");
    return 0;
}

// pair frames from the rig [4,4] fp32 (centre xyz, window azimuth; levelled frame) -> workspace
int sph_geometry(void* hv, const void* rig, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !rig) return fail("sph_geometry: null handle or rig");
    sph_geo_kernel<<<1, 32, 0, (cudaStream_t)stream>>>((const float*)rig, (SphGeo*)(h->ws + h->L.geo), h->cfg.alpha_c);
    return cuda_status("sph_geo_kernel");
}

// rig [4,4] fp32 (NULL: keep the last geometry), pieces [4,PH,PW,3] uint8, masks [4,PH,PW] uint8 0/1 ->
// left, right [4,3,RH,RW] uint8 (NCHW), vl, vr [4,RH,RW] uint8 (validity of the left / right camera, unmirrored)
int sph_rectify(void* hv, const void* rig, const void* pieces, const void* masks, void* left, void* right, void* vl, void* vr, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !pieces || !masks || !left || !right || !vl || !vr) return fail("sph_rectify: null argument");
    if (rig) { int e = sph_geometry(hv, rig, stream); if (e) return e; }
    const SphCfg& c = h->cfg;
    const int ny = 2;
    dim3 blk(RT_X, RT_Y), grd((c.RW + RT_X - 1) / RT_X, (c.RH + RT_Y * ny - 1) / (RT_Y * ny), 4);
    const SphPairGeo* geo = ((const SphGeo*)(h->ws + h->L.geo))->pg;
    const SphRowTap* taps = (const SphRowTap*)(h->ws + h->L.taps);
    const float2 *col = (const float2*)(h->ws + h->L.col), *frow = (const float2*)(h->ws + h->L.frow);
    cudaStream_t st = (cudaStream_t)stream;
    const uint8_t *P = (const uint8_t*)pieces, *Mk = (const uint8_t*)masks;
    uint8_t *Lf = (uint8_t*)left, *R = (uint8_t*)right, *VL = (uint8_t*)vl, *VR = (uint8_t*)vr;
    if (c.area_mode == 0) sph_rectify_kernel<0, 2><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, P, Mk, Lf, R, VL, VR);
    else if (c.area_mode == 1) sph_rectify_kernel<1, 2><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, P, Mk, Lf, R, VL, VR);
    else sph_rectify_kernel<2, 2><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, P, Mk, Lf, R, VL, VR);
    return cuda_status("sph_rectify_kernel");
}

// disp [4,RH,RW] fp32 (left-reference runs), vl [4,RH,RW] uint8 -> dr [4,RH,RW] fp32 (right-reference, unmirrored), wr uint8
// R19 hr2: sph_rectify from RGBA pieces [4,PH,PW,4] uint8 (alpha = 255 x lens mask) sampled by the texture unit. The texture objects
// are created on the first call for a pieces pointer (call once before any CUDA graph capture) and reused while the pointer stays.
static int rectify_tex_impl(void* hv, const void* rig, const void* pieces4, void* left, void* right, void* vl, void* vr, void* stream, int s2d);

int sph_rectify_tex(void* hv, const void* rig, const void* pieces4, void* left, void* right, void* vl, void* vr, void* stream) {
    return rectify_tex_impl(hv, rig, pieces4, left, right, vl, vr, stream, 0);
}

// R19 hr2 S2D: the same rectification, both images into ONE fp16 [8, RH/4, RW/4, 48] buffer (HWC8 input of an S2D engine)
int sph_rectify_tex_s2d(void* hv, const void* rig, const void* pieces4, void* lr, void* vl, void* vr, void* stream) {
    return rectify_tex_impl(hv, rig, pieces4, lr, lr, vl, vr, stream, 1);
}

static int rectify_tex_impl(void* hv, const void* rig, const void* pieces4, void* left, void* right, void* vl, void* vr, void* stream, int s2d) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !pieces4 || !left || !right || !vl || !vr) return fail("sph_rectify_tex: null argument");
    if (rig) { int e = sph_geometry(hv, rig, stream); if (e) return e; }
    const SphCfg& c = h->cfg;
    if (h->tex_ptr != pieces4) {
        tex_free(h);
        const size_t pitch = (size_t)c.PW * 4, plane = pitch * c.PH;
        for (int k = 0; k < 4; ++k) {
            cudaResourceDesc rd; memset(&rd, 0, sizeof rd);
            rd.resType = cudaResourceTypePitch2D; rd.res.pitch2D.devPtr = (void*)((const char*)pieces4 + k * plane);
            rd.res.pitch2D.desc = cudaCreateChannelDesc<uchar4>(); rd.res.pitch2D.width = c.PW; rd.res.pitch2D.height = c.PH;
            rd.res.pitch2D.pitchInBytes = pitch;
            cudaTextureDesc td; memset(&td, 0, sizeof td);
            td.addressMode[0] = td.addressMode[1] = cudaAddressModeBorder; td.filterMode = cudaFilterModeLinear;
            td.readMode = cudaReadModeNormalizedFloat; td.normalizedCoords = 0;
            if (cudaCreateTextureObject(&h->tex.t[k], &rd, &td, NULL) != cudaSuccess) {
                for (int j = 0; j < k; ++j) cudaDestroyTextureObject(h->tex.t[j]);
                return cuda_status("sph_rectify_tex: cudaCreateTextureObject (pitch / alignment?)");
            }
        }
        h->tex_ptr = pieces4;
    }
    const int ny = 2;
    dim3 blk(RT_X, RT_Y), grd((c.RW + RT_X - 1) / RT_X, (c.RH + RT_Y * ny - 1) / (RT_Y * ny), 4);
    const SphPairGeo* geo = ((const SphGeo*)(h->ws + h->L.geo))->pg;
    const SphRowTap* taps = (const SphRowTap*)(h->ws + h->L.taps);
    const float2 *col = (const float2*)(h->ws + h->L.col), *frow = (const float2*)(h->ws + h->L.frow);
    cudaStream_t st = (cudaStream_t)stream;
    uint8_t *Lf = (uint8_t*)left, *R = (uint8_t*)right, *VL = (uint8_t*)vl, *VR = (uint8_t*)vr;
    if (s2d && ((c.RH & 3) || (c.RW & 3))) return fail("sph_rectify_tex: S2D output needs RH, RW multiples of 4");
    if (!s2d) {
        if (c.area_mode == 0) sph_rectify_tex_kernel<0, 2, 0><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
        else if (c.area_mode == 1) sph_rectify_tex_kernel<1, 2, 0><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
        else sph_rectify_tex_kernel<2, 2, 0><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
    } else if ((c.RW % RT_X) == 0 && (c.RH % (RT_Y * ny)) == 0) {                     // staged, coalesced stores
        if (c.area_mode == 0) sph_rectify_tex_kernel<0, 2, 2><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
        else if (c.area_mode == 1) sph_rectify_tex_kernel<1, 2, 2><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
        else sph_rectify_tex_kernel<2, 2, 2><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
    } else {
        if (c.area_mode == 0) sph_rectify_tex_kernel<0, 2, 1><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
        else if (c.area_mode == 1) sph_rectify_tex_kernel<1, 2, 1><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
        else sph_rectify_tex_kernel<2, 2, 1><<<grd, blk, 0, st>>>(c, geo, taps, col, frow, h->tex, Lf, R, VL, VR);
    }
    return cuda_status("sph_rectify_tex_kernel");
}

// R19 hr2: in [n, 2H, 2W] uint8 0/1 -> out [n, H, W]: 1 where all four fine pixels are 1
int sph_minpool2(const void* in, void* out, int n, int H, int W, void* stream) {
    if (!in || !out || n < 1 || H < 1 || W < 1) return fail("sph_minpool2: bad argument");
    dim3 blk(32, 8), grd((W + 31) / 32, (H + 7) / 8, n);
    sph_minpool2_kernel<<<grd, blk, 0, (cudaStream_t)stream>>>(n, H, W, (const uint8_t*)in, (uint8_t*)out);
    return cuda_status("sph_minpool2_kernel");
}

int sph_warp(void* hv, const void* disp, const void* vl, void* dr, void* wr, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !disp || !vl || !dr || !wr) return fail("sph_warp: null argument");
    const SphCfg& c = h->cfg;
    const int threads = (c.RW + 31) / 32 * 32;
    sph_warp_kernel<<<4 * c.RH, threads, 0, (cudaStream_t)stream>>>(c.RW, (float*)disp, (const uint8_t*)vl, (float*)dr, (uint8_t*)wr);
    return cuda_status("sph_warp_kernel");
}

// disp, dr [4,RH,RW] fp32, vl, vr [4,RH,RW] uint8 -> q [4,H,WIN] fp32, ok [4,H,WIN] uint8; trust tr [4,H,WIN] fp32 when tr is
// not NULL (then wr [4,RH,RW] uint8, occ, conf [4,RH,RW] fp32 are needed). Uses the geometry of the last sph_rectify / sph_geometry.
int sph_fuse(void* hv, const void* disp, const void* dr, const void* vl, const void* vr, const void* wr, const void* occ, const void* conf,
             void* q, void* ok, void* tr, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !disp || !dr || !vl || !vr || !q || !ok) return fail("sph_fuse: null argument");
    if (tr && (!wr || !occ || !conf)) return fail("sph_fuse: trust needs wr, occ and conf");
    const SphCfg& c = h->cfg;
    dim3 blk(RT_X, RT_Y), grd((c.WIN + RT_X - 1) / RT_X, (c.H + RT_Y - 1) / RT_Y, 4);
    sph_fuse_kernel<<<grd, blk, 0, (cudaStream_t)stream>>>(c, (const SphGeo*)(h->ws + h->L.geo), (const float2*)(h->ws + h->L.col),
                                                           (const float2*)(h->ws + h->L.wrow), (const float2*)(h->ws + h->L.wcol),
                                                           (const float*)disp, (const float*)dr, (const uint8_t*)vl, (const uint8_t*)vr,
                                                           (const uint8_t*)wr, (const float*)occ, (const float*)conf, (float*)q, (uint8_t*)ok, (float*)tr);
    return cuda_status("sph_fuse_kernel");
}

// Round 3: sph_fuse with the merge rule and the coverage fill selectable. blend != 0: sph_rect._to_windows_blend's rule (needs wr,
// occ, conf: the weights are the trust; tr may still be NULL); blend == 0: the deployed smaller-|phi| rule (sph_fuse's kernel).
// fill_r in 1..7: uncovered window pixels take the nearest covered pixel within fill_r pixels (ok = 2, trust 0); 0: no fill.
int sph_fuse2(void* hv, const void* disp, const void* dr, const void* vl, const void* vr, const void* wr, const void* occ, const void* conf,
              void* q, void* ok, void* tr, int blend, int fill_r, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !disp || !dr || !vl || !vr || !q || !ok) return fail("sph_fuse2: null argument");
    if ((blend || tr) && (!wr || !occ || !conf)) return fail("sph_fuse2: the blend rule and the trust output need wr, occ and conf");
    if (fill_r < 0 || fill_r > 7) return fail("sph_fuse2: fill_r must be 0..7");
    const SphCfg& c = h->cfg;
    dim3 blk(RT_X, RT_Y), grd((c.WIN + RT_X - 1) / RT_X, (c.H + RT_Y - 1) / RT_Y, 4);
    cudaStream_t st = (cudaStream_t)stream;
    if (blend)
        sph_fuse_blend_kernel<<<grd, blk, 0, st>>>(c, (const SphGeo*)(h->ws + h->L.geo), (const float2*)(h->ws + h->L.col),
                                                    (const float2*)(h->ws + h->L.wrow), (const float2*)(h->ws + h->L.wcol),
                                                    (const float*)disp, (const float*)dr, (const uint8_t*)vl, (const uint8_t*)vr,
                                                    (const uint8_t*)wr, (const float*)occ, (const float*)conf, (float*)q, (uint8_t*)ok, (float*)tr);
    else
        sph_fuse_kernel<<<grd, blk, 0, st>>>(c, (const SphGeo*)(h->ws + h->L.geo), (const float2*)(h->ws + h->L.col),
                                              (const float2*)(h->ws + h->L.wrow), (const float2*)(h->ws + h->L.wcol),
                                              (const float*)disp, (const float*)dr, (const uint8_t*)vl, (const uint8_t*)vr,
                                              (const uint8_t*)wr, (const float*)occ, (const float*)conf, (float*)q, (uint8_t*)ok, (float*)tr);
    int e = cuda_status(blend ? "sph_fuse_blend_kernel" : "sph_fuse_kernel");
    if (e || fill_r == 0) return e;
    sph_fill_kernel<<<grd, blk, 0, st>>>(c.H, c.WIN, fill_r, (float*)q, (uint8_t*)ok);
    return cuda_status("sph_fill_kernel");
}


// Round 34 (refinement 4): the blend rule with the same-surface bilinear run value (sph_fuse_seg_kernel; ratio 1.1 for refinement 4)
// and the coverage fill as sph_fuse2.
int sph_fuse_seg(void* hv, const void* disp, const void* dr, const void* vl, const void* vr, const void* wr, const void* occ, const void* conf,
                 void* q, void* ok, void* tr, float ratio, int fill_r, void* rho_ws, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !disp || !dr || !vl || !vr || !wr || !occ || !conf || !q || !ok || !rho_ws) return fail("sph_fuse_seg: null argument");
    if (!(ratio >= 1.f && ratio < 2.f)) return fail("sph_fuse_seg: ratio must be in [1, 2)");
    if (fill_r < 0 || fill_r > 7) return fail("sph_fuse_seg: fill_r must be 0..7");
    const SphCfg& c = h->cfg;
    cudaStream_t st = (cudaStream_t)stream;
    float* rho = (float*)rho_ws;
    uint8_t* up = (uint8_t*)(rho + (size_t)8 * c.RH * c.RW);
    sph_rhopeak_kernel<<<dim3((c.RW + 31) / 32, (c.RH + 7) / 8, 8), 256, 0, st>>>(c, (const SphGeo*)(h->ws + h->L.geo), (const float2*)(h->ws + h->L.col),
                                                                               (const float*)disp, (const float*)dr, (const uint8_t*)vl,
                                                                               (const uint8_t*)vr, rho, up);
    dim3 blk(RT_X, RT_Y), grd((c.WIN + RT_X - 1) / RT_X, (c.H + RT_Y - 1) / RT_Y, 4);
    sph_fuse_seg_kernel<<<grd, blk, 0, st>>>(c, (const SphGeo*)(h->ws + h->L.geo), (const float2*)(h->ws + h->L.wrow), (const float2*)(h->ws + h->L.wcol),
                                              rho, up, (const float*)dr, (const uint8_t*)vl, (const uint8_t*)vr, (const uint8_t*)wr,
                                              (const float*)occ, (const float*)conf, (double)ratio, (float*)q, (uint8_t*)ok, (float*)tr);
    int e = cuda_status("sph_fuse_seg_kernel");
    if (e || fill_r == 0) return e;
    sph_fill_kernel<<<grd, blk, 0, st>>>(c.H, c.WIN, fill_r, (float*)q, (uint8_t*)ok);
    return cuda_status("sph_fill_kernel");
}
// bytes of sph_fuse_seg's workspace (inverse range maps + flags of the 8 runs)
size_t sph_fuse_seg_bytes(void* hv) {
    SphHandle* h = (SphHandle*)hv;
    return h ? (size_t)8 * h->cfg.RH * h->cfg.RW * 5 : 0;
}

// R14 fa: lg [4, 4*NT, RH/2, RW/2] fp32, din / dout [4, RH, RW] fp32 (separate buffers)
int sph_edge(void* hv, int NT, const void* lg, const void* din, void* dout, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !lg || !din || !dout || (NT != 9 && NT != 11)) return fail("sph_edge: bad argument");
    const SphCfg& c = h->cfg;
    dim3 blk(32, 8), grd((c.RW + 31) / 32, (c.RH + 7) / 8, 4);
    sph_edge_kernel<<<grd, blk, 0, (cudaStream_t)stream>>>(c.RH, c.RW, NT, (const float*)lg, (const float*)din, (float*)dout);
    return cuda_status("sph_edge_kernel");
}
// R19: lg [4, 64, RH/4, RW/4], x3 [4, 3, RH/4, RW/4] fp32 -> disp / occ / conf [4, RH, RW] fp32 (separate buffers)
int sph_d2s9(void* hv, const void* lg, const void* x3, float ratio, float diff, float live, int gate, void* disp, void* occ, void* conf, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !lg || !x3 || !disp || !occ || !conf) return fail("sph_d2s9: null argument");
    const SphCfg& c = h->cfg;
    dim3 blk(32, 8), grd((c.RW + 31) / 32, (c.RH + 7) / 8, 4);
    sph_d2s9_kernel<<<grd, blk, 0, (cudaStream_t)stream>>>(c.RH, c.RW, (const float*)lg, (const float*)x3, ratio, diff, live, gate,
                                                            (float*)disp, (float*)occ, (float*)conf);
    return cuda_status("sph_d2s9_kernel");
}

int sph_d2s(void* hv, const void* lg, const void* x3, float ratio, float diff, float live, int gate, void* disp, void* occ, void* conf, void* stream) {
    SphHandle* h = (SphHandle*)hv;
    if (!h || !lg || !x3 || !disp || !occ || !conf) return fail("sph_d2s: null argument");
    const SphCfg& c = h->cfg;
    if ((c.RH & 3) || (c.RW & 3)) return fail("sph_d2s: RH and RW must be multiples of 4");
    dim3 blk(32, 8), grd((c.RW + 31) / 32, (c.RH + 7) / 8, 4);
    sph_d2s_kernel<<<grd, blk, 0, (cudaStream_t)stream>>>(c.RH, c.RW, (const float*)lg, (const float*)x3, ratio, diff, live, gate,
                                                          (float*)disp, (float*)occ, (float*)conf, h->disp_offset);
    return cuda_status("sph_d2s_kernel");
}

int sph_set_disp_offset(void* hv, float offset) {
    SphHandle* h = (SphHandle*)hv;
    if (!h) return fail("sph_set_disp_offset: null handle");
    h->disp_offset = offset;
    return 0;
}
}  // extern "C"
