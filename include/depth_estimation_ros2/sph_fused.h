// C interface of the fused CUDA kernels in src/sph_fused.cu (rectification, depth-to-space head, warp, merge).
// All functions return 0 on success; sph_last_error() describes the last failure. Every buffer is device memory.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* sph_last_error(void);
size_t sph_workspace_bytes(int RH, int RW, int RHF, int H, int WIN);

// Grid / piece constants and a caller-owned device workspace of sph_workspace_bytes(...) bytes. Synchronous: call at setup.
void* sph_create(void* ws, size_t ws_bytes, int PH, int PW, int H, int WIN, int RH, int RW, int RHF,
                 double pxr, double rpxr, double rpxr_a, double rpxr_f, double K);
void sph_destroy(void* h);
int sph_area_mode(void* h);

// Body-fixed view: piece / window rows centred on elevation el_c, pair frames turned about their baselines by alpha_c (rad).
int sph_set_body(void* h, float el_c, float alpha_c);

// Pair frames from the rig [4,4] fp32 (camera centre xyz, window azimuth) into the workspace.
int sph_geometry(void* h, const void* rig, void* stream);

// RGBA pieces [4,PH,PW,4] uint8 (alpha = 255 x lens mask) -> ONE fp16 buffer [8, RH/4, RW/4, 48] (NHWC; left runs 0-3, right 4-7;
// values (v / 255 - 0.5) * 2, SpaceToDepth(4)) and the validity of both cameras on the grid, vl / vr [4,RH,RW] uint8.
int sph_rectify_tex_s2d(void* h, const void* rig, const void* pieces4, void* lr, void* vl, void* vr, void* stream);

// in [n,2H,2W] uint8 0/1 -> out [n,H,W]: 1 where all four fine pixels are 1.
int sph_minpool2(const void* in, void* out, int n, int H, int W, void* stream);

// Head apply step + gated hard selection: lg [4,64,RH/4,RW/4], x3 [4,3,RH/4,RW/4] fp32 -> disp / occ / conf [4,RH,RW] fp32.
int sph_d2s(void* h, const void* lg, const void* x3, float ratio, float diff, float live, int gate,
            void* disp, void* occ, void* conf, void* stream);
// R23: constant added by sph_d2s to every disparity > 0 (corrects an engine's systematic offset against its PyTorch reference; the
// shipped Orin engine reads 0.0165 grid px low). 0 (default) = sph_d2s's output exactly as without it. Call at setup.
int sph_set_disp_offset(void* h, float offset);

// Second direction of every pair: left-reference disparity rows forward-warped -> dr [4,RH,RW] fp32, wr [4,RH,RW] uint8.
int sph_warp(void* h, const void* disp, const void* vl, void* dr, void* wr, void* stream);

// Merge of the 8 runs into every camera's window: q [4,H,WIN] fp32 (= K / range), ok [4,H,WIN] uint8 (0 uncovered, 1 covered,
// 2 filled), tr [4,H,WIN] fp32 (trust). blend != 0: weighted merge of the two runs; fill_r: coverage fill radius (0 = off).
int sph_fuse2(void* h, const void* disp, const void* dr, const void* vl, const void* vr, const void* wr, const void* occ,
              const void* conf, void* q, void* ok, void* tr, int blend, int fill_r, void* stream);
// Round 34 (refinement 4): sph_fuse2's blend rule (blend 1) with the same-surface bilinear run value of round 32's "seg+peak" lookup
// (src/sph_fused.cu sph_fuse_seg_kernel; ratio 1.1); needs wr, occ and conf.
// rho_ws: a device workspace of sph_fuse_seg_bytes(h) bytes (the runs' inverse range maps and flags).
int sph_fuse_seg(void* h, const void* disp, const void* dr, const void* vl, const void* vr, const void* wr, const void* occ, const void* conf,
                 void* q, void* ok, void* tr, float ratio, int fill_r, void* rho_ws, void* stream);
size_t sph_fuse_seg_bytes(void* h);

#ifdef __cplusplus
}
#endif
