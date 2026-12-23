// The GPU stages around the engine in their one-step ("direct") form, for the network at twice the column rate.
//   ds_sample   the four camera images (BGRA, one texture each) -> the engine's input and the refinement stage's grey pair, in ONE kernel:
//               every rectified pixel is the mean of four bilinear samples of the RAW fisheye image around its position (= the pre-blur +
//               the two resamplings of the piece chain, 0.7 grey levels rms apart), positions from control points at the corners of the
//               4-row x 2-native-column cells (static for a rig)
//   ds_head     the d2s head step (sph_d2s) of the fine-column sub-pixels and the choice of the nearest trusted one per pixel
//               (hx_pool), one thread per quarter-resolution cell, straight to the 224 x 256 grid; logits as fp32 NCHW or fp16 HWC8
//   ds_merge    sph_fuse2's blend rule with the window -> run pixel lookup precomputed (static for a rig), fill included, output wherever
//               q / tr point (mapped host memory: no download)
// All functions return 0 on success; ds_last_error() describes the last failure. Buffers are device memory (or mapped host memory).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* ds_last_error(void);

// A texture object (bilinear, normalised read) on a pitch-linear BGRA image; 0 on failure. ds_free_texture destroys it.
unsigned long long ds_make_texture(const void* bgra, int W, int H, int pitch_bytes);
void ds_free_texture(unsigned long long tex);

// ctl: float2 [8][NCY + 1][NCX + 1] fisheye pixel of the cell corners (views 0-3 = the pairs' left images, 4-7 right); mask: the valid
// sub-pixels of every cell, uint32 [8][NCY][NCX]: bits 0-7 = the 4 x 2 native pixels (bit i * 2 + j), bits 8-23 = the 4 x 4 fine-column
// pixels (bit 8 + i * 4 + j). cam: the camera of each view. form 24: out_lr = fp16 [8, NCY, NCX, 24] (SpaceToDepth(4 rows, 2 native columns),
// channel c * 8 + i * 2 + j); form 48: fp16 [8, NCY, NCX, 48] (SpaceToDepth(4) of the pair at twice the column rate, the shipped engine's
// input); form 32: s8 [8, NCY, NCX, 32], the values of form 24 as v - 128 and 8 zero bytes (the stem kernel's records, stem_kernel.h);
// form 0: no colour output. pairs (at least 4): the first right image is number `pairs` of out_lr, so 4 = without a gap. out_grey: fp16 [8, 2 NCY, NCX, 4] = SpaceToDepth(2) of the grey native pair (null: not written).
int ds_sample(const void* ctl, const void* mask, const unsigned long long tex[4], const int cam[8], int NCY, int NCX, int form, int pairs,
              void* out_lr, void* out_grey, void* stream);
// the places of ds_sample's four bilinear samples around a pixel's position (x, y, fisheye pixels), for a check of its result on the host
void ds_taps(float xy[8]);

// lg [n, 64, h, w] fp32 (fmt 0) or [n, h, w, 64] fp16 (fmt 1), x3 [n, 3, h, w] fp32 -> disp, occ, conf fp32 [n, 4 h, 2 w]
// bad: int32 [n * ds_head_blocks(h, w)] or null, set to 1 for every block of 8 x 32 cells in which the network's numbers are not finite (cleared by the
// caller; the outputs are "no value, no trust" there)
int ds_head_blocks(int h, int w);
int ds_head(const void* lg, int fmt, const void* x3, int n, int h, int w, float ratio, float diff, float live, int gate, float trust_min,
            void* disp, void* occ, void* conf, void* bad, void* stream);

// Merge tables of a rig, from the geometry block / angle tables of a sph_fused handle on the same grid (sph_geometry must have run) and the
// static validity maps: tab = uint16 [4, H, WIN, 2] (run pixel y * RW + x of the camera's two runs, 0xFFFF = not covered), state = uint8
// [4, H, WIN] (0 no value, 1 measured, 2 + 1 + (dy + 3) * 7 + (dx + 3) = filled from the covered pixel at (dy, dx)). Synchronous setup.
int ds_merge_tables(void* sph_handle, const void* vl, const void* vr, int fill_r, void* tab, void* state);
int ds_merge(void* sph_handle, const void* tab, const void* state, const void* disp, const void* dr, const void* wr, const void* occ,
             const void* conf, void* q, void* tr, void* stream);

// (src/sph_fused.cu) what ds_merge needs of a handle: grid and window sizes, the q constants, the device tables
struct ds_sph_view { int H, WIN, RH, RW; float rpxr, rpxr_a, irpxr, K; const void *geo, *col, *wrow, *wcol; };
int sph_view(void* h, struct ds_sph_view* out);

#ifdef __cplusplus
}
#endif
