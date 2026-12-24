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
// The same for a network with two values per cell: lg fp16 [n, h, w, channels]: the shares of the cells' answers (64), of their other hypotheses (64), then the other hypothesis'
// confidence, visibility and correction (13 more are unused); with 160 channels (instead of 144) the trust of each of the cell's 4 x 4 pixels, added to the logit of the confidence; two fp32 [n, 4, h, w], in cells: disparity in front of the verification stage, the matching's second hypothesis and
// its weight, the answer. gate: give out the surface with the largest share (values within 10 % + 1/2 px of each other are one surface), 0 = the mean of all
// with 176 channels: moves = the result of da_run (pair_align.h), fp32 [n, 2, h, w, 4]: applied to the values, confidences and shares of the cells first; else null
// safe > 0: a pixel is SURE if its trust reaches trust_min and its way is free: its SAFE VALUE, up to which the ray is free with probability 1 - safe (0.05, 0.1 or 0.25: the levels that a network has learned; else
// only from the shares of its surfaces), is not nearer than 4/5 of its distance. The trust of every other pixel is replaced by 0.345 x (c + disparity / disparity of its safe value), c = 1 if the trust reaches at
// least `fair`, else 0 (sure_or_safe.hpp reads it)
int ds_head2(const void* lg, int channels, const void* x3, const void* two, const void* moves, int n, int h, int w, int gate, float trust_min, float safe, float fair, void* disp, void* occ, void* conf, void* bad,
             void* stream);

// The answer of a network with more rows than the pipeline's grid, brought back to that grid: disp, occ, conf fp32 [n, h_in, w]
// (ds_head's output) -> [n, h_out, w]; of the rows whose centre lies in an output row the nearest trusted value, else the most trusted one (the
// choice that ds_head makes between its two columns). h_out <= h_in <= 2 h_out.
// coded: the trust of the uncertain ones carries their safe values (ds_head2 with safe > 0); the nearest of them stays
int ds_rows(const void* d_in, const void* o_in, const void* c_in, int n, int h_in, int h_out, int w, float trust_min, int coded, void* disp, void* occ, void* conf,
            void* stream);

// Merge tables of a rig, from the geometry block / angle tables of a sph_fused handle on the same grid (sph_geometry must have run) and the
// static validity maps: tab = uint16 [4, H, WIN, 2] (run pixel y * RW + x of the camera's two runs, 0xFFFF = not covered), state = uint8
// [4, H, WIN] (0 no value, 1 measured, 2 + 1 + (dy + 3) * 7 + (dx + 3) = filled from the covered pixel at (dy, dx)). Synchronous setup.
int ds_merge_tables(void* sph_handle, const void* vl, const void* vr, int fill_r, void* tab, void* state);
int ds_merge(void* sph_handle, const void* tab, const void* state, const void* disp, const void* dr, const void* wr, const void* occ,
             const void* conf, int coded, void* q, void* tr, void* stream);   // coded: the trust comes from ds_head2 with safe > 0

// (src/sph_fused.cu) what ds_merge needs of a handle: grid and window sizes, the q constants, the device tables
struct ds_sph_view { int H, WIN, RH, RW; float rpxr, rpxr_a, irpxr, K; const void *geo, *col, *wrow, *wcol; };
int sph_view(void* h, struct ds_sph_view* out);

#ifdef __cplusplus
}
#endif
