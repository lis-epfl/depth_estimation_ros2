// C interface of the learned fine refinement stage in src/fine_refine.cu (round 23 "FineRefine2"): refines F7's per-run disparity
// on the native 4.4 px/deg fine image pair, between sph_d2s and sph_warp. Weights: models/*.frf made by scripts/export_refine.py
// (S2M2-derived model weights: CC BY-NC 4.0, see MODEL_LICENSE.md).
// All functions return 0 on success (pointers: non-null); frf_last_error() describes the last failure. Every buffer is device memory.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* frf_last_error(void);

// Checks a weights blob (the .frf file: header with the configuration + float32 weights) and returns the size of the device workspace
// frf_create needs for `runs` runs on an H x W grid (0 on error). Supported: enc rgb | grey, C 16 | 24, K <= 16, span <= 2 (J <= 6),
// head mlp | ctx | dw (k 3, 5 or 7) | ctx2 (header int 5 = 3: round 24 FineRefine4 head2, a second 3x3 layer mid -> mid after the first
// 3x3 layer; its weights h0b [mid,mid,3,3] + bias [mid] follow h0's in the blob), mid (head width) 32, or 16 for mlp | ctx | ctx2; optional
// aggregated cues (round 24 FineRefine4 agg 'soft': header int 14 = aggk, odd <= 9, 0 = none; header float 7 = beta > 0; needs K <= 14);
// grid H x W = 224 x 288 (the F7 grid; compiled in).
// ctx2 forms (round 24 FineRefine6, design_r24/learn/fine_refine6.py; weights-file VERSION 2, header int 0 = 2): header int 15 = the form
// word midb | hdil << 8 | head3 << 12 (other bits 0): h0 3x3 (K + 8 (+ 2) -> mid), h0b 3x3 (mid -> midb, dilation hdil), with head3 = 1
// a third 3x3 layer h0c (midb -> midb), then h1 (midb -> midb) and h2 (midb -> 2); every 3x3 layer zero-padded at the grid border. Weights
// in the blob: ..., h0 [mid,K+8(+2),3,3] + [mid], h0b [midb,mid,3,3] + [midb], (head3: h0c [midb,midb,3,3] + [midb]), h1 [midb,midb] +
// [midb], h2 [2,midb] + [2]. Forms (mid, midb, hdil, head3): 16/16/1/0 and 32/32/1/0 (= the version-1 ctx2 heads), 16/32/1/0, 24/16/1/0,
// 32/16/1/0, 24/24/1/0, 16/16/2/0, 16/16/1/1, and (round 26) 16/32/2/0; each with or without the aggregated cues. Version-1 files (every
// file before: int 15 = 0) are ctx2 heads with midb = mid, hdil 1, head3 0. Builds before the forms read version 1 only and refuse every
// version-2 file; builds before round 26's form 16/32/2/0 refuse a file with it (by its form word).
// Round 25 (weights-file VERSION 3, header int 0 = 3; scripts/export_refine.py --prot): a version-1 or -2 file (header int 15: 0, or a
// ctx2 form word) plus 8 float32 right after the header: float 0 = prot, the no-decrease PROTECTION fraction in (0, 1], floats 1..7 = 0;
// the weights follow. With prot < 1 the smoothing's no-decrease test drops a negative average only where F7's disparity at the pixel is
// >= max - prot (max - min) of its dky x dkx window (pixels near the window's maximum = possible thin structures stay protected, transition
// pixels may move); needs smoothing with the test (smr > 0, deg > 0). Files without it keep versions 1 / 2 and identical outputs. Builds
// before round 25 read versions 1 and 2 only and refuse every version-3 file.
// Round 26, LATTICE mode (weights-file VERSION 4, header int 0 = 4; design_r26/learn/fine_refine10.py FineRefine10 with laty / latx > 1):
// the version-3 layout (header int 15: 0, or a ctx2 form word; 8 float32 right after the header, then the weights) whose extension
// carries float 0 = prot in (0, 1] (1 = the plain no-decrease test), float 1 = ly, float 2 = lx = the lattice steps in y / x (0 or 1 =
// none, 2 or 4), floats 3, 4 = cy, cx (two-level lattice, below; 0 = ly, lx), float 5 = 1 for a block head / 2 for an S2D block head /
// 3 for a row-lattice S2D head (all below; else 0), floats 6, 7 = 0, or the dilation pair (dy, dx) = 1, 2 of the second 3x3 head layer
// of a 2 x 1 block head (below).
// With a lattice (ly > 1 or lx > 1) the raw correction is computed only at the lattice pixels (y % ly ==
// 0 and x % lx == 0): the feature kernel processes the lattice rows and writes z / flags COMPACTLY ([runs, H / ly, W / lx, 24] / [runs,
// H / ly, W / lx]), the head kernel runs unchanged on that compact grid (= the net's 3x3 head layers dilated by (ly, lx) at the lattice
// pixels, zero padding at the border) and writes a compact raw correction, and the lattice smoothing kernel brings it to EVERY pixel i
// with vl & finite disparity at full resolution: Gaussian (sms) x similarity (smt) weighted mean of the lattice corrections in the
// (2 smr + 1)^2 window (0 if no lattice pixel is usable), then the no-decrease test (deg, dky x dkx, prot) and max(d + c, 0) as without
// a lattice. A lattice needs: head ctx or ctx2 (any form) without aggregated cues; the smoothing on, smr 1..4 (without a lattice: 0..3);
// the edge guard OFF (geg <= 0; geg >= 1 is accepted too, as it cannot hold for non-negative disparities: lattice mode never evaluates
// the guard). Files without a lattice keep versions 1..3 and identical outputs. Builds before round 26 read versions 1..3 only and
// refuse every version-4 file; so does, for a file with a lattice or a block head (either kind), a build of src/fine_refine.cu with
// -DFRF_LATTICE=0.
// TWO-LEVEL lattice (extension floats 3, 4 = cy, cx, each the net step or twice it, <= 4; scripts/export_refine.py --corr-lattice; ctx2
// heads only): the NET lattice (ly, lx) stays the grid of z and of the first head layer ((1, 1): every pixel, as without a lattice), the
// head's LAST 3x3 layer, its 1x1 layers and the raw correction are computed only at the pixels of the CORRECTION lattice (y % cy == 0
// and x % cx == 0) = the net's outputs there, bit for bit what the one-level kernels give at those pixels; the lattice smoothing then
// runs with (cy, cx). E.g. a net trained without a lattice + (cy, cx) = (2, 2): dense features and first layer, the rest at every
// fourth pixel. Requirements as for a lattice (smoothing on, smr 1..4; edge guard off; no aggregated cues).
// BLOCK head (extension float 5 = 1, floats 1, 2 = the block by, bx, floats 3, 4 = 0; design_r26/learn/fine_refine10.py FineRefine11;
// blocks of 2 or 4 pixels: 2x1, 1x2, 2x2, 4x1, 1x4 (y x x); head ctx or ctx2): features and head on the compact grid H / by x W / bx as
// for a lattice (by, bx); the head's first layer also reads by bx - 1 block cues (disparity of the block's other pixels minus the
// lattice pixel's, clamped to +-2 px, 0 where that pixel is not valid / finite) and its last layer gives (delta, gate) for EVERY pixel
// of the block: the raw correction and the refine flags are dense again, and the smoothing kernels without a lattice follow (smr 1..3
// required; no direct update), then the no-decrease test and max(d + c, 0). Edge guard off and no aggregated cues, as for a lattice.
// BLOCK head 2 x 1 with its SECOND 3x3 layer dilated by (dy, dx) = (1, 2) on the compact grid (extension floats 6, 7 = 1, 2;
// FineRefine11 with hdyx [1, 2]; head ctx2 of the forms mid 32 / midb 32 and mid 16 / midb 32, form word hdil 1, no third layer): the
// block file of the same form in every other respect, weights included; that one layer reads its taps 1 compact row and 2 compact
// columns apart (zero padding (1, 2)), i.e. 2 px apart both ways on the image, because a compact pixel is 2 px x 1 px. Floats 6, 7 =
// 0, 0 in every other file (= "the form word's hdil both ways"); any other pair, and the pair on any other head, is refused. Builds
// before this one want floats 6, 7 = 0 and refuse such a file, as do the builds before round 26 and a -DFRF_LATTICE=0 build.
// S2D BLOCK head (extension float 5 = 2, floats 1, 2 = the block sy, sx = 2, 2 or 2, 1, floats 3, 4 = 0; design_r26/learn/
// fine_refine10.py FineRefine12; head ctx2 of the form 16/32/1/0 only): z and flags of EVERY pixel as for a file without a lattice;
// the head runs on the compact grid H / sy x W / sx. Its first layer reads the z records of the 3 x 3 blocks around a block (weights
// [16][sy sx (K + 8)][3][3], input channel (iy sx + ix) (K + 8) + c for block pixel (iy, ix): a 3 sy x 3 sx window at stride (sy, sx)
// on the dense z, zero for the blocks outside the image), the later layers are the form's 3x3 (16 -> 32) and 1x1 (32 -> 32) on the
// compact grid, and the last layer (weights [2 sy sx][32], bias [2 sy sx]) gives (delta, gate) for every pixel of the block, output
// channel (iy sx + ix) 2 + t. The raw correction is dense; the smoothing kernels without a lattice follow (smr 1..3 required), then
// the no-decrease test and max(d + c, 0). Edge guard off, no aggregated cues, no block cues. The weights in the file: encoder as
// always, then h0 [16][sy sx (K + 8)][3][3] + bias, h0b [32][16][3][3] + bias, h1 [32][32] + bias, h2 [2 sy sx][32] + bias (PyTorch
// order). Two head kernels run it (frf_s2dh_kernel: the first layer -> a hidden map of 32 B per block in the workspace;
// frf_s2dt_kernel: the rest), so a set takes four launches + the copy. Builds before this head (extension float 5 must be 0 or 1
// there) refuse such a file, as do the builds before round 26 (version 4) and a -DFRF_LATTICE=0 build.
// ROW-LATTICE S2D head (extension float 5 = 3, floats 1, 2 = ry, sx = 2, 2, floats 3, 4 = 0; design_r26/learn/fine_refine10.py
// FineRefine13; head ctx2 of the form 16/32/1/0 or 32/32/1/0): cosines and cues only at the pixels of the lattice ROWS (y % ry == 0,
// every column) = the features, z and flags of a BLOCK ry x 1 file (z [runs, H / ry, W, 24] with the block cue of the pixel below in
// the slot after the cosines, flags [runs, H, W]); the head runs on the compact grid H / ry x W / sx and gives (delta, gate) for every
// pixel of its ry x sx block. Its first layer reads the sx z records side by side of each cell of a 3 x 3 neighbourhood (weights
// [mid][sx (K + 8 + ry - 1)][3][3], input channel ix (K + 8 + ry - 1) + c, c = K cosines, 8 cues, the ry - 1 block cues: a 3 x 3 sx
// window at stride (1, sx) on the row-compact z, zero outside the image), then the form's 3x3 (mid -> 32) and 1x1 (32 -> 32) on the
// compact grid, and the last layer (weights [2 ry sx][32], bias [2 ry sx]), output channel (iy sx + ix) 2 + t. The raw correction is
// dense; the smoothing kernels without a lattice follow (smr 1..3 required), then the no-decrease test and max(d + c, 0). Edge guard
// off, no aggregated cues, K + ry - 1 <= 16. The weights in the file: encoder as always, then h0 [mid][sx (K + 8 + ry - 1)][3][3] +
// bias, h0b [32][mid][3][3] + bias, h1 [32][32] + bias, h2 [2 ry sx][32] + bias (PyTorch order; mid 16 or 32). It runs the block
// 2 x 1 feature kernel and the two S2D head kernels (frf_s2dh_kernel<1, 2, mid> on the row-compact z -> a hidden map of mid x 2 B per
// block; frf_s2dt_kernel<2, 2, mid, 32>, for mid 16 the S2D 2 x 2 head's own): four launches + the copy per set. Builds before this
// head (extension float 5 must be 0, 1 or 2 there) refuse such a file, as do the builds before round 26 (version 4) and a
// -DFRF_LATTICE=0 build.
// Round 27 (weights-file VERSION 5, header int 0 = 5; scripts/export_refine.py --value-smoothing): the version-4 layout (extension,
// any head form) with VALUE smoothing: header float 5 (smt) < 0 = the corrected map v = d0 + c is averaged over the window taps j with
// |v_j - v_i| <= |smt| max(v_i, 1e-3) (Gaussian sms), guided by itself, instead of the correction c guided by F7's disparity; the
// no-decrease test then acts on the result as before. A version-5 file needs smt < 0 and r > 0; smt < 0 in a version-1..4 file is
// refused, and builds before round 27 refuse version 5 (they would run smt < 0 as a correction smoothing without taps, i.e. no
// refinement). frf_set_smooth with smt < 0 selects the value smoothing for any file.
// Build: src/fine_refine.cu (the stage and every kernel the source had before round 26: their machine code is unchanged) +
// src/fine_refine_lat.cu (the same source compiled as a second unit: the lattice / block kernels and the kernels of the ctx2 form
// 16/32/2/0, with or without a lattice). One unit instead: -DFRF_LATTICE=1 (everything in src/fine_refine.cu; three ctx2 kernels then
// differ in integer code on sm_87) or -DFRF_LATTICE=0 (none of the second unit's kernels: files with a lattice, a block head of
// either kind, a row-lattice S2D head or the form 16/32/2/0 are refused); src/fine_refine_lat.cu is then empty.
// The form 16/32/2/0 without a lattice runs frf_head2s_kernel, which sweeps down the tile columns and carries the first layer's last
// rows from tile to tile (the dilation then costs no first-layer work; same bits as the tile-by-tile kernel).
// Blocks per SM (every build): the S2D block head's second head kernel never runs more blocks per SM than its first (a GPU whose
// shared memory holds one block of the first kernel per SM, as the desktop's, would otherwise run two blocks of the second; sm_87
// runs two blocks of both; same bits either way). Row-lattice S2D head: its first head kernel is capped at the blocks per SM that a
// block with the default head kernel's shared memory (72944 B) gets (the desktop: one instead of two; sm_87: two either way), the
// second at the first's.
// Debug environment variables of round 26: compiled ONLY with -DFRF_DEBUG_ENV (the test libraries of work/design_r26/cuda). The
// package's CMakeLists.txt does not define it: the package reads none of them and behaves as with the variables unset. Read by
// frf_create: FRF_HEAD2_PLAIN (the tile-by-tile kernel instead of the sweep kernel), FRF_HEAD_GRID=<n> (number of head-kernel blocks,
// default SMs x blocks per SM; any n gives the same bits), FRF_S2D_OCC (lifts the two caps above); read by frf_run:
// FRF_SMOOTH_GENERIC for a file WITH a lattice (the generic lattice smoothing kernel instead of the fast one; same bits). None of
// them changes a result. Only a timing build (-DFRF_DEBUG_ENV -DFRF_S2D_TIMING, never the package's) also reads FRF_S2D_PART=1 | 2,
// which runs one of the two S2D head kernels alone: the output is then NOT the stage's.
// FRF_SMOOTH_GENERIC for a file WITHOUT a lattice is the package's switch from before round 26 (the generic smoothing kernel instead
// of the fast one; same bits): read by frf_run in every build, as it was.
size_t frf_workspace_bytes(const void* blob, size_t blob_bytes, int H, int W, int runs);

// Converts the weights into the kernels' layouts and uploads them into the caller-owned workspace (synchronous: call at setup).
void* frf_create(const void* blob, size_t blob_bytes, void* ws, size_t ws_bytes, int H, int W, int runs);
void frf_destroy(void* h);
const char* frf_describe(void* h);

// Overrides the correction smoothing of the blob (round 23 phase 3; smr 0 = off; else the correction of the refined pixels is replaced by
// its bilateral Gaussian average over the (2 smr + 1)^2 window, tau = range similarity, then negative averages are dropped where F7's
// disparity spread over dky x dkx exceeds deg x its max; a version-3 file's protection fraction applies to that test and is kept).
// Lattice mode (version-4 file with a lattice): smr 1..4 (0 is refused: the smoothing brings the lattice correction to every pixel).
// Block head / S2D block head / row-lattice S2D head: smr 1..3 (0 is refused: these head kernels write the raw correction only).
// Round 27: smt < 0 = VALUE smoothing (see version 5 above).
// Call at setup (not during a capture).
int frf_set_smooth(void* h, int smr, float sms, float smt, float deg, int dky, int dkx);

// Overrides the edge guard of the blob (geg <= 0: guard off; window gky x gkx, odd, <= 15). Call at setup (not during a capture).
// Lattice mode / block head / S2D block head / row-lattice S2D head: the guard is never evaluated; 0 < geg < 1 is refused.
int frf_set_guard(void* h, float geg, int gky, int gkx);

// Round 30: LEARNED PROTECTION MASK of the no-decrease rule (work/design_r30/learn/thin_det30.py, a .fpd file from
// scripts/export_protect.py: 3x3 (12 -> 8), 3x3 dilation 2, 3x3 dilation 4, 3x3, 1x1 (8 -> 1), ReLUs). frf_set_protect makes frf_run
// compute, from the set's own disp (before the stage changes it), conf, occ, vl and the grey fine left image, a per-pixel mask
// sigmoid(logit) > thr (thr <= 0: the file's default) and the smoothing then drops a negative average only where the rule's tests hold
// AND the mask is set (thin structures stay protected, other edge pixels may move). One more launch per set. Needs the smoothing with
// the rule on (smr > 0, deg > 0) and no lattice (the dense smoothing kernels: block / S2D heads and files without a lattice). The
// workspace (frf_protect_bytes; caller-owned, as frf_create's) holds the detector's weights and the mask [runs, H, W] uint8.
// frf_share_protect(h, src): h reads src's mask (a cascade's second stage: the mask of the F7 disparity, computed by the first stage's
// frf_run, which must run before h's on the same stream) and runs no detector. Without either call: no mask, outputs as before.
// frf_run_part part 6 = the detector kernel alone (it is also part of parts 0 and 2). Call at setup (not during a capture).
// The detector's candidate test is the rule deg 0.3 / prot 0.65 / window 5 x 9 (.fpd header words 9 - 12): frf_set_protect refuses a
// stage whose rule differs (its mask is valid only at its own candidates), a second call on the same handle and an .fpd with
// non-finite weights; while a mask is attached frf_set_smooth cannot change the rule. The mask is 1 (= the rule as without the mask)
// before the detector's first run, in tiles without a candidate and where its output is not a number. frf_share_protect refuses
// h == src, an h that already has a mask, and a different rule; h reads src's mask buffer as attached at this call.
size_t frf_protect_bytes(const void* blob, size_t blob_bytes, int H, int W, int runs);
int frf_set_protect(void* h, const void* blob, size_t blob_bytes, float thr, void* ws, size_t ws_bytes);
int frf_share_protect(void* h, void* src);
// Round 34 (refinement 4, src/side_choice.cu): the protection detector run DENSELY by the caller before the stage. frf_protect_external
// (once, after frf_set_protect) turns the handle's own detector run off; frf_detect then computes, on the given disp / occ / conf / vl and
// the left fine image of lr, on the tiles with a rule candidate and the tiles force_tiles marks (u8 [runs][rows][cols] of frf_det_tiles'
// tile size, index (run * rows + tile row) * cols + tile column), two masks in one byte per pixel of the handle's mask
// (frf_protect_mask): bit 0 = sigmoid > the frf_set_protect threshold (the stage's rule mask, as before), bit 1 = sigmoid > veto_thr;
// other tiles get 1. The next frf_run uses it.
int frf_protect_external(void* h, float veto_thr);
int frf_detect(void* h, const void* lr, const void* vl, const void* vr, const void* disp, const void* occ, const void* conf,
               const void* force_tiles, void* stream);
void frf_det_tiles(int* rows, int* cols);
const void* frf_protect_mask(void* h);
// Round 34 (refinement 4: round 31's second smoothing pass, design_r31/learn/plugin_wsm31b.py): on the stage's OUTPUT (disp, after
// frf_run), without a network: every reference-valid pixel with a finite disparity > 0 is smoothed with the stage's value smoothing (taps
// = those pixels, Gaussian sigma x the value test |v_j - v_i| <= tau v_i, radius 2) and the stage file's no-decrease rule WITHOUT the
// protection mask, then max(d + c, 0); other pixels unchanged. Needs a stage without a lattice and with the 5 x 9 rule.
int frf_smooth_pass(void* h, float tau, float sigma, int radius, const void* vl, void* disp, void* stream);

// One set. lr: the engine input, fp16 [2 * runs, H/2, W/2, 48] (views 0..runs-1 = left / reference images, runs..2 runs-1 = right
// images; fine pixel (y, x), colour ch at cell (y/4, x/4), channel ch*16 + (y%4)*4 + (x%4); value v*2/255 - 1); vl / vr uint8
// [runs,H,W] lens validity of the left / right view on the run grid; disp (in / out) / occ / conf float32 [runs,H,W].
// disp is refined in place where vl, disp is finite and the edge guard does not hold; elsewhere it is unchanged.
// Two kernel launches on `stream` (aggregated cues: one more; smoothing: one more plus one device-to-device copy), no host
// synchronisation, no allocation: capturable in a CUDA graph. (Lattice mode / block head: three launches + the copy; S2D block
// head / row-lattice S2D head: four launches + the copy.)
int frf_run(void* h, const void* lr, const void* vl, const void* vr, void* disp, const void* occ, const void* conf, void* stream);

// Diagnostics and benchmarks: part 1 = features, correlation, cues and guard (+ the aggregated cues; writes the internal z / flag
// buffers), part 2 = head and update (reads them; disp in place); part 0 = both (= frf_run); part 3 = the aggregated-cue kernel alone
// (reads and writes z after a part-1 pass; nothing for models without aggregated cues). Round 26: part 4 = the head kernel alone
// (after a part-1 pass; with the smoothing on it writes the internal raw correction only), part 5 = the smoothing kernel + the copy
// alone (after parts 1 and 4; nothing with the smoothing off); parts 4 + 5 = part 2 without the round-30 protection detector (it
// runs in parts 0, 2 and 6 only: after parts 1, 4, 5 the smoothing reads the mask of the last set it ran on).
int frf_run_part(void* h, int part, const void* lr, const void* vl, const void* vr, void* disp, const void* occ, const void* conf,
                 void* stream);

// Diagnostics: copies an internal buffer to dst (device memory) on `stream`: which 0 = z [runs,H,W,24] fp16 (head input: 8 cues, then
// the K cosines (delta index K-1 .. 0), zero padding, and the 2 aggregated cues in the fixed slots 22 / 23 if the model has them),
// 1 = refine flags [runs,H,W] uint8 (1 = refined: vl & finite & no guard). Returns its size in bytes
// (dst may be null to query it), or 0 on error. Lattice mode: both buffers on the compact grid, z [runs, H / ly, W / lx, 24], flags
// [runs, H / ly, W / lx] (1 = vl & finite at the lattice pixel; two-level: the NET lattice's grid). Block head: z [runs, H / by, W / bx,
// 24] (the block cues in the slots after the cosines), flags [runs, H, W] (1 = vl & finite, every pixel). Row-lattice S2D head: as
// a block ry x 1 file, z [runs, H / ry, W, 24], flags [runs, H, W].
size_t frf_copy_buffer(void* h, int which, void* dst, void* stream);

// Round 37: with frf_set_nocopy(h, 1) frf_run leaves its result in frf_output(h) (float32 [runs, H, W]) instead of copying it back into disp
// (needs the smoothing on). Call at setup.
int frf_set_nocopy(void* h, int on);
void* frf_output(void* h);

#ifdef __cplusplus
}
#endif
