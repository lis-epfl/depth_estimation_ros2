// C interface of refinement 4's learned SIDE CHOICE at F7's d2s up-head (src/side_choice.cu; round 33 "C7", design_r33/learn/plugin_ls33z.py
// with design_r33/learn/side33.py / side33b.py). Weights: models/*.fsc made by scripts/export_side.py (S2M2-derived model weights: CC BY-NC
// 4.0, see MODEL_LICENSE.md). All functions return 0 on success; sc_last_error() describes the last failure. Every buffer is device memory.
//
// What it does (per set, on the 4 left-reference runs of the H x W run grid, between the engine and the refinement stage):
//  1. sc_head replaces the deployed head step (sph_d2s): the same 4-tap softmax mixing and hard gate, except that at a gated pixel
//     (live taps spanning max >= 1.5 x min and max - min > 1 px) of the VALID reference view the weights become those of the SIDE with
//     the larger head mass (taps >= the geometric mean of the live max / min = foreground side, renormalised inside the side) instead of
//     the one-hot on the heaviest tap (round 32's side-mass rule "C1"; outside the valid view: the one-hot as deployed). It also lists the
//     WIDE-gated valid pixels (live taps spanning max >= wratio x min, wratio from the .fsc) for step 2, and marks the protection
//     detector's tiles their veto window reads (sc_detector_tiles).
//  2. (the caller runs the protection detector on step 1's disp / occ / conf, on the candidate tiles and the marked ones: frf_detect,
//     bit 0 = p > the stage's threshold, bit 1 = p > the veto threshold)
//  3. sc_choose: at every listed pixel an MLP 55 -> 32 -> 32 -> 3 chooses between the background side's convex mean, the foreground
//     side's convex mean and the soft mix, from 42 head features, 3 colour features (2 x 2 fine block vs the sides' coarse cell colours),
//     4 stereo features (adaptive-support-weight cost of both side values on the fine pair) and 6 learned-feature cues (cosines of the
//     refinement stage's own encoder features, left pixel vs right view at x - d, for the three values, at the pixel and over its 3 x 3
//     neighbourhood). The default is step 1's choice; a change needs p(choice) - p(default) > margin; a change towards NEARER is undone
//     where the detector's p > veto threshold within veto_r pixels unless p(choice) - p(default) > soft_nearer; a change towards FARTHER
//     is undone where p > veto threshold within veto_rb pixels. Changed pixels get disparity, visibility and confidence of the new
//     weights (in place in disp / occ / conf).
// The 9-tap research form is the deployed 4-tap head with its 5 dead taps (bias -1e4): weights 0 there, tap values from the 3 x 3 cells
// with a replicate border (sph_arch._unfold3); the features keep that 9-tap order (tap 3 dy + dx = cell (i + dy - 1, j + dx - 1)).
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* sc_last_error(void);

// Parses the .fsc blob and the refinement stage's .frf blob (grey encoder, C 16: its encoder weights are the side choice's image
// encoder; the .fsc holds a checksum of the encoder it was trained with and the stage file must match it), allocates the device
// buffers for `runs` runs on an H x W grid (H, W multiples of 4) -> *handle.
int sc_create(const void* fsc, size_t fsc_bytes, const void* frf, size_t frf_bytes, int runs, int H, int W, void** handle);
void sc_destroy(void* handle);
const char* sc_describe(void* handle);
// The head gate the classifier was trained with (deployed: 1.5, 1.0, 0.001) and the thresholds of the protection detector's two masks.
int sc_settings(void* handle, float* gate_ratio, float* gate_diff, float* live, float* mask_thr, float* veto_thr);

// Step 1: lg [runs, 64, H/4, W/4] fp32 engine logits, x3 [runs, 3, H/4, W/4] fp32 (disp x 4, occ, conf), vl u8 [runs, H, W] -> disp / occ
// / conf fp32 [runs, H, W] (disp + doff where > 0, as sph_d2s), and the handle's list of wide-gated pixels.
int sc_head(void* handle, const void* lg, const void* x3, const void* vl, float doff, void* disp, void* occ, void* conf, void* stream);
// The detector tiles step 1 marked (u8 [runs][ceil(H / 16)][ceil(W / 32)], frf_det_tiles' layout), for frf_detect.
const void* sc_detector_tiles(void* handle);
// Step 3: lr = the engine input (fp16 [2 runs, H/2, W/2, 48] HWC8: views 0..runs-1 left, runs..2 runs-1 right), vl / vr u8 [runs, H, W],
// vr_fine u8 [runs, 2H, 2W], mask2 u8 [runs, H, W] (bit 1 = detector p > veto threshold) -> disp / occ / conf changed in place.
int sc_choose(void* handle, const void* lg, const void* x3, const void* lr, const void* vl, const void* vr, const void* vr_fine,
              const void* mask2, float doff, void* disp, void* occ, void* conf, void* stream);
// sc_choose in two parts, so that the protection detector (frf_detect, which sc_decide's veto reads) can run on another stream while
// sc_features computes the classifier inputs (it needs only sc_head's outputs and the images).
int sc_features(void* handle, const void* lg, const void* x3, const void* lr, const void* vr, const void* vr_fine, void* stream);
int sc_decide(void* handle, const void* mask2, float doff, void* disp, void* occ, void* conf, void* stream);
// Debug buffers (device pointers, valid after the last sc_choose on the stream): "code" u8 [runs, H, W] = 255 where not listed, else
// default | final << 2 | (margin rule changed) << 4 | (veto undid it) << 5 | (soft margin kept it inside the veto area) << 6 (choices:
// 0 background side, 1 foreground side, 2 soft mix); "fl" / "fr" fp16 [runs, H, W, 16] encoder features (right x vr); "cc" fp32
// [runs, H/4, W/4, 3] coarse cell colours (encoder features only at the pixels the cues read); "feat" fp32 [runs, H, W, 56] the
// classifier inputs of listed pixels (55 features + the MLP's argmax gain; only with sc_keep_features).
const void* sc_debug(void* handle, const char* name, size_t* bytes);
int sc_keep_features(void* handle, int on);

#ifdef __cplusplus
}
#endif
