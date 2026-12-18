// C interface of refinement 4's BAND-STOP of the refinement correction (src/band_stop.cu; round 31 design_r31/learn/plugin_lp31v.py,
// form te 0.04, ws 0.10, py 4:3-2:3-2:2, hb 3). All functions return 0 on success; bs_last_error() describes the last failure.
//
// With b = the refinement's input disparity and d = its output (both [runs, H, W] fp32, run grid) and c = d - b on the valid pixels
// (reference-valid, both finite and > 0), every valid pixel whose surroundings are SMOOTH at one of the window supports gets
//     out = b + (valid-weighted mean of c over the window) + (c - binomial_hb(c))
// i.e. the band of the correction between the small binomial kernel ([1 2 1] / 4 separable for hb 3) and the window is removed (the
// stage's pixel-scale texture and its large-scale bias stay). Supports, from the largest down (a pixel changed at one is not touched
// again): per level (f, sc), the f x f blocks of the run grid and the (2 sc + 1)^2-block window around the pixel's block; the window
// is smooth if none of its blocks holds an "edge" pixel (invalid, or a relative jump > te of d to a 4-neighbour) and (max - min) of d
// over its valid pixels <= ws x min; the window mean of c is computed per block and bilinearly upsampled (align_corners off), the
// smooth test per block and taken by the pixel's block. Pixels of no smooth window keep d.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* bs_last_error(void);
// levels = nlev pairs (f, sc), f in {1, 2, 4, 8} dividing H and W, supports f (2 sc + 1) strictly decreasing; f = 1 is not supported.
int bs_create(int runs, int H, int W, float te, float ws, int hb, const int* levels, int nlev, void** handle);
void bs_destroy(void* handle);
// b, vl: the refinement's input and the reference validity; d: its output, replaced in place.
int bs_run(void* handle, const float* b, const unsigned char* vl, float* d, void* stream);

#ifdef __cplusplus
}
#endif
