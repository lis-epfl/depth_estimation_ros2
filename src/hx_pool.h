// Round 36: the pairs sampled finer along the baseline (F7Pipeline::Options::hx). The network and its head run on a grid whose
// columns are `hx` times finer; this kernel brings the head's result back to the pipeline's own grid, so that every later stage
// (fine refinement, warp, merge into the camera windows) runs as it always did.
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
// dx / ox / cx: disparity (px of the fine-column grid), visibility, confidence [n, H, Wx] float. For every pixel of the pipeline's
// grid [n, H, W] (column rate rpxr, px/rad; fine-column grid: rpxrx): among the fine columns whose centre falls into the pixel the
// one with the LARGEST disparity that is trusted (visibility x confidence >= trust_min), else the most trusted one; its disparity
// in px of the pipeline's grid, its visibility and confidence. A pixel outside the fine-column grid gets no value and its validity
// vl [n, H, W] (uint8) is cleared.
int hx_pool(int n, int H, int W, int Wx, float rpxr, float rpxrx, float trust_min, const float* dx, const float* ox, const float* cx, float* d, float* o,
            float* c, unsigned char* vl, void* stream);
const char* hx_pool_error();
#ifdef __cplusplus
}
#endif
