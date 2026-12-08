// C interface of src/fisheye_pieces.cu: fisheye images -> RGBA sphere pieces on the GPU. All buffers are device memory; 0 = success.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Gaussian kernel (5 taps) of the pre-blur; call once at setup.
int fp_set_blur(double sigma);
// n interleaved 3-channel 8-bit images [n, H, W, 3] -> blurred 4-byte pixels [n, H, W, 4] (channels as the input, 4th byte 0).
int fp_blur(const void* src, void* dst4, int n, int H, int W, void* stream);
// The same, computing the blurred image only inside a box per camera (n <= 4; box_xxyy = x0, x1, y0, y1 inclusive for each camera, host
// memory; the kernel takes the values by value, so it can be captured in a CUDA graph). Pixels outside the boxes are not written.
int fp_blur_box(const void* src, void* dst4, int n, int H, int W, const int* box_xxyy, void* stream);
// Setup (synchronous): float maps map_x, map_y and ok mask, n = 4 * PH * PW values (camera-major) -> compact table: off (int32 [n], -1 =
// not ok) and frac (uint16 [n]).
int fp_make_table(const float* map_x, const float* map_y, const uint8_t* ok, int n, int H, int W, void* off, void* frac);
// blurred [n, H, W, 4] + table (np = PH * PW entries per camera) -> pieces [n, PH, PW, 4] (RGBA, alpha 255 where ok, 0 elsewhere).
// swap_rb = 1 for BGR images.
int fp_remap(const void* blurred4, int n, int H, int W, const void* off, const void* frac, int np, int swap_rb, void* pieces, void* stream);
const char* fp_last_error(void);

#ifdef __cplusplus
}
#endif
