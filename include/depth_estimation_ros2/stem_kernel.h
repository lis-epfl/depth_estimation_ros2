// The network's stem (first convolution, residual block, stride-2 convolution) and the head's guide convolution as
// CUDA kernels in 8-bit integer arithmetic on the tensor cores, between ds_sample and an engine that starts behind them.
//   image    s8 cells [8, 112, 256, 32] (ds_sample form 32): v - 128 of the 4 x 2 native pixels x 3 colours of a cell (24 bytes) + 8 zero bytes
//   sk_run   -> /cnn_backbone/down/Conv's output [8, 64, 56, 128] as s8 in TensorRT's C/32 layout ([8, 2, 56, 128, 32]), scale = the file's
//   sk_guide -> /hrc/Conv's output of the left images, fp16 [4, 56, 128, 64] (HWC8); sk_guide_s8: as s8 [4, 2, 56, 128, 32] (C/32), scale = the file's
// (112 / 56 rows: a picture of 448 rows. sk_set_rows takes 128, 144 or 160 cell rows as well = 512, 576 or 640 picture rows; the outputs then have half as many)
// Weights: a .stm file made together with the engine's graph: u8 activations with one scale per channel, s8 weights. 0 = success.
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
const char* sk_last_error(void);
void* sk_create(const void* blob, size_t bytes);      // uploads the weights (synchronous); the handle owns its device memory; null on failure
void sk_destroy(void* h);
int sk_set_rows(void* h, int cell_rows);                // 112 (the default), 128, 144 or 160
float sk_output_scale(void* h);
// pairs per run (default 4; 5 with the second look): the 8 images, the 4 left ones and every batch size above become 2 x pairs and pairs
int sk_set_pairs(void* h, int pairs);
int sk_run(void* h, const void* image, void* out, void* stream);
int sk_guide(void* h, const void* image, void* out, void* stream);
float sk_guide_scale(void* h);                        // 0: the file has none (version 1), sk_guide_s8 refuses
int sk_guide_s8(void* h, const void* image, void* out, void* stream);
// sk_run's output as fp16 values [8, 56, 128, 64] (HWC8), for engines whose input there is fp16 (desktop checks)
int sk_to_half(void* h, const void* s8, void* out, void* stream);
#ifdef __cplusplus
}
#endif
