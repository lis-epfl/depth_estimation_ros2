// Plain C entry points of the attention kernels (full and half column width)
#pragma once
#include <cuda_runtime.h>
// formats: 0 = [N][H][W][C] fp16 (TensorRT kHWC8), 1 = [N][C/32][H][W][32] int8 (kCHW32; value = q * scale)
extern "C" {
int sf_init();                                   // once, outside of any capture
int sf_mrt_weight_bytes(); int sf_pyr3_weight_bytes(); int sf_pyr23_weight_bytes(); int sf_fuse_weight_bytes(int level);
size_t sf_mrt_workspace_bytes(int N, int W1, int W2, int W3); size_t sf_fuse_workspace_bytes(int N, int C, int Hc, int Wc);
int sf_mrt(int mask, const void* const* in, void* out, const int* fi, int fo, const float* s, float so, const void* wt, void* ws, int N, int W1, int W2, int W3, cudaStream_t st);
int sf_pyr3(const void* in, void* z3, void* t3, int fi, int fo, float si, float so, const void* wt, int N, int W, cudaStream_t st);
int sf_pyr23(int mask, const void* z0, void* z3, void* out, int f0, int f3, int fo, float s0, float s3, float so, const void* wt, void* ws, int N, int W, cudaStream_t st);
int sf_fuse(int mask, int level, const void* z0, const void* z1, void* out, int f0, int f1, int fo, float s0, float s1, float so, const void* wt, void* ws, int N, int Wc, cudaStream_t st);
}
