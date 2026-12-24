// Launches of single kernels (attention_units.cuh), used by attention_api.cpp.  P = N / 2 pairs; st = stream; sizes as in attention_kernels.h
#pragma once
#include <cuda_runtime.h>
#include "../rows.h"
int sfu_e1(int W1, const void* z0, const void* z1, void* out, int f0, int f1, float s0, float s1, const void* w, int P, cudaStream_t st);
int sfu_e2(int W1, int W2, const void* t1e, const void* z2, void* out, int f2, float s2, const void* w, int P, cudaStream_t st);
int sfu_d2(int W2, const void* t2e, const void* t3u, void* out, const void* w, int P, cudaStream_t st);
int sfu_g0(int W3, const void* t2e, const void* z3, void* zs, void* kv, int f3, float s3, const void* w, int N, cudaStream_t st);
int sfu_g1(int W3, bool last, const void* zs, const void* kv, void* zo, void* ko, const void* w, int N, cudaStream_t st);
int sfu_g_init();
int sfu_d1(int W1, int W2, const void* t1e, const void* t2u, void* out, const void* w, int P, cudaStream_t st);
int sfu_d1r(int W1, int W2, const void* t1e, const void* t2u, void* out, void* rng, float U, const void* w, int P, int* nr, cudaStream_t st);      // output times U, ranges -> rng [*nr]
int sfu_lin(int CI, const void* in, void* out, int fi, float si, const void* w, int N, int H, int Wc, cudaStream_t st);
int sfu_fuse(int C, int R, const void* z0, const void* t, void* out, int f0, int fo, float s0, float so, const void* w, int N, int H, int Wd, cudaStream_t st);
int sfu_pyr3(int W3, const void* in, void* z3, void* t3, int fi, int fo, float si, float so, const void* w, int N, cudaStream_t st);
int sfu_p_init();
// int8 fusions (unit6.cu): int8 z0; coarse tensor t = fp16 internal, stored times U = so / 255 (int8 output) or 1, its range in rng [nr]
int sfu_q_init();
int sfu_qlin(int CI, const void* in, void* out, void* rng, int fi, float si, float U, const void* w, int N, int H, int Wc, int* nr, cudaStream_t st);
int sfu_qfuse(int H, int R, const void* z0, const void* t, const void* rng, void* out, int fo, float s0, float so, const void* w, int N, int nr, cudaStream_t st);
