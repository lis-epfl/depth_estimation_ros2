// DIRECT COMPARISON OF BOTH PICTURES INSIDE THE NETWORK'S OWN SURFACES, between the engine and the up-sampling head (ds_head2), for a network whose logits have 176 channels.
// The network matches cells of 8 x 8 picture pixels; what covers a few cells only is measured more exactly by comparing the pictures themselves at the network's answer:
//   1. every output pixel shows one or two surfaces (its candidates that agree within 10 % + 1/2 px): a position P and the weights of its eight candidates in it;
//   2. both pictures are compared at P + s, s = -1.5 .. 1.5 px in seven steps; the sums of the normalised correlation are collected per cell and value with these weights;
//   3. every value of a cell moves to the best shift as far as a small learned layer (weights file of the network, .aln) trusts the curve, which also corrects the value's confidence and share.
// Same operations as the training's form (net46.py, class Net). All functions return 0, else -1 with a text in da_last_error(). Memory: CUDA device pointers. stream: cudaStream_t.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* da_last_error(void);

// The small layer: inputs 31, hidden 32, outputs 4. bytes: the contents of the .aln file (its last four bytes, the checksum of the .stm file that belongs to it, may be missing). Returns a handle (nullptr: not a file of
// this form) for da_run.
void* da_layer(const void* bytes, size_t size);
void da_layer_free(void* layer);

// Bytes of the work space of da_run for n pairs of h x w cells.
size_t da_workspace_bytes(int n, int h, int w);
// Bytes of its result: float [n][2 values][h][w][4] = shift of the value (output pixels), factor of the odds of its confidence, addition to the logit of its share, 0
size_t da_result_bytes(int n, int h, int w);

// grey: fp16 [2 n][4 h][2 w][4] = SpaceToDepth(2) of the grey native pictures (8 h rows x 4 w columns, 2 v - 1), the left ones first (ds_sample). logits: fp16 [n][h][w][176]; x3, two: as ds_head2.
int da_run(void* layer, const void* grey, const void* logits, const void* x3, const void* two, int n, int h, int w, void* work, void* result, void* stream);

// The same from pictures that are prepared already (tests): left [n][4 h][4 w] fp16 pairs (two rows), right [n][4 h][8 w + 32] fp16 pairs at twice the column rate with 16 repeated columns on both sides
int da_run_prepared(void* layer, const void* left, const void* right, const void* logits, const void* x3, const void* two, int n, int h, int w, void* work, void* result, void* stream);
int da_prepare(const void* grey, int n, int h, int w, void* left, void* right, void* stream);

#ifdef __cplusplus
}
#endif
