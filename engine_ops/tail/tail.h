// Plain C entry points of the tail kernels
#pragma once
#include <cuda_runtime.h>
#include "../rows.h"
enum SaFmt { I8C32 = 1, F16HWC = 3 };                 // TensorRT kCHW32 int8, kHWC8 fp16
enum StKind { ST_REFIN = 1, ST_REFIN_D = 2, ST_UFUSE0 = 3, ST_UFUSE1 = 4, ST_GRU = 5, ST_RES = 6, ST_CAT = 7, ST_CATF = 8, ST_HEAD = 9, ST_RB = 10, ST_UPD = 11, ST_L3 = 12, ST_SKIP = 13 };
// tensor formats: F16HWC = 3 (fp16 [N][H][W][C]), I8C32 = 1 (int8 [N][C/32][H][W][32]) of the engine; between two of these nodes also Q8S = 5: int32 [N,33,H,W]: int8 [N][4][H][W][32], then one fp32 step per cell [N][H][W]; and Q8S2 = 7: int32 [N,34,H,W], two steps per cell (channels 0-63 and 64-127): [N][2][H][W]
enum { Q8S2 = 7 };
extern "C" {
int st_init();                                        // once, outside of a graph capture (shared memory limits)
int st_weight_bytes(int kind, int plain);        // plain: kinds 7 and 8 with hs = 1; kind 9: 1 with hs = 1, 2 / 3 with hs = 1 and qo = 1 / 2
size_t st_workspace_bytes(int kind, int N);
// refiner input: f [N,64,H,W], c1, c2 [N,9,H,W] fp16 planes, lg0, lg1 [N,1,H,W] fp16 planes, d = disparity features [N,96,H,W]  ->  o1 [N,256,H,W], o2 [N,128,H,W]
int st_refin(const void* f, const void* c1, const void* c2, const void* lg0, const void* lg1, const void* d, void* o1, void* o2, int ff, int fd, int fo1, int fo2, float sf, float sd, float so1, float so2, const void* wt, int N, int sms, cudaStream_t st);
// U-Net fusion of level 0 / 1: z0 [N,128,H,W], z1 [N,128 | 256,H/2,W/2] -> [N,128,H,W]
int st_ufuse(int level, const void* z0, const void* z1, void* out, int f0, int f1, int fo, float s0, float s1, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st);
// recurrent unit: h = state [N,128,H,W] in s8 C/32 with the step 1 / 127 (o2 of st_refin with fo2 = I8C32, so2 = 127), x = features [N,128,H,W] (fp16 HWC or int8 C/32) -> new state [N,128,H,W]
int st_gru(const void* h, const void* x, void* out, int fx, int fo, float sx, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st);
// the same for weights with two zeros in every four consecutive inputs (other weight stream: st_weight_bytes(ST_GRU, 1) bytes); features x in int8 C/32 only
int st_gru_sparse(const void* h, const void* x, void* out, int fx, int fo, float sx, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st);
// residual block of the U-Net at level 0: x [N,128,H,W] -> [N,128,H,W]
int st_res(const void* x, void* out, int fx, int fo, float sx, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st);
// gated fusion of the transformer's output a and the pyramid b (first N images) -> at ws: s8 [N,64,H,W] C/32, then one fp32 step per cell
int st_ff(const void* a, const void* b, int fa, int fb, float sa, float sb, const void* wt, void* ws, int N, int sms, cudaStream_t st);
// st_ff and st_head8 for 3 x 3 weights with two zeros in every four consecutive inputs (tail_sparse_layers.cuh): the same tensors and work space, other weight stream. st_sparse_weight_bytes: bytes of the whole stream of a node
// of kind 8 or of kind 9 with hs = 1 in this form (0: other kinds)
int st_ff_sparse(const void* a, const void* b, int fa, int fb, float sa, float sb, const void* wt, void* ws, int N, int sms, cudaStream_t st);
int st_head_sparse(const void* look, const void* state, const void* guide, void* o4, void* logits, int fx, int fs, float sx, float ss, const void* wt, void* ws, int N, int sms, cudaStream_t st);
int st_sparse_weight_bytes(int kind, int hs);
// input side of the refiner with the disparity features (from the disparity [N,1,H,W], fp16 plane) and the 3 x 3 layer behind the concatenation -> [N,128,H,W] as Q8S2, state tanh(ctx) in s8 C/32
int st_cat(const void* f, const void* c1, const void* c2, const void* lg0, const void* lg1, const void* disp, void* out, void* state, int ff, float sf, const float* sfp, int fo, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st);        // sfp: steps per cell of f (ff = 5)
// verification stage and up-sampling head: look [N,61,H,W], state [N,128,H,W], guide [N,64,H,W] (fp16 HWC8 or int8 C/32 each) -> o4 [N,4,H,W] fp16 planes, logits [N,64,H,W] fp16 HWC
int st_head(const void* look, const void* state, const void* guide, void* o4, void* logits, int fx, int fs, int fg, float sx, float ss, float sg, const void* wt, void* ws, int N, int sms, cudaStream_t st);
int st_catf(const void* a, const void* b, const void* c1, const void* c2, const void* lg0, const void* lg1, const void* disp, void* out, void* state, int fa, int fb, float sa, float sb, int fo, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st, int sparse);        // fo = 1, 3: out = the 256 channels in front of the 3 x 3 layer as a normal tensor; sparse: st_ff_sparse for the fusion
// the two attention blocks of the refiner's coarsest level: x [N,256,7,16] -> out (int8 C/32, scale si, so = 1 / scale, or fp16 HWC8)
int st_l3(const void* x, void* out, int fi, int fo, float si, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st);
// last layers of the update heads: h1, h2 [N,128,H,W] (int8 C/32 or fp16 HWC8) -> o0 = max(d0 + V1 h1, 0), o1, o2 = l0, l1 + V2 h2 (fp16 planes)
int st_upd(const void* h1, const void* h2, const void* d0, const void* l0, const void* l1, void* o0, void* o1, void* o2, int f1, int f2, float s1, float s2, const void* wt, void* ws, int N, int sms, cudaStream_t st);
// residual block with 64 channels, x [N,64,H,W] (H x W = 56 x 128 or 28 x 64) -> y, and its 2 x 2 average yp (nullptr: none); so, sp = 1 / scale
int st_rb(const void* x, void* y, void* yp, int fx, int fy, int fp, float s, float so, float sp, const void* wt, void* ws, int N, int H, int sms, cudaStream_t st);
size_t st_rb_workspace_bytes(int N, int H);
// the same for 3 x 3 weights with two zeros in every four consecutive inputs (other weight stream: st_rb_sparse_weight_bytes() bytes); same work space
int st_rb_sparse(const void* x, void* y, void* yp, int fx, int fy, int fp, float s, float so, float sp, const void* wt, void* ws, int N, int H, int sms, cudaStream_t st);
int st_rb_sparse_weight_bytes();
// verification stage and up-sampling head (as st_head) with one step per tensor for the hidden values (other weight stream: st_weight_bytes(ST_HEAD, 1) bytes); the guide in fp16 HWC8
// two = 1 / 2 / 3: two values per cell (the logits have 144 / 160 / 176 channels: tail_plugin.cpp); weight stream: st_weight_bytes(ST_HEAD, 2 / 3 / 4) bytes
int st_head8(const void* look, const void* state, const void* guide, void* o4, void* logits, int fx, int fs, float sx, float ss, const void* wt, void* ws, int N, int sms, cudaStream_t st, int two);
size_t st_head8_workspace_bytes(int N);
// 1 x 1 branch of the residual blocks with 128 channels: o = y + W2 relu(W1 x + b1) + b2, x, y [N,128,H,W] (H x W = 56 x 128 or 28 x 64), op = 2 x 2 average of o (nullptr: none); f = format of all tensors
int st_skip(const void* x, const void* y, void* o, void* op, int f, float sx, float sy, float so, float sp, const void* wt, void* ws, int N, int H, int sms, cudaStream_t st);
size_t st_skip_workspace_bytes(int N, int H);
// the entry points that depend on the number of rows, for the plugin: st_api() = 56 rows, st_api_r72() = 72 rows (rows.h)
struct StApi { decltype(&st_init) init; decltype(&st_weight_bytes) weight_bytes; decltype(&st_workspace_bytes) workspace_bytes; decltype(&st_refin) refin; decltype(&st_ufuse) ufuse; decltype(&st_gru) gru; decltype(&st_gru_sparse) gru_sparse; decltype(&st_res) res; decltype(&st_cat) cat; decltype(&st_head) head; decltype(&st_catf) catf; decltype(&st_l3) l3; decltype(&st_upd) upd; decltype(&st_rb) rb; decltype(&st_rb_workspace_bytes) rb_workspace_bytes; decltype(&st_rb_sparse) rb_sparse; decltype(&st_head8) head8; decltype(&st_head8_workspace_bytes) head8_workspace_bytes; decltype(&st_head_sparse) head_sparse; decltype(&st_skip) skip; decltype(&st_skip_workspace_bytes) skip_workspace_bytes; };
const StApi* st_api();
}
