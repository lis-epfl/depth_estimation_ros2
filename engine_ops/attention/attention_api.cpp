// Plain C entry points (attention.h): sizes of the weight streams (the tool that prepares the graph writes them in this order), workspaces, sequences of launches
#include "attention.h"
#include "attention_units.h"
namespace {
constexpr int grp(int blocks) { return (blocks + 15) / 16; }
constexpr int wpv3(int W) { return (ROWS3 * W + 15) / 16; }
constexpr int kv_bytes(int CB, int TP) { return 2 * TP * CB * 256; }
// bytes: groups of 512
constexpr int n_lin(int ci, int co) { return (grp(co / 8) + (ci / 16) * (co / 16)) * 512; }
constexpr int n_mlp(int i, int h, int o) { return (grp((o + h) / 8) + (i / 16) * (h / 16) + (h / 16) * (o / 16)) * 512; }
constexpr int n_fus(int c) { return n_mlp(2 * c, c, c) + n_mlp(2 * c, 2 * c, c); }
constexpr int n_kv(int c) { return (grp(c / 8) + 2 * (c / 16) * (c / 16)) * 512; }
constexpr int n_blk(int c) { return 2 * (n_kv(c) + 2 * (c / 16) * (c / 16) * 512 + n_mlp(c, c, c)); }
constexpr int O_E1 = 0, O_E2 = O_E1 + n_lin(64, 64) + n_fus(64) + n_blk(64), O_G0 = O_E2 + n_lin(64, 128) + n_fus(128) + n_blk(128), O_G1 = O_G0 + n_lin(128, 128) + n_fus(128) + n_kv(128),
              O_D2 = O_G0 + n_lin(128, 128) + n_fus(128) + 4 * n_blk(128) + n_lin(128, 128), O_D1 = O_D2 + n_fus(128) + n_blk(128) + n_lin(128, 64), O_TOP = O_D1 + n_fus(64) + n_blk(64) + n_lin(64, 64), O_END = O_TOP + n_fus(64);
constexpr int N_P3 = 2 * (ROWS3 > 8 ? 7 : 6) * 512 + 4 * (n_blk(128) / 2);
size_t al(size_t x) { return (x + 511) & ~size_t(511); }
const char* at(const void* p, size_t o) { return static_cast<const char*>(p) + o; }
size_t rng_bytes(int N) { return al(static_cast<size_t>(N) * ROWS1 * 8 * 4); }              // ranges of a coarse tensor: at most one float per 8 cells of level 1
// 64-channel fusions with an int8 fine input: first matrices in int8 (attention_fuse8.h; the error is far below the rounding of the int8 tensors)
}  // namespace
#define RUN(bit, call) do { if (mask & (1 << (bit))) { const int r_ = call; if (r_) return r_; } } while (0)
extern "C" {
int sf_init() { int r = sfu_g_init(); r = r ? r : sfu_p_init(); return r ? r : sfu_q_init(); }
int sf_mrt_weight_bytes() { return O_END; }
int sf_pyr3_weight_bytes() { return N_P3; }
int sf_pyr23_weight_bytes() { return N_P3 + 2 * n_lin(128, 128) + n_fus(128); }
int sf_fuse_weight_bytes(int level) { return (level == 1 ? n_lin(128, 64) : n_lin(64, 64)) + n_fus(64); }
// t1e, t1u, t2e, t2u, t3u (fp16), two states of level 3 (fp32), two sets of keys / values
size_t sf_mrt_workspace_bytes(int N, int W1, int W2, int W3) { const size_t n = N; return 2 * al(n * 64 * ROWS1 * W1 * 2) + al(n * 128 * ROWS2 * W2 * 2) + al(n * 64 * ROWS2 * W2 * 2) + al(n * 128 * ROWS3 * W3 * 2) + 2 * al(n * wpv3(W3) * 16 * 128 * 4) + 2 * al(n * kv_bytes(16, wpv3(W3))) + rng_bytes(N); }
size_t sf_fuse_workspace_bytes(int N, int C, int Hc, int Wc) { return al(static_cast<size_t>(N) * C * Hc * Wc * 2) + rng_bytes(N); }
// mask: bit i = run kernel i (E1, E2, G0, G1-G4, D2, D1, TOP).  fi [4] / fo: formats (0 fp16 [N][H][W][C] = TensorRT kHWC8, 1 int8 [N][C/32][H][W][32] = kCHW32), s [4]: scales of the inputs, so: 1 / scale of the output
int sf_mrt(int mask, const void* const* in, void* out, const int* fi, int fo, const float* s, float so, const void* w, void* ws, int N, int W1, int W2, int W3, cudaStream_t st) {
  if (!((W1 == 64 && W2 == 32) || (W1 == 32 && W2 == 16) || (W1 == 64 && W2 == 16)) || W3 * 2 != W2 || N % 2) return -1;
  const size_t n = N; const int P = N / 2; char* b = static_cast<char*>(ws); void *zs[2], *kv[2];
  void* t1e = b; b += al(n * 64 * ROWS1 * W1 * 2); void* t1u = b; b += al(n * 64 * ROWS1 * W1 * 2); void* t2e = b; b += al(n * 128 * ROWS2 * W2 * 2); void* t2u = b; b += al(n * 64 * ROWS2 * W2 * 2); void* t3u = b; b += al(n * 128 * ROWS3 * W3 * 2);
  for (void*& p : zs) { p = b; b += al(n * wpv3(W3) * 16 * 128 * 4); } for (void*& p : kv) { p = b; b += al(n * kv_bytes(16, wpv3(W3))); }
  void* rng = b; const bool q = fi[0] == 1; const float U = q && fo == 1 ? so / 255.f : 1.f; int nr = P * ROWS1 * 2 * (W1 / 32);      // int8 path of the last fusion: unit and range of its coarse input (ranges: one per warp of D1)
  RUN(0, sfu_e1(W1, in[0], in[1], t1e, fi[0], fi[1], s[0], s[1], at(w, O_E1), P, st));
  RUN(1, sfu_e2(W1, W2, t1e, in[2], t2e, fi[2], s[2], at(w, O_E2), P, st));
  RUN(2, sfu_g0(W3, t2e, in[3], zs[0], kv[0], fi[3], s[3], at(w, O_G0), N, st));
  for (int i = 0; i < 4; ++i) RUN(3 + i, sfu_g1(W3, i == 3, zs[i & 1], kv[i & 1], i == 3 ? t3u : zs[1 - (i & 1)], kv[1 - (i & 1)], at(w, O_G1 + static_cast<size_t>(i) * n_blk(128)), N, st));
  RUN(7, sfu_d2(W2, t2e, t3u, t2u, at(w, O_D2), P, st));
  if (q) {
    RUN(8, sfu_d1r(W1, W2, t1e, t2u, t1u, rng, U, at(w, O_D1), P, &nr, st));
    RUN(9, sfu_qfuse(ROWS0, 128 / W1, in[0], t1u, rng, out, fo, s[0], so, at(w, O_TOP), N, nr, st));
  } else {
    RUN(8, sfu_d1(W1, W2, t1e, t2u, t1u, at(w, O_D1), P, st));
    RUN(9, sfu_fuse(64, 128 / W1, in[0], t1u, out, fi[0], fo, s[0], so, at(w, O_TOP), N, ROWS0, 128, st));
  }
  return 0;
}
int sf_pyr3(const void* in, void* z3, void* t3, int fi, int fo, float si, float so, const void* w, int N, int W, cudaStream_t st) { return sfu_pyr3(W, in, z3, t3, fi, fo, si, so, w, N, st); }      // t3 = nullptr: the attention blocks alone
// output of enc2 [N,128,14,2 W] -> level-3 output z3 [N,128,7,W] and the fusion of level 2 [N,128,14,2 W]
int sf_pyr23(int mask, const void* z0, void* z3, void* out, int f0, int f3, int fo, float s0, float s3, float so, const void* w, void* ws, int N, int W, cudaStream_t st) {
  RUN(0, sfu_pyr3(W, z0, z3, ws, f0, f3, s0, s3, w, N, st));
  RUN(1, sfu_fuse(128, 2, z0, ws, out, f0, fo, s0, so, at(w, N_P3 + 2 * n_lin(128, 128)), N, ROWS2, 2 * W, st));
  return 0;
}
// level 0: 64 channels at 56 x 128, coarse 64 channels at 28 x 64;  level 1: 64 channels at 28 x 64, coarse 128 channels at 14 x Wc
int sf_fuse(int mask, int level, const void* z0, const void* z1, void* out, int f0, int f1, int fo, float s0, float s1, float so, const void* w, void* ws, int N, int Wc, cudaStream_t st) {
  const int CI = level ? 128 : 64, H = level ? ROWS2 : ROWS1;
  if (f0 == 1) {
    void* rng = const_cast<char*>(at(ws, al(static_cast<size_t>(N) * 64 * H * Wc * 2))); int nr = N * H * Wc / (level ? 16 : 32);
    RUN(0, sfu_qlin(CI, z1, ws, rng, f1, s1, fo == 1 ? so / 255.f : 1.f, w, N, H, Wc, &nr, st));
    RUN(1, sfu_qfuse(2 * H, level ? 64 / Wc : 2, z0, ws, rng, out, fo, s0, so, at(w, n_lin(CI, 64)), N, nr, st));
    return 0;
  }
  RUN(0, sfu_lin(CI, z1, ws, f1, s1, w, N, H, Wc, st));
  RUN(1, sfu_fuse(64, level ? 64 / Wc : 2, z0, ws, out, f0, fo, s0, so, at(w, n_lin(CI, 64)), N, 2 * H, level ? 64 : 128, st));
  return 0;
}
const SfApi* sf_api() { static const SfApi a{sf_init, sf_mrt_workspace_bytes, sf_fuse_workspace_bytes, sf_mrt, sf_pyr3, sf_pyr23, sf_fuse, sf_pyr3_weight_bytes, sf_pyr23_weight_bytes}; return &a; }
}
