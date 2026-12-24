// Launches of the tail kernels (all return a cudaError_t or -1); so = 1 / scale of the outputs
#ifndef SR_TG
#define SR_TG 1
#endif
#include "tail_refiner_input.cuh"
#include "tail.h"
using namespace sa;
constexpr size_t SH_R = static_cast<size_t>(ST_SHARED_GROUPS(RL::C1 + SR_W, RL::END)) * 512;
int st_gru_sparse_init(); int st_gru_sparse_weight_bytes(); int st_gru_init(); int st_gru_weight_bytes(int kind); size_t st_gru_workspace_bytes(int kind, int N);
int st_head8_init(); int st_head8_weight_bytes(int two); int st_head_init(); int st_head_weight_bytes(); size_t st_head_workspace_bytes(int N);
int st_ff_init(); int st_ff_weight_bytes(); size_t st_ff_workspace_bytes(int N); int st_sparse_init(); int st_ff_sparse_weight_bytes(); int st_head_sparse_weight_bytes();
int st_cat_init(); int st_cat_weight_bytes(int plain); size_t st_cat_workspace_bytes(int N);
int st_rb_init(); int st_rb_weight_bytes(); int st_rb_sparse_init();
int st_skip_init(); int st_skip_weight_bytes();
int st_upd_init(); int st_upd_weight_bytes(); size_t st_upd_workspace_bytes(int N);
int st_l3_init(); int st_l3_weight_bytes(); size_t st_l3_workspace_bytes(int N);
int st_fuse_init(); int st_fuse_go(int level, const void* z0, const void* z1, void* out, int f0, int f1, int fo, float s0, float s1, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st); int st_fuse_weight_bytes(int level);
extern "C" int st_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SH_R)); };
  lim(k_refin<I8C32, I8C32, ROWS0, 128>); lim(k_refin<I8C32, F16HWC, ROWS0, 128>); lim(k_refin<F16HWC, I8C32, ROWS0, 128>); lim(k_refin<F16HWC, F16HWC, ROWS0, 128>);
  if (e != cudaSuccess) return static_cast<int>(e); int f = st_fuse_init(); if (!f) f = st_gru_init(); if (!f) f = st_gru_sparse_init(); if (!f) f = st_ff_init(); if (!f) f = st_head_init(); if (!f) f = st_head8_init(); if (!f) f = st_rb_init(); if (!f) f = st_rb_sparse_init(); if (!f) f = st_upd_init(); if (!f) f = st_l3_init(); if (!f) f = st_skip_init(); if (!f) f = st_sparse_init(); return f ? f : st_cat_init();
}
extern "C" int st_weight_bytes(int kind, int plain) { return kind == ST_REFIN ? RL::END * 512 : kind == ST_UFUSE0 ? st_fuse_weight_bytes(0) : kind == ST_UFUSE1 ? st_fuse_weight_bytes(1) : kind == ST_GRU && plain ? st_gru_sparse_weight_bytes() : kind == ST_GRU || kind == ST_RES ? st_gru_weight_bytes(kind) : kind == ST_CAT ? st_cat_weight_bytes(plain) : kind == ST_CATF ? st_ff_weight_bytes() + st_cat_weight_bytes(plain) : kind == ST_HEAD ? (plain ? st_head8_weight_bytes(plain - 1) : st_head_weight_bytes()) : kind == ST_RB ? st_rb_weight_bytes() : kind == ST_UPD ? st_upd_weight_bytes() : kind == ST_L3 ? st_l3_weight_bytes() : kind == ST_SKIP ? st_skip_weight_bytes() : 0; }
extern "C" int st_sparse_weight_bytes(int kind, int hs) { return kind == ST_CATF ? st_ff_sparse_weight_bytes() + st_cat_weight_bytes(hs) : kind == ST_HEAD && hs ? st_head_sparse_weight_bytes() : 0; }
extern "C" size_t st_workspace_bytes(int kind, int N) { return kind == ST_UFUSE0 ? static_cast<size_t>(N) * 128 * ROWS1 * 64 * 2 : kind == ST_UFUSE1 ? static_cast<size_t>(N) * 128 * ROWS2 * 32 * 2 : kind == ST_GRU || kind == ST_RES ? st_gru_workspace_bytes(kind, N) : kind == ST_CAT ? st_cat_workspace_bytes(N) : kind == ST_CATF ? st_ff_workspace_bytes(N) + st_cat_workspace_bytes(N) : kind == ST_HEAD ? st_head_workspace_bytes(N) : kind == ST_UPD ? st_upd_workspace_bytes(N) : kind == ST_L3 ? st_l3_workspace_bytes(N) : 0; }
template <int FO, int FT> static int go(const void* f, const half* c1, const half* c2, const half* l0, const half* l1, const void* d, void* o1, void* o2, int ff, int fd, float sf, float sd, float so1, float so2, const uint4* w, int N, int sms, cudaStream_t st) {
  k_refin<FO, FT, ROWS0, 128><<<sms, 32 * SR_W, SH_R, st>>>(f, c1, c2, l0, l1, d, o1, o2, ff, fd, sf, sd, so1, so2, w, N); return static_cast<int>(cudaGetLastError());
}
extern "C" int st_refin(const void* f, const void* c1, const void* c2, const void* lg0, const void* lg1, const void* d, void* o1, void* o2, int ff, int fd, int fo1, int fo2, float sf, float sd, float so1, float so2, const void* wt, int N, int sms, cudaStream_t st) {
  const half *a = static_cast<const half*>(c1), *b = static_cast<const half*>(c2), *l0 = static_cast<const half*>(lg0), *l1 = static_cast<const half*>(lg1); const uint4* w = static_cast<const uint4*>(wt);
#define G_(x, y) if (fo1 == x && fo2 == y) return go<x, y>(f, a, b, l0, l1, d, o1, o2, ff, fd, sf, sd, so1, so2, w, N, sms, st);
  G_(I8C32, I8C32) G_(I8C32, F16HWC) G_(F16HWC, I8C32) G_(F16HWC, F16HWC)
#undef G_
  return -1;
}
extern "C" int st_ufuse(int level, const void* z0, const void* z1, void* out, int f0, int f1, int fo, float s0, float s1, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st) { return st_fuse_go(level, z0, z1, out, f0, f1, fo, s0, s1, so, wt, ws, N, sms, st); }
// kinds 7 and 8 share this: kind 8 = the gated fusion in front (a, b: first N images of the transformer's output and of the pyramid)
extern "C" int st_catf(const void* a, const void* b, const void* c1, const void* c2, const void* lg0, const void* lg1, const void* disp, void* out, void* state, int fa, int fb, float sa_, float sb_, int fo, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st, int sparse) {
  const int e = (sparse ? st_ff_sparse : st_ff)(a, b, fa, fb, sa_, sb_, wt, ws, N, sms, st); if (e) return e; char* p = static_cast<char*>(ws);
  return st_cat(p, c1, c2, lg0, lg1, disp, out, state, Q8S, 1.f, reinterpret_cast<const float*>(p + static_cast<size_t>(N) * ROWS0 * 128 * 64), fo, so, static_cast<const char*>(wt) + (sparse ? st_ff_sparse_weight_bytes() : st_ff_weight_bytes()), p + st_ff_workspace_bytes(N), N, sms, st);
}
extern "C" const StApi* st_api() { static const StApi a{st_init, st_weight_bytes, st_workspace_bytes, st_refin, st_ufuse, st_gru, st_gru_sparse, st_res, st_cat, st_head, st_catf, st_l3, st_upd, st_rb, st_rb_workspace_bytes, st_rb_sparse, st_head8, st_head8_workspace_bytes, st_head_sparse, st_skip, st_skip_workspace_bytes}; return &a; }
