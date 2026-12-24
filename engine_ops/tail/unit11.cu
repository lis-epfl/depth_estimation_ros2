// Launches of the verification stage and the up-sampling head with one step per tensor (tail_verification8.cuh)
#include "tail_verification8.cuh"
#include "tail.h"
using namespace sa;
constexpr int V8H = ROWS0, V8W = 128, V8N = V8H * V8W, V8B = 32 * SG_W, GV1 = V0::END, GV2 = GV1 + V1::END, GV3 = GV2 + V1::END, GV4 = GV3 + V3::END;
constexpr size_t SV8_0 = static_cast<size_t>(ST_SHARED_GROUPS(V0::WC + SG_W, V0::END)) * 512, SV8_1 = static_cast<size_t>(ST_SHARED_GROUPS(V1::WC + SG_W, V1::END)) * 512, SV8_3 = static_cast<size_t>(ST_SHARED_GROUPS(V3::WC + SG_W, V3::END)) * 512, SV8_4 = static_cast<size_t>(ST_SHARED_GROUPS(V4::WC + SG_W, V4::END)) * 512;
int st_head8_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k, size_t n) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(n)); };
  lim(k_v0<V8H, V8W>, SV8_0); lim(k_v1<false, V8H, V8W>, SV8_1); lim(k_v1<true, V8H, V8W>, SV8_1); lim(k_v3<V8H, V8W>, SV8_3); lim(k_v4<V8H, V8W, 8>, SV8_4); lim(k_v4<V8H, V8W, 18>, SV8_4); lim(k_v4<V8H, V8W, 20>, SV8_4); lim(k_v4<V8H, V8W, 22>, SV8_4); return static_cast<int>(e);
}
int st_head8_weight_bytes(int two) { return (GV4 + (two == 3 ? V4E<22>::ALL : two == 2 ? V4E<20>::ALL : two ? V4E<18>::ALL : V4E<8>::ALL)) * 512; }
size_t st_head8_workspace_bytes(int N) { return static_cast<size_t>(N) * V8N * (4 * 64 + 2 * 128); }                 // a, h (then the guide), r, look-up in 8 bit | s', state in 8 bit
extern "C" int st_head8(const void* look, const void* state, const void* guide, void* o4, void* logits, int fx, int fs, float sx, float ss, const void* wt, void* ws, int N, int sms, cudaStream_t st, int two) {
  const size_t n = static_cast<size_t>(N) * V8N; char *a = static_cast<char*>(ws), *h = a + 64 * n, *r = h + 64 * n, *s2 = r + 64 * n, *lq = s2 + 128 * n, *sq = s2; const uint4* w = static_cast<const uint4*>(wt);
  const char *x = static_cast<const char*>(look), *s = static_cast<const char*>(state);
  if (fx != I8C32) { k_v_q<8, V8H, V8W><<<static_cast<int>(n / 32), 128, 0, st>>>(look, lq); x = lq; sx = 1.f / 127.f; }
  if (fs != I8C32) { sq = lq + 64 * n; k_v_q<16, V8H, V8W><<<static_cast<int>(n / 32), 128, 0, st>>>(state, sq); s = sq; ss = 1.f / 127.f; }
  k_v0<V8H, V8W><<<sms, V8B, SV8_0, st>>>(x, sx, s, ss, a, w, N);
  k_v1<false, V8H, V8W><<<sms, V8B, SV8_1, st>>>(a, nullptr, h, w + GV1 * 32, N);
  k_v1<true, V8H, V8W><<<sms, V8B, SV8_1, st>>>(h, a, r, w + GV2 * 32, N);
  k_v3<V8H, V8W><<<sms, V8B, SV8_3, st>>>(r, s, ss, static_cast<const char*>(guide), static_cast<half*>(o4), s2, h, w + GV3 * 32, N);          // the guide in 8 bit takes the place of h
  if (two == 3) k_v4<V8H, V8W, 22><<<sms, V8B, SV8_4, st>>>(s2, h, static_cast<char*>(logits), w + GV4 * 32, N);
  else if (two == 2) k_v4<V8H, V8W, 20><<<sms, V8B, SV8_4, st>>>(s2, h, static_cast<char*>(logits), w + GV4 * 32, N);
  else if (two) k_v4<V8H, V8W, 18><<<sms, V8B, SV8_4, st>>>(s2, h, static_cast<char*>(logits), w + GV4 * 32, N);
  else k_v4<V8H, V8W, 8><<<sms, V8B, SV8_4, st>>>(s2, h, static_cast<char*>(logits), w + GV4 * 32, N);
  return static_cast<int>(cudaGetLastError());
}
