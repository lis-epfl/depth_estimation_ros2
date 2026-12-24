// Launch of the update heads' last layers (tail_update_heads.cuh)
#include "tail_update_heads.cuh"
#include "tail.h"
using namespace sa;
constexpr int KH = ROWS0, KW = 128, KB_ = 32 * SG_W; constexpr size_t SK = static_cast<size_t>(ST_SHARED_GROUPS(UP::WC + SG_W, UP::END)) * 512;
int st_upd_init() { return static_cast<int>(cudaFuncSetAttribute(k_upd<KH, KW>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SK))); }
int st_upd_weight_bytes() { return UP::END * 512; }
size_t st_upd_workspace_bytes(int N) { return static_cast<size_t>(N) * KH * KW * 256 + 512; }          // only for fp16 inputs: their 8-bit forms and largest values
extern "C" int st_upd(const void* h1, const void* h2_, const void* d0, const void* l0, const void* l1, void* o0, void* o1, void* o2, int f1, int f2, float s1, float s2, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const size_t n = static_cast<size_t>(N) * KH * KW; const void* x[2] = {h1, h2_}; const int f[2] = {f1, f2}; const int* m[2] = {nullptr, nullptr}; char* p = static_cast<char*>(ws); int* mx = reinterpret_cast<int*>(p + 256 * n);
  for (int i = 0; i < 2; ++i) if (f[i] == F16HWC) {
    k_rb_zero<0><<<1, 32, 0, st>>>(mx + i); k_rb_max<0><<<256, 256, 0, st>>>(static_cast<const half2*>(x[i]), mx + i, static_cast<int>(64 * n)); k_up_q<KH, KW><<<static_cast<unsigned>(n / 32), 128, 0, st>>>(x[i], mx + i, p + 128 * n * i); x[i] = p + 128 * n * i; m[i] = mx + i;
  }
  k_upd<KH, KW><<<sms, KB_, SK, st>>>(static_cast<const char*>(x[0]), static_cast<const char*>(x[1]), s1, s2, m[0], m[1], static_cast<const half*>(d0), static_cast<const half*>(l0), static_cast<const half*>(l1), static_cast<half*>(o0), static_cast<half*>(o1), static_cast<half*>(o2), static_cast<const uint4*>(wt), N);
  return static_cast<int>(cudaGetLastError());
}
