// Launches of the attention blocks of the refiner's coarsest level (tail_coarse_attention.cuh)
#include "tail_coarse_attention.cuh"
#include "tail.h"
using namespace sa;
constexpr size_t LSA = static_cast<size_t>(LA::SH) * 512, LSF = static_cast<size_t>(ST_SHARED_GROUPS(LF::WC + SG_W, LF::END)) * 512; constexpr int LBL = 2 * LA::END + LF::END;          // groups of a block
int st_l3_init() {
  int f = static_cast<int>(cudaFuncSetAttribute(k_l3a<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(LSA))); auto lim = [&](auto k) { if (!f) f = static_cast<int>(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(LSF))); };
  lim(k_l3f<Q8S>); lim(k_l3f<I8C32>); lim(k_l3f<F16HWC>); return f;
}
int st_l3_weight_bytes() { return 2 * LBL * 512; }
// x of the second block (s8 + steps) | x of the first one (fp16 inputs only) | the two parts of a projection
size_t st_l3_workspace_bytes(int N) { return static_cast<size_t>(N) * (2 * (L3N * 256 + L3S) + L3G * 512 * 16); }
extern "C" int st_l3(const void* x, void* out, int fi, int fo, float si, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  char* p = static_cast<char*>(ws); char* q1 = p; float* s1 = reinterpret_cast<float*>(p + static_cast<size_t>(N) * L3N * 256); p += static_cast<size_t>(N) * (L3N * 256 + L3S);
  char* q0 = p; float* s0 = reinterpret_cast<float*>(p + static_cast<size_t>(N) * L3N * 256); p += static_cast<size_t>(N) * (L3N * 256 + L3S); uint4* part = reinterpret_cast<uint4*>(p);
  const uint4* w = static_cast<const uint4*>(wt); const int g = sms < N * L3H ? sms : N * L3H; if (g * SG_W < N * L3H) return -1; const char* a = static_cast<const char*>(x); const float* sa_ = nullptr;
  if (fi == F16HWC) { k_l3q<0><<<N * L3N / 32, 128, 0, st>>>(x, q0, s0); a = q0; sa_ = s0; }
  k_l3a<0><<<2 * N, L3T, LSA, st>>>(a, sa_, si, part, w); k_l3f<Q8S><<<g, 256, LSF, st>>>(a, sa_, si, part, q1, s1, 1.f, w + 2 * LA::END * 32, N); w += LBL * 32;
  k_l3a<0><<<2 * N, L3T, LSA, st>>>(q1, s1, 1.f, part, w); w += 2 * LA::END * 32;
  if (fo == I8C32) k_l3f<I8C32><<<g, 256, LSF, st>>>(q1, s1, 1.f, part, static_cast<char*>(out), nullptr, so, w, N); else k_l3f<F16HWC><<<g, 256, LSF, st>>>(q1, s1, 1.f, part, static_cast<char*>(out), nullptr, 1.f, w, N);
  return static_cast<int>(cudaGetLastError());
}
