// Launches of the U-Net fusions: 1 x 1 convolution of the coarse level (up_conv, before the bilinear x 2: both are linear), then the gated fusion
#include "tail_fusion.cuh"
namespace sa {
template <int FI, int CI, int CO>
__global__ __launch_bounds__(128) void k_lint(const void* in, void* out, float si, const uint4* wt, int HW) {
  const int t = threadIdx.x & 31, u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), img = u / (HW / 16), pos = (u % (HW / 16)) * 16;
  uint32_t a[1][CI][2]; const half2 s2 = hc2(si);
  UNROLL for (int hf = 0; hf < 2; ++hf) {
    const char* p = Word<FI>::template at<CI>(in, img, HW, pos + 8 * hf + (t >> 2), t & 3);
    UNROLL for (int g = 0; g < CI / 2; ++g) {
      if constexpr (FI == I8C32) { const uint32_t b = *reinterpret_cast<const uint32_t*>(p + Word<FI>::off(g, HW)) ^ 0x80808080u; a[0][2 * g][hf] = u2(__hmul2(i8_lo(b), s2)); a[0][2 * g + 1][hf] = u2(__hmul2(i8_hi(b), s2)); }
      else { const uint2 v = *reinterpret_cast<const uint2*>(p + Word<FI>::off(g, HW)); a[0][2 * g][hf] = v.x; a[0][2 * g + 1][hf] = v.y; }
    }
  }
  WS s{wt + t, t, 0}; float o[1][CO][4]; linear<CI, CO>(a, s, o); tstore<CO>(out, img, HW, pos, t, o[0], 0); tstore<CO>(out, img, HW, pos + 8, t, o[0], 1);
}
}  // namespace sa
#include "tail.h"
using namespace sa;
constexpr size_t SH_F = static_cast<size_t>(ST_SHARED_GROUPS(UW1 + ST_W, UEND)) * 512; constexpr int n_lin(int ci, int co) { return 1 + (ci / 16) * (co / 16); }
int st_fuse_weight_bytes(int level) { return (n_lin(level ? 256 : 128, 128) + UEND) * 512; }
int st_fuse_init() {
  cudaError_t e = cudaSuccess; auto lim = [&](auto* k) { if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SH_F)); };
  lim(k_ufuse<I8C32, ROWS0, 128>); lim(k_ufuse<I8C32, ROWS1, 64>); lim(k_ufuse<F16HWC, ROWS0, 128>); lim(k_ufuse<F16HWC, ROWS1, 64>); lim(k_ufuse<Q8S, ROWS0, 128>); return static_cast<int>(e);
}
int st_fuse_go(int level, const void* z0, const void* z1, void* out, int f0, int f1, int fo, float s0, float s1, float so, const void* wt, void* ws, int N, int sms, cudaStream_t st) {
  const uint4 *w = static_cast<const uint4*>(wt), *t = static_cast<const uint4*>(ws); const int HW = level ? ROWS2 * 32 : ROWS1 * 64, nb = (N * HW / 16 + 3) / 4; if ((N * HW / 16) % 4 || (f1 != I8C32 && f1 != F16HWC) || (f0 != I8C32 && f0 != F16HWC)) return -1;
  if (level) { if (f1 == I8C32) k_lint<I8C32, 32, 16><<<nb, 128, 0, st>>>(z1, ws, s1, w, HW); else k_lint<F16HWC, 32, 16><<<nb, 128, 0, st>>>(z1, ws, s1, w, HW); }
  else { if (f1 == I8C32) k_lint<I8C32, 16, 16><<<nb, 128, 0, st>>>(z1, ws, s1, w, HW); else k_lint<F16HWC, 16, 16><<<nb, 128, 0, st>>>(z1, ws, s1, w, HW); }
  if (const cudaError_t e = cudaGetLastError()) return static_cast<int>(e);
  w += n_lin(level ? 256 : 128, 128) * 32;
  if (level) { if (fo == I8C32) k_ufuse<I8C32, ROWS1, 64><<<sms, 32 * ST_W, SH_F, st>>>(z0, t, out, f0, s0, so, w, N); else k_ufuse<F16HWC, ROWS1, 64><<<sms, 32 * ST_W, SH_F, st>>>(z0, t, out, f0, s0, so, w, N); }
  else { if (fo == Q8S) k_ufuse<Q8S, ROWS0, 128><<<sms, 32 * ST_W, SH_F, st>>>(z0, t, out, f0, s0, 1.f, w, N); else if (fo == I8C32) k_ufuse<I8C32, ROWS0, 128><<<sms, 32 * ST_W, SH_F, st>>>(z0, t, out, f0, s0, so, w, N); else k_ufuse<F16HWC, ROWS0, 128><<<sms, 32 * ST_W, SH_F, st>>>(z0, t, out, f0, s0, so, w, N); }
  return static_cast<int>(cudaGetLastError());
}
