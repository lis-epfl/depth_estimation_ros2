// Launches of the int8 fusions (attention_fuse8.h)
#include "attention_fuse8.h"
#include "attention_units.h"
using namespace sf;
#define W(p) static_cast<const uint4*>(p)
static int q_sms() { static int n = 0; if (!n) { int d = 0; cudaGetDevice(&d); cudaDeviceProp p; if (cudaGetDeviceProperties(&p, d)) return 0; n = p.multiProcessorCount; } return n; }
template <int R, int H, int Wd> static int qi() { const int r = cudaFuncSetAttribute(q_fuse<I8, R, H, Wd>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q_END); return r ? r : cudaFuncSetAttribute(q_fuse<F16H, R, H, Wd>, cudaFuncAttributeMaxDynamicSharedMemorySize, Q_END); }
int sfu_q_init() { int r = q_sms() ? 0 : 1; r = r ? r : qi<2, ROWS0, 128>(); r = r ? r : qi<4, ROWS0, 128>(); r = r ? r : qi<2, ROWS1, 64>(); return r ? r : qi<4, ROWS1, 64>(); }
int sfu_qfuse(int H, int R, const void* z0, const void* t, const void* rng, void* out, int fo, float s0, float so, const void* w, int N, int nr, cudaStream_t st) {
#define Q_(R, H, WD) if (fo) q_fuse<I8, R, H, WD><<<q_sms(), 32 * QW, Q_END, st>>>(z0, t, static_cast<const float*>(rng), out, s0, so, W(w), N, nr); else q_fuse<F16H, R, H, WD><<<q_sms(), 32 * QW, Q_END, st>>>(z0, t, static_cast<const float*>(rng), out, s0, so, W(w), N, nr)
  if (H == ROWS0) { if (R == 2) { Q_(2, ROWS0, 128); } else { Q_(4, ROWS0, 128); } } else { if (R == 2) { Q_(2, ROWS1, 64); } else { Q_(4, ROWS1, 64); } }
  return static_cast<int>(cudaGetLastError());
}
// returns the number of range values (one per warp) in *nr
int sfu_qlin(int CI, const void* in, void* out, void* rng, int fi, float si, float U, const void* w, int N, int H, int Wc, int* nr, cudaStream_t st) {
  float* r = static_cast<float*>(rng);
  if (CI == 64) { const int nb = N * H * Wc / 32 / 4; *nr = 4 * nb; if (fi) q_lin<I8, 2, 8, 8><<<nb, 128, 0, st>>>(in, out, r, si, U, W(w), H, Wc); else q_lin<F16H, 2, 8, 8><<<nb, 128, 0, st>>>(in, out, r, si, U, W(w), H, Wc); }
  else { const int nb = N * H * Wc / 16 / 4; *nr = 4 * nb; if (fi) q_lin<I8, 1, 16, 8><<<nb, 128, 0, st>>>(in, out, r, si, U, W(w), H, Wc); else q_lin<F16H, 1, 16, 8><<<nb, 128, 0, st>>>(in, out, r, si, U, W(w), H, Wc); }
  return static_cast<int>(cudaGetLastError());
}
