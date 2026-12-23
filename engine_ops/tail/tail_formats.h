// Tensor access of the kernels
//   F16HWC  [N][H][W][C] fp16                = TensorRT kHWC8 (C a multiple of 8)
//   I8C32   [N][C/32][H][W][32] int8         = TensorRT kCHW32, value = q * scale
//   F16T    internal: [N][H][W][4][C/8] pairs of fp16: pair j of all channel blocks side by side, so that the thread that owns (cell, j) of
//           the tensor-core layout reads and writes its values with 128-bit accesses, a warp 8 cells without gaps
// All functions work on 8 tokens = one row half hf of one group: z[c][2 hf], z[c][2 hf + 1] = channels 8c + 2j, 8c + 2j + 1 of token tid / 4, j = tid % 4
#pragma once
#include "tail_device.h"
#include "tail.h"

namespace sa {

// ---- internal tensors (F16T)
DFI const uint4* tcell(const void* p, int CB, int img, int HW, int cell, int j) { return reinterpret_cast<const uint4*>(p) + ((static_cast<long long>(img) * HW + cell) * 4 + j) * (CB / 4); }
template <int CB>
DFI void tstore(void* p, int img, int HW, int pos, int t, const float (&z)[CB][4], int hf) {
  uint4* q = const_cast<uint4*>(tcell(p, CB, img, HW, pos + (t >> 2), t & 3));
  UNROLL for (int c = 0; c < CB; c += 4) stw(q + c / 4, pk(z[c][2 * hf], z[c][2 * hf + 1]), pk(z[c + 1][2 * hf], z[c + 1][2 * hf + 1]), pk(z[c + 2][2 * hf], z[c + 2][2 * hf + 1]), pk(z[c + 3][2 * hf], z[c + 3][2 * hf + 1]));
}
DFI void madd(uint32_t v, float w, float& a, float& b) { float x, y; upk(v, x, y); a = fmaf(w, x, a); b = fmaf(w, y, b); }

}  // namespace sa
