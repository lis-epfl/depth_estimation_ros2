// Two CUDA kernels for networks with a second matching hypothesis and a verification stage.
//   SphMatch2  the matching stage (layer norm, scores, optimal transport), both read-outs, the 2 x 18 cost samples and every derived input channel
//   SphLook    the cost samples around an intermediate disparity and its local shape (the "second look")
// Input of both: the transformer output, 2 * B views (B left, then B right), 64 channels, H x W cells.
#pragma once
#include <cuda_runtime.h>

enum SphFormat { SPH_LINEAR = 0, SPH_CHW16 = 1, SPH_CHW32 = 2 };          // layout of a 4-D tensor (HWC8 with at most 16 channels = CHW16)
enum SphType { SPH_HALF = 0, SPH_INT8 = 1, SPH_FLOAT = 2 };

struct SphNorm {
  float gamma[64], beta[64];          // layer norm
  float eps;
  float in_scale;                     // INT8 input: real value = scale * q
};

struct SphMatch2Args {
  const void* in;
  void *disp0, *conf0, *occ0;         // [B,1,H,W] FP16 linear: disparity (cells), its 5-tap mass, visibility
  void *corr1, *corr2;                // mode 0: [B,9,H,W] FP16, cost samples at disp0 (fine / coarse level)
  void *disp2, *mass2;                // [B,1,H,W] FP16 linear: best match outside +-2 columns of the first, its 5-tap mass
  void* ex;                           // mode 0: 23 channels (padded to 32); mode 1: 64 channels = local_inputs (41) + the 23
  float* work;                        // mode 1: B * H * W floats of scratch memory (the disparity in FP32)
  int B, H;
  int iters;                          // optimal transport passes, >= 2
  int mode;                           // 0 / 1
  int literal;                        // 0: centroid around the arg-max column; 1: (sum w j + 1e-4) / (sum w + 1e-4) as in the original code, which shifts by 1e-4 * column / mass
  int corr_format;                    // SPH_LINEAR or SPH_CHW16
  float corr_scale;                   // factor on corr1 / corr2 (1 = the raw scores)
  int ex_type, ex_format;             // SPH_INT8 + SPH_CHW32 | SPH_HALF + SPH_CHW16 | SPH_HALF + SPH_LINEAR
  float ex_scale;                     // INT8: real value = scale * q (1 / 127 for the range [-1, 1])
  SphNorm n;
};

struct SphLookArgs {
  const void* in;
  const void *d1, *disp0;             // [B,1,H,W] FP16 linear, cells
  void* re;                           // 36 channels (INT8 C/32: padded to 64, FP16 C/16: to 48)
  // joint form (ex != 0): 61 channels = [the 36, the 23 channels ex of SphMatch2, tanh(l0 / 3), tanh(l1 / 3)]: the whole input of a verification stage, one convolution
  const void* ex;                     // [B,23,H,W] in the type and layout of re
  const void *l0, *l1;                // [B,1,H,W] FP16 linear: logits of confidence and visibility
  float ex_scale;
  int B, H;
  int re_type, re_format; float re_scale;
  SphNorm n;
};

// 0 = launched; other = error (unsupported size / format, CUDA error). They only launch kernels on the stream.
int sph_match2_launch(const SphMatch2Args& a, int W, int in_type, int in_format, cudaStream_t stream);
int sph_look_launch(const SphLookArgs& a, int W, int in_type, int in_format, cudaStream_t stream);
// host-side function attributes (dynamic shared memory limit); W = 0: every width of the library. Call before the first launch / capture
int sph_match2_prepare(int W);
int sph_look_prepare(int W);
