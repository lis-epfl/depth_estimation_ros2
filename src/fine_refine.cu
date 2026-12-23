// depth_estimation_ros2: CUDA inference of the learned fine refinement stage (round 23 "FineRefine2", PyTorch reference
// work/design_r23/p3/fine_refine2.py). It refines F7's per-run disparity on the native 4.4 px/deg fine image pair of every run, after
// sph_d2s and before sph_warp (disp updated in place). The S2M2-derived model weights it runs are CC BY-NC 4.0 (MODEL_LICENSE.md).
//
// Model (per left-reference run, 2.2 px/deg run grid H x W = 224 x 288; fine pair 2H x 2W):
//   encoder   SpaceToDepth(2) of the normalised fine image (rgb: 12 ch; grey: mean of the 3 channels, 4 ch) -> 3x3 conv (zero padding)
//             -> ReLU -> 1x1 conv: features [C] per grid pixel, same weights for the left and the right view
//   matching  K cosines between the left feature at x and the right feature linearly interpolated at x - (d + delta_k),
//             delta_k = linspace(-span, span, K); right features zeroed where vr = 0; computed from J = ceil(2 span) + 2 integer
//             partner columns (dot products, squared norms, neighbour dot products), exactly as FineRefine2.correlation
//   cues      log(|fL|^2 + 1e-4)/4, min(d/16, 4), log1p(d), logit(conf)/4, logit(occ)/4 (clamped to [1e-4, 1-1e-4]), partner column in
//             [-1, 1], cos / sin of the sub-pixel phase of x - d
//   head      'mlp': 1x1 (K+8 -> mid), ReLU, 1x1 (mid -> mid), ReLU, 1x1 (mid -> 2); 'ctx': first layer 3x3; 'dw': 1x1, ReLU, depthwise
//             k x k, 1x1, ReLU, 1x1; 'ctx2' (round 24 FineRefine4 head2): 3x3 (K+8 -> mid), ReLU, 3x3 (mid -> mid), ReLU, 1x1, ReLU, 1x1
//             (zero padding at the grid border everywhere); hidden width mid = 32, or 16 for 'mlp' / 'ctx' / 'ctx2'. ctx2 forms (round 24
//             FineRefine6, weights-file version 2): 3x3 (K+8 -> mid), ReLU, 3x3 (mid -> midb, dilation hdil), ReLU, [head3: 3x3 (midb ->
//             midb), ReLU,] 1x1 (midb -> midb), ReLU, 1x1 (midb -> 2), every 3x3 layer zero-padded (its input = 0 outside the grid);
//             (mid, midb, hdil, head3) = 16/32/1/0, 24/16/1/0, 32/16/1/0, 24/24/1/0, 16/16/2/0, 16/16/1/1, and (round 26) 16/32/2/0
//   output    d' = max(d + sigmoid(o1) * amp * tanh(o0), 0) where vl & finite(d) & !guard, else d unchanged; non-finite d count as 0 in
//             every computation; guard = max - min of d over a gky x gkx window (clipped at the border) > geg * max(max, 1e-3)
//   agg       (optional; round 24 FineRefine4 agg 'soft', work/design_r24/learn/fine_refine4.py; weights file aggk > 0) two more head
//             inputs after the 8 cues (head input K + 10): ca_k = box average over aggk x aggk of cos_k * m / box average of m (m = vl &
//             finite(d); zero padding, i.e. sums clipped to the grid), p = softmax(beta * ca) over the K offsets, cue1 = sum_k p_k delta_k /
//             span, cue2 = max_k p_k; in z slots 22, 23 (the last two: free for K <= 14; one aligned 32-bit store per pixel)
//   lattice   (optional; round 26 FineRefine10 laty / latx, work/design_r26/learn/fine_refine10.py; weights-file version 4) the raw
//             correction gate * delta is computed only at the LATTICE pixels y % ly == 0 && x % lx == 0 (ly, lx in {1, 2, 4}): every
//             3x3 head layer of such a net is dilated by (ly, lx), i.e. it is the SAME head on the sub-sampled z map (zero padding), so
//             features, cues and head run on the compact grid Hc x Wc = H / ly x W / lx. The correction reaches EVERY pixel i with
//             vl & finite(d) through the lattice form of the smoothing (lattice taps only; work/design_r26/learn/plugin_lat.py
//             smooth_lat, phase 0; no usable tap: correction 0), then the no-decrease rule and d' = max(d + c_s, 0) as before. A
//             lattice needs a ctx / ctx2 head without aggregated cues, the smoothing on (smr 1..4) and the edge guard off (it is not
//             evaluated). ly = lx = 1 (every file of versions 1..3): nothing of this, the kernels and outputs as before round 26.
//   S2D block head  (optional; round 26 FineRefine12 sy / sx, work/design_r26/learn/fine_refine10.py; weights-file version 4 with
//             extension float 5 = 2) z of EVERY pixel as without a lattice; the head runs on the compact grid Hc x Wc = H / sy x W / sx
//             of the blocks of sy x sx pixels ((sy, sx) = (2, 2) or (2, 1)). Its first layer is a 3x3 conv on the space-to-depth of z:
//             input channel (iy sx + ix) (K + 8) + c = z channel c of block pixel (iy, ix), i.e. a 3 sy x 3 sx window with stride
//             (sy, sx) on the dense z; zero padding on the COMPACT grid (the blocks outside the image contribute 0). Then the layers
//             of the ctx2 form 16 / 32 on the compact grid: ReLU, 3x3 (16 -> 32), ReLU, 1x1 (32 -> 32), ReLU, 1x1 (32 -> 2 sy sx), output
//             channel (iy sx + ix) 2 + t = (delta, gate) of block pixel (iy, ix). Raw correction gate * amp tanh(delta) at every pixel
//             with vl & finite(d); then the smoothing WITHOUT a lattice (smr 1..3), the no-decrease rule and d' = max(d + c_s, 0) as
//             for a file without a lattice. Needs the smoothing on and the edge guard off (it is not evaluated); no block cues.
//
// Kernels (feature and head kernels persistent: a fixed grid that loops over its work items; weights copied into shared memory once per
// block):
//   frf_feat_kernel<CIN,C,KQ> one block per (run, grid row) at a time, 288 threads: the encoder input rows y-1..y+1 of both views from
//                             the fp16 S2D engine input (lr) into shared memory, the 3x3 conv and the 1x1 conv on the tensor cores
//                             (mma.sync m16n8k16 / m16n8k8, fp16 operands, fp32 accumulation; the 3x3 conv's im2col read straight from
//                             shared memory, its fp32 result converted in registers into the 1x1 conv's operand), right features (fp16)
//                             in shared memory, then one thread per pixel: correlation, cues, guard (all fp32) -> z [runs,H,W,24] fp16
//                             (8 cues, K cosines, zero padding) and a refine flag [runs,H,W] uint8
//   frf_head_kernel<HEAD,DWK,MID> one block per 8 x 32 pixel tile at a time, 256 threads: the z tile (+ halo) in shared memory, the
//                             head's 1x1 / 3x3 convolutions on the tensor cores (ldmatrix operands; layer to layer in registers; z tiles
//                             prefetched with cp.async), dw 3x3: depthwise and h1 folded into one 3x3 conv on the tensor cores
//                             (FRF_DW3_FOLD), dw 5x5 / 7x7: depthwise on the CUDA cores (fp32); the last 1x1 (mid -> 2) in fp32; update of
//                             disp in place. MID = the hidden width (32; 16 for mlp / ctx), from the weights file
//   frf_head2_kernel<MIDA, MIDB, DIL, NL>  ('ctx2' heads: widths of h0 / of the later layers, dilation of h0b, number of 3x3 layers) as
//                             frf_head_kernel, but tiles of 16 x 32 pixels (MIDA 16 with NL 2, and 24 / 16; else 8 x 32), the z tile with
//                             a 2-pixel halo (3 for DIL 2 / NL 3; one buffer, the next tile's copy overlapping the later layers), the first
//                             3x3 layer on the tile + halo into shared memory (fp16, zero outside the grid), for NL 3 the second one likewise
//                             on the tile + 1-pixel halo, the last 3x3 layer from there on the tensor cores, then h1 / h2 / update as above
//   frf_agg_kernel<KA>        (models with aggregated cues only; runs between the two kernels above) one block per strip of 32 x 56
//                             pixels, 128 threads, streaming down the rows: the cosine slots of the strip + 4-pixel halo from z into a
//                             shared-memory ring of rows (cp.async one group of 4 rows ahead; invalid pixels zeroed, the count channel m
//                             added), the separable box sums on the tensor cores (per row one product with a constant 0/1 band matrix =
//                             the horizontal sums, accumulated down the rows as a sliding window; the fp16 x 0/+-1 products are exact,
//                             fp32 accumulation), then one lane per pixel: softmax and the two cues -> z slots 22, 23 (fp16; the head's
//                             first layer reads them like the other inputs, BuildB packs their weights there)
//   lattice mode (round 26)   = the template parameter LAT = 1 of the feature and head kernels (LAT = 0, the default: the code as before)
//                             and its own smoothing kernels:
//     frf_feat_kernel<CIN,C,KQ,1>  one block per (run, LATTICE row) at a time; encoder, right features and the dot products for the whole
//                             row exactly as before (the tensor-core part is untouched), then the scalar part (correlation, cues, flag)
//                             only for the lattice columns: the lanes of the lattice pixels hand their dot products through shared
//                             memory to the lanes tid < Wc (whole warps beyond them stop), which write z [runs,Hc,Wc,24] and the flag
//                             [runs,Hc,Wc] COMPACTLY; bit-identical to the full-resolution kernel's z / flag at the lattice pixels
//     frf_head_kernel<HEAD,DWK,MID,1> / frf_head2_kernel<MIDA,MIDB,DIL,NL,1>  the same head on the compact grid; its last tile row /
//                             column may be partial (Wc 144 = 4.5 x 32, 72 = 2.25 x 32; Hc 56 = 3.5 x 16): tile counts rounded up, z
//                             beyond the grid = 0 as at the grid border, nothing written beyond it; always writes the raw correction
//                             gate * delta -> corr [runs,Hc,Wc] (never disp)
//     frf_smooth_lat_kernel, frf_smooth_lat_fast_kernel<LY,LX,SR,DY,DX>  corr on the compact grid -> dout at full resolution (joint
//                             bilateral up-sampling guided by d, the no-decrease rule, the update), then the device copy dout -> disp
//   two-level lattice (round 26; file extension floats 3, 4 = the correction lattice, coarser than the net lattice)
//                             = LAT 2 / 3 / 4 of frf_head2_kernel (last 3x3 layer strided by (1, 2) / (2, 1) / (2, 2) over the net grid):
//                             everything up to the last 3x3 layer as LAT 1 (for a net without a lattice: on every pixel, after the LAT 0
//                             feature kernel), then the last 3x3 layer, h1 and h2 only at the correction-lattice pixels (C2Lat2::last:
//                             the operations of the one-level kernel in the same order, so the same bits there) -> corr and its flags
//                             flagc on the correction grid; then the lattice smoothing kernels with the correction lattice's steps
//   dilated 16/32 form (round 26: ctx2 (16, 32, hdil 2), weights-file version 2 / 3 as the other forms)
//                             without a lattice: frf_head2s_kernel<16, 32>, the SWEEP arrangement of frf_head2_kernel<16, 32, 2, 2>: a
//                             block takes a contiguous range of tiles in column-major order and carries the last 4 rows of the first
//                             layer's output to the tile below, so that layer runs on 16 new rows x 36 columns per tile instead of the
//                             tile + 2-pixel halo (20 x 36); same bits as the tile-by-tile kernel (debug variable FRF_HEAD2_PLAIN). With
//                             a lattice / block head: frf_head2_kernel<16, 32, 2, 2, LAT> as the other forms. All of them are compiled
//                             with the lattice kernels (FRF_LATTICE below), none is a kernel of the source before round 26
//   block head (round 26; file extension float 5; design_r26/learn/fine_refine10.py FineRefine11)
//                             = LAT 2 of frf_feat_kernel (as LAT 1, plus the block cues into the z slots after the cosines and the flags
//                             of EVERY pixel: FeatBlk) and LAT 5 / 6 of the head kernels (2 / 4 pixels per block: as LAT 1, the last 1x1
//                             layer with (delta, gate) per block pixel: BlkOut) -> corr [runs,H,W]; then the smoothing kernels WITHOUT a
//                             lattice (frf_smooth_kernel / frf_smooth_fast_kernel), as for a file without a lattice
//     second layer dilated by (dy, dx) = (1, 2) on the compact grid (FineRefine11 hdyx [1, 2]; file extension floats 6, 7 = 1, 2; the
//                             block 2 x 1 with ctx2 32/32 or 16/32): frf_head2_kernel<32 | 16, 32, 12, 2, 5>. The same kernel with
//                             the dilation PER AXIS (its DIL parameter 12 = the pair (1, 2), C2DY / C2DX): h0 on the tile + a halo
//                             of 1 row and 2 columns (z tile: + 2 rows, + 3 columns), the second layer's taps 1 row / 2 columns apart.
//                             On the 2 x 1 block's grid (a compact pixel = 2 px x 1 px) the taps are then 2 px apart both ways, at
//                             the multiply-accumulates of the plain block head; 32/32: 80480 B of shared memory (two blocks per SM
//                             on sm_87 leave 83968 B; dilation 2 along y as well would need 88.7 KB), 16/32: 76544 B
//   S2D block head (round 26; file extension float 5 = 2; design_r26/learn/fine_refine10.py FineRefine12)
//                             the feature kernel WITHOUT a lattice (z and flags of every pixel, guard off), then TWO head kernels and
//                             the smoothing kernels without a lattice. Two kernels because of sm_87's shared memory: two blocks per SM
//                             leave 83968 B per block; the weights take 27.7 KB (first layer, 2 x 2) + 19.8 KB, the z window 192 B per
//                             compact pixel (+ halo) and the hidden planes 32 B: one kernel could hold tiles of 3 compact rows only.
//     frf_s2dh_kernel<SY,SX,16>  the FIRST layer (S2G). A block walks down strips of 16 (2 x 2) / 32 (2 x 1) compact columns in steps
//                             of 4 / 8 compact rows; the strip's z rows (+ one block left and right, zero outside the image) live in a
//                             shared-memory RING: a step reads the 12 / 20 dense z rows of its windows, 8 / 16 of them new, and the next
//                             step's new rows arrive (cp.async) while it computes. 4 warps compute (per window row = one dense z row
//                             of the 3 SY x 3 SX footprint = 3 SX contiguous z records: k16 chunks straight from the ring by ldmatrix,
//                             one operand load per chunk for both n tiles, fp32 accumulation), the other 4 warps fetch: the kernel is
//                             bound by the tensor units, which 4 warps saturate. ReLU, then fp16 -> the H MAP hm [16 / 8 planes][runs,
//                             Hc, Wc][8] in the workspace. Every compact pixel is computed exactly once (no halo recomputation).
//     frf_s2dt_kernel<SY,SX,16,32>  the LATER layers (S2T): tiles of 16 x 16 compact pixels; the h map of the tile + a 1-pixel halo
//                             (zero outside the compact grid) in shared memory, two buffers (the next tile's planes arrive during the
//                             computation); the second 3x3 layer on the tensor cores from there, then h1 / h2 as the block head
//                             (BlkOut: (delta, gate) per block pixel) -> corr [runs,H,W] at the pixels whose flag is set
//   row-lattice S2D head (round 26; file extension float 5 = 3; design_r26/learn/fine_refine10.py FineRefine13 with ry 2, sx 2)
//                             cosines and cues on the lattice ROWS only, the head on the grid H / 2 x W / 2 with (delta, gate) for
//                             every pixel of its 2 x 2 block: the BLOCK 2 x 1 feature kernel as it is (LAT 2 with (ly, lx) = (2, 1):
//                             z [runs, H / 2, W, 24] with the block cue after the cosines, the flags of every pixel), then the two
//                             S2D head kernels on that row-compact z map and the smoothing kernels without a lattice:
//     frf_s2dh_kernel<1,2,MIDA>  the first layer over 2 z records side by side = a 3 x 6 footprint with stride (1, 2) on the z grid
//                             (per window row 6 contiguous records = 9 k16 chunks): strips of 16 compact columns, steps of 8 compact
//                             rows (10 z rows in the ring's window, 8 of them new); MIDA 16 | 32 (one operand load of 16 | 32 bytes
//                             per chunk for its 2 | 4 n tiles) -> the h map hm [MIDA / 8 planes][runs, Hc, Wc][8]
//     frf_s2dt_kernel<2,2,MIDA,32>  the later layers: for MIDA 16 the S2D 2 x 2 head's tail kernel ITSELF (one function for both
//                             forms; it reads its weights where that form's first-layer block ends), for MIDA 32 its instantiation
//                             with 4 h planes
// Numerics: the fp16 rounding of the tensor-core operands (image, weights, hidden activations, features, z) gives differences of the
// order of PyTorch's own TF32 convolutions (cudnn.allow_tf32, PyTorch's default) against true fp32; the correlation, cues, guard and
// update are fp32 with PyTorch's operation order (no FMA contraction where PyTorch rounds twice); the guard is exact.
// Build: never with --use_fast_math (IEEE division / sqrt / floor rounding are relied upon).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <string>
#include <vector>

#include "depth_estimation_ros2/fine_refine.h"

// dw 3x3 head: 1 = depthwise conv and h1 folded into one 3x3 conv on the tensor cores (default; fewer instructions, more tensor work:
// meant for sm_87's A100-class tensor cores), 0 = depthwise conv on the CUDA cores (fewer tensor FMAs). Both verified.
#ifndef FRF_DW3_FOLD
#define FRF_DW3_FOLD 1
#endif

// Lattice mode and the block heads (round 26; weights-file version 4) have their own kernel instantiations (LAT >= 1 of the feature /
// head kernels, the lattice smoothing kernels, the two kernels of the S2D block head), and so has the dilated ctx2 form (16, 32, hdil 2)
// of round 26 in every mode (also without a lattice: frf_head2s_kernel / frf_head2_kernel<16, 32, 2, 2, 0>). FRF_LATTICE selects where
// they are compiled:
//   2 (default)  in the SECOND translation unit src/fine_refine_lat.cu (it includes this file with FRF_LATTICE_TU defined and compiles
//                only the lattice kernels and their entry points frf_lat:: below). This unit then holds exactly the kernels of the
//                source before round 26, each with the machine code it had (verified per kernel on sm_87 and sm_120,
//                work/design_r26/cuda/README.md), and reaches the lattice kernels through frf_lat::. Both files must be in the build.
//   1            in this unit (one translation unit; fine_refine_lat.cu then compiles to nothing). nvcc 12.8 then emits three of the
//                old ctx2 head kernels for sm_87 with a few integer instructions placed differently (same floating-point
//                instructions, same outputs).
//   0            not at all: a weights file with a lattice, a block head, an S2D block head, a row-lattice S2D head or the ctx2 form
//                (16, 32, hdil 2) is refused (fine_refine_lat.cu compiles to nothing); the kernels as in 2.
#ifndef FRF_LATTICE
#define FRF_LATTICE 2
#endif
// The debug environment variables of round 26 (FRF_HEAD_GRID, FRF_HEAD2_PLAIN, FRF_S2D_OCC, FRF_S2D_PART, and FRF_SMOOTH_GENERIC for
// the lattice smoothing kernels) are compiled ONLY with -DFRF_DEBUG_ENV. The test libraries of work/design_r26/cuda define it; the
// package build (CMakeLists.txt) does NOT: it reads none of them and behaves as with the variables unset (the default kernels, block
// counts and blocks-per-SM caps). The macro changes host code only: every kernel has the same machine code with and without it.
// FRF_SMOOTH_GENERIC for a file without a lattice is the package's switch from before round 26: read in every build, as it was.
// FRF_SMOOTH_FAST1 (round 29) is read in every build too: set, value smoothing (smt < 0) with the 5x9 rule runs the round-23 fast
// kernel frf_smooth_fast_kernel instead of frf_smooth_vs_kernel (same outputs, bit for bit; a regression switch).
#ifdef FRF_LATTICE_TU                          // this compilation is src/fine_refine_lat.cu
#define FRF_UNIT_MAIN 0
#define FRF_UNIT_LAT (FRF_LATTICE == 2)
#else                                          // this compilation is the stage: host code, C API, the kernels without a lattice
#define FRF_UNIT_MAIN 1
#define FRF_UNIT_LAT 0
#endif
#define FRF_LAT_KERNELS (FRF_UNIT_LAT || (FRF_UNIT_MAIN && FRF_LATTICE == 1))   // the lattice kernels are compiled in this unit

#if FRF_UNIT_MAIN || FRF_UNIT_LAT              // (else: fine_refine_lat.cu of a build without the second unit, nothing to compile)

#if FRF_LATTICE == 2
// The lattice kernels of the second unit, by form: the kernel function (for cudaFuncSetAttribute and the occupancy query) and its
// launch; smooth launches the lattice smoothing kernel that fits p. p = the kernel parameters (FrfDev) by address: the struct is
// local to each unit (anonymous namespace), compiled from the same lines. Not exported from the library.
namespace frf_lat {
struct Kern {
  const void* fn;
  void (*launch)(const void* p, int grid, size_t smem, void* stream);
};
__attribute__((visibility("hidden"))) Kern feat(int cin, int c, int kq, int lat);                 // frf_feat_kernel<cin, c, kq, lat>, lat 1 | 2
__attribute__((visibility("hidden"))) Kern head(int mid, int lat);                                // frf_head_kernel<1, 1, mid, lat>, lat 1 | 5 | 6
__attribute__((visibility("hidden"))) Kern head2(int mida, int midb, int dil, int nl, int lat);   // frf_head2_kernel<.., lat>, lat 1..6;
                                                                 // form (16, 32, 2, 2): also lat 0 and lat 7 = frf_head2s_kernel<16, 32>
__attribute__((visibility("hidden"))) void smooth(const void* p, void* stream);
__attribute__((visibility("hidden"))) Kern s2d(int sy, int sx, int which);   // S2D block head (2, 2) | (2, 1), ctx2 16 / 32: which 0 =
                                                                 // frf_s2dh_kernel<sy, sx, 16>, 1 = frf_s2dt_kernel<sy, sx, 16, 32>
__attribute__((visibility("hidden"))) Kern hyb(int mida, int which);         // row-lattice S2D head (ry 2, sx 2), ctx2 mida / 32 (mida
                                                                 // 16 | 32): which 0 = frf_s2dh_kernel<1, 2, mida>, 1 =
                                                                 // frf_s2dt_kernel<2, 2, mida, 32> (mida 16: = s2d(2, 2, 1))
}  // namespace frf_lat
#endif

namespace {

// Head width (hidden channels of h0 / hd / h0b / h1): the head kernels' template parameter MID, chosen by the weights file's mid: 32
// (every head type), or 16 for the mlp / ctx / ctx2 heads (round 24; the dw heads stay 32-wide: their depthwise layer maps lane = channel).
// The ctx2 forms (version-2 files) have their own widths: h0 MIDA = mid 16 / 24 / 32, h0b / h0c / h1 MIDB = midb (frf_head2_kernel).
#ifndef FRF_GREY_SPLIT
#define FRF_GREY_SPLIT 0      // 1: grey encoder input and weights as fp16 hi + lo parts (matches PyTorch's true-fp32 4-channel conv to
#endif                        // ~1e-4 px; 3 mma per tap); 0 (deployed): plain fp16 like the rgb path (1 mma per tap; the grey mean rounded
                              // to fp16 = <= 0.06 grey levels), about 1e-3 px from PyTorch, see design_r23/NOTES.md
constexpr int kZp = 24;        // z record: 8 cues + K cosines (K <= 16), zero padded (aggregated cues: slots 22, 23, K <= 14), fp16
constexpr int kKmax = 16;
constexpr int kJmax = 6;
constexpr int kFS = 24;        // shared-memory feature record stride (halves): 3 x 16 B, odd number of 16 B chunks (conflict-free)
// Round 37 (src/fine_refine256.cu): the same source compiled a second time for the CENTRE 256 columns of the grid (the window
// of the network at twice the column rate; outside it every pixel is invalid) and, with FRF_GREY_DIRECT, with `lr` = the grey fine pair
// itself, fp16 [2 * runs, H, W, 4] (SpaceToDepth(2) of the grey native image: ds_sample's out_grey) instead of the engine's colour input.
#ifndef FRF_GRID_W
#define FRF_GRID_W 288
#endif
#ifndef FRF_GREY_DIRECT
#define FRF_GREY_DIRECT 0
#endif
constexpr int kTA = FRF_GRID_W;  // threads of the feature kernel (9 warps; 8 for the 256-column form)
constexpr int kW = FRF_GRID_W;   // grid columns and rows: the feature kernel is compiled for the F7 grid (index arithmetic in constants)
constexpr int kWX0 = (288 - kW) / 2;   // first column of this form in the 288-column grid (the partner-column cue is that grid's)
static_assert(kW == 288 || kW == 256, "grid width");
constexpr int kH = 224;
constexpr int kTB = 256;       // threads of the head kernel (8 warps)
constexpr int kTY = 8, kTX = 32;   // head tile
constexpr int kAS = 40;        // dw head: stride (halves) of the activations in shared memory (conflict-free ldmatrix / stores)

#if FRF_UNIT_MAIN
thread_local std::string g_err;
int Fail(const std::string& s) { g_err = s; return -1; }
#endif

__host__ __device__ __forceinline__ size_t al16(size_t x) { return (x + 15) & ~static_cast<size_t>(15); }

// ------------------------------------------------------------------------------------------------------ configuration --
struct FrfDev {                 // kernel parameters (by value)
  const __half* lr;
  const uint8_t* vl;
  const uint8_t* vr;
  float* disp;
  const float* occ;
  const float* conf;
  const unsigned char* wA;
  const unsigned char* wB;
  __half* z;
  uint8_t* flag;
  float* corr;                   // smoothing on (smr > 0): the head writes the raw correction gate * delta here (disp untouched)
  float* dout;                   // smoothing: the smoothed result, copied back into disp
  int H, W, runs, K, J, gky, gkx, quarter;
  float span, amp, eps, geg;
  int smr, dky, dkx;             // correction smoothing (round 23 phase 3; smr 0 = off)
  float sms, smt, deg;
  float offs[kKmax];
  int aggk;                      // aggregated cues (round 24; 0 = none): window aggk x aggk, softmax temperature beta (appended after
  float beta;                    // the older fields: the parameter offsets of the other kernels are unchanged)
  float prot;                    // round 25: no-decrease protection fraction (1 = every pixel of an edge window; version-3 files;
                                 // appended last, as aggk / beta, so the other kernels' parameter offsets stay as they were)
  int ly, lx;                    // round 26: lattice step in y / x (1, 1 = none; version-4 files): the raw correction exists only at the
  int Hc, Wc;                    // pixels y % ly == 0 && x % lx == 0; Hc x Wc = H / ly x W / lx = the COMPACT grid of z / flag / corr
                                 // (appended after prot: the parameter offsets of the older kernels are unchanged)
  uint8_t* flagc;                // round 26, TWO-LEVEL lattice (correction lattice (cy, cx) coarser than the net lattice (ly, lx); ctx2
                                 // heads, frf_head2_kernel LAT 2..4): ly / lx / Hc / Wc / z / flag belong to the NET grid for the feature
                                 // and head kernels, corr is compact on the CORRECTION grid [runs, H / cy, W / cx] and the head writes
                                 // the refine flags of that grid here; the lattice smoothing kernels get a copy of this struct with
                                 // (ly, lx, Hc, Wc, flag) = (cy, cx, H / cy, W / cx, flagc). Unused (null) otherwise. (appended last)
  __half* hm;                    // round 26, S2D BLOCK HEAD (FineRefine12; frf_s2dh_kernel -> frf_s2dt_kernel): the first head layer's
                                 // output on the compact grid Hc x Wc = H / sy x W / sx, fp16, as MIDA / 8 planes [runs, Hc, Wc][8]
                                 // (channel 8 j + e of a pixel in plane j); (ly, lx) = the block (sy, sx) for the two head kernels,
                                 // z / flag / corr dense. Unused (null) otherwise. (appended last)
                                 // ROW-LATTICE S2D HEAD (FineRefine13): the same for its two head kernels, with (ly, lx) = (ry, sx),
                                 // Hc x Wc = H / ry x W / sx, but z ROW-COMPACT [runs, Hc, W, 24] (written by the block (ry, 1)
                                 // feature kernel, which gets a copy of this struct with lx = 1, Wc = W); flag / corr dense
  const uint8_t* pmask;          // round 30: the PROTECTION MASK [runs, H, W] (frf_set_protect / frf_share_protect): the smoothing kernels
                                 // without a lattice drop a negative average only where the rule's tests hold and pmask[q] != 0; null =
                                 // every pixel (the rule as before). (appended last)
};

// weight blocks in the kernels' layouts (B operands as per-lane mma fragments: a k16 fragment = 32 lanes x 2 x u32, k8 = 32 x u32)
template <int CIN, int C>
struct LayA {
  static constexpr int NT = C / 8;                                          // n tiles of 8 output channels
  static constexpr int DYB = (CIN == 12 ? (256 + 256 + 128) : 256) * NT;    // one dy row of the 3x3 conv: chunks (16, 16, 8) | (16)
  static constexpr int E0 = 0;
  static constexpr int E0L = 3 * DYB;                                       // grey: low fp16 parts of the 3x3 weights (hi + lo split)
  static constexpr int E0B = (CIN == 4 ? 6 : 3) * DYB;
  static constexpr int E2 = E0B + ((4 * C + 15) & ~15);
  static constexpr int E2B = E2 + (C == 24 ? (256 + 128) : 256) * NT;       // 1x1: chunks (16, 8) | (16)
  static constexpr int BYTES = E2B + ((4 * C + 15) & ~15);
};

// HEAD: 0 mlp, 1 ctx, 2 dw (DWK), 3 ctx2 (two 3x3 layers; the round-24 layout, which frf_head2_kernel's LayC / BuildC reproduce byte for
// byte for the forms (16, 16, 1, 2) / (32, 32, 1, 2); kept as their reference: static_assert after LayC)
template <int HEAD, int DWK, int MID>
struct LayB {
  static_assert(MID == 16 || MID == 32, "head width (mid) 16 or 32");
  static_assert(HEAD != 2 || MID == 32, "dw heads: mid 32 only (the depthwise layer maps lane = channel; kAS = 32 + 8)");
  static_assert(HEAD >= 0 && HEAD <= 3, "head type 0..3");
  static constexpr int NT = MID / 8;                                        // n tiles of 8 hidden channels
  static constexpr int KC = MID / 16;                                       // k chunks of 16 hidden channels (h1, dw fold, ctx2 h0b)
  static constexpr int T = (HEAD == 1 || HEAD == 3) ? 9 : 1;                // taps of the first layer
  static constexpr int H0 = 0;                                              // per tap: chunks (16, 8) x NT n tiles = NT x 384 B
  static constexpr int H0T = NT * 384;                                      // (mid 32: 1536 B)
  static constexpr int H0B = T * H0T;
  static constexpr int HD = H0B + 4 * MID;                                  // dw: [MID][DWK*DWK] fp32
  static constexpr int HDB = HD + (HEAD == 2 ? ((4 * MID * DWK * DWK + 15) & ~15) : 0);
  static constexpr int H1 = HDB + (HEAD == 2 ? 4 * MID : 0);                // chunks (16, 16): KC x NT n tiles x 256 B (mid 32: 2048 B)
  static constexpr int H1B = H1 + KC * NT * 256;
  static constexpr int H2W = H1B + 4 * MID;                                 // [2][MID] fp32
  static constexpr int H2B = H2W + 8 * MID;                                 // 2 fp32 (16 B)
  // dw 3x3: depthwise and h1 folded into ONE 3x3 conv 32 -> 32 on the tensor cores (no nonlinearity between them): weights
  // h1.w[n][k] * hd.w[k][tap] per tap (chunks (16, 16) x 4 n tiles), bias h1.b + h1.w . hd.b in H1B
  static constexpr bool FOLD = HEAD == 2 && DWK == 3 && FRF_DW3_FOLD;
  static constexpr int H1F = H2B + 16;
  // ctx2: the second 3x3 layer h0b (MID -> MID) in the folded conv's layout at H1F (per tap and k chunk: NT n tiles x 256 B), its bias
  // [MID] fp32 at HBB
  static constexpr int HBB = H1F + 9 * KC * NT * 256;
  static constexpr int BYTES = HEAD == 3 ? HBB + 4 * MID : H1F + (FOLD ? 9 * KC * NT * 256 : 0);
};

// ----------------------------------------------------------------------------------------------------- device helpers --
__device__ __forceinline__ void mma16(float* d, const uint32_t* a, uint2 b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void mma8(float* d, const uint32_t* a, uint32_t b) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(b));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm2(uint32_t* r, const void* p) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
// 16-byte global -> shared copy without registers; src_bytes 0 = zero fill (the tile's out-of-grid pixels)
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack2(uint32_t u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
__device__ __forceinline__ uint32_t lds32(const __half* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 frag16(const unsigned char* base, int lane) { return reinterpret_cast<const uint2*>(base)[lane]; }
__device__ __forceinline__ uint32_t frag8(const unsigned char* base, int lane) { return reinterpret_cast<const uint32_t*>(base)[lane]; }

// sel(a, i) = a[i] for a compile-time-sized register array without local memory
template <int N>
__device__ __forceinline__ float sel(const float (&a)[N], int i) {
  float r = a[0];
#pragma unroll
  for (int m = 1; m < N; ++m) r = (i == m) ? a[m] : r;
  return r;
}

// ------------------------------------------------------------------------------------------------- feature kernel --
// The encoder of one pixel range p0..p0+15 of a grid row for BOTH views (one m tile each; same weights, so every B fragment is loaded
// once for the two tiles). mma row r <-> pixel p0 + 2 (r % 8) + r / 8 (even pixels in rows 0-7, odd ones in rows 8-15: the 32-bit
// im2col loads from the [col][CIN] input rows are then bank-conflict free). Result (C fragment layout): c0, c1 = pixel p0 + 2g,
// channels 8 nt + 2t, +1; c2, c3 = pixel p0 + 2g + 1.
// in_*: the view's input rows [3][W+4][CIN] (column index = grid column + 1; pad columns zero). The 3x3 conv's K per dy row: the three
// pixels x-1, x, x+1 are contiguous (3 CIN halves), padded to 40 (rgb) / 16 (grey) with zero weights.
template <int CIN, int C>
__device__ __forceinline__ void encode_pair(const __half* inL, const __half* inR, int RS, int p0, const unsigned char* sW,
                                            float (&fl)[C / 8][4], float (&fr)[C / 8][4], int lane) {
  using L = LayA<CIN, C>;
  constexpr int NT = L::NT;
  const int g = lane >> 2, t = lane & 3;
  float aL[NT][4], aR[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int j = 0; j < 4; ++j) aL[n][j] = aR[n][j] = 0.f;
#pragma unroll
  for (int dy = 0; dy < 3; ++dy) {
    const int off = dy * RS + (p0 + 2 * g) * CIN + 2 * t;
    const __half *l0 = inL + off, *l1 = l0 + CIN, *r0 = inR + off, *r1 = r0 + CIN;
    const unsigned char* wd = sW + L::E0 + dy * L::DYB;
    {
      const uint32_t a[4] = {lds32(l0), lds32(l1), lds32(l0 + 8), lds32(l1 + 8)};
      const uint32_t b[4] = {lds32(r0), lds32(r1), lds32(r0 + 8), lds32(r1 + 8)};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint2 w = frag16(wd + n * 256, lane);
        mma16(aL[n], a, w);
        mma16(aR[n], b, w);
      }
    }
    if (CIN == 4 && FRF_GREY_SPLIT) {                                       // grey: x_hi w_lo + x_lo w_hi (+ x_hi w_hi above)
      const __half *m0 = l0 + 6 * RS, *m1 = l1 + 6 * RS, *s0 = r0 + 6 * RS, *s1 = r1 + 6 * RS;
      const uint32_t a[4] = {lds32(l0), lds32(l1), lds32(l0 + 8), lds32(l1 + 8)};
      const uint32_t b[4] = {lds32(r0), lds32(r1), lds32(r0 + 8), lds32(r1 + 8)};
      const uint32_t al[4] = {lds32(m0), lds32(m1), lds32(m0 + 8), lds32(m1 + 8)};
      const uint32_t bl[4] = {lds32(s0), lds32(s1), lds32(s0 + 8), lds32(s1 + 8)};
      const unsigned char* wl = sW + L::E0L + dy * L::DYB;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint2 w = frag16(wd + n * 256, lane), wlo = frag16(wl + n * 256, lane);
        mma16(aL[n], al, w);
        mma16(aR[n], bl, w);
        mma16(aL[n], a, wlo);
        mma16(aR[n], b, wlo);
      }
    }
    if (CIN == 12) {
      const uint32_t a[4] = {lds32(l0 + 16), lds32(l1 + 16), lds32(l0 + 24), lds32(l1 + 24)};
      const uint32_t b[4] = {lds32(r0 + 16), lds32(r1 + 16), lds32(r0 + 24), lds32(r1 + 24)};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint2 w = frag16(wd + NT * 256 + n * 256, lane);
        mma16(aL[n], a, w);
        mma16(aR[n], b, w);
      }
      const uint32_t a8[2] = {lds32(l0 + 32), lds32(l1 + 32)}, b8[2] = {lds32(r0 + 32), lds32(r1 + 32)};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint32_t w = frag8(wd + 2 * NT * 256 + n * 128, lane);
        mma8(aL[n], a8, w);
        mma8(aR[n], b8, w);
      }
    }
  }
  const float* b0 = reinterpret_cast<const float*>(sW + L::E0B);
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const float u = b0[8 * n + 2 * t], v = b0[8 * n + 2 * t + 1];
    aL[n][0] = fmaxf(aL[n][0] + u, 0.f); aL[n][1] = fmaxf(aL[n][1] + v, 0.f); aL[n][2] = fmaxf(aL[n][2] + u, 0.f); aL[n][3] = fmaxf(aL[n][3] + v, 0.f);
    aR[n][0] = fmaxf(aR[n][0] + u, 0.f); aR[n][1] = fmaxf(aR[n][1] + v, 0.f); aR[n][2] = fmaxf(aR[n][2] + u, 0.f); aR[n][3] = fmaxf(aR[n][3] + v, 0.f);
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int j = 0; j < 4; ++j) fl[n][j] = fr[n][j] = 0.f;
  {
    const uint32_t a[4] = {pack2(aL[0][0], aL[0][1]), pack2(aL[0][2], aL[0][3]), pack2(aL[1][0], aL[1][1]), pack2(aL[1][2], aL[1][3])};
    const uint32_t b[4] = {pack2(aR[0][0], aR[0][1]), pack2(aR[0][2], aR[0][3]), pack2(aR[1][0], aR[1][1]), pack2(aR[1][2], aR[1][3])};
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const uint2 w = frag16(sW + L::E2 + n * 256, lane);
      mma16(fl[n], a, w);
      mma16(fr[n], b, w);
    }
  }
  if (C == 24) {
    const uint32_t a8[2] = {pack2(aL[NT - 1][0], aL[NT - 1][1]), pack2(aL[NT - 1][2], aL[NT - 1][3])};
    const uint32_t b8[2] = {pack2(aR[NT - 1][0], aR[NT - 1][1]), pack2(aR[NT - 1][2], aR[NT - 1][3])};
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const uint32_t w = frag8(sW + L::E2 + NT * 256 + n * 128, lane);
      mma8(fl[n], a8, w);
      mma8(fr[n], b8, w);
    }
  }
  const float* b2 = reinterpret_cast<const float*>(sW + L::E2B);
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const float u = b2[8 * n + 2 * t], v = b2[8 * n + 2 * t + 1];
    fl[n][0] += u; fl[n][1] += v; fl[n][2] += u; fl[n][3] += v;
    fr[n][0] += u; fr[n][1] += v; fr[n][2] += u; fr[n][3] += v;
  }
}

__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}

// dot(fl, fr) of two fp16 feature records in shared memory (fp32 products and sums)
template <int C>
__device__ __forceinline__ float dot_rec(const __half* a, const __half* b) {
  float s = 0.f;
#pragma unroll
  for (int q = 0; q < C / 8; ++q) {
    const uint4 u = reinterpret_cast<const uint4*>(a)[q], w = reinterpret_cast<const uint4*>(b)[q];
    const uint32_t uu[4] = {u.x, u.y, u.z, u.w}, ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 x = unpack2(uu[e]), y = unpack2(ww[e]);
      s = fmaf(x.x, y.x, s);
      s = fmaf(x.y, y.y, s);
    }
  }
  return s;
}

constexpr int kCS = 40;        // corr tile row stride (floats): conflict-free float2 stores / reads
constexpr int kCCS = 7;        // lattice mode: stride (floats) of a lattice pixel's kJmax dot products in shared memory (odd: conflict-free)
static_assert(kCCS >= kJmax && kCCS % 2 == 1 && kW % 4 == 0, "lattice hand-over record");

// Lattice mode of the feature kernel, the HAND-OVER after the dot products: the lattice lanes publish their kJmax dot products (0 where
// the partner column is outside the grid, as cc) in sCC, then lane tid takes over the lattice column x = lx * tid (compact column tid):
// its d, partner base (the same expressions on the same sD value = the same bits), |fr|^2 / fr . fr(next) of its partner columns; the
// warps past Wc are done with the row (has = false). FeatLat<0> (no lattice) does nothing; its by-value parameters keep the kernel's
// locals free of address-taking, which (verified on the sm_87 / sm_120 cubins) keeps the machine code of the LAT 0 kernels identical to
// the code before round 26 (a dead `if (LAT) { ... }` block in the kernel did not).
template <int LAT> struct FeatLat {
  template <class... A> static __device__ __forceinline__ void handover(A...) {}
};
// BLOCK mode of the feature kernel (round 26, LAT 2; work/design_r26/learn/fine_refine10.py FineRefine11): the lattice mode with the
// lattice steps (ly, lx) = the block (by, bx), nb = by bx <= 4 pixels per block, plus, per lattice pixel (y, x), nb - 1 extra cues for
// the block's other pixels k = iy bx + ix (k = 1 .. nb - 1): dd_k = clamp(d0(y + iy, x + ix) - d0(y, x), -2, 2) where that pixel is
// refined (vl and a finite disparity), else 0 (d0 = d with non-finite values set to 0) -> z slots 8 + K + k - 1 (after the cosines;
// K 13: slots 21..23), and the refine flags of ALL the block's pixels, DENSE ([runs, H, W]: the correction of a block head is dense).
// FeatBlk<0 | 1> is empty (arguments by value, as FeatLat<0>).
template <int LAT> struct FeatBlk {
  template <class... A> static __device__ __forceinline__ void cues(A...) {}
};
#if FRF_LAT_KERNELS
template <> struct FeatLat<1> {
  static __device__ __forceinline__ void handover(const FrfDev& p, float* sCC, const float* sD, const float* sNR, const float* sMR, int tid,
                                                  int lxs, int run, int yr, int J, bool latc, bool& has, int& x, size_t& pix, float& d,
                                                  bool& fin, float& d0, float& xm, float& basef, int& base, float (&cc)[kJmax],
                                                  float (&nn)[kJmax], float (&mm)[kJmax]) {
    if (has && latc) {
      float* o = sCC + (x >> lxs) * kCCS;
#pragma unroll
      for (int m = 0; m < kJmax; ++m) o[m] = cc[m];
    }
    __syncthreads();
    has = tid < p.Wc;
    x = has ? tid << lxs : 0;
    pix = (static_cast<size_t>(run) * p.Hc + yr) * p.Wc + (has ? tid : 0);   // compact pixel index
    d = has ? sD[x] : 0.f;
    fin = isfinite(d);
    d0 = fin ? d : 0.f;
    xm = __fsub_rn(static_cast<float>(x + kWX0), d0);                       // (positions in the 288-column grid's numbers: same bits)
    basef = floorf(__fsub_rn(xm, p.span));
    base = static_cast<int>(fmaxf(fminf(basef, 1e6f), -1e6f)) - kWX0;
#pragma unroll
    for (int m = 0; m < kJmax; ++m) {
      const int col = base + m;
      const bool in = has && m < J && col >= 0 && col < kW;
      cc[m] = has ? sCC[tid * kCCS + m] : 0.f;
      nn[m] = in ? sNR[col] : 0.f;
      mm[m] = in ? sMR[col] : 0.f;
    }
  }
};
template <> struct FeatBlk<2> {
  // lane = the lattice pixel (y, x) of run `run` (d0 its disparity, non-finite = 0); zv its z record (K cosines from slot 8)
  static __device__ __forceinline__ void cues(const FrfDev& p, const float* sD, const uint8_t* sVL, int run, int y, int x, float d0, int K,
                                              float (&zv)[kZp]) {
    const int bx = p.lx, nb = p.ly * p.lx, bxs = bx == 4 ? 2 : (bx == 2 ? 1 : 0);
    float dd[3];
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      dd[k - 1] = 0.f;
      if (k < nb) {
        const int iy = k >> bxs, ix = k & (bx - 1);
        const size_t q = (static_cast<size_t>(run) * kH + y + iy) * kW + x + ix;
        float dk;
        uint8_t vk;
        if (iy == 0) {                                                      // the lattice row itself: staged in shared memory
          dk = sD[x + ix];
          vk = sVL[x + ix];
        } else {
          dk = p.disp[q];
          vk = p.vl[q];
        }
        const bool fk = isfinite(dk), ok = vk != 0 && fk;
        dd[k - 1] = ok ? fminf(fmaxf(__fsub_rn(fk ? dk : 0.f, d0), -2.f), 2.f) : 0.f;
        p.flag[q] = ok ? 1 : 0;
      }
    }
#pragma unroll
    for (int s = 8; s < kZp; ++s)
#pragma unroll
      for (int k = 1; k < 4; ++k)
        if (k < nb && s == 8 + K + k - 1) zv[s] = dd[k - 1];
  }
};
#endif

// KQ: 9 or 13 = quarter-pixel offsets with that K (K and J compile-time, select-free interpolation); 0 = any K / span (runtime K, J,
// FineRefine2's index arithmetic)
// LAT 1 (round 26, lattice mode; LAT 0 = the code before, unchanged): the work items are the lattice rows y = ly * yc only (runs x Hc);
// the encoder, the right features and the per-m-tile dot products are computed for the whole row exactly as without a lattice (so a
// lattice pixel gets the bits the full-resolution kernel gives it), then every lattice lane hands its kJmax dot products over through
// shared memory (sCC) to the lanes tid < Wc, lane tid = lattice column x = lx * tid: only ceil(Wc / 32) warps run the scalar part
// (cosines, cues) and write z / flag COMPACTLY ([runs, Hc, Wc, 24] / [runs, Hc, Wc]). No edge guard in lattice mode (flag = vl & finite).
// LAT 2 (block mode): as LAT 1 with (ly, lx) = the block steps, plus FeatBlk<2> (the block cues in z, the flags of every pixel DENSE).
template <int CIN, int C, int KQ, int LAT = 0>
__global__ void __launch_bounds__(kTA, 2) frf_feat_kernel(const FrfDev p) {
  using L = LayA<CIN, C>;
  constexpr int NT = L::NT, NW = kTA / 32;
  constexpr int MAXIT = (2 * 3 * (kW / 2) + kTA - 1) / kTA;                 // input items per thread (W <= 288)
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int W = kW, H = kH;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int K = KQ ? KQ : p.K, J = KQ ? (KQ - 1) / 4 + 2 : p.J;
  const int RS = (W + 4) * CIN;                                             // input row stride (halves)
  const size_t inb = static_cast<size_t>(CIN == 4 && FRF_GREY_SPLIT ? 12 : 6) * RS * 2;   // input rows (grey split: + the low fp16 parts)
  const size_t regb = al16(inb > static_cast<size_t>(W) * kFS * 2 + static_cast<size_t>(NW) * 16 * kCS * 4
                               ? inb : static_cast<size_t>(W) * kFS * 2 + static_cast<size_t>(NW) * 16 * kCS * 4);
  unsigned char* sW = smem;
  __half* sIN = reinterpret_cast<__half*>(smem + L::BYTES);                 // [2 views][3 rows][W+4][CIN] (grey: then the lo parts); then sFL [W][kFS] + corr tiles
  __half* sFL = sIN;
  float* sCorr = reinterpret_cast<float*>(sIN + static_cast<size_t>(W) * kFS) + warp * 16 * kCS;   // this warp's [16][kCS]
  __half* sFR = reinterpret_cast<__half*>(smem + L::BYTES + regb);          // [W+1][kFS] right features (zero where vr = 0; record W = 0)
  float* sNR = reinterpret_cast<float*>(sFR + static_cast<size_t>(W + 1) * kFS);   // |fr[x]|^2
  float* sMR = sNR + W;                                                     // fr[x] . fr[x+1] (0 at the last column)
  float* sNL = sMR + W;                                                     // |fl[x]|^2
  float* sD = sNL + W;                                                      // the row's d, conf, occ, column max / min of d over the guard rows
  float* sCf = sD + W;
  float* sOc = sCf + W;
  float* sVx = sOc + W;
  float* sVn = sVx + W;
  uint8_t* sVL = reinterpret_cast<uint8_t*>(sVn + W);                      // vl, vr of the row
  uint8_t* sVR = sVL + W;
  float* sCC = reinterpret_cast<float*>(sVR + W);                          // LAT: [Wc][kCCS] dot products of the lattice pixels (hand-over)
  for (int i = tid; i < L::BYTES / 16; i += kTA) reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(p.wA)[i];
  for (int i = tid; i < kFS / 8; i += kTA) reinterpret_cast<uint4*>(sFR + static_cast<size_t>(W) * kFS)[i] = make_uint4(0u, 0u, 0u, 0u);
  const int Wc = W >> 1, MT = W >> 4, items = 2 * 3 * Wc;
  const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lkh = (lane >> 4) * 8;

  const int HR = LAT ? p.Hc : H;                                            // work rows per run (lattice: the rows y = ly * yr)
  const int lxs = LAT ? (p.lx == 4 ? 2 : (p.lx == 2 ? 1 : 0)) : 0;          // log2(lx)
  for (int row = blockIdx.x; row < p.runs * HR; row += gridDim.x) {
    const int run = row / HR, yr = row - run * HR, y = LAT ? yr * p.ly : yr;
    const size_t rowpix = (static_cast<size_t>(run) * H + y) * W;
    __syncthreads();                                                        // weights loaded; previous row's readers done
    // ---- phase 0: encoder input rows y-1, y, y+1 of both views (zero outside the grid); all loads issued before the stores
    {
      // per column x = tid: d, conf, occ, vl, vr of the row and the vertical max / min of d (non-finite = 0) over the guard rows
      float cd = 0.f, ccf = 0.f, coc = 0.f, vx = -INFINITY, vn = INFINITY;
      uint8_t cvl = 0, cvr = 0;
      if (tid < W) {
        const size_t pp = rowpix + tid;
        cd = p.disp[pp]; ccf = p.conf[pp]; coc = p.occ[pp]; cvl = p.vl[pp]; cvr = p.vr[pp];
        if (!LAT) {                                                         // (lattice mode: no edge guard, no guard rows)
          const int ry = p.gky >> 1, ya = max(y - ry, 0), yb = min(y + ry, H - 1);
          for (int yy = ya; yy <= yb; ++yy) {
            const float v = p.disp[(static_cast<size_t>(run) * H + yy) * W + tid];
            const float v0 = isfinite(v) ? v : 0.f;
            vx = fmaxf(vx, v0);
            vn = fminf(vn, v0);
          }
        }
      }
      uint4 q[MAXIT][3];                                                    // the three colour chunks of (view, row, cell) items
#pragma unroll
      for (int it = 0; it < MAXIT; ++it) {
        const int i = tid + it * kTA;
        const int cx = i % Wc, k = i / Wc, dy = k % 3, v = k / 3, gy = y - 1 + dy;
#pragma unroll
        for (int c = 0; c < 3; ++c) q[it][c] = make_uint4(0u, 0u, 0u, 0u);
        if (i < items && gy >= 0 && gy < H) {
#if FRF_GREY_DIRECT
          q[it][0] = __ldg(reinterpret_cast<const uint4*>(p.lr) + (static_cast<size_t>(v * p.runs + run) * H + gy) * Wc + cx);   // 2 grid pixels
#else
          const __half* src = p.lr + ((static_cast<size_t>(v * p.runs + run) * (H >> 1) + (gy >> 1)) * Wc + cx) * 48 + (gy & 1) * 8;
#pragma unroll
          for (int c = 0; c < 3; ++c) q[it][c] = __ldg(reinterpret_cast<const uint4*>(src + c * 16));
#endif
        }
      }
#pragma unroll
      for (int it = 0; it < MAXIT; ++it) {
        const int i = tid + it * kTA;
        if (i >= items) break;
        const int cx = i % Wc, k = i / Wc, dy = k % 3, v = k / 3;
        __half* dst = sIN + (v * 3 + dy) * RS + (2 * cx + 1) * CIN;
        if (CIN == 12) {
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            *reinterpret_cast<uint2*>(dst + c * 4) = make_uint2(q[it][c].x, q[it][c].z);        // pixel 2cx:   (i0 j0, i0 j1, i1 j0, i1 j1)
            *reinterpret_cast<uint2*>(dst + CIN + c * 4) = make_uint2(q[it][c].y, q[it][c].w);  // pixel 2cx+1
          }
        } else if (FRF_GREY_DIRECT) {                                       // the grey pair as it is: (i0 j0, i0 j1, i1 j0, i1 j1) per pixel
          *reinterpret_cast<uint2*>(dst) = make_uint2(q[it][0].x, q[it][0].y);
          *reinterpret_cast<uint2*>(dst + CIN) = make_uint2(q[it][0].z, q[it][0].w);
        } else {                                                            // grey: mean of the three colours
          float s[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) s[j] = 0.f;
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            const float2 a = unpack2(q[it][c].x), b = unpack2(q[it][c].y), e = unpack2(q[it][c].z), d = unpack2(q[it][c].w);
            s[0] += a.x; s[1] += a.y; s[2] += b.x; s[3] += b.y; s[4] += e.x; s[5] += e.y; s[6] += d.x; s[7] += d.y;
          }
          float lo[8];                                                      // split into fp16 hi + lo: the conv sees the fp32 mean
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s[j] = s[j] * (1.f / 3.f);                                       // as torch.mean (sum x 1/n)
            lo[j] = s[j] - __half2float(__float2half_rn(s[j]));
          }
          *reinterpret_cast<uint2*>(dst) = make_uint2(pack2(s[0], s[1]), pack2(s[4], s[5]));
          *reinterpret_cast<uint2*>(dst + CIN) = make_uint2(pack2(s[2], s[3]), pack2(s[6], s[7]));
          if (FRF_GREY_SPLIT) {
            *reinterpret_cast<uint2*>(dst + 6 * RS) = make_uint2(pack2(lo[0], lo[1]), pack2(lo[4], lo[5]));
            *reinterpret_cast<uint2*>(dst + 6 * RS + CIN) = make_uint2(pack2(lo[2], lo[3]), pack2(lo[6], lo[7]));
          }
        }
      }
      if (tid < W) {
        sD[tid] = cd; sCf[tid] = ccf; sOc[tid] = coc; sVx[tid] = vx; sVn[tid] = vn; sVL[tid] = cvl; sVR[tid] = cvr;
      }
      // pad columns: index 0 (x = -1), W+1 (x = W), W+2, W+3 (read only against zero weights)
      for (int i = tid; i < (CIN == 4 && FRF_GREY_SPLIT ? 12 : 6) * 4 * CIN / 2; i += kTA) {
        const int r = i / (4 * CIN / 2), qq = i - r * (4 * CIN / 2), col = qq / (CIN / 2), e = qq - col * (CIN / 2);
        const int ci = col == 0 ? 0 : W + col;
        reinterpret_cast<uint32_t*>(sIN + r * RS + ci * CIN)[e] = 0u;
      }
    }
    __syncthreads();
    // ---- phase 1: features of both views; right ones (fp16, zero where vr = 0) -> sFR with |fr|^2 and fr . fr(next) (from the
    //      fp16 values); left ones kept in registers (fp16) until every warp has read its input rows, |fl|^2 -> sNL
    uint32_t keep[2][NT][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int mt = warp + i * NW;
      if (mt >= MT) break;
      float fl[NT][4], fr[NT][4];
      encode_pair<CIN, C>(sIN, sIN + 3 * RS, RS, 16 * mt, sW, fl, fr, lane);
      const int pa = 16 * mt + 2 * g, pb = pa + 1;
      const float ma = sVR[pa] ? 1.f : 0.f, mb = sVR[pb] ? 1.f : 0.f;
      float na = 0.f, nb = 0.f, la = 0.f, lb = 0.f, mab = 0.f, mbn = 0.f;
      float ra[NT][2];
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint32_t ua = pack2(fr[n][0] * ma, fr[n][1] * ma), ub = pack2(fr[n][2] * mb, fr[n][3] * mb);
        *reinterpret_cast<uint32_t*>(sFR + pa * kFS + 8 * n + 2 * t) = ua;
        *reinterpret_cast<uint32_t*>(sFR + pb * kFS + 8 * n + 2 * t) = ub;
        const float2 xa = unpack2(ua), xb = unpack2(ub);
        ra[n][0] = xa.x; ra[n][1] = xa.y;
        na = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, na));
        nb = fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, nb));
        mab = fmaf(xa.x, xb.x, fmaf(xa.y, xb.y, mab));
        keep[i][n][0] = pack2(fl[n][0], fl[n][1]);
        keep[i][n][1] = pack2(fl[n][2], fl[n][3]);
        const float2 ya = unpack2(keep[i][n][0]), yb = unpack2(keep[i][n][1]);
        la = fmaf(ya.x, ya.x, fmaf(ya.y, ya.y, la));
        lb = fmaf(yb.x, yb.x, fmaf(yb.y, yb.y, lb));
        // fr[pb] . fr[pb + 1]: pixel pb + 1 = p0 + 2 (g + 1) is the next quad's pa
        const float nx0 = __shfl_down_sync(0xffffffffu, ra[n][0], 4), nx1 = __shfl_down_sync(0xffffffffu, ra[n][1], 4);
        mbn = fmaf(xb.x, nx0, fmaf(xb.y, nx1, mbn));
      }
      na = quad_sum(na); nb = quad_sum(nb); la = quad_sum(la); lb = quad_sum(lb); mab = quad_sum(mab); mbn = quad_sum(mbn);
      if (t == 0) {
        sNR[pa] = na; sNR[pb] = nb; sNL[pa] = la; sNL[pb] = lb; sMR[pa] = mab;
        if (g < 7) sMR[pb] = mbn;                                          // g == 7: the neighbour is in the next m tile (below)
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int mt = warp + i * NW;
      if (mt >= MT) break;
      const int pa = 16 * mt + 2 * g, pb = pa + 1;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        *reinterpret_cast<uint32_t*>(sFL + pa * kFS + 8 * n + 2 * t) = keep[i][n][0];
        *reinterpret_cast<uint32_t*>(sFL + pb * kFS + 8 * n + 2 * t) = keep[i][n][1];
      }
    }
    for (int mt = tid; mt < MT; mt += kTA) {                                // fr . fr(next) across m-tile boundaries
      const int x = 16 * mt + 15;
      sMR[x] = x + 1 < W ? dot_rec<C>(sFR + x * kFS, sFR + (x + 1) * kFS) : 0.f;
    }
    __syncthreads();
    // ---- phase 3: lane l owns pixel x = 16 (warp + NW (l / 16)) + l % 16 (lattice mode: until the hand-over below)
    const int mine = warp + NW * (lane >> 4);
    bool has = mine < MT;
    int x = 16 * (has ? mine : 0) + (lane & 15);
    size_t pix = rowpix + x;
    float d = has ? sD[x] : 0.f;
    bool fin = isfinite(d);
    float d0 = fin ? d : 0.f;
    float xm = __fsub_rn(static_cast<float>(x + kWX0), d0);                // x - d (in the 288-column grid's numbers)
    float basef = floorf(__fsub_rn(xm, p.span));
    int base = static_cast<int>(fmaxf(fminf(basef, 1e6f), -1e6f)) - kWX0;
    const bool latc = !LAT || (x & (p.lx - 1)) == 0;                        // lattice mode: this lane's pixel is a lattice column
    float cc[kJmax], nn[kJmax], mm[kJmax];
#pragma unroll
    for (int m = 0; m < kJmax; ++m) cc[m] = nn[m] = mm[m] = 0.f;
    // dot products with the J partner columns: per m tile one 16 x 32 tensor-core product of the left features with a window of right
    // features (window = [min base, min base + 32) of the tile's pixels), else (window too wide, depth edges) on the CUDA cores
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int mt = warp + i * NW;
      if (mt >= MT) break;
      int lo = base, hi = base;
#pragma unroll
      for (int s = 1; s < 16; s <<= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, s));
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, s));
      }
      lo = __shfl_sync(0xffffffffu, lo, 16 * i);
      hi = __shfl_sync(0xffffffffu, hi, 16 * i);
      const bool own = (lane >> 4) == i;
      if (hi + J - lo <= 32) {
        const int p0 = 16 * mt;
        uint32_t a[4], a8[2];
        ldsm4(a, sFL + (p0 + lrow) * kFS + lkh);
        if (C == 24) ldsm2(a8, sFL + (p0 + lrow) * kFS + 16);
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int np = 0; np < 2; ++np) {                                    // n tiles 2np, 2np+1: k 0-15
          const int col = lo + 16 * np + (lane & 7) + ((lane >> 4) << 3);
          const int cc2 = (col >= 0 && col < W) ? col : W;
          uint32_t b[4];
          ldsm4(b, sFR + cc2 * kFS + ((lane >> 3) & 1) * 8);
          mma16(acc[2 * np], a, make_uint2(b[0], b[1]));
          mma16(acc[2 * np + 1], a, make_uint2(b[2], b[3]));
        }
        if (C == 24) {                                                      // k 16-23 of the four n tiles
          const int col = lo + 8 * (lane >> 3) + (lane & 7);
          const int cc2 = (col >= 0 && col < W) ? col : W;
          uint32_t b[4];
          ldsm4(b, sFR + cc2 * kFS + 16);
#pragma unroll
          for (int n = 0; n < 4; ++n) mma8(acc[n], a8, b[n]);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          *reinterpret_cast<float2*>(sCorr + g * kCS + 8 * n + 2 * t) = make_float2(acc[n][0], acc[n][1]);
          *reinterpret_cast<float2*>(sCorr + (g + 8) * kCS + 8 * n + 2 * t) = make_float2(acc[n][2], acc[n][3]);
        }
        __syncwarp();
        if (own) {
#pragma unroll
          for (int m = 0; m < kJmax; ++m) {
            const int col = base + m;
            if (m < J && col >= 0 && col < W) {
              cc[m] = sCorr[(lane & 15) * kCS + col - lo];
              nn[m] = sNR[col];
              mm[m] = sMR[col];
            }
          }
        }
        __syncwarp();
      } else if (own && latc) {
#pragma unroll
        for (int m = 0; m < kJmax; ++m) {
          const int col = base + m;
          if (m < J && col >= 0 && col < W) {
            cc[m] = dot_rec<C>(sFL + x * kFS, sFR + col * kFS);
            nn[m] = sNR[col];
            mm[m] = sMR[col];
          }
        }
      }
    }
    // lattice mode: the hand-over to the compact lanes (FeatLat<1>; FeatLat<0> is empty and takes its arguments by value, so that the
    // kernels without a lattice compile to the machine code they had before)
    FeatLat<LAT ? 1 : 0>::handover(p, sCC, sD, sNR, sMR, tid, lxs, run, yr, J, latc, has, x, pix, d, fin, d0, xm, basef, base, cc, nn, mm);
    if (!has) continue;
    // K cosines (fp32; z holds them in reverse order: channel 8 + kp = delta index K-1-kp)
    const float nl = sNL[x];
    float zv[kZp];
#pragma unroll
    for (int k = 0; k < kZp; ++k) zv[k] = 0.f;
    if (KQ != 0) {
      // delta = -span + k/4: sample kp sits at (x - d - span) + kp/4 = base + f + kp/4, i.e. in segment kp/4 + carry(kp % 4) at
      // t = f + (kp % 4)/4 - carry; the four phases r = kp % 4 share t_r (and its interpolation weights) in every segment. Bernstein
      // form as FineRefine2 (num = (1-t) c0 + t c1, den2 = (1-t)^2 n0 + 2t(1-t) m0 + t^2 n1): stable where den2 -> 0 (invalid partner)
      const float f = __fsub_rn(__fsub_rn(xm, p.span), basef);
      float wa[4], wb[4], wc[4], wn0[4], wn1[4];
      bool cr[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float sr = f + 0.25f * static_cast<float>(r);
        cr[r] = sr >= 1.f;
        const float t = cr[r] ? sr - 1.f : sr, om = 1.f - t;
        wn0[r] = om; wn1[r] = t; wa[r] = om * om; wb[r] = 2.f * t * om; wc[r] = t * t;
      }
      float val[kJmax - 1][4];
#pragma unroll
      for (int sg = 0; sg < kJmax - 1; ++sg) {
        const float n0 = nn[sg], n1 = nn[sg + 1], m0 = mm[sg], c0 = cc[sg], c1 = cc[sg + 1];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          val[sg][r] = 0.f;
          if (sg <= J - 2) {
            const float num = fmaf(wn1[r], c1, wn0[r] * c0);
            const float den2 = fmaf(wc[r], n1, fmaf(wb[r], m0, wa[r] * n0));
            const float v = fmaxf(nl * den2, 1e-12f);
            val[sg][r] = __fdividef(num, fmaf(v, rsqrtf(v), p.eps));
          }
        }
      }
      // FineRefine2 clamps the segment index to J-2: when x - d - delta_0 (the top sample, kp = K-1) rounds up onto the column base + J-1,
      // the reference evaluates segment J-2 at t = 0 (a discontinuity of the reference at a rounding tie; reproduced exactly)
      const float pt = __fsub_rn(xm, p.offs[0]), fpt = floorf(pt);
      float vtop = 0.f;
      const bool topc = __fsub_rn(fpt, basef) > static_cast<float>(J - 2);
      if (topc) {
        const float t = __fsub_rn(pt, fpt), om = 1.f - t;
        const float c0 = cc[J - 2 < kJmax ? J - 2 : 0], c1 = cc[J - 1 < kJmax ? J - 1 : 0], n0 = nn[J - 2 < kJmax ? J - 2 : 0], n1 = nn[J - 1 < kJmax ? J - 1 : 0];
        const float m0 = mm[J - 2 < kJmax ? J - 2 : 0];
        const float v = fmaxf(nl * (om * om * n0 + 2.f * t * om * m0 + t * t * n1), 1e-12f);
        vtop = __fdividef(om * c0 + t * c1, fmaf(v, rsqrtf(v), p.eps));
      }
#pragma unroll
      for (int kp = 0; kp < kKmax; ++kp) {
        const int q4 = kp >> 2, r = kp & 3;
        if (kp < K) zv[8 + kp] = (r != 0 && cr[r] && q4 + 1 < kJmax - 1) ? val[q4 + 1 < kJmax - 1 ? q4 + 1 : q4][r] : val[q4][r];
        if (kp == K - 1 && topc) zv[8 + kp] = vtop;
      }
    } else {                                                                // any delta: FineRefine2.correlation's index arithmetic
#pragma unroll
      for (int kp = 0; kp < kKmax; ++kp) {
        if (kp < K) {
          const float pk = __fsub_rn(xm, p.offs[K - 1 - kp]);
          const float fp = floorf(pk), tt = __fsub_rn(pk, fp);
          int ii = static_cast<int>(__fsub_rn(fp, basef));
          ii = ii < 0 ? 0 : (ii > J - 2 ? J - 2 : ii);
          const float c0 = sel(cc, ii), c1 = sel(cc, ii + 1), n0 = sel(nn, ii), n1 = sel(nn, ii + 1), m0 = sel(mm, ii);
          const float om = 1.f - tt;
          const float num = om * c0 + tt * c1;
          const float den2 = om * om * n0 + 2.f * tt * om * m0 + tt * tt * n1;
          const float v = fmaxf(nl * den2, 1e-12f);
          zv[8 + kp] = __fdividef(num, v * rsqrtf(v) + p.eps);
        }
      }
    }
    const float cf = fminf(fmaxf(sCf[x], 1e-4f), 0.9999f), oc = fminf(fmaxf(sOc[x], 1e-4f), 0.9999f);
    zv[0] = 0.25f * __logf(nl + 1e-4f);
    zv[1] = fminf(d0 * 0.0625f, 4.f);
    zv[2] = log1pf(d0);
    zv[3] = 0.25f * __logf(__fdividef(cf, 1.f - cf));
    zv[4] = 0.25f * __logf(__fdividef(oc, 1.f - oc));
    zv[5] = fminf(fmaxf(__fdividef(xm, static_cast<float>(W + 2 * kWX0 - 1)) * 2.f - 1.f, -1.f), 1.f);
    __sincosf(6.2831855f * __fsub_rn(xm, floorf(xm)), &zv[7], &zv[6]);
    FeatBlk<LAT>::cues(p, sD, sVL, run, y, x, d0, K, zv);                  // block mode (LAT 2): the block cues, the other pixels' flags
    uint4* zo = reinterpret_cast<uint4*>(p.z + pix * kZp);
#pragma unroll
    for (int q = 0; q < 3; ++q)
      zo[q] = make_uint4(pack2(zv[8 * q], zv[8 * q + 1]), pack2(zv[8 * q + 2], zv[8 * q + 3]), pack2(zv[8 * q + 4], zv[8 * q + 5]),
                         pack2(zv[8 * q + 6], zv[8 * q + 7]));
    // edge guard on F7's disparity (non-finite = 0), window clipped at the grid border (max_pool2d semantics), separable; exact
    bool guard = false;
    if (!LAT && p.geg > 0.f) {
      float mx = -INFINITY, mn = INFINITY;
      const int rx = p.gkx >> 1, xa = max(x - rx, 0), xb = min(x + rx, W - 1);
      for (int xx = xa; xx <= xb; ++xx) {
        mx = fmaxf(mx, sVx[xx]);
        mn = fminf(mn, sVn[xx]);
      }
      guard = __fsub_rn(mx, mn) > __fmul_rn(p.geg, fmaxf(mx, 1e-3f));
    }
    p.flag[LAT == 2 ? rowpix + x : pix] = (sVL[x] != 0 && fin && !guard) ? 1 : 0;   // (block mode: the dense flags)
  }
}

// ---------------------------------------------------------------------------------------------------- head kernel --
// BLOCK mode of the head kernels (round 26; LAT 5: NB = 2 pixels per block, LAT 6: NB = 4; FineRefine11): the head runs on the compact
// grid exactly as in lattice mode (LAT 1; its first layer reads the block cues in z like every other input), but its last layer h2 has
// 2 NB outputs: (delta, gate) for each pixel k = iy bx + ix of the lattice pixel's by x bx block ((by, bx) = (p.ly, p.lx)). The h2
// weights [2 NB][MID] fp32 and bias [2 NB] live in an EXTENSION of the weight block, right after the layout's bytes (BlkX::BYTES, a
// multiple of 16; the layout's own h2 area is unused). The tail (BlkOut::out, in place of head_out / c2_out): h1 bias + ReLU, the 2 NB
// sums by fmaf over the lane's channels, quad reduction, then per block pixel k its bias, delta = amp tanh, gate = sigmoid and
// corr = gate x delta into the DENSE correction buffer at the pixel (y + iy, x + ix) where its DENSE flag is set (written by the block
// feature kernel). pix = the dense index of the block's lattice pixel; own: this lane has a lattice pixel inside the compact grid.
// The dense correction is then smoothed and applied by the kernels without a lattice. BlkOut<.., LAT < 5> is empty (arguments by
// value, as FeatLat<0>).
template <int MID, int LAT>
struct BlkX {
  static constexpr int NB = LAT == 5 ? 2 : (LAT == 6 ? 4 : 1);
  static constexpr int BYTES = LAT >= 5 ? (NB * (2 * MID * 4 + 2 * 4) + 15) & ~15 : 0;
};
template <int MID, int LAT, bool BLK = (LAT >= 5)>
struct BlkOut {
  template <class... A> static __device__ __forceinline__ void out(A...) {}
};
#if FRF_LAT_KERNELS
template <int MID, int LAT>
struct BlkOut<MID, LAT, true> {
  static_assert(LAT == 5 || LAT == 6, "block mode: LAT 5 (2 pixels per block) or 6 (4)");
  // b1 = the h1 bias [MID], xw = the extension (h2 weights [2 NB][MID], then the bias [2 NB]), acc = the h1 C fragments of 2 m tiles
  static __device__ __forceinline__ void out(const FrfDev& p, const float* b1, const float* xw, const float (&acc)[2][MID / 8][4],
                                             size_t pix, bool own, int lane) {
    constexpr int NB = BlkX<MID, LAT>::NB, NO = 2 * NB, NT = MID / 8;
    const int t = lane & 3, bx = p.lx, bxs = bx == 4 ? 2 : (bx == 2 ? 1 : 0);
    const float* b2 = xw + NO * MID;
    size_t q[NB];                                                           // the block's pixels (dense) and their flags, loaded early
    bool ref[NB];
#pragma unroll
    for (int k = 0; k < NB; ++k) {
      q[k] = pix + static_cast<size_t>(k >> bxs) * p.W + (k & (bx - 1));
      ref[k] = own && p.flag[q[k]] != 0;
    }
    float r[NO];
#pragma unroll
    for (int e = 0; e < NO; ++e) r[e] = 0.f;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float s[NO];
#pragma unroll
        for (int e = 0; e < NO; ++e) s[e] = 0.f;
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int ch = 8 * n + 2 * t + j;
            const float h = fmaxf(acc[mi][n][2 * hr + j] + b1[ch], 0.f);
#pragma unroll
            for (int e = 0; e < NO; ++e) s[e] = fmaf(h, xw[e * MID + ch], s[e]);
          }
#pragma unroll
        for (int e = 0; e < NO; ++e) {
          float v = s[e];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (mi == (t >> 1) && hr == (t & 1)) r[e] = v;                    // lane t of the quad owns (m tile t / 2, row half t % 2)
        }
      }
#pragma unroll
    for (int k = 0; k < NB; ++k) {
      const float o0 = r[2 * k] + b2[2 * k], o1 = r[2 * k + 1] + b2[2 * k + 1];
      if (ref[k]) {
        const float delta = __fmul_rn(p.amp, tanhf(o0));
        const float gate = 1.f / __fadd_rn(1.f, expf(-o1));
        p.corr[q[k]] = __fmul_rn(gate, delta);                             // smoothed and applied by frf_smooth_kernel (dense)
      }
    }
  }
};
#endif

// h2 (MID -> 2, fp32) on the h1 C fragments, quad reduction, update of the pixel each lane owns
// (LAT 1, lattice mode: pix = the COMPACT pixel index; the raw correction always goes to corr, disp is not touched)
template <int HEAD, int DWK, int MID, int LAT = 0>
__device__ __forceinline__ void head_out(const FrfDev& p, const unsigned char* sW, const float (&acc)[2][MID / 8][4], size_t pix,
                                         bool refine, float d, int lane);
template <int HEAD, int DWK, int MID, int LAT = 0>
__device__ __forceinline__ void head_tail(const FrfDev& p, const unsigned char* sW, const uint32_t (&a1)[2][MID / 16][4], size_t pix,
                                          bool refine, float d, int lane) {
  using L = LayB<HEAD, DWK, MID>;
  constexpr int NT = L::NT, KC = L::KC;
  float acc[2][NT][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[mi][n][0] = acc[mi][n][1] = acc[mi][n][2] = acc[mi][n][3] = 0.f;
#pragma unroll
  for (int c = 0; c < KC; ++c)
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const uint2 b = frag16(sW + L::H1 + (c * NT + n) * 256, lane);
      mma16(acc[0][n], a1[0][c], b);
      mma16(acc[1][n], a1[1][c], b);
    }
  head_out<HEAD, DWK, MID, LAT>(p, sW, acc, pix, refine, d, lane);
}
// h1 bias + ReLU, h2 (MID -> 2, fp32) on the h1 C fragments, quad reduction, update of the pixel each lane owns
template <int HEAD, int DWK, int MID, int LAT>
__device__ __forceinline__ void head_out(const FrfDev& p, const unsigned char* sW, const float (&acc)[2][MID / 8][4], size_t pix,
                                         bool refine, float d, int lane) {
  using L = LayB<HEAD, DWK, MID>;
  const int g = lane >> 2, t = lane & 3;
  const float* b1 = reinterpret_cast<const float*>(sW + L::H1B);
  const float* w2 = reinterpret_cast<const float*>(sW + L::H2W);
  const float* b2 = reinterpret_cast<const float*>(sW + L::H2B);
  // block mode (LAT 5 / 6): the tail with 2 NB outputs (nothing for LAT 0..4); the two-output tail below then stores nothing
  BlkOut<MID, LAT>::out(p, b1, reinterpret_cast<const float*>(sW + L::BYTES), acc, pix, refine, lane);
  float o[2][2][2];                                                         // [m tile][row g | g+8][output]
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int n = 0; n < L::NT; ++n)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ch = 8 * n + 2 * t + j;
          const float h = fmaxf(acc[mi][n][2 * hr + j] + b1[ch], 0.f);
          s0 = fmaf(h, w2[ch], s0);
          s1 = fmaf(h, w2[MID + ch], s1);
        }
      o[mi][hr][0] = s0; o[mi][hr][1] = s1;
    }
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float v = o[mi][hr][j];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        o[mi][hr][j] = v;
      }
  const int mi = t >> 1, hr = t & 1;
  const float o0 = (mi ? (hr ? o[1][1][0] : o[1][0][0]) : (hr ? o[0][1][0] : o[0][0][0])) + b2[0];
  const float o1 = (mi ? (hr ? o[1][1][1] : o[1][0][1]) : (hr ? o[0][1][1] : o[0][0][1])) + b2[1];
  (void)g;
  if (LAT < 5 && refine) {
    const float delta = __fmul_rn(p.amp, tanhf(o0));
    const float gate = 1.f / __fadd_rn(1.f, expf(-o1));
    if (LAT || p.smr > 0) p.corr[pix] = __fmul_rn(gate, delta);          // smoothed and applied by frf_smooth_kernel (lattice mode:
    else p.disp[pix] = fmaxf(__fadd_rn(d, __fmul_rn(gate, delta)), 0.f);  // by frf_smooth_lat_kernel, from the compact corr)
  }
}

// LAT 1 (round 26, lattice mode; LAT 0 = the code before, unchanged): the same head on the COMPACT grid Hc x Wc (z / flag / corr compact;
// a 3x3 layer on the compact grid = the lattice net's dilated layer at the lattice pixels, zero padding at the compact border). Hc / Wc
// need not be multiples of the tile: the last tile row / column may be partial (z outside the grid is zero-filled by the fetch; the
// lanes whose pixel lies outside write nothing). Head types without a hidden 3x3 layer only (mlp, ctx).
template <int HEAD, int DWK, int MID, int LAT = 0>
__global__ void __launch_bounds__(kTB, 2) frf_head_kernel(const FrfDev p) {
  static_assert(!LAT || HEAD == 0 || HEAD == 1, "lattice mode: mlp / ctx heads (the dw heads' hidden layer would need the grid test)");
  static_assert(LAT <= 1 || LAT >= 5, "frf_head_kernel: LAT 0, 1 (lattice), 5 / 6 (block mode); the two-level lattice is for ctx2 heads");
  using L = LayB<HEAD, DWK, MID>;
  constexpr int NT = L::NT, KC = L::KC;                                     // n tiles / k chunks of the hidden layers (mid 32: 4 / 2)
  constexpr bool BLK = LAT >= 5;                                            // block mode: flag / corr dense, the tail BlkOut
  constexpr int WBYTES = L::BYTES + BlkX<MID, LAT>::BYTES;                  // weight block (block mode: + the h2 extension)
  constexpr int HZ = HEAD == 1 ? 1 : (HEAD == 2 ? DWK / 2 : 0);
  constexpr int ZTR = kTY + 2 * HZ, ZTC = kTX + 2 * HZ, NP = ZTR * ZTC;
  constexpr int ZB = (NP * kZp * 2 + 15) & ~15;
  constexpr int AB = (kTY * kTX * kAS * 2 + 15) & ~15;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* sW = smem;
  constexpr int ZR = (HEAD == 2 && !L::FOLD) ? (ZB > AB ? ZB : AB) : ZB;   // one z buffer (dw5/7: also the depthwise output, aliased)
  constexpr bool DB = HEAD != 2;                                            // z double buffering (mlp / ctx: 2 blocks / SM still fit on sm_87)
  __half* sZ0 = reinterpret_cast<__half*>(smem + WBYTES);                  // z tiles + halo [ZTR][ZTC][24]: this tile / the next
  __half* sZ1 = reinterpret_cast<__half*>(smem + WBYTES + (DB ? ZR : 0));
  __half* sH = reinterpret_cast<__half*>(smem + WBYTES + (DB ? 2 : 1) * ZR);     // dw: h0 output [NP][kAS]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int i = tid; i < WBYTES / 16; i += kTB) reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(p.wB)[i];
  const int H = LAT ? p.Hc : p.H, W = LAT ? p.Wc : p.W;                    // (lattice mode: the compact grid, partial tiles included)
  const int ntx = LAT ? (W + kTX - 1) / kTX : W / kTX, nty = LAT ? (H + kTY - 1) / kTY : H / kTY, ntiles = p.runs * nty * ntx;
  float wdw[HEAD == 2 ? DWK * DWK : 1];
  float bdw = 0.f;
  if (HEAD == 2) {
    __syncthreads();
#pragma unroll
    for (int k = 0; k < (HEAD == 2 ? DWK * DWK : 1); ++k) wdw[k] = reinterpret_cast<const float*>(sW + L::HD)[lane * DWK * DWK + k];
    bdw = reinterpret_cast<const float*>(sW + L::HDB)[lane];
  }
  // ldmatrix row of this lane within a 16-row A tile, and its k half
  const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lkh = (lane >> 4) * 8;

  // z tile (+ halo) of `tile` -> buf with cp.async (double buffering: the next tile's copy overlaps this tile's compute)
  auto fetch = [&](int tl, __half* buf) {
    const int rn = tl / (nty * ntx), rm = tl - rn * nty * ntx, yy0 = (rm / ntx) * kTY, xx0 = (rm % ntx) * kTX;
    for (int i = tid; i < NP * 3; i += kTB) {
      const int q = i / 3, part = i - q * 3, zy = q / ZTC, zx = q - zy * ZTC, gy = yy0 - HZ + zy, gx = xx0 - HZ + zx;
      const bool in = gy >= 0 && gy < H && gx >= 0 && gx < W;
      const __half* src = p.z + ((static_cast<size_t>(rn) * H + (in ? gy : 0)) * W + (in ? gx : 0)) * kZp + part * 8;
      cp_async16(reinterpret_cast<uint4*>(buf) + i, src, in ? 16 : 0);
    }
  };
  if (DB && static_cast<int>(blockIdx.x) < ntiles) fetch(blockIdx.x, sZ0);
  cp_async_commit();
  int it_ = 0;
  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x, ++it_) {
    const int run = tile / (nty * ntx), rem = tile - run * nty * ntx, ty = rem / ntx, tx = rem - ty * ntx;
    const int y0 = ty * kTY, x0 = tx * kTX;
    __half* sZ = (it_ & 1) ? sZ1 : sZ0;
    __half* sA = sZ;                                                        // dw: depthwise output [TY*TX][kAS] (aliases this tile's z)
    // the pixel this lane updates at the end (row = warp; lane t of quad g: m tile t / 2, row half t % 2), loaded early
    // (lattice mode: a compact pixel, which may lie outside the grid in a partial tile: nothing to update; disp is not read)
    // (block mode: the DENSE index of the lane's lattice pixel; the tail reads the dense flags of its block)
    const bool myin = !LAT || (y0 + warp < H && x0 + 16 * (t >> 1) + g + 8 * (t & 1) < W);
    const size_t mypix = !myin ? 0 : BLK ? (static_cast<size_t>(run) * p.H + (y0 + warp) * p.ly) * p.W + (x0 + 16 * (t >> 1) + g + 8 * (t & 1)) * p.lx
                                         : (static_cast<size_t>(run) * H + y0 + warp) * W + x0 + 16 * (t >> 1) + g + 8 * (t & 1);
    const bool myref = myin && (BLK || p.flag[mypix] != 0);
    const float myd = LAT ? 0.f : p.disp[mypix];
    __syncthreads();                                                        // weights loaded; previous tile's readers of the other buffer done
    if (DB) {
      if (tile + static_cast<int>(gridDim.x) < ntiles) fetch(tile + gridDim.x, (it_ & 1) ? sZ0 : sZ1);
      cp_async_commit();
      cp_async_wait1();                                                     // this tile's copies (all but the newest group) landed
    } else {
      fetch(tile, sZ0);
      cp_async_commit();
      cp_async_wait0();
    }
    __syncthreads();
    uint32_t a1[2][KC][4];                                                  // h1 operand: [m tile][k chunk][4]
    const int r = warp;                                                     // tile row of this warp (kTY == 8 warps)
    if (HEAD != 2) {
      float acc[2][NT][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[mi][n][0] = acc[mi][n][1] = acc[mi][n][2] = acc[mi][n][3] = 0.f;
#pragma unroll
      for (int tap = 0; tap < L::T; ++tap) {
        const int ky = HEAD == 1 ? tap / 3 : 0, kx = HEAD == 1 ? tap % 3 : 0;
        uint32_t a[2][4], a8[2][2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const __half* rowp = sZ + ((r + ky) * ZTC + 16 * mi + lrow + kx) * kZp;
          ldsm4(a[mi], rowp + lkh);
          ldsm2(a8[mi], rowp + 16);
        }
        const unsigned char* wt = sW + L::H0 + tap * L::H0T;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint2 b = frag16(wt + n * 256, lane);
          mma16(acc[0][n], a[0], b);
          mma16(acc[1][n], a[1], b);
          const uint32_t b8 = frag8(wt + NT * 256 + n * 128, lane);
          mma8(acc[0][n], a8[0], b8);
          mma8(acc[1][n], a8[1], b8);
        }
      }
      const float* b0 = reinterpret_cast<const float*>(sW + L::H0B);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int c = 0; c < KC; ++c) {
          float h[2][4];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int n = 2 * c + j;
            const float u = b0[8 * n + 2 * t], v = b0[8 * n + 2 * t + 1];
            h[j][0] = fmaxf(acc[mi][n][0] + u, 0.f); h[j][1] = fmaxf(acc[mi][n][1] + v, 0.f);
            h[j][2] = fmaxf(acc[mi][n][2] + u, 0.f); h[j][3] = fmaxf(acc[mi][n][3] + v, 0.f);
          }
          a1[mi][c][0] = pack2(h[0][0], h[0][1]); a1[mi][c][1] = pack2(h[0][2], h[0][3]);
          a1[mi][c][2] = pack2(h[1][0], h[1][1]); a1[mi][c][3] = pack2(h[1][2], h[1][3]);
        }
    } else {
      // h0 (1x1) on every pixel of the tile and its halo; h outside the grid = 0 (the depthwise conv's zero padding)
      const float* b0 = reinterpret_cast<const float*>(sW + L::H0B);
      for (int mt = warp; mt < (NP + 15) / 16; mt += kTB / 32) {
        float acc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
        int q = 16 * mt + lrow;
        q = q < NP ? q : NP - 1;
        uint32_t a[4], a8[2];
        ldsm4(a, sZ + q * kZp + lkh);
        ldsm2(a8, sZ + q * kZp + 16);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          mma16(acc[n], a, frag16(sW + L::H0 + n * 256, lane));
          mma8(acc[n], a8, frag8(sW + L::H0 + NT * 256 + n * 128, lane));
        }
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int qq = 16 * mt + g + 8 * hr;
          if (qq < NP) {
            const int zy = qq / ZTC, zx = qq - zy * ZTC, gy = y0 - HZ + zy, gx = x0 - HZ + zx;
            const bool in = gy >= 0 && gy < H && gx >= 0 && gx < W;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
              const float u = b0[8 * n + 2 * t], v = b0[8 * n + 2 * t + 1];
              const float h0 = in ? fmaxf(acc[n][2 * hr] + u, 0.f) : 0.f, h1 = in ? fmaxf(acc[n][2 * hr + 1] + v, 0.f) : 0.f;
              *reinterpret_cast<uint32_t*>(sH + qq * kAS + 8 * n + 2 * t) = pack2(h0, h1);
            }
          }
        }
      }
      __syncthreads();
      if (L::FOLD) {                                                        // dw3: folded 3x3 conv 32 -> 32 on h (tensor cores)
        float acc[2][NT][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int n = 0; n < NT; ++n) acc[mi][n][0] = acc[mi][n][1] = acc[mi][n][2] = acc[mi][n][3] = 0.f;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
          const int ky = tap / 3, kx = tap % 3;
#pragma unroll
          for (int c = 0; c < KC; ++c) {
            uint32_t a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) ldsm4(a[mi], sH + ((r + ky) * ZTC + 16 * mi + lrow + kx) * kAS + 16 * c + lkh);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
              const uint2 b = frag16(sW + L::H1F + ((tap * KC + c) * NT + n) * 256, lane);
              mma16(acc[0][n], a[0], b);
              mma16(acc[1][n], a[1], b);
            }
          }
        }
        head_out<HEAD, DWK, MID, LAT>(p, sW, acc, mypix, myref, myd, lane);
        continue;
      }
      if (!L::FOLD) {
        // depthwise DWK x DWK (fp32): lane = channel, 8 consecutive pixels per item (sliding window)
        for (int item = warp; item < kTY * (kTX / 8); item += kTB / 32) {
          const int rr = item / (kTX / 8), s8 = (item - rr * (kTX / 8)) * 8;
          float out[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) out[i] = bdw;
#pragma unroll
          for (int ky = 0; ky < DWK; ++ky) {
            float rw[8 + DWK - 1];
#pragma unroll
            for (int i = 0; i < 8 + DWK - 1; ++i) rw[i] = __half2float(sH[((rr + ky) * ZTC + s8 + i) * kAS + lane]);
#pragma unroll
            for (int kx = 0; kx < DWK; ++kx) {
              const float w = wdw[ky * DWK + kx];
#pragma unroll
              for (int i = 0; i < 8; ++i) out[i] = fmaf(w, rw[i + kx], out[i]);
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) sA[(rr * kTX + s8 + i) * kAS + lane] = __float2half_rn(out[i]);
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int c = 0; c < KC; ++c) ldsm4(a1[mi][c], sA + (r * kTX + 16 * mi + lrow) * kAS + 16 * c + lkh);
      }
    }
    head_tail<HEAD, DWK, MID, LAT>(p, sW, a1, mypix, myref, myd, lane);
  }
}

// ----------------------------------------------------------------------------------------------- ctx2 head kernel --
// Round 24 ctx2 heads: FineRefine4 head2 = 1 (head 'ctx'; work/design_r24/learn/fine_refine4.py) and its FineRefine6 forms
// (work/design_r24/learn/fine_refine6.py: midb, hdil, head3). With 3x3 convs h0 (K + 8 (+ 2) -> MIDA), h0b (MIDA -> MIDB, dilation DIL)
// and, for NL = 3 (FineRefine6 head3), h0c (MIDB -> MIDB):
//   NL 2: h = relu(h0b(relu(h0(z))))        NL 3: h = relu(h0c(relu(h0b(relu(h0(z))))))
// (zero padding at the grid border for EVERY layer: z = 0 and every layer's activations = 0 outside the grid), then h1 (MIDB -> MIDB),
// h2 / update as the other heads. Forms (MIDA, MIDB, DIL, NL) = (16, 16, 1, 2) and (32, 32, 1, 2) (the round-24 ctx2 heads mid 16 / 32),
// (16, 32, 1, 2), (24, 16, 1, 2), (32, 16, 1, 2), (24, 24, 1, 2), (16, 16, 2, 2) and (16, 16, 1, 3) (round 24 batch X).
// One block per TY x 32 pixel tile at a time (256 threads, persistent; tile index arithmetic with the compiled F7 grid kH x kW, as the
// feature kernel; TY = 16 for MIDA 16 with NL 2 and for (24, 16, 1, 2), else 8):
// (DIL = 12, the dilation PAIR (dy, dx) = (1, 2) of the block 2 x 1 head: every halo below is then per axis, rows from dy and columns
// from dx: h0 on the tile + (1, 2), z on the tile + (2, 3); C2T's HZ0 / ZH are the rows', HZX / ZHX the columns'.)
//   z     the tile + ZH-pixel halo (ZH = 2; 3 for DIL 2 or NL 3; (TY + 2 ZH) x (32 + 2 ZH) records = rows of 3 (32 + 2 ZH) 16-byte chunks)
//         in ONE shared buffer via cp.async (thread t < 2 x chunks per row copies chunk t % (chunks per row) of the rows t / (chunks per
//         row) + 2 i); the next tile's copy is issued as soon as the first layer has read this one, so it overlaps the later layers and
//         the tail
//   h0    3x3 conv (K + 8 (+ 2) -> MIDA) on the tile + HZ0-pixel halo (HZ0 = ZH - 1) in m tiles of 16 linear pixels; warp w owns m tiles
//         w, w + 8, w + 16, ... (two branch-free code paths: MPW or MPW - 1 m tiles), which share every B fragment; accumulators start at
//         the bias), ReLU, 0 outside the grid -> fp16 h in shared memory as MIDA / 8 planes [pixels + 1][8 halves] (the C-fragment stores
//         and the ldmatrix rows are conflict-free without padding; the extra pixel is a dummy slot for the rows of the last m tile)
//   h0b   (NL 3 only) 3x3 conv MIDA -> MIDB (dilation DIL) on the tile + 1-pixel halo, m tiles as h0 (A rows from the h planes), bias,
//         ReLU, 0 outside the grid -> MIDB / 8 planes of the same form
//   last  the last 3x3 layer (NL 2: h0b, MIDA -> MIDB, dilation DIL; NL 3: h0c, MIDB -> MIDB) per warp TY / 8 tile rows (2 m tiles of 16
//         pixels each, sharing the B fragments), 9 taps x the input's k chunks (16 channels each, plus one of 8 for a 24-wide input) on
//         the tensor cores (the folded dw3 conv's loop; accumulators start at the bias), ReLU -> h1 operand -> c2_tail per row (h1 / h2 /
//         update: head_tail with the ctx2 weight layout and k chunks (16, 8) for MIDB 24)
// Weights in shared memory: LayC (for (16, 16, 1, 2) / (32, 32, 1, 2) byte for byte LayB<3, 1, MID>, the round-24 ctx2 layout).
template <int MIDA, int MIDB, int NL>
struct LayC {
  static_assert((MIDA == 16 || MIDA == 24 || MIDA == 32) && (MIDB == 16 || MIDB == 24 || MIDB == 32) && (NL == 2 || NL == 3), "ctx2 form");
  static constexpr int NTA = MIDA / 8, NTB = MIDB / 8;                      // n tiles of h0 / of h0b, h0c, h1
  static constexpr int KCA = MIDA / 16, K8A = MIDA % 16 ? 1 : 0;            // k chunks of a MIDA-wide input: 16 channels each (+ one of 8)
  static constexpr int KCB = MIDB / 16, K8B = MIDB % 16 ? 1 : 0;            // ... of a MIDB-wide input (h0c, h1)
  static constexpr int H0 = 0;                                              // h0 per tap: chunks (16, 8) x NTA n tiles = NTA x 384 B
  static constexpr int H0T = NTA * 384;
  static constexpr int H0B = 9 * H0T;                                       // h0 bias [MIDA] fp32
  static constexpr int H1 = H0B + 4 * MIDA;                                 // h1 (MIDB -> MIDB): k16 chunk c, n tile n at (c NTB + n) 256,
  static constexpr int H1B = H1 + KCB * NTB * 256 + K8B * NTB * 128;        // then the k8 chunk (n 128); bias [MIDB] fp32
  static constexpr int H2W = H1B + 4 * MIDB;                                // [2][MIDB] fp32
  static constexpr int H2B = H2W + 8 * MIDB;                                // 2 fp32 (16 B)
  static constexpr int H1F = H2B + 16;                                      // h0b (MIDA -> MIDB) per tap (TBA bytes): k16 chunks c, n tiles
  static constexpr int TBA = KCA * NTB * 256 + K8A * NTB * 128;             // at (c NTB + n) 256, then the k8 chunk
  static constexpr int HBB = H1F + 9 * TBA;                                 // h0b bias [MIDB] fp32
  static constexpr int HCF = HBB + 4 * MIDB;                                // NL 3: h0c (MIDB -> MIDB) per tap (TBB bytes), bias [MIDB] at HCB
  static constexpr int TBB = KCB * NTB * 256 + K8B * NTB * 128;
  static constexpr int HCB = HCF + 9 * TBB;
  static constexpr int BYTES = NL == 3 ? HCB + 4 * MIDB : HBB + 4 * MIDB;
};
template <int MID>                                                          // the version-1 ctx2 heads keep the round-24 weight layout
constexpr bool SameC2Layout() {
  using A = LayC<MID, MID, 2>;
  using B = LayB<3, 1, MID>;
  return A::H0 == B::H0 && A::H0T == B::H0T && A::H0B == B::H0B && A::H1 == B::H1 && A::H1B == B::H1B && A::H2W == B::H2W && A::H2B == B::H2B &&
         A::H1F == B::H1F && A::HBB == B::HBB && A::BYTES == B::BYTES && A::TBA == B::KC * B::NT * 256;
}
static_assert(SameC2Layout<16>() && SameC2Layout<32>(), "LayC (16, 16, 2) / (32, 32, 2) must equal the round-24 ctx2 layout LayB<3, 1, MID>");

// The dilation of the SECOND 3x3 layer per axis, (rows, columns), from the kernels' DIL parameter: 1, 2 = that dilation both ways (every
// form before); a two-digit value = the pair 10 dy + dx, of which 12 = (dy, dx) = (1, 2) is instantiated (FineRefine11 hdyx [1, 2]: the
// block 2 x 1 head, whose taps are then 2 px apart both ways). A code in the one parameter and not a second parameter: the template
// argument lists (= the symbol names) and the machine code of every kernel accepted before stay what they were.
constexpr int C2DY(int dil) { return dil >= 10 ? dil / 10 : dil; }
constexpr int C2DX(int dil) { return dil >= 10 ? dil % 10 : dil; }
template <int MIDA, int MIDB, int DIL, int NL>
struct C2T {                                                                // ctx2 tile geometry per form
  static constexpr int TY = ((MIDA == 16 && NL == 2) || (MIDA == 24 && MIDB == 16 && DIL == 1 && NL == 2)) ? 16 : 8;   // tile rows
  static constexpr int DY = C2DY(DIL), DX = C2DX(DIL);                      // dilation of the second 3x3 layer: rows, columns
  static constexpr int HZ0 = NL == 3 ? 1 + DY : DY;                         // halo of h0's output: rows
  static constexpr int HZX = NL == 3 ? 1 + DX : DX;                         // ... and columns (= HZ0 unless DIL is a pair)
  static constexpr int ZH = HZ0 + 1;                                        // halo of the z tile: rows
  static constexpr int ZHX = HZX + 1;                                       // ... and columns
  static constexpr int ZC = kTX + 2 * ZHX;                                  // z tile columns (records): 36 | 38
  static constexpr int ZT = 3 * ZC;                                         // 16-byte chunks per z tile row (108 | 114)
  static constexpr int HC = kTX + 2 * HZX;                                  // h0 output columns: 34 | 36
  static constexpr int NPZ = (TY + 2 * ZH) * ZC;                            // z records of the tile + halo
  static constexpr int NPH = (TY + 2 * HZ0) * HC;                           // h0 pixels of the tile + halo
  static constexpr int MT = (NPH + 15) / 16;                                // h0 m tiles (TY 8 / 16, HZ0 1: 22 / 39)
  static constexpr int MPW = (MT + kTB / 32 - 1) / (kTB / 32);              // h0 m tiles of the busiest warps (3 / 5)
  static constexpr int BC = kTX + 2;                                        // NL 3: h0b output (tile + 1-pixel halo): columns, pixels, m
  static constexpr int NPB = (TY + 2) * BC;                                 // tiles, m tiles of the busiest warps
  static constexpr int MTB = (NPB + 15) / 16;
  static constexpr int MPWB = (MTB + kTB / 32 - 1) / (kTB / 32);
  static constexpr int SMEM_Z = (NPZ * kZp * 2 + 15) & ~15;
  static constexpr int SMEM_H = (MIDA / 8) * (NPH + 1) * 16;
  static constexpr int SMEM_B = NL == 3 ? (MIDB / 8) * (NPB + 1) * 16 : 0;
  static_assert(ZT > 0 && MT > 0 && MPW > 0 && MTB > 0 && MPWB > 0, "ctx2 tile geometry");   // (and every member is referenced in
};                                                                          // every unit that names a form: no nvcc warning #177-D)
// frf_head2s_kernel (the sweep arrangement of the form (MIDA, MIDB, DIL 2, NL 2)): CR h rows are carried from tile to tile, and the z
// buffer holds only the TY + 2 z rows under the TY new h rows of a tile
template <int MIDA, int MIDB>
struct C2S {
  static constexpr int CR = 2 * C2T<MIDA, MIDB, 2, 2>::HZ0;                 // carried h rows (4)
  static constexpr int ZR = C2T<MIDA, MIDB, 2, 2>::TY + 2 * C2T<MIDA, MIDB, 2, 2>::ZH - CR;   // z buffer rows (18)
  static constexpr int SMEM_Z = (ZR * C2T<MIDA, MIDB, 2, 2>::ZC * kZp * 2 + 15) & ~15;
};

// S2D BLOCK HEAD (round 26; FineRefine12, blocks of SY x SX pixels): geometry and weight layouts of its two kernels (below, after the
// sweep kernel). First-layer kernel frf_s2dh_kernel<SY, SX, MIDA>: a block walks down strips of TXC compact columns in steps of SR
// compact rows = NMS m tiles of 16 compact pixels. Its first AW warps COMPUTE (each NM m tiles of the step with all NTA n tiles: one
// ldmatrix and one weight load serve NTA / NM NTA mma; the kernel is bound by the tensor units' throughput, which 4 warps with >= 4
// independent mma chains each saturate), the other warps FETCH. The z strip = the dense records of the strip's blocks + a 1-block halo
// left and right (ZC records per row); its rows live in a RING of RR rows: a step reads WIN = SY (SR + 2) rows, of which NEW = SY SR
// are new (the others it shares with the step above), and the NEW rows of the next step are copied into the RR - WIN rows it does not
// read while it computes. A window row = one dense z row of the 3 SY x 3 SX footprint = 3 SX CONTIGUOUS z records = RK halves of k,
// taken as NK16 k16 chunks (+ one k8 chunk for SX 1). Weights: per window row r and k chunk the B fragments of the NTA = 2 n tiles
// INTERLEAVED per lane (one load per lane gives both): k16 chunk c at r ROWB + c NTA 256, lane l, n tile n at + (l NTA + n) 8; then the
// k8 chunk at r ROWB + NK16 NTA 256, lane l, n tile n at + (l NTA + n) 4; then the bias [MIDA] fp32.
// ROW-LATTICE S2D HEAD (FineRefine13, ry 2, sx 2): the same kernel as <1, 2, MIDA>, MIDA 16 or 32, on the ROW-COMPACT z map of the
// block (2, 1) feature kernel: SY = 1 z row per compact row (the z rows are the lattice rows), SX = 2 z records per compact column (a
// record = the lattice pixel's 8 cues, K cosines and block cue), NTA = 2 | 4 n tiles. Its values: TXC 16, SR 8, NMS 8, NM 2, NS 1,
// ZC 36, NEW 8, WIN 10, RR 18, SMEM_Z 31104 B, WR 3, RK 144, NK16 9, NK8 0, ROWB 4608 | 9216, BYTES 13888 | 27776. Its tail kernel is
// frf_s2dt_kernel<2, 2, MIDA, 32> (the output block has 2 x 2 pixels), which reads its weights at S2G<2, 2, MIDA>::BYTES: (2, 2, 32)
// is admitted for that offset (55424) and LAT only, no first-layer kernel of that form exists.
template <int SY, int SX, int MIDA>
struct S2G {
  static_assert((SY == 2 && (SX == 1 || SX == 2) && MIDA == 16) || (SY == 1 && SX == 2 && (MIDA == 16 || MIDA == 32)) ||
                (SY == 2 && SX == 2 && MIDA == 32),
                "S2D block head: blocks of 2 x 1 or 2 x 2 pixels, first layer 16 wide; row-lattice S2D head: (1, 2), 16 or 32 wide");
  static constexpr int NB = SY * SX;                                        // pixels (z records) per block
  static constexpr int LAT = (NB == 2 && SY == 2) ? 5 : 6;                  // the tail's BlkOut / BlkX code (2 | 4 pixels per block; the
                                                                            // row-lattice form: 2 z records, 4 pixels)
  static constexpr int NTA = MIDA / 8;
  static constexpr int TXC = SX == 2 ? 16 : 32;                             // strip width (compact columns)
  static constexpr int SR = (SY == 2 && SX == 2) ? 4 : 8;                   // compact rows per step
  static constexpr int NMS = SR * TXC / 16;                                 // m tiles per step (4 | 16)
  static constexpr int AW = 4;                                              // warps that compute; the others fetch
  static constexpr int NM = NMS / AW;                                       // m tiles per computing warp (1 | 4)
  static constexpr int NS = NM * NTA >= 4 ? 1 : 4 / (NM * NTA);             // partial sums per accumulator (2 | 1): >= 4 mma chains per warp
  static constexpr int NFT = kTB - 32 * AW;                                 // fetching threads (128)
  static constexpr int ZC = SX * (TXC + 2);                                 // z strip columns (dense records): 36 | 34
  static constexpr int ZT = 3 * ZC;                                         // 16-byte chunks per z row
  static constexpr int NEW = SY * SR;                                       // new z rows per step (8 | 16)
  static constexpr int WIN = NEW + 2 * SY;                                  // z rows a step reads (12 | 20)
  static constexpr int RR = WIN + NEW;                                      // ring rows (20 | 36)
  static constexpr int SMEM_Z = RR * ZC * kZp * 2;                          // 34560 | 58752 B
  static constexpr int WR = 3 * SY;                                         // window rows
  static constexpr int RK = 3 * SX * kZp;                                   // k of a window row (halves): 144 | 72
  static constexpr int NK16 = RK / 16, NK8 = (RK % 16) / 8;                 // its k16 chunks (9 | 4) and k8 chunk (0 | 1)
  static constexpr int ROWB = NTA * (NK16 * 256 + NK8 * 128);               // B fragments of a window row
  static constexpr int H0B = WR * ROWB;                                     // bias [MIDA] fp32
  static constexpr int BYTES = H0B + 4 * MIDA;                              // 27712 | 13888 B
};
// Tail kernel frf_s2dt_kernel<SY, SX, MIDA, MIDB>: tiles of 16 x 16 compact pixels (a warp: the 16 columns of two tile rows = two m
// tiles); the first layer's output of the tile + 1-pixel halo as MIDA / 8 planes [NPH + 1][8 halves], two buffers (the next tile's
// planes arrive while this tile is computed). Weights: LayC<MIDA, MIDB, 2> (its h0 area unused) + the h2 extension BlkX, after the
// first-layer kernel's block.
template <int MIDA>
struct S2T {
  static constexpr int TY = 16, TX = 16, HC = TX + 2, NPH = (TY + 2) * HC, PS = NPH + 1;
  static constexpr int HB = (MIDA / 8) * PS * 16;                           // one buffer of planes (10400 B)
  static constexpr int NCH = (MIDA / 8) * NPH;                              // 16-byte chunks of a tile's planes (648)
};

// ldmatrix / cp.async on 32-bit shared-space addresses (computed once per kernel; the tap offsets become immediates)
__device__ __forceinline__ void ldsm4a(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm2a(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void cp_async16a(uint32_t s, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(src_bytes));
}

// h0 of the warp's NM m tiles (m tile i = mt0 + 8 i; zs[i] = shared address of this lane's ldmatrix row: z record of its pixel's window
// origin + its k half): accumulators start at the bias, ReLU, 0 outside the grid (bad: per (i, row half) a 4-bit field, nonzero = this
// lane's pixel lies outside the grid for this tile), fp16 -> h planes at sH (plane stride NPH + 1)
template <int MIDA, int MIDB, int DIL, int NL, int NM>
__device__ __forceinline__ void c2_h0(const unsigned char* sW, __half* sH, const uint32_t (&zs)[C2T<MIDA, MIDB, DIL, NL>::MPW], int mt0,
                                      uint64_t bad, int lane) {
  using L = LayC<MIDA, MIDB, NL>;
  using G = C2T<MIDA, MIDB, DIL, NL>;
  constexpr int NT = L::NTA, NW = kTB / 32, NPH = G::NPH, PS = G::NPH + 1;
  const int g = lane >> 2, t = lane & 3;
  const float* b0 = reinterpret_cast<const float*>(sW + L::H0B);
  float acc[NM][NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const float u = b0[8 * n + 2 * t], v = b0[8 * n + 2 * t + 1];
#pragma unroll
    for (int i = 0; i < NM; ++i) {
      acc[i][n][0] = u; acc[i][n][1] = v; acc[i][n][2] = u; acc[i][n][3] = v;
    }
  }
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const uint32_t off = static_cast<uint32_t>(((tap / 3) * G::ZC + tap % 3) * kZp * 2);
    const unsigned char* wt = sW + L::H0 + tap * L::H0T;
    uint2 b[NT];
    uint32_t b8[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      b[n] = frag16(wt + n * 256, lane);
      b8[n] = frag8(wt + NT * 256 + n * 128, lane);
    }
#pragma unroll
    for (int i = 0; i < NM; ++i) {
      uint32_t a[4], a8[2];
      ldsm4a(a, zs[i] + off);
      ldsm2a(a8, zs[i] + off + 32);                                         // channels 16..23 (lanes 0..15 have k half 0)
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        mma16(acc[i][n], a, b[n]);
        mma8(acc[i][n], a8, b8[n]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < NM; ++i)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      int q = 16 * (mt0 + NW * i) + g + 8 * hr;
      if (i == G::MPW - 1) q = min(q, NPH);                                 // (the m tiles before the last lie inside)
      const bool out = (bad & (uint64_t{15} << (4 * (2 * i + hr)))) != 0u;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint32_t hv = pack2(fmaxf(acc[i][n][2 * hr], 0.f), fmaxf(acc[i][n][2 * hr + 1], 0.f));
        *reinterpret_cast<uint32_t*>(sH + (n * PS + q) * 8 + 2 * t) = out ? 0u : hv;
      }
    }
}

// NL 3: h0b (3x3, MIDA -> MIDB, dilation DIL) of the warp's NM m tiles of the tile + 1-pixel halo (m tile i = mt0 + 8 i; hb[i] = shared
// address of this lane's ldmatrix row: h plane 0 | 1 (its k half) at its pixel's window origin in the h0 region), accumulators start at
// the bias, ReLU, 0 outside the grid (bad as in c2_h0) -> fp16 planes at sB (plane stride NPB + 1)
template <int MIDA, int MIDB, int DIL, int NL, int NM>
__device__ __forceinline__ void c2_mid(const unsigned char* sW, __half* sB, const uint32_t (&hb)[C2T<MIDA, MIDB, DIL, NL>::MPWB], int mt0,
                                       uint64_t bad, int lane) {
  using L = LayC<MIDA, MIDB, NL>;
  using G = C2T<MIDA, MIDB, DIL, NL>;
  constexpr int NT = L::NTB, KC = L::KCA, NW = kTB / 32, NPB = G::NPB, PSB = G::NPB + 1, PS = G::NPH + 1;
  static_assert(NL != 3 || G::DY == G::DX, "ctx2 with three 3x3 layers: one dilation for both axes");
  const int g = lane >> 2, t = lane & 3;
  const float* bb = reinterpret_cast<const float*>(sW + L::HBB);
  float acc[NM][NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const float u = bb[8 * n + 2 * t], v = bb[8 * n + 2 * t + 1];
#pragma unroll
    for (int i = 0; i < NM; ++i) {
      acc[i][n][0] = u; acc[i][n][1] = v; acc[i][n][2] = u; acc[i][n][3] = v;
    }
  }
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const uint32_t off = static_cast<uint32_t>(DIL * ((tap / 3) * G::HC + tap % 3) * 16);
    const unsigned char* wt = sW + L::H1F + tap * L::TBA;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
      uint2 b[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n) b[n] = frag16(wt + (c * NT + n) * 256, lane);
#pragma unroll
      for (int i = 0; i < NM; ++i) {
        uint32_t a[4];
        ldsm4a(a, hb[i] + off + static_cast<uint32_t>(2 * c * PS * 16));
#pragma unroll
        for (int n = 0; n < NT; ++n) mma16(acc[i][n], a, b[n]);
      }
    }
    if (L::K8A) {                                                           // 24-wide input: channels 16..23 (plane 2; rows of lanes 0..15)
      uint32_t b8[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n) b8[n] = frag8(wt + KC * NT * 256 + n * 128, lane);
#pragma unroll
      for (int i = 0; i < NM; ++i) {
        uint32_t a8[2];
        ldsm2a(a8, hb[i] + off + static_cast<uint32_t>(2 * KC * PS * 16));
#pragma unroll
        for (int n = 0; n < NT; ++n) mma8(acc[i][n], a8, b8[n]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < NM; ++i)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      int q = 16 * (mt0 + NW * i) + g + 8 * hr;
      if (i == G::MPWB - 1) q = min(q, NPB);                                // (dummy slot NPB for the rows past the last pixel)
      const bool out = (bad & (uint64_t{15} << (4 * (2 * i + hr)))) != 0u;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint32_t hv = pack2(fmaxf(acc[i][n][2 * hr], 0.f), fmaxf(acc[i][n][2 * hr + 1], 0.f));
        *reinterpret_cast<uint32_t*>(sB + (n * PSB + q) * 8 + 2 * t) = out ? 0u : hv;
      }
    }
}

// h1 bias + ReLU, h2 (MIDB -> 2, fp32) on the h1 C fragments, quad reduction, update of the pixel each lane owns (= head_out with the
// ctx2 weight layout; LAT 1 = lattice mode: pix = the compact pixel index, the raw correction always goes to corr)
template <int MIDA, int MIDB, int NL, int LAT = 0>
__device__ __forceinline__ void c2_out(const FrfDev& p, const unsigned char* sW, const float (&acc)[2][MIDB / 8][4], size_t pix,
                                       bool refine, float d, int lane) {
  using L = LayC<MIDA, MIDB, NL>;
  const int g = lane >> 2, t = lane & 3;
  const float* b1 = reinterpret_cast<const float*>(sW + L::H1B);
  const float* w2 = reinterpret_cast<const float*>(sW + L::H2W);
  const float* b2 = reinterpret_cast<const float*>(sW + L::H2B);
  // block mode (LAT 5 / 6): the tail with 2 NB outputs (nothing for LAT 0..4); the two-output tail below then stores nothing
  BlkOut<MIDB, LAT>::out(p, b1, reinterpret_cast<const float*>(sW + L::BYTES), acc, pix, refine, lane);
  float o[2][2][2];                                                         // [m tile][row g | g+8][output]
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int n = 0; n < L::NTB; ++n)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ch = 8 * n + 2 * t + j;
          const float h = fmaxf(acc[mi][n][2 * hr + j] + b1[ch], 0.f);
          s0 = fmaf(h, w2[ch], s0);
          s1 = fmaf(h, w2[MIDB + ch], s1);
        }
      o[mi][hr][0] = s0; o[mi][hr][1] = s1;
    }
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int hr = 0; hr < 2; ++hr)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float v = o[mi][hr][j];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        o[mi][hr][j] = v;
      }
  const int mi = t >> 1, hr = t & 1;
  const float o0 = (mi ? (hr ? o[1][1][0] : o[1][0][0]) : (hr ? o[0][1][0] : o[0][0][0])) + b2[0];
  const float o1 = (mi ? (hr ? o[1][1][1] : o[1][0][1]) : (hr ? o[0][1][1] : o[0][0][1])) + b2[1];
  (void)g;
  if (LAT < 5 && refine) {
    const float delta = __fmul_rn(p.amp, tanhf(o0));
    const float gate = 1.f / __fadd_rn(1.f, expf(-o1));
    if (LAT || p.smr > 0) p.corr[pix] = __fmul_rn(gate, delta);          // smoothed and applied by frf_smooth_kernel (lattice mode:
    else p.disp[pix] = fmaxf(__fadd_rn(d, __fmul_rn(gate, delta)), 0.f);  // by frf_smooth_lat_kernel, from the compact corr)
  }
}
// h1 (MIDB -> MIDB) on the tensor cores from the A fragments a1 (k16 chunks) and a18 (k8 chunk, MIDB 24 only), then c2_out
template <int MIDA, int MIDB, int NL, int LAT = 0>
__device__ __forceinline__ void c2_tail(const FrfDev& p, const unsigned char* sW, const uint32_t (&a1)[2][LayC<MIDA, MIDB, NL>::KCB][4],
                                        const uint32_t (&a18)[2][2], size_t pix, bool refine, float d, int lane) {
  using L = LayC<MIDA, MIDB, NL>;
  constexpr int NT = L::NTB, KC = L::KCB;
  float acc[2][NT][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[mi][n][0] = acc[mi][n][1] = acc[mi][n][2] = acc[mi][n][3] = 0.f;
#pragma unroll
  for (int c = 0; c < KC; ++c)
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const uint2 b = frag16(sW + L::H1 + (c * NT + n) * 256, lane);
      mma16(acc[0][n], a1[0][c], b);
      mma16(acc[1][n], a1[1][c], b);
    }
  if (L::K8B) {
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const uint32_t b8 = frag8(sW + L::H1 + KC * NT * 256 + n * 128, lane);
      mma8(acc[0][n], a18[0], b8);
      mma8(acc[1][n], a18[1], b8);
    }
  }
  c2_out<MIDA, MIDB, NL, LAT>(p, sW, acc, pix, refine, d, lane);
}

// the last 3x3 layer (NL 2: h0b, MIDA -> MIDB, dilation DIL; NL 3: h0c, MIDB -> MIDB) for the tile rows warp + 8 (R0 + rr), rr < RN (2 m
// tiles of 16 pixels each, all sharing the B fragments; accumulators start at the bias), ReLU, then h1 / h2 / update (c2_tail) per row;
// hs = this lane's ldmatrix row in the input planes (tile row warp, column lrow, its k half's plane)
template <int MIDA, int MIDB, int DIL, int NL, int R0, int RN, int LAT, int RPW>
__device__ __forceinline__ void c2_last(const FrfDev& p, const unsigned char* sW, uint32_t hs, const size_t (&mypix)[RPW],
                                        const bool (&myref)[RPW], const float (&myd)[RPW], int lane) {
  using L = LayC<MIDA, MIDB, NL>;
  using G = C2T<MIDA, MIDB, DIL, NL>;
  constexpr int NT = L::NTB;
  constexpr int IC = NL == 3 ? G::BC : G::HC, PSI = NL == 3 ? G::NPB + 1 : G::NPH + 1;
  constexpr int DLY = NL == 3 ? 1 : G::DY, DLX = NL == 3 ? 1 : G::DX;      // its dilation: rows, columns
  constexpr int KC = NL == 3 ? L::KCB : L::KCA, K8 = NL == 3 ? L::K8B : L::K8A;
  constexpr int WF = NL == 3 ? L::HCF : L::H1F, WB = NL == 3 ? L::HCB : L::HBB, TI = NL == 3 ? L::TBB : L::TBA;
  constexpr int KC1 = L::KCB;                                               // k chunks of the h1 operand
  const int t = lane & 3;
  const float* bb = reinterpret_cast<const float*>(sW + WB);
  float acc[RN][2][NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const float u = bb[8 * n + 2 * t], v = bb[8 * n + 2 * t + 1];
#pragma unroll
    for (int rr = 0; rr < RN; ++rr)
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        acc[rr][mi][n][0] = u; acc[rr][mi][n][1] = v; acc[rr][mi][n][2] = u; acc[rr][mi][n][3] = v;
      }
  }
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const int ky = tap / 3, kx = tap % 3;
#pragma unroll
    for (int c = 0; c < KC; ++c) {
      uint32_t a[RN][2][4];
#pragma unroll
      for (int rr = 0; rr < RN; ++rr)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          ldsm4a(a[rr][mi], hs + static_cast<uint32_t>((2 * c * PSI + (8 * (R0 + rr) + DLY * ky) * IC + 16 * mi + DLX * kx) * 16));
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint2 b = frag16(sW + WF + tap * TI + (c * NT + n) * 256, lane);
#pragma unroll
        for (int rr = 0; rr < RN; ++rr) {
          mma16(acc[rr][0][n], a[rr][0], b);
          mma16(acc[rr][1][n], a[rr][1], b);
        }
      }
    }
    if (K8) {                                                             // 24-wide input: channels 16..23 (plane 2; rows of lanes 0..15)
      uint32_t a8[RN][2][2];
#pragma unroll
      for (int rr = 0; rr < RN; ++rr)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          ldsm2a(a8[rr][mi], hs + static_cast<uint32_t>((2 * KC * PSI + (8 * (R0 + rr) + DLY * ky) * IC + 16 * mi + DLX * kx) * 16));
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint32_t b8 = frag8(sW + WF + tap * TI + KC * NT * 256 + n * 128, lane);
#pragma unroll
        for (int rr = 0; rr < RN; ++rr) {
          mma8(acc[rr][0][n], a8[rr][0], b8);
          mma8(acc[rr][1][n], a8[rr][1], b8);
        }
      }
    }
  }
#pragma unroll
  for (int rr = 0; rr < RN; ++rr) {
    uint32_t a1[2][KC1][4];                                               // h1 operand of row rr: [m tile][k chunk][4] (+ k8 chunk a18)
    uint32_t a18[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int c = 0; c < KC1; ++c) {
        a1[mi][c][0] = pack2(fmaxf(acc[rr][mi][2 * c][0], 0.f), fmaxf(acc[rr][mi][2 * c][1], 0.f));
        a1[mi][c][1] = pack2(fmaxf(acc[rr][mi][2 * c][2], 0.f), fmaxf(acc[rr][mi][2 * c][3], 0.f));
        a1[mi][c][2] = pack2(fmaxf(acc[rr][mi][2 * c + 1][0], 0.f), fmaxf(acc[rr][mi][2 * c + 1][1], 0.f));
        a1[mi][c][3] = pack2(fmaxf(acc[rr][mi][2 * c + 1][2], 0.f), fmaxf(acc[rr][mi][2 * c + 1][3], 0.f));
      }
    if (L::K8B) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        a18[mi][0] = pack2(fmaxf(acc[rr][mi][2 * KC1][0], 0.f), fmaxf(acc[rr][mi][2 * KC1][1], 0.f));
        a18[mi][1] = pack2(fmaxf(acc[rr][mi][2 * KC1][2], 0.f), fmaxf(acc[rr][mi][2 * KC1][3], 0.f));
      }
    }
    c2_tail<MIDA, MIDB, NL, LAT>(p, sW, a1, a18, mypix[R0 + rr], myref[R0 + rr], myd[R0 + rr], lane);
  }
}

// TWO-LEVEL lattice (round 26, second step): LAT 2 / 3 / 4 of frf_head2_kernel = lattice mode as LAT 1 (z / flag / h0 on the compact NET
// grid Hc x Wc = H / ly x W / lx; the full grid for a net without a lattice, whose z / flags the LAT 0 feature kernel writes) with a
// CORRECTION lattice (cy, cx) = (SY ly, SX lx) coarser than the net lattice, (SY, SX) = (1, 2) / (2, 1) / (2, 2): h0 (NL 3: and h0b)
// run as in LAT 1 on every net pixel of the tile + halo; the LAST 3x3 layer, h1, h2 and the raw correction are evaluated only at the
// net pixels with row % SY == 0 and column % SX == 0 (tile origins are even) = a conv of stride (SY, SX) over the input planes with its
// usual taps on the net grid (dilation DL). Per warp NU "units" of 16 correction pixels, one mma m tile each (A row j of a unit = the
// plane pixel at column SX j of its row: ldmatrix takes one row address per lane):
//   LAT 2 (1, 2): the even columns of the tile rows warp + 8 u, u < TY / 8          (NU = TY / 8)
//   LAT 3 (2, 1): the columns 16 u .. 16 u + 15 of the tile row 2 warp, u < 2      (NU = 2)
//   LAT 4 (2, 2): the even columns of the tile row 2 warp                           (NU = 1)
// (SY 2 with 8-row tiles: the 4 lattice rows of a tile belong to warps 0..3, warps 4..7 have no last-layer work.) Lane t of quad g owns
// the pixel (unit u = t / 2, A row g + 8 (t % 2)) if u < NU and the pixel lies inside the net grid (partial tiles as in LAT 1). The
// operations per pixel are those of c2_last / c2_tail / c2_out in the same order (accumulators from the bias, taps, k chunks, ReLU, h1,
// bias + ReLU, h2 by fmaf over the lane's channels, quad reduction, + bias), so a correction-lattice pixel gets the bits the LAT 0 / LAT
// 1 kernel computes for it. Outputs, compact on the CORRECTION grid [runs, Hc / SY, Wc / SX]: the raw correction gate x delta -> corr
// where the net-grid flag is set; the flag itself -> flagc at every owned pixel (the lattice smoothing kernels read both).
// C2Lat2<.., LAT> for LAT 0 / 1 is empty and takes its arguments by value (as FeatLat<0>: the kernels without a lattice keep their
// machine code).
template <int MIDA, int MIDB, int DIL, int NL, int LAT, bool TWO = (LAT >= 2 && LAT <= 4)>
struct C2Lat2 {
  template <class... A> static __device__ __forceinline__ void last(A...) {}
};
#if FRF_LAT_KERNELS
template <int MIDA, int MIDB, int DIL, int NL, int LAT>
struct C2Lat2<MIDA, MIDB, DIL, NL, LAT, true> {
  static_assert(LAT >= 2 && LAT <= 4, "two-level lattice: LAT 2 (stride 1, 2), 3 (2, 1) or 4 (2, 2)");
  static_assert(C2DY(DIL) == C2DX(DIL), "two-level lattice: one dilation for both axes");
  static constexpr int SY = LAT >= 3 ? 2 : 1, SX = LAT != 3 ? 2 : 1;       // stride of the last 3x3 layer over the net grid
  static constexpr int NU = LAT == 2 ? C2T<MIDA, MIDB, DIL, NL>::TY / 8 : (LAT == 3 ? 2 : 1);   // units (m tiles) per warp
  // hs = this lane's ldmatrix row of unit 0 in the input planes: tile row SY warp, column SX lrow, its k half's plane
  static __device__ __forceinline__ void last(const FrfDev& p, const unsigned char* sW, uint32_t hs, int run, int y0, int x0, int H, int W,
                                              int warp, int lane) {
    using L = LayC<MIDA, MIDB, NL>;
    using G = C2T<MIDA, MIDB, DIL, NL>;
    constexpr int NT = L::NTB, TY = G::TY;
    constexpr int IC = NL == 3 ? G::BC : G::HC, PSI = NL == 3 ? G::NPB + 1 : G::NPH + 1, DL = NL == 3 ? 1 : DIL;
    constexpr int KC = NL == 3 ? L::KCB : L::KCA, K8 = NL == 3 ? L::K8B : L::K8A;
    constexpr int WF = NL == 3 ? L::HCF : L::H1F, WB = NL == 3 ? L::HCB : L::HBB, TI = NL == 3 ? L::TBB : L::TBA;
    constexpr int KC1 = L::KCB;                                             // k chunks of the h1 operand
    constexpr int UO = LAT == 2 ? 8 * IC : 16;                              // plane pixels from unit u to unit u + 1 (8 rows | 16 columns)
    static_assert(TY % 2 == 0 && kTX % 2 == 0 && NU <= 2, "two-level lattice: even tiles, at most 2 units per warp");
    if (SY * warp >= TY) return;                                            // (8-row tiles, SY 2: no lattice row for warps 4..7)
    const int g = lane >> 2, t = lane & 3, u = t >> 1, hr = t & 1;
    // the correction-lattice pixel this lane owns: its net-grid position, its compact index on the correction grid
    const int row = y0 + SY * warp + (LAT == 2 ? 8 * u : 0), col = x0 + (LAT == 3 ? 16 * u : 0) + SX * (g + 8 * hr);
    const bool own = u < NU && row < H && col < W;
    const size_t cpix = own ? (static_cast<size_t>(run) * (H / SY) + row / SY) * (W / SX) + col / SX : 0;
    const bool refine = own && p.flag[(static_cast<size_t>(run) * H + row) * W + col] != 0;
    if (own) p.flagc[cpix] = refine ? 1 : 0;
    // ---- the last 3x3 layer at the units' 16 pixels (accumulators start at the bias)
    const float* bb = reinterpret_cast<const float*>(sW + WB);
    float acc[NU][NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const float bu = bb[8 * n + 2 * t], bv = bb[8 * n + 2 * t + 1];
#pragma unroll
      for (int i = 0; i < NU; ++i) {
        acc[i][n][0] = bu; acc[i][n][1] = bv; acc[i][n][2] = bu; acc[i][n][3] = bv;
      }
    }
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int ky = tap / 3, kx = tap % 3;
#pragma unroll
      for (int c = 0; c < KC; ++c) {
        uint32_t a[NU][4];
#pragma unroll
        for (int i = 0; i < NU; ++i) ldsm4a(a[i], hs + static_cast<uint32_t>((2 * c * PSI + DL * ky * IC + DL * kx + i * UO) * 16));
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint2 b = frag16(sW + WF + tap * TI + (c * NT + n) * 256, lane);
#pragma unroll
          for (int i = 0; i < NU; ++i) mma16(acc[i][n], a[i], b);
        }
      }
      if (K8) {                                                             // 24-wide input: channels 16..23 (plane 2; rows of lanes 0..15)
        uint32_t a8[NU][2];
#pragma unroll
        for (int i = 0; i < NU; ++i) ldsm2a(a8[i], hs + static_cast<uint32_t>((2 * KC * PSI + DL * ky * IC + DL * kx + i * UO) * 16));
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint32_t b8 = frag8(sW + WF + tap * TI + KC * NT * 256 + n * 128, lane);
#pragma unroll
          for (int i = 0; i < NU; ++i) mma8(acc[i][n], a8[i], b8);
        }
      }
    }
    // ---- ReLU -> h1 operand (as c2_last), h1 (MIDB -> MIDB) on the tensor cores (as c2_tail)
    uint32_t a1[NU][KC1][4];
    uint32_t a18[NU][2];
#pragma unroll
    for (int i = 0; i < NU; ++i) {
#pragma unroll
      for (int c = 0; c < KC1; ++c) {
        a1[i][c][0] = pack2(fmaxf(acc[i][2 * c][0], 0.f), fmaxf(acc[i][2 * c][1], 0.f));
        a1[i][c][1] = pack2(fmaxf(acc[i][2 * c][2], 0.f), fmaxf(acc[i][2 * c][3], 0.f));
        a1[i][c][2] = pack2(fmaxf(acc[i][2 * c + 1][0], 0.f), fmaxf(acc[i][2 * c + 1][1], 0.f));
        a1[i][c][3] = pack2(fmaxf(acc[i][2 * c + 1][2], 0.f), fmaxf(acc[i][2 * c + 1][3], 0.f));
      }
      if (L::K8B) {
        a18[i][0] = pack2(fmaxf(acc[i][2 * KC1][0], 0.f), fmaxf(acc[i][2 * KC1][1], 0.f));
        a18[i][1] = pack2(fmaxf(acc[i][2 * KC1][2], 0.f), fmaxf(acc[i][2 * KC1][3], 0.f));
      }
    }
    float h1[NU][NT][4];
#pragma unroll
    for (int i = 0; i < NU; ++i)
#pragma unroll
      for (int n = 0; n < NT; ++n) h1[i][n][0] = h1[i][n][1] = h1[i][n][2] = h1[i][n][3] = 0.f;
#pragma unroll
    for (int c = 0; c < KC1; ++c)
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint2 b = frag16(sW + L::H1 + (c * NT + n) * 256, lane);
#pragma unroll
        for (int i = 0; i < NU; ++i) mma16(h1[i][n], a1[i][c], b);
      }
    if (L::K8B) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint32_t b8 = frag8(sW + L::H1 + KC1 * NT * 256 + n * 128, lane);
#pragma unroll
        for (int i = 0; i < NU; ++i) mma8(h1[i][n], a18[i], b8);
      }
    }
    // ---- h1 bias + ReLU, h2 (MIDB -> 2, fp32), quad reduction, the raw correction of the owned pixel (as c2_out)
    const float* b1 = reinterpret_cast<const float*>(sW + L::H1B);
    const float* w2 = reinterpret_cast<const float*>(sW + L::H2W);
    const float* b2 = reinterpret_cast<const float*>(sW + L::H2B);
    float o[NU][2][2];                                                      // [unit][A row g | g + 8][output]
#pragma unroll
    for (int i = 0; i < NU; ++i)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int ch = 8 * n + 2 * t + j;
            const float h = fmaxf(h1[i][n][2 * hh + j] + b1[ch], 0.f);
            s0 = fmaf(h, w2[ch], s0);
            s1 = fmaf(h, w2[MIDB + ch], s1);
          }
        o[i][hh][0] = s0; o[i][hh][1] = s1;
      }
    float q0 = 0.f, q1 = 0.f;
#pragma unroll
    for (int i = 0; i < NU; ++i)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float v = o[i][hh][j];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          if (u == i && hr == hh) (j ? q1 : q0) = v;
        }
    const float o0 = q0 + b2[0], o1 = q1 + b2[1];
    if (refine) {
      const float delta = __fmul_rn(p.amp, tanhf(o0));
      const float gate = 1.f / __fadd_rn(1.f, expf(-o1));
      p.corr[cpix] = __fmul_rn(gate, delta);                               // smoothed and applied by the lattice smoothing kernels
    }
  }
};
#endif

// LAT 1 (round 26, lattice mode; LAT 0 = the code before, unchanged): the same head on the COMPACT grid Hc x Wc (z / flag / corr compact;
// every 3x3 layer on the compact grid = the lattice net's dilated layer at the lattice pixels, zero padding at the compact border). The
// grid dimensions are run-time values and need not be multiples of the tile: in a partial tile (the last tile row / column, th x tw
// pixels inside the grid) the z fetch zero-fills outside the grid, h0's (NL 3: and h0b's) outputs are 0 at every position outside the
// grid, also inside the tile (the "bottom" / "right" edge classes of a lane's pixels start at the partial extent th / tw instead of the
// tile size; a launch has either full or partial last tiles), and the lanes whose pixel lies outside write nothing. The tile before a
// partial one has its halo inside the grid (frf_create checks th, tw >= 4 > halo). The raw correction goes to the compact corr; disp is
// not read.
// LAT 2 / 3 / 4 (two-level lattice): as LAT 1 up to the input planes of the last 3x3 layer, then C2Lat2 (the strided last layer, h1, h2;
// corr / flagc compact on the correction grid).
// LAT 5 / 6 (block mode, 2 / 4 pixels per block): as LAT 1 up to h1, then the tail BlkOut (h2 with 2 NB outputs from the weight
// extension; flags and corrections DENSE).
template <int MIDA, int MIDB, int DIL, int NL, int LAT = 0>
__global__ void __launch_bounds__(kTB, 2) frf_head2_kernel(const FrfDev p) {
  using L = LayC<MIDA, MIDB, NL>;
  using G = C2T<MIDA, MIDB, DIL, NL>;
  constexpr int NT = L::NTB, NW = kTB / 32, TY = G::TY, RPW = TY / 8, MPW = G::MPW, HZ0 = G::HZ0, ZH = G::ZH;
  constexpr int HZX = G::HZX, ZHX = G::ZHX;                                 // (the halos along x: = HZ0, ZH unless DIL is a pair)
  constexpr int ZC = G::ZC, ZT = G::ZT, HC = G::HC, NPH = G::NPH, PS = G::NPH + 1, MT0 = G::MT;
  // the last 3x3 layer: its input planes (NL 2: h0's, NL 3: h0b's) with their columns / plane stride, its dilation, the input's k chunks,
  // its weights (per tap TI bytes from WF) and bias (WB)
  constexpr int IC = NL == 3 ? G::BC : HC, PSI = NL == 3 ? G::NPB + 1 : PS, DLY = NL == 3 ? 1 : G::DY, DLX = NL == 3 ? 1 : G::DX;
  constexpr int KC = NL == 3 ? L::KCB : L::KCA, K8 = NL == 3 ? L::K8B : L::K8A;
  constexpr int WF = NL == 3 ? L::HCF : L::H1F, WB = NL == 3 ? L::HCB : L::HBB, TI = NL == 3 ? L::TBB : L::TBA;
  constexpr int KC1 = L::KCB;                                               // k chunks of the h1 operand
  constexpr int SY = (LAT == 3 || LAT == 4) ? 2 : 1, SX = (LAT == 2 || LAT == 4) ? 2 : 1;   // two-level lattice: stride of the last layer
  constexpr bool BLK = LAT >= 5;                                            // block mode: flag / corr dense, the tail BlkOut
  constexpr int WBYTES = L::BYTES + BlkX<MIDB, LAT>::BYTES;                 // weight block (block mode: + the h2 extension)
  constexpr int HK = kH, WK = kW;
  const int H = LAT ? p.Hc : HK, W = LAT ? p.Wc : WK;                      // (lattice mode: the compact grid, partial tiles included)
  const int ntx = LAT ? (W + kTX - 1) / kTX : WK / kTX, nty = LAT ? (H + TY - 1) / TY : HK / TY;
  // rows / columns of the LAST tile row / column inside the grid (lattice mode: the partial extent, if any), and the "bottom" / "right"
  // edge class of a stored pixel at row / column o of the tile + hz-pixel halo region (LAT 0: the expressions before, unchanged)
  const int th = LAT ? (H % TY ? H % TY : TY) : TY, tw = LAT ? (W % kTX ? W % kTX : kTX) : kTX;
#define C2_BOT(o, hz) (LAT ? (o) >= th + (hz) : ((hz) == 1 ? (o) == TY + 1 : (o) >= TY + (hz)))
#define C2_RGT(o, hz) (LAT ? (o) >= tw + (hz) : ((hz) == 1 ? (o) == kTX + 1 : (o) >= kTX + (hz)))
  static_assert(HK % TY == 0 && TY % 8 == 0 && MT0 > (MPW - 1) * NW && 2 * MPW <= 16, "ctx2 tile geometry");
  static_assert(NL == 2 || (G::MTB > (G::MPWB - 1) * NW && 2 * G::MPWB <= 16), "ctx2 tile geometry (h0b on the halo)");
  static_assert(2 * ZT <= kTB && (TY + 2 * ZH) % 2 == 0, "ctx2 z fetch");
  static_assert(RPW <= 2, "ctx2: at most 2 tile rows per warp (c2_last calls)");
  static_assert(G::DY == G::DX || (NL == 2 && LAT == 5 && G::DY == 1 && G::DX == 2), "ctx2: the dilation pair (1, 2) is the block 2 x 1 head's");
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* sW = smem;
  __half* sZ = reinterpret_cast<__half*>(smem + WBYTES);                   // [(TY + 2 ZH) x ZC records][24]
  __half* sH = reinterpret_cast<__half*>(smem + WBYTES + G::SMEM_Z);       // [MIDA / 8][NPH + 1][8]: channel 8 j + e of pixel q at
                                                                            // (j (NPH + 1) + q) 8 + e (pixel NPH: dummy slot)
  __half* sB = reinterpret_cast<__half*>(smem + WBYTES + G::SMEM_Z + G::SMEM_H);     // NL 3: [MIDB / 8][NPB + 1][8] (h0b output)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int i = tid; i < WBYTES / 16; i += kTB) reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(p.wB)[i];
  const int ntiles = p.runs * nty * ntx;
  const uint32_t sZa = static_cast<uint32_t>(__cvta_generic_to_shared(sZ)), sHa = static_cast<uint32_t>(__cvta_generic_to_shared(sH));
  // ldmatrix row of this lane within a 16-row A tile, and its k half
  const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lkh = (lane >> 4) * 8;
  // z fetch: thread tid < 2 ZT copies the 16-byte chunk fj (record fj / 3, part fj % 3) of the tile rows frb + 2 i; source offsets in
  // halves relative to the tile origin (32-bit: the z buffer has 6.2 M halves), zero fill outside the grid
  const bool fth = tid < 2 * ZT;
  const int frb = fth ? tid / ZT : 0, fj = fth ? tid - frb * ZT : 0, frec = fj / 3, fpart = fj - 3 * frec;
  const uint32_t fdst = sZa + static_cast<uint32_t>((frb * ZT + fj) * 16);
  const int frel = ((frb - ZH) * W + frec - ZHX) * kZp + fpart * 8;
  auto fetch = [&](int tl) {
    if (!fth) return;
    const int rn = tl / (nty * ntx), rm = tl - rn * nty * ntx, yy0 = (rm / ntx) * TY, xx0 = (rm % ntx) * kTX;
    const int o0 = ((rn * H + yy0) * W + xx0) * kZp + frel;
    const bool inx = static_cast<unsigned>(xx0 - ZHX + frec) < static_cast<unsigned>(W);
#pragma unroll
    for (int i = 0; i < (TY + 2 * ZH) / 2; ++i) {
      const bool in = inx && static_cast<unsigned>(yy0 - ZH + frb + 2 * i) < static_cast<unsigned>(H);
      cp_async16a(fdst + static_cast<uint32_t>(i * 2 * ZT * 16), p.z + (in ? o0 + i * 2 * W * kZp : 0), in ? 16 : 0);
    }
  };
  if (static_cast<int>(blockIdx.x) < ntiles) fetch(blockIdx.x);
  cp_async_commit();
  uint32_t zs[MPW];                                                         // per h0 m tile of this warp: this lane's ldmatrix row (the z
  uint64_t ecls = 0u;                                                       // record at its pixel's 3x3 window origin; rows past the last
#pragma unroll                                                              // pixel clamped) + its k half
  for (int i = 0; i < MPW; ++i) {
    const int q = min(16 * (warp + NW * i) + lrow, NPH - 1);
    zs[i] = sZa + static_cast<uint32_t>(((q / HC) * ZC + q % HC) * kZp * 2 + lkh * 2);
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {                                        // edge class of the pixel this lane stores (row g + 8 hr):
      const int qs = 16 * (warp + NW * i) + g + 8 * hr, oy = qs / HC, ox = qs - oy * HC;   // top / bottom halo rows, left / right halo columns
      const uint64_t c = qs >= NPH ? 0u : ((HZ0 == 1 ? oy == 0 : oy < HZ0) ? 1u : 0u) | (C2_BOT(oy, HZ0) ? 2u : 0u) |
                                              ((HZX == 1 ? ox == 0 : ox < HZX) ? 4u : 0u) | (C2_RGT(ox, HZX) ? 8u : 0u);
      ecls |= c << (4 * (2 * i + hr));
    }
  }
  uint32_t hb[G::MPWB];                                                     // NL 3: the same for h0b on the tile + 1-pixel halo (A rows:
  uint64_t eclsb = 0u;                                                      // h planes at the window origin of its pixel)
  if (NL == 3) {
#pragma unroll
    for (int i = 0; i < G::MPWB; ++i) {
      const int q = min(16 * (warp + NW * i) + lrow, G::NPB - 1);
      hb[i] = sHa + static_cast<uint32_t>(((lane >> 4) * PS + (q / G::BC) * HC + q % G::BC) * 16);
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int qs = 16 * (warp + NW * i) + g + 8 * hr, oy = qs / G::BC, ox = qs - oy * G::BC;
        const uint64_t c = qs >= G::NPB ? 0u : (oy == 0 ? 1u : 0u) | (C2_BOT(oy, 1) ? 2u : 0u) | (ox == 0 ? 4u : 0u) | (C2_RGT(ox, 1) ? 8u : 0u);
        eclsb |= c << (4 * (2 * i + hr));
      }
    }
  }
  const uint32_t hs = (NL == 3 ? static_cast<uint32_t>(__cvta_generic_to_shared(sB)) : sHa) +
                      static_cast<uint32_t>(((lane >> 4) * PSI + SY * warp * IC + SX * lrow) * 16);   // last layer: this lane's ldmatrix row
  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const int run = tile / (nty * ntx), rem = tile - run * nty * ntx, ty = rem / ntx, tx = rem - ty * ntx;
    const int y0 = ty * TY, x0 = tx * kTX;
    // the pixels this lane updates at the end (rows warp + 8 rr; lane t of quad g: m tile t / 2, row half t % 2), loaded early
    // (lattice mode: compact pixels, which may lie outside the grid in a partial tile: nothing to update; disp is not read)
    size_t mypix[RPW];
    bool myref[RPW];
    float myd[RPW];
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
      // (block mode: the DENSE index of the lane's lattice pixel; the tail reads the dense flags of its block)
      const bool myin = !LAT || (y0 + warp + 8 * rr < H && x0 + 16 * (t >> 1) + g + 8 * (t & 1) < W);
      mypix[rr] = !myin ? 0 : BLK ? (static_cast<size_t>(run) * p.H + (y0 + warp + 8 * rr) * p.ly) * p.W +
                                        (x0 + 16 * (t >> 1) + g + 8 * (t & 1)) * p.lx
                                  : (static_cast<size_t>(run) * H + y0 + warp + 8 * rr) * W + x0 + 16 * (t >> 1) + g + 8 * (t & 1);
      myref[rr] = myin && (BLK || p.flag[mypix[rr]] != 0);
      myd[rr] = LAT ? 0.f : p.disp[mypix[rr]];
    }
    cp_async_wait0();
    __syncthreads();                                                        // this tile's z landed (all threads); weights loaded; the
                                                                            // previous tile's readers of h are done
    // ---- h0 (3x3, K + 8 (+ 2) -> MIDA) on the tile + HZ0-pixel halo -> bias, ReLU, 0 outside the grid -> h (fp16)
    {
      const uint64_t tf = (ty == 0 ? 1u : 0u) | (ty == nty - 1 ? 2u : 0u) | (tx == 0 ? 4u : 0u) | (tx == ntx - 1 ? 8u : 0u);
      const uint64_t bad = ecls & (tf * 0x1111111111111111ull);             // nonzero field: this lane's pixel (i, row half) is outside
      if (warp + (MPW - 1) * NW < MT0) c2_h0<MIDA, MIDB, DIL, NL, MPW>(sW, sH, zs, warp, bad, lane);
      else c2_h0<MIDA, MIDB, DIL, NL, MPW - 1>(sW, sH, zs, warp, bad, lane);
    }
    __syncthreads();                                                        // h complete; every warp done with this tile's z
    if (tile + static_cast<int>(gridDim.x) < ntiles) fetch(tile + gridDim.x);   // the next tile's z, overlapping the rest of the tile
    cp_async_commit();
    if (NL == 3) {                                                          // ---- h0b (3x3, MIDA -> MIDB, dilation DIL) on the tile +
      const uint64_t tf = (ty == 0 ? 1u : 0u) | (ty == nty - 1 ? 2u : 0u) | (tx == 0 ? 4u : 0u) | (tx == ntx - 1 ? 8u : 0u);   // 1-pixel
      const uint64_t bad = eclsb & (tf * 0x1111111111111111ull);                                                               // halo
      if (warp + (G::MPWB - 1) * NW < G::MTB) c2_mid<MIDA, MIDB, DIL, NL, G::MPWB>(sW, sB, hb, warp, bad, lane);
      else c2_mid<MIDA, MIDB, DIL, NL, G::MPWB - 1>(sW, sB, hb, warp, bad, lane);
      __syncthreads();                                                      // h0b output complete
    }
    // two-level lattice (LAT 2..4): the strided last layer, h1, h2, corr / flagc on the correction grid (nothing for LAT 0 / 1)
    C2Lat2<MIDA, MIDB, DIL, NL, LAT>::last(p, sW, hs, run, y0, x0, H, W, warp, lane);
    if (LAT >= 2 && LAT <= 4) continue;
    if (RPW == 2 && NT > 2) {                                               // (16, 32): the last layer + tail one row at a time (the
      c2_last<MIDA, MIDB, DIL, NL, 0, 1, LAT>(p, sW, hs, mypix, myref, myd, lane);   // 64 accumulators of two rows would spill)
      c2_last<MIDA, MIDB, DIL, NL, 1, 1, LAT>(p, sW, hs, mypix, myref, myd, lane);
      continue;
    }
    // ---- the last 3x3 layer on its input planes for the tile rows warp + 8 rr (2 m tiles of 16 pixels each; accumulators start at the
    // bias)
    const float* bb = reinterpret_cast<const float*>(sW + WB);
    float acc[RPW][2][NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const float u = bb[8 * n + 2 * t], v = bb[8 * n + 2 * t + 1];
#pragma unroll
      for (int rr = 0; rr < RPW; ++rr)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          acc[rr][mi][n][0] = u; acc[rr][mi][n][1] = v; acc[rr][mi][n][2] = u; acc[rr][mi][n][3] = v;
        }
    }
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int ky = tap / 3, kx = tap % 3;
#pragma unroll
      for (int c = 0; c < KC; ++c) {
        uint32_t a[RPW][2][4];
#pragma unroll
        for (int rr = 0; rr < RPW; ++rr)
#pragma unroll
          for (int mi = 0; mi < 2; ++mi)
            ldsm4a(a[rr][mi], hs + static_cast<uint32_t>((2 * c * PSI + (8 * rr + DLY * ky) * IC + 16 * mi + DLX * kx) * 16));
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint2 b = frag16(sW + WF + tap * TI + (c * NT + n) * 256, lane);
#pragma unroll
          for (int rr = 0; rr < RPW; ++rr) {
            mma16(acc[rr][0][n], a[rr][0], b);
            mma16(acc[rr][1][n], a[rr][1], b);
          }
        }
      }
      if (K8) {                                                             // 24-wide input: channels 16..23 (plane 2; rows of lanes 0..15)
        uint32_t a8[RPW][2][2];
#pragma unroll
        for (int rr = 0; rr < RPW; ++rr)
#pragma unroll
          for (int mi = 0; mi < 2; ++mi)
            ldsm2a(a8[rr][mi], hs + static_cast<uint32_t>((2 * KC * PSI + (8 * rr + DLY * ky) * IC + 16 * mi + DLX * kx) * 16));
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint32_t b8 = frag8(sW + WF + tap * TI + KC * NT * 256 + n * 128, lane);
#pragma unroll
          for (int rr = 0; rr < RPW; ++rr) {
            mma8(acc[rr][0][n], a8[rr][0], b8);
            mma8(acc[rr][1][n], a8[rr][1], b8);
          }
        }
      }
    }
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
      uint32_t a1[2][KC1][4];                                               // h1 operand of row rr: [m tile][k chunk][4] (+ k8 chunk a18)
      uint32_t a18[2][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int c = 0; c < KC1; ++c) {
          a1[mi][c][0] = pack2(fmaxf(acc[rr][mi][2 * c][0], 0.f), fmaxf(acc[rr][mi][2 * c][1], 0.f));
          a1[mi][c][1] = pack2(fmaxf(acc[rr][mi][2 * c][2], 0.f), fmaxf(acc[rr][mi][2 * c][3], 0.f));
          a1[mi][c][2] = pack2(fmaxf(acc[rr][mi][2 * c + 1][0], 0.f), fmaxf(acc[rr][mi][2 * c + 1][1], 0.f));
          a1[mi][c][3] = pack2(fmaxf(acc[rr][mi][2 * c + 1][2], 0.f), fmaxf(acc[rr][mi][2 * c + 1][3], 0.f));
        }
      if (L::K8B) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          a18[mi][0] = pack2(fmaxf(acc[rr][mi][2 * KC1][0], 0.f), fmaxf(acc[rr][mi][2 * KC1][1], 0.f));
          a18[mi][1] = pack2(fmaxf(acc[rr][mi][2 * KC1][2], 0.f), fmaxf(acc[rr][mi][2 * KC1][3], 0.f));
        }
      }
      c2_tail<MIDA, MIDB, NL, LAT>(p, sW, a1, a18, mypix[rr], myref[rr], myd[rr], lane);
    }
  }
#undef C2_BOT
#undef C2_RGT
}

#if FRF_LAT_KERNELS
// ------------------------------------------------------------------------------ ctx2 head kernel, dilated form, sweep --
// Round 26: the form (16, 32, DIL 2, NL 2) without a lattice (FineRefine6 hdil 2 on the default head), arranged so that the dilation
// costs no first-layer work. frf_head2_kernel<16, 32, 2, 2> computes h0 on the tile + 2-pixel halo, 20 x 36 pixels = 45 m tiles per
// 16 x 32 tile (the undilated form: 18 x 34 = 39), because every tile recomputes its halo. Here a block takes a CONTIGUOUS range of
// tiles in column-major order (down the 14 tiles of a column, then the next column) and keeps h in place: the last CR = 4 rows of a
// tile's h region (image rows y0 + 14 .. y0 + 17) are the first 4 rows of the region of the tile below. They are moved to the top of the
// planes (288 16-byte chunks, one or two per thread) and h0 runs only on the 16 new rows x 36 columns = 36 m tiles (the m tiles 9 .. 44
// of the region, 4 or 5 per warp), which read 18 of the region's 22 z rows: the z buffer holds those 18 rows only (C2S). The first tile
// of a block's range and the top tile of a column are FULL tiles (nothing to carry): their top 4 h rows (m tiles 0 .. 8, one or two
// per warp) are computed first, from the region's first 6 z rows in the first 6 buffer rows, which are then refilled with the rows 4 ..
// 9; the 36 other m tiles follow as for every tile. Every h value is computed by the m tile, with the operands and in the order of
// frf_head2_kernel<16, 32, 2, 2>; the last layer and the tail are its code (c2_last): the outputs are bit-identical to that kernel's
// (verified, work/design_r26/cuda). Same weights (LayC), h planes (C2T) and launch (grid, threads); shared memory 74672 B instead of
// 81968 B (two blocks per SM of sm_87's 164 KB with 16 KB to spare instead of 2 KB).
template <int MIDA, int MIDB>
__global__ void __launch_bounds__(kTB, 2) frf_head2s_kernel(const FrfDev p) {
  constexpr int DIL = 2, NL = 2;
  using L = LayC<MIDA, MIDB, NL>;
  using G = C2T<MIDA, MIDB, DIL, NL>;
  constexpr int NW = kTB / 32, TY = G::TY, RPW = TY / 8, MPW = G::MPW, HZ0 = G::HZ0, ZH = G::ZH;
  constexpr int ZC = G::ZC, ZT = G::ZT, HC = G::HC, NPH = G::NPH, PS = G::NPH + 1, MT0 = G::MT;
  constexpr int CR = C2S<MIDA, MIDB>::CR;                                   // carried h rows (4)
  constexpr int CMT = CR * HC / 16;                                         // their m tiles (9)
  constexpr int MTC = MT0 - CMT;                                            // m tiles of the TY new h rows (36)
  constexpr int MPC = (MTC + NW - 1) / NW;                                  // ... of the busiest warps (5)
  constexpr int NCP = (MIDA / 8) * CR * HC;                                 // 16-byte chunks of the carried rows (288)
  constexpr int ZR = C2S<MIDA, MIDB>::ZR;                                   // z buffer rows (18)
  constexpr int TZ = CR + 2;                                                // z rows under the top CR h rows of a full tile (6)
  constexpr int H = kH, W = kW, ntx = kW / kTX, nty = kH / TY;
  static_assert(L::NTB > 2 && RPW == 2 && L::K8A == 0, "sweep kernel: the (16, 32) form (c2_last one tile row at a time)");
  static_assert((CR * HC) % 16 == 0 && NPH % 16 == 0 && MT0 == NPH / 16, "sweep kernel: the carried rows are whole m tiles");
  static_assert(MTC > (MPC - 1) * NW && MPC <= MPW && CMT > NW && CMT <= 2 * NW && 2 * MPW <= 16, "sweep kernel: m tiles per warp");
  static_assert(kH % TY == 0 && 2 * ZT <= kTB && ZR % 2 == 0 && TZ % 2 == 0 && TZ <= ZR && CR == 2 * HZ0 && ZR == TY + 2 && NCP <= 2 * kTB,
                "sweep kernel: z fetch / carry");
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* sW = smem;
  __half* sZ = reinterpret_cast<__half*>(smem + L::BYTES);                 // [ZR x ZC records][24]
  __half* sH = reinterpret_cast<__half*>(smem + L::BYTES + C2S<MIDA, MIDB>::SMEM_Z);   // [MIDA / 8][NPH + 1][8], as frf_head2_kernel
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int i = tid; i < L::BYTES / 16; i += kTB) reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(p.wB)[i];
  // this block's tiles: positions [s0, s1) of the column-major order (position s = run s / (nty ntx), column (s % (nty ntx)) / nty,
  // tile row s % nty); a tile continues the one before it unless it is the first of the range or the top of a column
  const int ntiles = p.runs * nty * ntx;
  const int s0 = static_cast<int>((static_cast<unsigned>(blockIdx.x) * static_cast<unsigned>(ntiles)) / gridDim.x);
  const int s1 = static_cast<int>(((static_cast<unsigned>(blockIdx.x) + 1u) * static_cast<unsigned>(ntiles)) / gridDim.x);
  const uint32_t sZa = static_cast<uint32_t>(__cvta_generic_to_shared(sZ)), sHa = static_cast<uint32_t>(__cvta_generic_to_shared(sH));
  const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lkh = (lane >> 4) * 8;
  // z fetch as frf_head2_kernel (thread tid < 2 ZT: chunk fj of the buffer rows frb + 2 i). Buffer row b holds the z row b + CR of the
  // tile's region (the rows under its TY new h rows). mode 0, a continuing tile: all of them. A full tile: mode 1 (before its top
  // part) the region's first TZ rows in the first TZ buffer rows + the rows the top part does not touch; mode 2 (after it) the
  // first TZ buffer rows again, now with the region's rows CR .. CR + TZ - 1
  const bool fth = tid < 2 * ZT;
  const int frb = fth ? tid / ZT : 0, fj = fth ? tid - frb * ZT : 0, frec = fj / 3, fpart = fj - 3 * frec;
  const uint32_t fdst = sZa + static_cast<uint32_t>((frb * ZT + fj) * 16);
  const int frel = ((frb - ZH) * W + frec - ZH) * kZp + fpart * 8;
  auto fetch = [&](int sq, int mode) {
    if (!fth) return;
    const int rn = sq / (nty * ntx), rm = sq - rn * nty * ntx, txx = rm / nty, tyy = rm - txx * nty, yy0 = tyy * TY, xx0 = txx * kTX;
    const int o0 = ((rn * H + yy0) * W + xx0) * kZp + frel;
    const bool inx = static_cast<unsigned>(xx0 - ZH + frec) < static_cast<unsigned>(W);
#pragma unroll
    for (int i = 0; i < ZR / 2; ++i) {
      if (mode == 2 && i >= TZ / 2) continue;
      const int ro = 2 * i + ((mode == 1 && i < TZ / 2) ? 0 : CR);          // region row of the buffer row 2 i (this thread: + frb)
      const bool in = inx && static_cast<unsigned>(yy0 - ZH + frb + ro) < static_cast<unsigned>(H);
      cp_async16a(fdst + static_cast<uint32_t>(i * 2 * ZT * 16), p.z + (in ? o0 + ro * W * kZp : 0), in ? 16 : 0);
    }
  };
  if (s0 < s1) fetch(s0, 1);                                                // (the first tile of the range is a full tile)
  cp_async_commit();
  // Per m tile slot i of this warp: this lane's ldmatrix row for the pixel 16 (warp + NW i) + lrow of the BUFFER (z window origin: row
  // q / HC, column q % HC) = the top part's m tile warp + NW i (i < 2) and, CR rows further down in the region, the m tile CMT + warp
  // + NW i of the new rows; and the edge classes of the pixels the lane stores (as frf_head2_kernel): eclt for the top part (above the
  // grid, left, right), eclc for the new rows (below the grid, left, right)
  uint32_t zs[MPW];
  uint64_t eclt = 0u, eclc = 0u;
#pragma unroll
  for (int i = 0; i < MPW; ++i) {
    const int q = min(16 * (warp + NW * i) + lrow, 16 * MTC - 1);
    zs[i] = sZa + static_cast<uint32_t>(((q / HC) * ZC + q % HC) * kZp * 2 + lkh * 2);
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int qs = 16 * (warp + NW * i) + g + 8 * hr, oy = qs / HC, ox = qs - oy * HC;
      const uint64_t cx = (ox < HZ0 ? 4u : 0u) | (ox >= kTX + HZ0 ? 8u : 0u);
      const uint64_t ct = (i >= 2 || qs >= CR * HC) ? 0u : (oy < HZ0 ? 1u : 0u) | cx;
      const uint64_t cc = (i >= MPC || qs + CR * HC >= NPH) ? 0u : (oy + CR >= TY + HZ0 ? 2u : 0u) | cx;
      eclt |= ct << (4 * (2 * i + hr));
      eclc |= cc << (4 * (2 * i + hr));
    }
  }
  const uint32_t hs = sHa + static_cast<uint32_t>(((lane >> 4) * PS + warp * HC + lrow) * 16);   // last layer: this lane's ldmatrix row
  for (int sq = s0; sq < s1; ++sq) {
    const int run = sq / (nty * ntx), rem = sq - run * nty * ntx, tx = rem / nty, ty = rem - tx * nty;
    const int y0 = ty * TY, x0 = tx * kTX;
    const bool cnt = sq > s0 && ty != 0;
    size_t mypix[RPW];
    bool myref[RPW];
    float myd[RPW];
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
      mypix[rr] = (static_cast<size_t>(run) * H + y0 + warp + 8 * rr) * W + x0 + 16 * (t >> 1) + g + 8 * (t & 1);
      myref[rr] = p.flag[mypix[rr]] != 0;
      myd[rr] = p.disp[mypix[rr]];
    }
    cp_async_wait0();
    __syncthreads();                                                        // this tile's z landed (all threads); weights loaded; the
                                                                            // previous tile's readers of h are done
    const uint64_t tf = (ty == 0 ? 1u : 0u) | (ty == nty - 1 ? 2u : 0u) | (tx == 0 ? 4u : 0u) | (tx == ntx - 1 ? 8u : 0u);
    if (cnt) {
      // ---- the carried rows: h rows TY .. TY + CR - 1 of the tile above = rows 0 .. CR - 1 of this one
      for (int i = tid; i < NCP; i += kTB) {
        const int pl = i / (CR * HC);
        uint4* d = reinterpret_cast<uint4*>(sH) + pl * PS + (i - pl * (CR * HC));
        *d = d[TY * HC];
      }
    } else {
      // ---- a full tile: h0 on its top CR rows = the m tiles 0 .. CMT - 1 (warp w: m tile w, and NW + w if there is one), from the
      // region's first TZ z rows; then those buffer rows get the z rows CR .. CR + TZ - 1
      const uint64_t badt = eclt & (tf * 0x1111111111111111ull);
      if (warp + NW < CMT) c2_h0<MIDA, MIDB, DIL, NL, 2>(sW, sH, zs, warp, badt, lane);
      else c2_h0<MIDA, MIDB, DIL, NL, 1>(sW, sH, zs, warp, badt, lane);
      __syncthreads();                                                      // every warp done with those z rows
      fetch(sq, 2);
      cp_async_commit();
      cp_async_wait0();
    }
    __syncthreads();                                                        // the carried rows moved before h0 overwrites their source
                                                                            // rows / the full tile's z rows landed
    // ---- h0 on the new rows CR .. TY + CR - 1: the m tiles CMT + warp + NW i
    const uint64_t bad = eclc & (tf * 0x1111111111111111ull);
    if (warp + (MPC - 1) * NW < MTC) c2_h0<MIDA, MIDB, DIL, NL, MPC>(sW, sH, zs, warp + CMT, bad, lane);
    else c2_h0<MIDA, MIDB, DIL, NL, MPC - 1>(sW, sH, zs, warp + CMT, bad, lane);
    __syncthreads();                                                        // h complete; every warp done with this tile's z
    if (sq + 1 < s1) fetch(sq + 1, (sq + 1) % nty == 0 ? 1 : 0);            // the next tile's z, overlapping the rest of the tile (a
    cp_async_commit();                                                      // column top is a full tile)
    c2_last<MIDA, MIDB, DIL, NL, 0, 1, 0>(p, sW, hs, mypix, myref, myd, lane);   // the last layer + tail one tile row at a time, as
    c2_last<MIDA, MIDB, DIL, NL, 1, 1, 0>(p, sW, hs, mypix, myref, myd, lane);   // frf_head2_kernel for (16, 32)
  }
}

// -------------------------------------------------------------------------------- S2D block head (FineRefine12), 2 kernels --
// Round 26: design_r26/learn/fine_refine10.py FineRefine12 with blocks of SY x SX = 2 x 2 or 2 x 1 pixels and the ctx2 form 16 / 32. The
// z record and the flag of EVERY pixel come from the feature kernel without a lattice (unchanged). The head runs on the compact grid
// Hc x Wc = H / SY x W / SX: its first layer h0 reads the NB = SY SX z records of each block of a 3x3 block neighbourhood (PyTorch
// channel (iy SX + ix) (K + 8) + c) = a conv with a 3 SY x 3 SX footprint and stride (SY, SX) over the dense z grid, zero outside the
// image (zero padding on the compact grid); h0b (3x3 on the compact grid), h1 and h2 as the block heads (h2: (delta, gate) per block
// pixel, BlkOut), the raw correction gate x amp tanh(delta) -> the DENSE corr where the pixel's flag is set; then the smoothing kernels
// without a lattice.
// Why two kernels: the first layer's weights (27.7 KB for 2 x 2) and the z window of a compact tile (4 records = 192 B per compact
// pixel, plus the halo) leave no room for the first layer's output planes and the later layers' weights (19.8 KB) in the 83968 B a
// block may take with two blocks per SM on sm_87 (one kernel could only work on tiles of <= 3 compact rows). So:
//   frf_s2dh_kernel<SY, SX, MIDA>        h0 alone (S2G): a block takes a contiguous range of STEPS in column-major order = it walks
//                                        down strips of 16 | 32 compact columns in steps of 4 | 8 compact rows (2 x 2 | 2 x 1), the
//                                        strip's z rows in a shared-memory ring (a step's 8 | 16 new dense rows arrive while the step
//                                        before is computed; the first step of a strip / of the block's range waits for all its 12 |
//                                        20 rows). Each compact pixel is computed once (no halo recomputation). Per window row the
//                                        3 SX records are contiguous in the ring, so k runs over them in k16 chunks (2 x 2: 9 mma16
//                                        per n tile instead of 6 mma16 + 6 mma8). 4 warps compute (each NM m tiles of the step with
//                                        both n tiles: one ldmatrix and one 16-byte weight load per chunk), 4 warps fetch: the
//                                        kernel is bound by the tensor units' throughput (measured: 4 computing warps = 8 with half
//                                        the work each; 2 are slower by 1.7 x), so the instruction count per mma is what counts.
//                                        Accumulators from the bias (NS partial sums), ReLU, fp16 -> the h map p.hm (MIDA / 8
//                                        planes [runs, Hc, Wc][8]).
//   frf_s2dt_kernel<SY, SX, MIDA, MIDB>  h0b / h1 / h2 on 16 x 16 compact tiles (tile = blockIdx.x + i gridDim.x): the h planes of
//                                        the tile + 1-pixel halo from the map by cp.async (zero outside the compact grid),
//                                        double-buffered; per warp the two m tiles of the tile rows warp and warp + 8 through the
//                                        last layer (c2_last's operations in its order) and c2_tail -> BlkOut (LAT 5 | 6 = 2 | 4
//                                        pixels per block).
// Both: 256 threads, any grid (the same bits for any number of blocks); strips / steps / tiles beyond the compact grid (grids that
// are no multiple of them; none at the F7 grid) read zeros there and write nothing outside the grid.
// Row-lattice S2D head (FineRefine13, ry 2, sx 2): frf_s2dh_kernel<1, 2, MIDA> reads the ROW-COMPACT z map [runs, Hc, W, 24] of the
// block (2, 1) feature kernel (SY = 1: one z row per compact row, "dense row" below = z row; PyTorch channel ix (K + 9) + c, c = K
// cosines, 8 cues, the block cue) in steps of 8 compact rows, and frf_s2dt_kernel<2, 2, MIDA, 32> writes its 2 x 2 output block.
template <int SY, int SX, int MIDA>
__global__ void __launch_bounds__(kTB, 2) frf_s2dh_kernel(const FrfDev p) {
  using G = S2G<SY, SX, MIDA>;
  constexpr int NT = G::NTA, AW = G::AW, NM = G::NM, NS = G::NS, NFT = G::NFT, TXC = G::TXC, SR = G::SR;
  constexpr int ZT = G::ZT, NEW = G::NEW, WIN = G::WIN, RR = G::RR, WR = G::WR;
  static_assert((NT == 2 || NT == 4) && (G::NK8 == 0 || NT == 2) && NFT > 0 && G::NMS == NM * AW && TXC % 16 == 0 && G::BYTES % 16 == 0 &&
                SY * (SR - 1) + WR == WIN && RR >= WIN + NEW && (NS == 1 || NS == 2), "S2D first layer: strip / ring / warps / accumulators");
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* sW = smem;
  __half* sZ = reinterpret_cast<__half*>(smem + G::BYTES);                 // the ring: [RR rows][ZC records][24]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int i = tid; i < G::BYTES / 16; i += kTB) reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(p.wB)[i];
  const int H = SY == 1 ? p.Hc : p.H, W = p.W, Hc = p.Hc, Wc = p.Wc;       // the z grid (dense; SY 1: the lattice rows) and the compact grid (h0)
  // this block's steps: positions [s0, s1) of the column-major order (position s = run s / (ntx nsy), strip (s % (ntx nsy)) / nsy,
  // step s % nsy down the strip)
  const int ntx = (Wc + TXC - 1) / TXC, nsy = (Hc + SR - 1) / SR, nst = p.runs * ntx * nsy;
  const int s0 = static_cast<int>((static_cast<unsigned>(blockIdx.x) * static_cast<unsigned>(nst)) / gridDim.x);
  const int s1 = static_cast<int>(((static_cast<unsigned>(blockIdx.x) + 1u) * static_cast<unsigned>(nst)) / gridDim.x);
  const size_t npc = static_cast<size_t>(p.runs) * Hc * Wc;               // pixels of an h-map plane
  const uint32_t sZa = static_cast<uint32_t>(__cvta_generic_to_shared(sZ));
  const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lkh = (lane >> 4) * 8;
  const bool cmp = warp < AW;                                               // this warp computes (else it fetches)
  // z fetch, by the threads of the other warps. Region row R of a strip = the dense row R - SY (the strip's z rows from its top halo
  // block down), kept in ring row R % RR; step k reads the region rows NEW k .. NEW k + WIN - 1. Of a step's window rows [r0, WIN)
  // (r0 = 0: all of them, for the first step of a strip / of the block's range; else the NEW rows the step above did not read) the
  // 16-byte chunks j (window row r0 + j / ZT; record (j % ZT) / 3 = dense column SX (x0 - 1) + record, part (j % ZT) % 3): fetching
  // thread f copies j = f, f + NFT, ...; zero fill outside the image
  auto fetch = [&](int sq, bool all) {
    if (cmp) return;
    const int rn = sq / (ntx * nsy), rm = sq - rn * ntx * nsy, txx = rm / nsy, k = rm - txx * nsy;
    const int r0 = all ? 0 : WIN - NEW, n = (WIN - r0) * ZT;
    const int gx0 = SX * (txx * TXC - 1), gy0 = NEW * k - SY;
    for (int j = tid - 32 * AW; j < n; j += NFT) {
      const int jr = j / ZT, fj = j - jr * ZT, frec = fj / 3, fpart = fj - 3 * frec, rw = r0 + jr;
      const int gx = gx0 + frec, gy = gy0 + rw;
      const bool in = static_cast<unsigned>(gx) < static_cast<unsigned>(W) && static_cast<unsigned>(gy) < static_cast<unsigned>(H);
      const int sl = (NEW * k + rw) % RR;                                   // ring row of the region row NEW k + rw
      const size_t o = ((static_cast<size_t>(rn) * H + gy) * W + gx) * kZp + fpart * 8;
      cp_async16a(sZa + static_cast<uint32_t>((sl * ZT + fj) * 16), p.z + (in ? o : 0), in ? 16 : 0);
    }
  };
  // per m tile of this warp (m tile warp + AW i of the step = its pixels 16 m .. 16 m + 15, row-major: one compact row yr): this lane's
  // ldmatrix row within a z row = the record at its pixel's window origin (column SX xc of the strip) + its k half
  uint32_t zc[NM];
  int yr[NM];
#pragma unroll
  for (int i = 0; i < NM; ++i) {
    const int q = 16 * ((warp & (AW - 1)) + AW * i) + lrow, yc = q / TXC, xc = q - yc * TXC;
    zc[i] = sZa + static_cast<uint32_t>(SX * xc * kZp * 2 + lkh * 2);
    yr[i] = yc;
  }
  const float* b0 = reinterpret_cast<const float*>(sW + G::H0B);
  for (int sq = s0; sq < s1; ++sq) {
    const int run = sq / (ntx * nsy), rem = sq - run * ntx * nsy, tx = rem / nsy, k = rem - tx * nsy;
    if (sq == s0 || k == 0) {                                               // the first step of the range / of a strip: all its z rows,
      __syncthreads();                                                      // once every warp is done with the ring
      fetch(sq, true);
      cp_async_commit();
    }
    cp_async_wait0();
    __syncthreads();                                                        // this step's z rows landed (all threads); weights loaded;
                                                                            // the step before is done with the rows the next fetch replaces
    if (sq + 1 < s1 && k + 1 < nsy) fetch(sq + 1, false);                   // the next step's new rows, overlapping this step
    cp_async_commit();
    if (!cmp) continue;
    const int base = (NEW * k) % RR;
    float acc[NM][NS][NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const float u = b0[8 * n + 2 * t], v = b0[8 * n + 2 * t + 1];
#pragma unroll
      for (int i = 0; i < NM; ++i)
#pragma unroll
        for (int s = 0; s < NS; ++s) {
          acc[i][s][n][0] = s ? 0.f : u; acc[i][s][n][1] = s ? 0.f : v; acc[i][s][n][2] = s ? 0.f : u; acc[i][s][n][3] = s ? 0.f : v;
        }
    }
#pragma unroll
    for (int r = 0; r < WR; ++r) {
      uint32_t za[NM];                                                      // this lane's ldmatrix row in window row r of each m tile
#pragma unroll
      for (int i = 0; i < NM; ++i) {
        const int sl = base + SY * yr[i] + r;
        za[i] = zc[i] + static_cast<uint32_t>((sl >= RR ? sl - RR : sl) * ZT * 16);
      }
      const unsigned char* wr = sW + r * G::ROWB;
#pragma unroll
      for (int c = 0; c < G::NK16; ++c) {
        const uint4* bp = reinterpret_cast<const uint4*>(wr + c * NT * 256) + (NT / 2) * lane;   // all the n tiles' fragments
        uint2 b[NT];
#pragma unroll
        for (int n = 0; n < NT; n += 2) {
          const uint4 bb = bp[n / 2];
          b[n] = make_uint2(bb.x, bb.y);
          b[n + 1] = make_uint2(bb.z, bb.w);
        }
#pragma unroll
        for (int i = 0; i < NM; ++i) {
          uint32_t a[4];
          ldsm4a(a, za[i] + static_cast<uint32_t>(32 * c));
#pragma unroll
          for (int n = 0; n < NT; ++n) mma16(acc[i][(r * G::NK16 + c) % NS][n], a, b[n]);
        }
      }
      if (G::NK8) {                                                         // SX 1: the last 8 halves of the 3 records (lanes 0..15 have
        const uint2 b8 = reinterpret_cast<const uint2*>(wr + G::NK16 * NT * 256)[lane];   // k half 0)
#pragma unroll
        for (int i = 0; i < NM; ++i) {
          uint32_t a8[2];
          ldsm2a(a8, za[i] + static_cast<uint32_t>(32 * G::NK16));
          mma8(acc[i][r % NS][0], a8, b8.x);
          mma8(acc[i][r % NS][1], a8, b8.y);
        }
      }
    }
    // ReLU, fp16 -> the h map: lane t of quad g holds the channels 8 n + 2 t, + 1 of the m-tile rows g and g + 8
#pragma unroll
    for (int i = 0; i < NM; ++i)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int q = 16 * (warp + AW * i) + g + 8 * hr, yc = q / TXC, xc = q - yc * TXC, gy = SR * k + yc, gx = tx * TXC + xc;
        if (gy < Hc && gx < Wc) {
          const size_t pc = (static_cast<size_t>(run) * Hc + gy) * Wc + gx;
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            float v0 = acc[i][0][n][2 * hr], v1 = acc[i][0][n][2 * hr + 1];
            if (NS == 2) {
              v0 += acc[i][NS - 1][n][2 * hr]; v1 += acc[i][NS - 1][n][2 * hr + 1];
            }
            *reinterpret_cast<uint32_t*>(p.hm + (n * npc + pc) * 8 + 2 * t) = pack2(fmaxf(v0, 0.f), fmaxf(v1, 0.f));
          }
        }
      }
  }
}

template <int SY, int SX, int MIDA, int MIDB>
__global__ void __launch_bounds__(kTB, 2) frf_s2dt_kernel(const FrfDev p) {
  using L = LayC<MIDA, MIDB, 2>;
  using T = S2T<MIDA>;
  constexpr int LAT = S2G<SY, SX, MIDA>::LAT;
  constexpr int NT = L::NTB, KC = L::KCA, KC1 = L::KCB, TY = T::TY, TX = T::TX, HC = T::HC, NPH = T::NPH, PS = T::PS, HB = T::HB;
  constexpr int NCH = T::NCH, CPT = (NCH + kTB - 1) / kTB;                 // plane chunks of a tile; per thread at most (3)
  constexpr int WBYTES = L::BYTES + BlkX<MIDB, LAT>::BYTES;
  static_assert(L::K8A == 0 && L::K8B == 0 && TY == 2 * (kTB / 32) && TX == 16 && WBYTES % 16 == 0, "S2D tail: tile / widths");
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* sW = smem;
  __half* sH = reinterpret_cast<__half*>(smem + WBYTES);                   // 2 x [MIDA / 8][NPH + 1][8]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  {
    const uint4* wsrc = reinterpret_cast<const uint4*>(p.wB + S2G<SY, SX, MIDA>::BYTES);
    for (int i = tid; i < WBYTES / 16; i += kTB) reinterpret_cast<uint4*>(sW)[i] = wsrc[i];
  }
  const int H = p.Hc, W = p.Wc;                                             // the compact grid
  const int ntx = (W + TX - 1) / TX, nty = (H + TY - 1) / TY, ntiles = p.runs * nty * ntx;
  const size_t npc = static_cast<size_t>(p.runs) * H * W;
  const uint32_t sHa = static_cast<uint32_t>(__cvta_generic_to_shared(sH));
  const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8;
  // the planes of a tile + 1-pixel halo into buffer bf: thread tid copies the chunks tid + kTB j (plane c / NPH, region pixel c % NPH),
  // zero outside the compact grid (= the zero padding of h0b)
  auto fetch = [&](int tl, int bf) {
    const int rn = tl / (nty * ntx), rm = tl - rn * nty * ntx, tyy = rm / ntx, txx = rm - tyy * ntx;
#pragma unroll
    for (int j = 0; j < CPT; ++j) {
      const int c = tid + kTB * j;
      if (c < NCH) {
        const int pl = c / NPH, q = c - pl * NPH, oy = q / HC, ox = q - oy * HC, gy = tyy * TY - 1 + oy, gx = txx * TX - 1 + ox;
        const bool in = static_cast<unsigned>(gy) < static_cast<unsigned>(H) && static_cast<unsigned>(gx) < static_cast<unsigned>(W);
        const size_t so = in ? (pl * npc + (static_cast<size_t>(rn) * H + gy) * W + gx) * 8 : 0;
        cp_async16a(sHa + static_cast<uint32_t>(bf * HB + (pl * PS + q) * 16), p.hm + so, in ? 16 : 0);
      }
    }
  };
  if (static_cast<int>(blockIdx.x) < ntiles) fetch(blockIdx.x, 0);
  cp_async_commit();
  // last layer: this lane's ldmatrix row of m tile 0 (tile row warp, column lrow: its window origin in the region, its k half's plane)
  const uint32_t hs0 = sHa + static_cast<uint32_t>(((lane >> 4) * PS + warp * HC + lrow) * 16);
  const float* bb = reinterpret_cast<const float*>(sW + L::HBB);
  int bf = 0;
  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x, bf ^= 1) {
    const int run = tile / (nty * ntx), rem = tile - run * nty * ntx, ty = rem / ntx, tx = rem - ty * ntx;
    // the block this lane updates: lane t of quad g owns (m tile t / 2 = tile row warp + 8 (t / 2), A row g + 8 (t % 2) = its column);
    // BlkOut gets the DENSE index of the block's first pixel
    const int my = ty * TY + warp + 8 * (t >> 1), mx = tx * TX + g + 8 * (t & 1);
    const bool myin = my < H && mx < W;
    const size_t mypix = myin ? (static_cast<size_t>(run) * p.H + my * p.ly) * p.W + mx * p.lx : 0;
    cp_async_wait0();
    __syncthreads();                                                        // this tile's planes landed (all threads); weights loaded;
                                                                            // the readers of the other buffer are done
    if (tile + static_cast<int>(gridDim.x) < ntiles) fetch(tile + gridDim.x, bf ^ 1);   // the next tile's planes, overlapping this tile
    cp_async_commit();
    const uint32_t hs = hs0 + static_cast<uint32_t>(bf * HB);
    float acc[2][NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const float u = bb[8 * n + 2 * t], v = bb[8 * n + 2 * t + 1];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        acc[mi][n][0] = u; acc[mi][n][1] = v; acc[mi][n][2] = u; acc[mi][n][3] = v;
      }
    }
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int ky = tap / 3, kx = tap % 3;
#pragma unroll
      for (int c = 0; c < KC; ++c) {
        uint32_t a[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) ldsm4a(a[mi], hs + static_cast<uint32_t>((2 * c * PS + (8 * mi + ky) * HC + kx) * 16));
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint2 b = frag16(sW + L::H1F + tap * L::TBA + (c * NT + n) * 256, lane);
          mma16(acc[0][n], a[0], b);
          mma16(acc[1][n], a[1], b);
        }
      }
    }
    uint32_t a1[2][KC1][4];                                                 // h1 operand: [m tile][k chunk][4]
    uint32_t a18[2][2];                                                     // (no k8 chunk: MIDB 32)
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      a18[mi][0] = a18[mi][1] = 0u;
#pragma unroll
      for (int c = 0; c < KC1; ++c) {
        a1[mi][c][0] = pack2(fmaxf(acc[mi][2 * c][0], 0.f), fmaxf(acc[mi][2 * c][1], 0.f));
        a1[mi][c][1] = pack2(fmaxf(acc[mi][2 * c][2], 0.f), fmaxf(acc[mi][2 * c][3], 0.f));
        a1[mi][c][2] = pack2(fmaxf(acc[mi][2 * c + 1][0], 0.f), fmaxf(acc[mi][2 * c + 1][1], 0.f));
        a1[mi][c][3] = pack2(fmaxf(acc[mi][2 * c + 1][2], 0.f), fmaxf(acc[mi][2 * c + 1][3], 0.f));
      }
    }
    c2_tail<MIDA, MIDB, 2, LAT>(p, sW, a1, a18, mypix, myin, 0.f, lane);
  }
}
#endif  // FRF_LAT_KERNELS

// ------------------------------------------------------------------------------------------------ aggregated-cue kernel --
// Round 24 (FineRefine4 agg 'soft'): per pixel, the K cosines of z box-summed over aggk x aggk (zero padding: sums clipped to the grid;
// PyTorch's avg_pool2d count_include_pad divides both sums by aggk^2, which cancels) with the mask m = vl & finite(d), ca_k = S_k / S_m
// (0 where S_m = 0), p = softmax(beta ca), cue1 = sum_k p_k delta_k / span, cue2 = max_k p_k -> z slots 22, 23 (fp16; the last two slots
// are free for every K <= 14 and 4-byte aligned: one 32-bit store per pixel).
// One block (4 warps) per strip of 32 output columns x 56 output rows of a run (144 blocks for 4 runs, one wave), streaming down the rows:
//   rows   z slots 8..23 (16 halves: the K cosines in z order, then zeros) of the strip's 40 extended columns (4-pixel halo) in a ring of
//          17 rows in shared memory (the window's 9 rows + 4 entering rows of the current group + 4 prefetched ones), loaded with
//          cp.async one group of 4 rows ahead (outside the grid: zero fill); each thread then zeroes its own invalid pixels and sets
//          channel K := 1 (m) on its valid ones (16-byte halves XOR-swizzled by column: conflict-free ldmatrix). A pixel's slots 22, 23
//          may already hold the cues another block wrote: they are channels 14, 15, which no sum uses (K <= 13), or channel 14 = m (K = 14)
//   sums   warp w = output columns 8w .. 8w+7. Per extended row one m16n8k16 product: A = the row's 16 channels x 16 columns
//          (ldmatrix.trans), B = the constant band matrix B[k][n] = |k - n - 4| <= aggk / 2 -> the horizontal window sums of the 8 columns;
//          vertically a sliding window: the first output row of the strip sums aggk rows, every next one adds the entering row (B) and the
//          leaving one (-B) (fp16 x 0/+-1 products exact, fp32 accumulation; channel K = S_m exact)
//   cues   per group of 4 output rows the warp's 32 pixels x 16 sums through a warp-private shared buffer to one lane per pixel: max,
//          softmax (exp2, max subtracted), cues (fast intrinsics: the results are rounded to fp16), one 32-bit store
constexpr int kAX = 32, kAR = 4;                              // strip width (4 warps x 8 columns); halo = the largest window radius (aggk <= 9)
constexpr int kAEX = kAX + 2 * kAR;                           // 40 extended columns
constexpr int kASEG = 56;                                     // output rows per block (224 = 4 segments)
constexpr int kAG = 4;                                        // output rows per group (32 pixels per warp: one per lane in the cue phase)
constexpr int kARING = 2 * kAR + 1 + 2 * kAG;                 // ring rows: window 9 + entering 4 + prefetched 4
constexpr int kAT = 128;                                      // threads (4 warps)
constexpr int kAVS = 20;                                      // cue phase: stride (floats) of a pixel's 16 sums (conflict-free stores / float4 loads)
constexpr int kAggSmem = kARING * kAEX * 32 + (kAT / 32) * kAX * kAVS * 4;   // ring 21760 B + 4 warp buffers 10240 B

__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// issue the copies of extended rows r0 .. r0 + nrows - 1 (grid rows; ring slot (r - ys + kAR) % kARING) and load vl / d of the pixels this
// thread copies (item i = pixel tid + kAT i of the rows), for agg_fix after the copies landed
template <int NI>
__device__ __forceinline__ void agg_issue(const FrfDev& p, uint4* ring, int run, int r0, int nrows, int ys, int x0, int tid,
                                          uint8_t (&mv)[NI], float (&md)[NI], bool (&inq)[NI]) {
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int q = tid + kAT * i;
    const bool item = q < nrows * kAEX;
    const int ey = q / kAEX, ex = q - ey * kAEX, gy = r0 + ey, gx = x0 - kAR + ex, sw = (ex >> 2) & 1;
    const bool in = item && gy >= 0 && gy < p.H && gx >= 0 && gx < p.W;
    const size_t pp = (static_cast<size_t>(run) * p.H + (in ? gy : 0)) * p.W + (in ? gx : 0);   // (outside: a valid address, not used)
    inq[i] = in;
    mv[i] = __ldg(p.vl + pp);
    md[i] = __ldg(static_cast<const float*>(p.disp) + pp);
    if (item) {
      uint4* dst = ring + ((gy - ys + kAR) % kARING * kAEX + ex) * 2;
      const __half* src = p.z + pp * kZp + 8;
      cp_async16(dst + sw, src, in ? 16 : 0);
      cp_async16(dst + (sw ^ 1), src + 8, in ? 16 : 0);
    }
  }
}
// after this thread's copies of those rows landed: zero its invalid pixels, channel K := 1 on its valid ones
template <int NI>
__device__ __forceinline__ void agg_fix(uint4* ring, int K, int r0, int nrows, int ys, int tid, const uint8_t (&mv)[NI], const float (&md)[NI],
                                        const bool (&inq)[NI]) {
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int q = tid + kAT * i;
    if (q < nrows * kAEX) {
      const int ey = q / kAEX, ex = q - ey * kAEX, sw = (ex >> 2) & 1;
      uint4* rec = ring + ((r0 + ey - ys + kAR) % kARING * kAEX + ex) * 2;
      if (inq[i] && mv[i] != 0 && isfinite(md[i])) reinterpret_cast<__half*>(rec + ((K >> 3) ^ sw))[K & 7] = __float2half_rn(1.f);
      else rec[0] = rec[1] = make_uint4(0u, 0u, 0u, 0u);                    // cos * m = 0, m = 0
    }
  }
}

// KA: 13 or 9 = quarter-pixel offsets with that K (compile-time K), 0 = any K <= 14 (runtime K)
template <int KA>
__global__ void __launch_bounds__(kAT) frf_agg_kernel(const FrfDev p) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int K = KA ? KA : p.K;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int nsx = p.W / kAX, nseg = p.H / kASEG;
  const int run = blockIdx.x / (nsx * nseg), rem = blockIdx.x - run * (nsx * nseg), seg = rem / nsx;
  const int ys = seg * kASEG, x0 = (rem - seg * nsx) * kAX;
  uint4* ring = reinterpret_cast<uint4*>(smem);                            // [kARING][kAEX][2] 16-byte halves
  float* sT = reinterpret_cast<float*>(smem + kARING * kAEX * 32) + warp * kAX * kAVS;   // this warp's [32 pixels][kAVS] sums
  // ---- prologue: rows ys-4 .. ys+7 (the first output row's window and the first group's entering rows; the loop prefetches the rest)
  constexpr int NA = (3 * kAG * kAEX + kAT - 1) / kAT, NB = (kAG * kAEX + kAT - 1) / kAT;
  uint8_t mvA[NA], mvB[NB];
  float mdA[NA], mdB[NB];
  bool inA[NA], inB[NB];
  agg_issue<NA>(p, ring, run, ys - kAR, 3 * kAG, ys, x0, tid, mvA, mdA, inA);
  cp_async_commit();
  cp_async_wait0();                                                         // this thread's copies of the first 12 rows landed
  agg_fix<NA>(ring, K, ys - kAR, 3 * kAG, ys, tid, mvA, mdA, inA);
  __syncthreads();
  const int rad = p.aggk >> 1;
  uint2 bp, bn;                                                             // B fragments: rows k = 2t, 2t+1 | 2t+8, 2t+9; column n = g
  {
    const uint32_t one = 0x3C00u, mone = 0xBC00u;                           // fp16 +1, -1
    const bool k0 = abs(2 * t - g - kAR) <= rad, k1 = abs(2 * t + 1 - g - kAR) <= rad;
    const bool k2 = abs(2 * t + 8 - g - kAR) <= rad, k3 = abs(2 * t + 9 - g - kAR) <= rad;
    bp.x = (k0 ? one : 0u) | (k1 ? one << 16 : 0u);
    bp.y = (k2 ? one : 0u) | (k3 ? one << 16 : 0u);
    bn.x = (k0 ? mone : 0u) | (k1 ? mone << 16 : 0u);
    bn.y = (k2 ? mone : 0u) | (k3 ? mone << 16 : 0u);
  }
  // ldmatrix.trans row of this lane: matrix s = lane / 8 = (column half s / 2, channel half s % 2), row = column 8 w + 8 (s / 2) + lane % 8
  const int s4 = lane >> 3, jc = 8 * warp + 8 * (s4 >> 1) + (lane & 7);
  const uint4* arow = ring + 2 * jc + ((s4 & 1) ^ ((jc >> 2) & 1));        // + 2 kAEX per ring slot
  auto row_of = [&](int r) { return arow + 2 * kAEX * ((r - ys + kAR) % kARING); };
  float v[4];                                                               // D fragment of the current output row: channels g, g+8 x columns 2t, 2t+1
  {                                                                         // the strip's first output row: aggk rows, 3 partial sums
    float a3[3][4];
#pragma unroll
    for (int u = 0; u < 3; ++u) a3[u][0] = a3[u][1] = a3[u][2] = a3[u][3] = 0.f;
#pragma unroll
    for (int dd = 0; dd < 2 * kAR + 1; ++dd) {
      if (dd <= 2 * rad) {
        uint32_t a[4];
        ldsm4t(a, row_of(ys - rad + dd));
        mma16(a3[dd % 3], a, bp);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = (a3[0][j] + a3[1][j]) + a3[2][j];
  }
  for (int g0 = 0; g0 < kASEG; g0 += kAG) {                                // output rows ys + g0 .. ys + g0 + 3
    if (g0 > 0) {
      cp_async_wait0();                                                     // this group's entering rows (prefetched one group ago)
      agg_fix<NB>(ring, K, ys + g0 + kAG, kAG, ys, tid, mvB, mdB, inB);
      __syncthreads();                                                      // fixes visible; every warp done with the previous group's rows
    }
    if (g0 + kAG < kASEG) {                                                 // prefetch the next group's entering rows (ys+g0+8 ..)
      agg_issue<NB>(p, ring, run, ys + g0 + 2 * kAG, kAG, ys, x0, tid, mvB, mdB, inB);
      cp_async_commit();
    }
    float vo[kAG][4];
#pragma unroll
    for (int j = 0; j < kAG; ++j) {
      const int y = ys + g0 + j;
      if (g0 + j > 0) {                                                     // add the entering row y + rad, subtract the leaving one y - 1 - rad
        uint32_t a[4], b[4];
        ldsm4t(a, row_of(y + rad));
        ldsm4t(b, row_of(y - 1 - rad));
        float en[4] = {0.f, 0.f, 0.f, 0.f}, le[4] = {0.f, 0.f, 0.f, 0.f};
        mma16(en, a, bp);
        mma16(le, b, bn);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = v[k] + (en[k] + le[k]);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) vo[j][k] = v[k];
    }
    __syncwarp();                                                           // the previous group's reads of sT done
#pragma unroll
    for (int j = 0; j < kAG; ++j) {
      const int q0 = j * 8 + 2 * t;                                         // pixel (row j, column 2t) of the warp's 4 x 8 pixels
      sT[q0 * kAVS + g] = vo[j][0];
      sT[(q0 + 1) * kAVS + g] = vo[j][1];
      sT[q0 * kAVS + g + 8] = vo[j][2];
      sT[(q0 + 1) * kAVS + g + 8] = vo[j][3];
    }
    __syncwarp();
    {                                                                       // lane = pixel (row lane / 8, column lane % 8)
      float s[16];
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        const float4 f = reinterpret_cast<const float4*>(sT + lane * kAVS)[c4];
        s[4 * c4] = f.x; s[4 * c4 + 1] = f.y; s[4 * c4 + 2] = f.z; s[4 * c4 + 3] = f.w;
      }
      const float cnt = KA ? s[KA] : sel(s, K);                             // S_m (exact integer)
      float m4[4] = {s[0], s[1], K > 2 ? s[2] : s[0], K > 3 ? s[3] : s[0]};  // max over the K sums: 4 interleaved chains
#pragma unroll
      for (int c = 4; c < kKmax - 2; ++c)
        if (c < K) m4[c & 3] = fmaxf(m4[c & 3], s[c]);
      const float mx = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
      // p_k = 2^((S_k - max S) * beta log2(e) / S_m) / sum (S_m = 0: every S_k = 0 -> uniform, as PyTorch's ca = 0)
      const float sc = cnt > 0.5f ? __fdividef(p.beta * 1.44269504f, cnt) : 0.f, nb = -mx * sc;
      float se[3] = {0.f, 0.f, 0.f}, so[3] = {0.f, 0.f, 0.f};
#pragma unroll
      for (int c = 0; c < kKmax - 2; ++c) {
        if (c < K) {
          const float e = ex2_approx(fmaf(s[c], sc, nb));
          se[c % 3] += e;
          so[c % 3] = fmaf(e, p.offs[K - 1 - c], so[c % 3]);               // z channel c = delta index K - 1 - c
        }
      }
      const float rs = __fdividef(1.f, (se[0] + se[1]) + se[2]);           // = max_k p_k (the max term is 2^0)
      const float sot = (so[0] + so[1]) + so[2];
      const size_t pix = (static_cast<size_t>(run) * p.H + ys + g0 + (lane >> 3)) * p.W + x0 + 8 * warp + (lane & 7);
      *reinterpret_cast<uint32_t*>(p.z + pix * kZp + kZp - 2) = pack2(__fdividef(sot * rs, p.span), rs);   // slots 22, 23
    }
  }
}

// --------------------------------------------------------------------------------------------------------- host side --
// ---------------------------------------------------------------------------------------------------- smoothing kernel --
// Round 23 phase 3 (smr > 0) = FineRefine2.smooth (p3/fine_refine2.py): the correction c of the refined pixels (flag) is replaced by its
// bilateral Gaussian average over the (2 smr + 1)^2 window (weights: refined neighbours x exp(-(dy^2 + dx^2) / (2 sms^2)) x
// [|d0_j - d0_i| <= smt * max(d0_i, 1e-3)]); negative averages are dropped where max - min of d0 over dky x dkx (in-image pixels, as
// max_pool2d's padding) > deg * max(max, 1e-3) (deg 0: no such test). dout = max(d0 + c_s, 0) on refined pixels, disp's own bits elsewhere.
// Round 25 (prot < 1, version-3 weights files): there the negative average is dropped only where d0_i >= max - prot * (max - min), i.e.
// pixels near the window's maximum (potential thin structures) stay protected and transition pixels may move farther; prot 1 = as before.
// d0 = disp with non-finite values set to 0. One thread per pixel, a 32 x 8 tile with its halo (<= 7) in shared memory.
constexpr int kSX = 32, kSY = 8, kSH = 7;
#if FRF_UNIT_MAIN                              // (not a template: the lattice unit must not compile a second copy)
__global__ void __launch_bounds__(kSX * kSY) frf_smooth_kernel(const FrfDev p) {
  __shared__ float sD[kSY + 2 * kSH][kSX + 2 * kSH];        // d0; NaN = outside the image
  __shared__ float sC[kSY + 2 * kSH][kSX + 2 * kSH];        // c on refined pixels; NaN = not refined / outside
  const int H = p.H, W = p.W, run = blockIdx.z, x0 = blockIdx.x * kSX, y0 = blockIdx.y * kSY;
  const int hy = max(p.smr, p.deg > 0.f ? p.dky / 2 : 0), hx = max(p.smr, p.deg > 0.f ? p.dkx / 2 : 0);
  const int TW = kSX + 2 * hx, TH = kSY + 2 * hy;
  const size_t base = static_cast<size_t>(run) * H * W;
  for (int i = threadIdx.y * kSX + threadIdx.x; i < TW * TH; i += kSX * kSY) {
    const int ty = i / TW, tx = i - ty * TW, y = y0 - hy + ty, x = x0 - hx + tx;
    float dv = __int_as_float(0x7fc00000), cv = __int_as_float(0x7fc00000);
    if (y >= 0 && y < H && x >= 0 && x < W) {
      const size_t q = base + static_cast<size_t>(y) * W + x;
      const float d = p.disp[q];
      dv = isfinite(d) ? d : 0.f;
      if (p.flag[q]) cv = p.corr[q];
    }
    sD[ty][tx] = dv;
    sC[ty][tx] = cv;
  }
  __syncthreads();
  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= W || y >= H) return;
  const size_t q = base + static_cast<size_t>(y) * W + x;
  const int cy = threadIdx.y + hy, cx = threadIdx.x + hx;
  if (isnan(sC[cy][cx])) {                                     // not refined: unchanged
    p.dout[q] = p.disp[q];
    return;
  }
  // R27 E-EDGE0b (design_r27 NOTES 20b): smt < 0 = VALUE smoothing guided by the corrected map (v = d0 + c averaged over the taps with
  // |v_j - v_i| <= |smt| max(v_i, 1e-3); correction = v_s - d0); smt > 0: the deployed correction smoothing, unchanged operations.
  const bool vs = p.smt < 0.f;
  const float di = sD[cy][cx], gi = vs ? di + sC[cy][cx] : di, lim = fabsf(p.smt) * fmaxf(gi, 1e-3f), den = 2.f * p.sms * p.sms;
  float sw = 0.f, swc = 0.f;
  for (int dy = -p.smr; dy <= p.smr; ++dy)
    for (int dx = -p.smr; dx <= p.smr; ++dx) {
      const float cj = sC[cy + dy][cx + dx];
      const float gj = vs ? sD[cy + dy][cx + dx] + cj : sD[cy + dy][cx + dx];
      if (isnan(cj) || !(fabsf(gj - gi) <= lim)) continue;
      const float g = expf(-static_cast<float>(dy * dy + dx * dx) / den);
      sw += g;
      swc += g * (vs ? gj : cj);
    }
  float cs = swc / fmaxf(sw, 1e-12f);
  if (vs) cs -= di;
  if (p.deg > 0.f && cs < 0.f) {
    float mx = -INFINITY, mn = INFINITY;
    const int ry = p.dky / 2, rx = p.dkx / 2;
    for (int dy = -ry; dy <= ry; ++dy)
      for (int dx = -rx; dx <= rx; ++dx) {
        const float v = sD[cy + dy][cx + dx];
        if (isnan(v)) continue;
        mx = fmaxf(mx, v);
        mn = fminf(mn, v);
      }
    if (mx - mn > p.deg * fmaxf(mx, 1e-3f) && (p.prot >= 1.f || di >= mx - __fmul_rn(p.prot, mx - mn)) &&
        (p.pmask == nullptr || p.pmask[q] != 0)) cs = 0.f;
  }
  p.dout[q] = fmaxf(di + cs, 0.f);
}

#endif  // FRF_UNIT_MAIN

// Fast form of frf_smooth_kernel for the deployed setting (compile-time radius SR and no-decrease window DY x DX; the Orin runs scalar
// CUDA-core kernels ~25x slower than the desktop, where the generic form costs 0.03 ms but the Orin 0.7 ms): the Gaussian weights once per
// block, refined / in-image masks instead of NaN tests, the window max / min separably (rows, then columns). Same maths and order of the
// weighted sums as the generic kernel (bit-identical outputs, checked by check_smooth.py through frf_smooth_generic).
template <int SR, int DY, int DX>
__global__ void __launch_bounds__(kSX * kSY) frf_smooth_fast_kernel(const FrfDev p) {
  constexpr int HY = SR > DY / 2 ? SR : DY / 2, HX = SR > DX / 2 ? SR : DX / 2;
  constexpr int TH = kSY + 2 * HY, TW = kSX + 2 * HX;
  __shared__ float sD[TH][TW];                                 // d0 (0 outside the image)
  __shared__ float sC[TH][TW];                                 // c on refined pixels, 0 elsewhere
  __shared__ unsigned char sM[TH][TW];                         // 1 = refined, 0 = not refined / outside
  __shared__ unsigned char sI[TH][TW];                         // 1 = inside the image (for the window max / min)
  __shared__ float sMx[TH][kSX], sMn[TH][kSX];                 // row max / min over DX (DY > 0 only)
  __shared__ float sG[2 * SR + 1][2 * SR + 1];
  const int H = p.H, W = p.W, run = blockIdx.z, x0 = blockIdx.x * kSX, y0 = blockIdx.y * kSY;
  const int tid = threadIdx.y * kSX + threadIdx.x;
  const size_t base = static_cast<size_t>(run) * H * W;
  if (tid < (2 * SR + 1) * (2 * SR + 1)) {
    const int dy = tid / (2 * SR + 1) - SR, dx = tid % (2 * SR + 1) - SR;
    sG[dy + SR][dx + SR] = expf(-static_cast<float>(dy * dy + dx * dx) / (2.f * p.sms * p.sms));
  }
  for (int i = tid; i < TW * TH; i += kSX * kSY) {
    const int ty = i / TW, tx = i - ty * TW, y = y0 - HY + ty, x = x0 - HX + tx;
    float dv = 0.f, cv = 0.f;
    unsigned char mv = 0, iv = 0;
    if (y >= 0 && y < H && x >= 0 && x < W) {
      const size_t q = base + static_cast<size_t>(y) * W + x;
      const float d = p.disp[q];
      dv = isfinite(d) ? d : 0.f;
      iv = 1;
      if (p.flag[q]) { cv = p.corr[q]; mv = 1; }
    }
    sD[ty][tx] = dv; sC[ty][tx] = cv; sM[ty][tx] = mv; sI[ty][tx] = iv;
  }
  __syncthreads();
  if (DY > 0) {                                                // row pass of the window max / min (in-image pixels only)
    for (int i = tid; i < TH * kSX; i += kSX * kSY) {
      const int ty = i / kSX, tx = i - ty * kSX;
      float mx = -INFINITY, mn = INFINITY;
#pragma unroll
      for (int dx = -DX / 2; dx <= DX / 2; ++dx) {
        if (sI[ty][tx + HX + dx]) {
          const float v = sD[ty][tx + HX + dx];
          mx = fmaxf(mx, v); mn = fminf(mn, v);
        }
      }
      sMx[ty][tx] = mx; sMn[ty][tx] = mn;
    }
    __syncthreads();
  }
  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= W || y >= H) return;
  const size_t q = base + static_cast<size_t>(y) * W + x;
  const int cy = threadIdx.y + HY, cx = threadIdx.x + HX;
  if (!sM[cy][cx]) {
    p.dout[q] = p.disp[q];
    return;
  }
  const bool vs = p.smt < 0.f;                                 // R27 E-EDGE0b: smt < 0 = value smoothing (see frf_smooth_kernel)
  const float di = sD[cy][cx], gi = vs ? di + sC[cy][cx] : di, lim = fabsf(p.smt) * fmaxf(gi, 1e-3f);
  float sw = 0.f, swc = 0.f;
#pragma unroll
  for (int dy = -SR; dy <= SR; ++dy)
#pragma unroll
    for (int dx = -SR; dx <= SR; ++dx) {
      const float cj = sC[cy + dy][cx + dx], gj = vs ? sD[cy + dy][cx + dx] + cj : sD[cy + dy][cx + dx];
      const bool use = sM[cy + dy][cx + dx] && fabsf(gj - gi) <= lim;
      const float g = use ? sG[dy + SR][dx + SR] : 0.f;
      sw += g;
      swc += g * (vs ? gj : cj);
    }
  float cs = swc / fmaxf(sw, 1e-12f);
  if (vs) cs -= di;
  if (DY > 0 && p.deg > 0.f && cs < 0.f) {
    float mx = -INFINITY, mn = INFINITY;
#pragma unroll
    for (int dy = -DY / 2; dy <= DY / 2; ++dy) {
      mx = fmaxf(mx, sMx[threadIdx.y + HY + dy][threadIdx.x]);
      mn = fminf(mn, sMn[threadIdx.y + HY + dy][threadIdx.x]);
    }
    if (mx - mn > p.deg * fmaxf(mx, 1e-3f) && (p.prot >= 1.f || di >= mx - __fmul_rn(p.prot, mx - mn)) &&
        (p.pmask == nullptr || p.pmask[q] != 0)) cs = 0.f;
  }
  p.dout[q] = fmaxf(di + cs, 0.f);
}

// Round 29 E-SM: frf_smooth_fast_kernel for VALUE smoothing (smt < 0) with the window rule (deg > 0, DY x DX), with fewer shared-memory
// loads per tap. One float per tile pixel holds the tap value v = d0 + c on refined pixels and NaN elsewhere (not refined / outside), so
// a tap is one load and the NaN fails the range test (|v_j - v_i| <= lim) as the refined mask did; d0 is kept with NaN outside the image
// for the window max / min (fmaxf / fminf return the other operand for a NaN = the in-image test). The centre's refined flag is read
// from global memory. Same floating-point operations and the same order of the weighted sums as frf_smooth_fast_kernel: an unused tap
// adds g = 0 to sw and g * 0 instead of g * v_j (= +-0) to swc, which leaves swc unchanged (swc starts at +0 and never becomes -0:
// sums of normal products). Bit-identical outputs (round 29: against frf_smooth_fast_kernel on the desktop, DEV frames and random
// edge cases with NaN / +-inf / negative / huge / denormal / -0.0 disparities and invalid masks; on the Orin, the stage outputs).
template <int SR, int DY, int DX>
__global__ void __launch_bounds__(kSX * kSY) frf_smooth_vs_kernel(const FrfDev p) {
  static_assert(DY > 0 && DX > 0, "frf_smooth_vs_kernel: the window rule is part of this form");
  constexpr int HY = SR > DY / 2 ? SR : DY / 2, HX = SR > DX / 2 ? SR : DX / 2;
  constexpr int TH = kSY + 2 * HY, TW = kSX + 2 * HX;
  __shared__ float sV[TH][TW];                                 // v = d0 + c on refined pixels, NaN elsewhere
  __shared__ float sD[TH][TW];                                 // d0 in the image (0 for a non-finite disp), NaN outside
  __shared__ float sMx[TH][kSX], sMn[TH][kSX];                 // row max / min over DX
  __shared__ float sG[2 * SR + 1][2 * SR + 1];
  const int H = p.H, W = p.W, run = blockIdx.z, x0 = blockIdx.x * kSX, y0 = blockIdx.y * kSY;
  const int tid = threadIdx.y * kSX + threadIdx.x;
  const size_t base = static_cast<size_t>(run) * H * W;
  const float qnan = __int_as_float(0x7fc00000);
  if (tid < (2 * SR + 1) * (2 * SR + 1)) {
    const int dy = tid / (2 * SR + 1) - SR, dx = tid % (2 * SR + 1) - SR;
    sG[dy + SR][dx + SR] = expf(-static_cast<float>(dy * dy + dx * dx) / (2.f * p.sms * p.sms));
  }
  for (int i = tid; i < TW * TH; i += kSX * kSY) {
    const int ty = i / TW, tx = i - ty * TW, y = y0 - HY + ty, x = x0 - HX + tx;
    float dv = qnan, vv = qnan;
    if (y >= 0 && y < H && x >= 0 && x < W) {
      const size_t q = base + static_cast<size_t>(y) * W + x;
      const float d = p.disp[q];
      dv = isfinite(d) ? d : 0.f;
      if (p.flag[q]) vv = dv + p.corr[q];
    }
    sD[ty][tx] = dv; sV[ty][tx] = vv;
  }
  __syncthreads();
  for (int i = tid; i < TH * kSX; i += kSX * kSY) {            // row pass of the window max / min (NaN = outside: skipped)
    const int ty = i / kSX, tx = i - ty * kSX;
    float mx = -INFINITY, mn = INFINITY;
#pragma unroll
    for (int dx = -DX / 2; dx <= DX / 2; ++dx) {
      const float v = sD[ty][tx + HX + dx];
      mx = fmaxf(mx, v); mn = fminf(mn, v);
    }
    sMx[ty][tx] = mx; sMn[ty][tx] = mn;
  }
  __syncthreads();
  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= W || y >= H) return;
  const size_t q = base + static_cast<size_t>(y) * W + x;
  if (!p.flag[q]) {
    p.dout[q] = p.disp[q];
    return;
  }
  const int cy = threadIdx.y + HY, cx = threadIdx.x + HX;
  const float di = sD[cy][cx], gi = sV[cy][cx], lim = fabsf(p.smt) * fmaxf(gi, 1e-3f);
  float sw = 0.f, swc = 0.f;
#pragma unroll
  for (int dy = -SR; dy <= SR; ++dy)
#pragma unroll
    for (int dx = -SR; dx <= SR; ++dx) {
      const float gj = sV[cy + dy][cx + dx];
      const bool use = fabsf(gj - gi) <= lim;
      const float g = use ? sG[dy + SR][dx + SR] : 0.f;
      sw += g;
      swc += g * (use ? gj : 0.f);
    }
  float cs = swc / fmaxf(sw, 1e-12f);
  cs -= di;
  if (p.deg > 0.f && cs < 0.f) {
    float mx = -INFINITY, mn = INFINITY;
#pragma unroll
    for (int dy = -DY / 2; dy <= DY / 2; ++dy) {
      mx = fmaxf(mx, sMx[threadIdx.y + HY + dy][threadIdx.x]);
      mn = fminf(mn, sMn[threadIdx.y + HY + dy][threadIdx.x]);
    }
    if (mx - mn > p.deg * fmaxf(mx, 1e-3f) && (p.prot >= 1.f || di >= mx - __fmul_rn(p.prot, mx - mn)) &&
        (p.pmask == nullptr || p.pmask[q] != 0)) cs = 0.f;
  }
  p.dout[q] = fmaxf(di + cs, 0.f);
}

// ------------------------------------------------------------------------------------------- lattice smoothing kernels --
// Round 26, lattice mode (ly, lx; work/design_r26/learn/plugin_lat.py smooth_lat / apply_rule, lattice phase 0): the raw correction c
// exists only at the lattice pixels (y % ly == 0 && x % lx == 0; COMPACT corr / flag [runs, Hc, Wc] written by the lattice head / feature
// kernels) and is brought to EVERY pixel i with m_i = vl_i & finite(d_i) at full resolution:
//   c_s(i) = sum_j w_ij c_j / max(sum_j w_ij, 1e-12) over the window offsets (dy, dx) in [-smr, smr]^2 whose target j = (y + dy, x + dx)
//            is a lattice pixel inside the image with its compact flag set and |d0_j - d0_i| <= smt * max(d0_i, 1e-3),
//            w_ij = exp(-(dy^2 + dx^2) / (2 sms^2)); no usable tap: c_s = 0 (joint-bilateral upsampling of the lattice correction)
// then the no-decrease rule on the full-resolution d0 and dout = max(d0 + c_s, 0) exactly as frf_smooth_kernel (deg, dky x dkx, prot);
// dout = disp's own bits where !m_i. d0 = disp with non-finite values set to 0. The sums run over dy ascending, then dx ascending, the
// lattice taps only, in both forms (bit-identical outputs; in a -DFRF_DEBUG_ENV build FRF_SMOOTH_GENERIC selects the generic form).
// Generic form: any ly, lx in {1, 2, 4}, smr <= 4, any no-decrease window; one thread per pixel, tile + halo in shared memory as
// frf_smooth_kernel, the tap loops stride over the lattice.
#if FRF_LAT_KERNELS
__global__ void __launch_bounds__(kSX * kSY) frf_smooth_lat_kernel(const FrfDev p) {
  __shared__ float sD[kSY + 2 * kSH][kSX + 2 * kSH];        // d0; NaN = outside the image
  __shared__ float sC[kSY + 2 * kSH][kSX + 2 * kSH];        // c at the usable taps (lattice pixel with its compact flag set); NaN elsewhere
  const int H = p.H, W = p.W, run = blockIdx.z, x0 = blockIdx.x * kSX, y0 = blockIdx.y * kSY;
  const int hy = max(p.smr, p.deg > 0.f ? p.dky / 2 : 0), hx = max(p.smr, p.deg > 0.f ? p.dkx / 2 : 0);
  const int TW = kSX + 2 * hx, TH = kSY + 2 * hy;
  const int lys = p.ly == 4 ? 2 : (p.ly == 2 ? 1 : 0), lxs = p.lx == 4 ? 2 : (p.lx == 2 ? 1 : 0);   // log2 of the lattice steps
  const size_t base = static_cast<size_t>(run) * H * W, basec = static_cast<size_t>(run) * p.Hc * p.Wc;
  for (int i = threadIdx.y * kSX + threadIdx.x; i < TW * TH; i += kSX * kSY) {
    const int ty = i / TW, tx = i - ty * TW, y = y0 - hy + ty, x = x0 - hx + tx;
    float dv = __int_as_float(0x7fc00000), cv = __int_as_float(0x7fc00000);
    if (y >= 0 && y < H && x >= 0 && x < W) {
      const float d = p.disp[base + static_cast<size_t>(y) * W + x];
      dv = isfinite(d) ? d : 0.f;
      if ((y & (p.ly - 1)) == 0 && (x & (p.lx - 1)) == 0) {
        const size_t qc = basec + static_cast<size_t>(y >> lys) * p.Wc + (x >> lxs);
        if (p.flag[qc]) cv = p.corr[qc];
      }
    }
    sD[ty][tx] = dv;
    sC[ty][tx] = cv;
  }
  __syncthreads();
  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= W || y >= H) return;
  const size_t q = base + static_cast<size_t>(y) * W + x;
  const float dq = p.disp[q];
  if (!(p.vl[q] != 0 && isfinite(dq))) {                       // m_i false: unchanged
    p.dout[q] = dq;
    return;
  }
  const int cy = threadIdx.y + hy, cx = threadIdx.x + hx;
  const float di = sD[cy][cx], lim = p.smt * fmaxf(di, 1e-3f), den = 2.f * p.sms * p.sms;
  float sw = 0.f, swc = 0.f;
  // the first offsets >= -smr that reach a lattice row / column, then steps of ly / lx
  const int dy0 = -p.smr + ((p.smr - y) & (p.ly - 1)), dx0 = -p.smr + ((p.smr - x) & (p.lx - 1));
  for (int dy = dy0; dy <= p.smr; dy += p.ly)
    for (int dx = dx0; dx <= p.smr; dx += p.lx) {
      const float cj = sC[cy + dy][cx + dx];
      if (isnan(cj) || !(fabsf(sD[cy + dy][cx + dx] - di) <= lim)) continue;
      const float g = expf(-static_cast<float>(dy * dy + dx * dx) / den);
      sw += g;
      swc = fmaf(g, cj, swc);
    }
  float cs = swc / fmaxf(sw, 1e-12f);
  if (p.deg > 0.f && cs < 0.f) {
    float mx = -INFINITY, mn = INFINITY;
    const int ry = p.dky / 2, rx = p.dkx / 2;
    for (int dy = -ry; dy <= ry; ++dy)
      for (int dx = -rx; dx <= rx; ++dx) {
        const float v = sD[cy + dy][cx + dx];
        if (isnan(v)) continue;
        mx = fmaxf(mx, v);
        mn = fminf(mn, v);
      }
    if (mx - mn > p.deg * fmaxf(mx, 1e-3f) && (p.prot >= 1.f || di >= mx - __fmul_rn(p.prot, mx - mn))) cs = 0.f;
  }
  p.dout[q] = fmaxf(di + cs, 0.f);
}
#endif  // FRF_LAT_KERNELS

// Fast form for compile-time (LY, LX, SR, DY x DX), in the style of frf_smooth_fast_kernel (Gaussian weights once per block, masks
// instead of NaN tests, the window max / min separably). Every tile (32 x 8, origin a multiple of the lattice steps) has LY * LX pixel
// classes (y % LY, x % LX), and a class decides which window offsets reach lattice pixels (LY = LX = SR = 2: 9 taps for (even, even), 6
// for (even, odd) and (odd, even), 4 for (odd, odd), instead of 25). The threads are therefore grouped BY CLASS: 256 / (LY LX) pixels
// per class = whole warps, so a warp visits exactly its class's taps (compile-time offsets, no masked taps): thread tid -> class
// tid / NPC, pixel (py + LY j, px + LX i) of the tile. The lattice taps of the tile + SR halo sit compactly in shared memory (sC / sM
// [NCY][NCX]: lattice rows y0 + LY (a - AY), columns x0 + LX (b - AX)); d0 of the tile + halo at full resolution (similarity test,
// window max / min). Same maths and order of the weighted sums as frf_smooth_lat_kernel.
template <int LY, int LX, int SR, int DY, int DX>
__global__ void __launch_bounds__(kSX * kSY) frf_smooth_lat_fast_kernel(const FrfDev p) {
  static_assert((LY == 1 || LY == 2 || LY == 4) && (LX == 1 || LX == 2 || LX == 4) && kSX % LX == 0 && kSY % LY == 0 &&
                (kSX * kSY / (LY * LX)) % 32 == 0, "lattice smoothing: every pixel class must fill whole warps");
  static_assert(SR >= 1 && SR <= 4 && DY % 2 == (DY > 0) && DX % 2 == (DY > 0) && DY / 2 <= kSH && DX / 2 <= kSH, "lattice smoothing window");
  constexpr int HY = SR > DY / 2 ? SR : DY / 2, HX = SR > DX / 2 ? SR : DX / 2;
  constexpr int TH = kSY + 2 * HY, TW = kSX + 2 * HX;
  constexpr int AY = SR / LY, AX = SR / LX;                                  // lattice rows / columns of the halo before the tile
  constexpr int NCY = (kSY - 1 + SR) / LY + AY + 1, NCX = (kSX - 1 + SR) / LX + AX + 1;   // lattice rows / columns of the tile + SR halo
  constexpr int NCLS = LY * LX, NPC = kSX * kSY / NCLS, CW = kSX / LX;       // classes, pixels per class, class pixels per tile row
  static_assert(NCY * NCX <= kSX * kSY, "lattice smoothing: one thread per tap record");
  __shared__ float sD[TH][TW];                                 // d0 (0 outside the image)
  __shared__ unsigned char sI[TH][TW];                         // 1 = inside the image (for the window max / min)
  __shared__ float sC[NCY][NCX];                               // c at the lattice pixels with their compact flag set, 0 elsewhere
  __shared__ unsigned char sM[NCY][NCX];                       // 1 = usable tap (lattice pixel inside the image, flag set)
  __shared__ float sMx[TH][kSX], sMn[TH][kSX];                 // row max / min over DX (DY > 0 only)
  __shared__ float sG[2 * SR + 1][2 * SR + 1];
  const int H = p.H, W = p.W, run = blockIdx.z, x0 = blockIdx.x * kSX, y0 = blockIdx.y * kSY;
  const int tid = threadIdx.y * kSX + threadIdx.x;
  const size_t base = static_cast<size_t>(run) * H * W, basec = static_cast<size_t>(run) * p.Hc * p.Wc;
  if (tid < (2 * SR + 1) * (2 * SR + 1)) {
    const int dy = tid / (2 * SR + 1) - SR, dx = tid % (2 * SR + 1) - SR;
    sG[dy + SR][dx + SR] = expf(-static_cast<float>(dy * dy + dx * dx) / (2.f * p.sms * p.sms));
  }
  for (int i = tid; i < TW * TH; i += kSX * kSY) {
    const int ty = i / TW, tx = i - ty * TW, y = y0 - HY + ty, x = x0 - HX + tx;
    float dv = 0.f;
    unsigned char iv = 0;
    if (y >= 0 && y < H && x >= 0 && x < W) {
      const float d = p.disp[base + static_cast<size_t>(y) * W + x];
      dv = isfinite(d) ? d : 0.f;
      iv = 1;
    }
    sD[ty][tx] = dv; sI[ty][tx] = iv;
  }
  if (tid < NCY * NCX) {                                       // the lattice taps of the tile + SR halo
    const int a = tid / NCX, b = tid - a * NCX, y = y0 + LY * (a - AY), x = x0 + LX * (b - AX);
    float cv = 0.f;
    unsigned char mv = 0;
    if (y >= 0 && y < H && x >= 0 && x < W) {
      const size_t qc = basec + static_cast<size_t>(y / LY) * p.Wc + x / LX;
      if (p.flag[qc]) { cv = p.corr[qc]; mv = 1; }
    }
    sC[a][b] = cv; sM[a][b] = mv;
  }
  __syncthreads();
  if (DY > 0) {                                                // row pass of the window max / min (in-image pixels only)
    for (int i = tid; i < TH * kSX; i += kSX * kSY) {
      const int ty = i / kSX, tx = i - ty * kSX;
      float mx = -INFINITY, mn = INFINITY;
#pragma unroll
      for (int dx = -DX / 2; dx <= DX / 2; ++dx) {
        if (sI[ty][tx + HX + dx]) {
          const float v = sD[ty][tx + HX + dx];
          mx = fmaxf(mx, v); mn = fminf(mn, v);
        }
      }
      sMx[ty][tx] = mx; sMn[ty][tx] = mn;
    }
    __syncthreads();
  }
  // this thread's pixel: class cls (uniform per warp), the j-th lattice row / i-th lattice column of the tile shifted by (py, px)
  const int cls = tid / NPC, k = tid - cls * NPC, j = k / CW, ii = k - j * CW;
  const int py = cls / LX, px = cls - py * LX, ty = py + LY * j, tx = px + LX * ii;
  const int x = x0 + tx, y = y0 + ty;
  if (x >= W || y >= H) return;
  const size_t q = base + static_cast<size_t>(y) * W + x;
  const float dq = p.disp[q];
  if (!(p.vl[q] != 0 && isfinite(dq))) {                       // m_i false: unchanged
    p.dout[q] = dq;
    return;
  }
  const float di = sD[ty + HY][tx + HX], lim = p.smt * fmaxf(di, 1e-3f);
  float sw = 0.f, swc = 0.f;
#pragma unroll
  for (int c = 0; c < NCLS; ++c) {
    if (cls == c) {                                            // (uniform per warp; c, cpy, cpx are constants after unrolling)
      const int cpy = c / LX, cpx = c % LX;
#pragma unroll
      for (int dy = -SR; dy <= SR; ++dy) {
        if ((cpy + dy) % LY == 0) {                            // the offset reaches a lattice row
#pragma unroll
          for (int dx = -SR; dx <= SR; ++dx) {
            if ((cpx + dx) % LX == 0) {                        // ... and a lattice column
              const int a = j + (cpy + dy) / LY + AY, b = ii + (cpx + dx) / LX + AX;
              const bool use = sM[a][b] && fabsf(sD[cpy + LY * j + HY + dy][cpx + LX * ii + HX + dx] - di) <= lim;
              const float g = use ? sG[dy + SR][dx + SR] : 0.f;
              sw += g;
              swc = fmaf(g, sC[a][b], swc);
            }
          }
        }
      }
    }
  }
  float cs = swc / fmaxf(sw, 1e-12f);
  if (DY > 0 && p.deg > 0.f && cs < 0.f) {
    float mx = -INFINITY, mn = INFINITY;
#pragma unroll
    for (int dy = -DY / 2; dy <= DY / 2; ++dy) {
      mx = fmaxf(mx, sMx[ty + HY + dy][tx]);
      mn = fminf(mn, sMn[ty + HY + dy][tx]);
    }
    if (mx - mn > p.deg * fmaxf(mx, 1e-3f) && (p.prot >= 1.f || di >= mx - __fmul_rn(p.prot, mx - mn))) cs = 0.f;
  }
  p.dout[q] = fmaxf(di + cs, 0.f);
}

#if FRF_LAT_KERNELS
// the lattice smoothing kernel for ps (its ly / lx / Hc / Wc / flag / corr: the correction lattice): the fast form for the deployed
// setting (r 2, no-decrease window 5 x 9) on the lattices 2 x 2, 1 x 2, 2 x 1, else the generic form (a -DFRF_DEBUG_ENV build with
// FRF_SMOOTH_GENERIC set: always the generic form)
void LaunchSmoothLat(const FrfDev& ps, cudaStream_t st) {
  const dim3 grid((ps.W + kSX - 1) / kSX, (ps.H + kSY - 1) / kSY, ps.runs), blk(kSX, kSY);
  const bool dec59 = ps.deg > 0.f && ps.dky == 5 && ps.dkx == 9;
#ifdef FRF_DEBUG_ENV
  const bool generic = getenv("FRF_SMOOTH_GENERIC") != nullptr;                               // (debug builds only: the generic form)
#else
  const bool generic = false;
#endif
  const bool fast = !generic && ps.smr == 2 && dec59;
  if (fast && ps.ly == 2 && ps.lx == 2) frf_smooth_lat_fast_kernel<2, 2, 2, 5, 9><<<grid, blk, 0, st>>>(ps);
  else if (fast && ps.ly == 1 && ps.lx == 2) frf_smooth_lat_fast_kernel<1, 2, 2, 5, 9><<<grid, blk, 0, st>>>(ps);
  else if (fast && ps.ly == 2 && ps.lx == 1) frf_smooth_lat_fast_kernel<2, 1, 2, 5, 9><<<grid, blk, 0, st>>>(ps);
  else frf_smooth_lat_kernel<<<grid, blk, 0, st>>>(ps);
}
#endif

#if FRF_UNIT_MAIN                              // ---- from here to the end of the C API: the stage itself (not in the lattice unit)
struct Blob {
  int grey, C, K, J, head, dwk, mid, gky, gkx;
  int smr, dky, dkx;
  float sms, smt, deg;
  float span, amp, eps, geg;
  float offs[kKmax];
  const float* w;
  size_t nw;
  int aggk;                                  // aggregated cues (header int 14; 0 = none) and their softmax temperature (header float 7)
  float beta;
  int midb, hdil, head3;                     // ctx2 form (version-2 files: header int 15; version 1: midb = mid, hdil 1, head3 0)
  int hdy, hdx;                              // dilation (rows, columns) of the second 3x3 head layer: (hdil, hdil), or the pair of a
                                             // version-4 file's extension floats 6, 7 ((1, 2): the block 2 x 1 head, FineRefine11 hdyx)
  int version;                               // weights-file version (header int 0): 1, 2 = a ctx2 form, 3 = + the header extension
  bool form2;                                // a ctx2 form word in header int 15 (version 2, or version 3 with a nonzero form word)
  float prot;                                // no-decrease protection fraction (versions 3, 4: extension float 0; else 1)
  int ly, lx;                                // lattice steps (version 4: extension floats 1, 2; else 1, 1 = no lattice): the NET lattice
  int cy, cx;                                // CORRECTION lattice steps (version 4: extension floats 3, 4; 0 = (ly, lx), as every other file)
  bool blk;                                  // BLOCK mode (version 4: extension float 5 = 1): (ly, lx) = the block (by, bx), cy = cx = 1
  int sy, sx;                                // S2D BLOCK HEAD (version 4: extension float 5 = 2, floats 1, 2 = the block): the block, else
                                             // (1, 1); such a file has ly = lx = cy = cx = 1 (z / flag / corr dense) and blk false
  int hsx;                                   // ROW-LATTICE S2D HEAD (version 4: extension float 5 = 3, floats 1, 2 = (ry, sx)): sx, the z
                                             // records per compact pixel of the head, else 1. Such a file is a BLOCK (ry, 1) file for the
                                             // features, z, flags and the dense correction (blk true, (ly, lx) = (ry, 1), sy = sx = 1);
                                             // its head runs on the grid H / ly x W / hsx (the two S2D head kernels)
};
constexpr size_t kHeader = 8 + 16 * 4 + 24 * 4;
constexpr size_t kExt3 = 8 * 4;              // versions 3, 4: 8 float32 after the header (0: prot in (0, 1]; version 3: 1..7 reserved = 0;
                                             // version 4: 1, 2 = the net lattice steps ly, lx, 3, 4 = the correction lattice steps cy,
                                             // cx (0 = ly, lx), 5 = 1 for block mode | 2 for the S2D block head (1, 2 = the block) |
                                             // 3 for the row-lattice S2D head (1, 2 = ry, sx), 6, 7 = the dilation (dy, dx) of the
                                             // second 3x3 head layer where it is not the form word's hdil both ways: 1, 2 with the
                                             // block 2 x 1 head; 0, 0 = every other file), then the weights
constexpr int kSmrLat = 4;                   // largest smoothing radius in lattice mode (3 without a lattice, as before)

// ctx2 forms the kernels run, (mid, midb, hdil, head3) -> frf_head2_kernel<mid, midb, hdil, head3 ? 3 : 2>. The last one (round 26:
// 16 / 32 with the second 3x3 layer dilated by 2) is not a kernel of the source before round 26: every instantiation for it is compiled
// with the lattice kernels (FRF_LATTICE; second unit in the default build), none in a build with FRF_LATTICE 0.
constexpr int kC2Forms[9][4] = {{16, 16, 1, 0}, {32, 32, 1, 0}, {16, 32, 1, 0}, {24, 16, 1, 0}, {32, 16, 1, 0}, {24, 24, 1, 0},
                                {16, 16, 2, 0}, {16, 16, 1, 1}, {16, 32, 2, 0}};
constexpr bool C2Round26(int mid, int midb, int hdil, int head3) { return mid == 16 && midb == 32 && hdil == 2 && head3 == 0; }
bool C2Supported(int mid, int midb, int hdil, int head3) {
  for (const auto& f : kC2Forms)
    if (f[0] == mid && f[1] == midb && f[2] == hdil && f[3] == head3) return true;
  return false;
}

int ParseBlob(const void* blob, size_t bytes, Blob* b) {
  if (!blob || bytes < kHeader) return Fail("weights blob too small");
  const char* c = static_cast<const char*>(blob);
  if (memcmp(c, "F7RFINE1", 8) != 0) return Fail("not a fine refinement weights file (magic F7RFINE1 missing)");
  int32_t iv[16];
  float fv[24];
  memcpy(iv, c + 8, sizeof iv);
  memcpy(fv, c + 8 + sizeof iv, sizeof fv);
  if (iv[0] < 1 || iv[0] > 5)
    return Fail("weights file version " + std::to_string(iv[0]) + " (this build reads versions 1 to 5)");
  // Version 5 (round 27) = the version-4 layout with VALUE smoothing (header float 5 = smt < 0: the corrected map d0 + c is averaged over
  // the taps with |v_j - v_i| <= |smt| max(v_i, 1e-3)); builds before round 27 refuse it (they would run a negative smt as the correction
  // smoothing with no taps, i.e. no refinement), and this build refuses smt < 0 in versions 1..4.
  // Version 4 (round 26) = the version-3 layout with the lattice in the extension: float 1 = ly, float 2 = lx (0 or 1 = none, else 2
  // or 4) = the NET lattice; float 3 = cy, float 4 = cx = the CORRECTION lattice (0 = the net lattice; else ly or 2 ly, lx or 2 lx, at
  // most 4). Read first: a lattice allows the smoothing radius 4.
  b->ly = b->lx = b->cy = b->cx = 1;
  b->blk = false;
  b->sy = b->sx = 1;
  b->hsx = 1;
  if (iv[0] == 4 || iv[0] == 5) {
    if (bytes < kHeader + kExt3) return Fail("version-4 / 5 weights file too small for its header extension");
    float ext[8];
    memcpy(ext, c + kHeader, sizeof ext);
    for (int i = 1; i <= 2; ++i)
      if (!(ext[i] == 0.f || ext[i] == 1.f || ext[i] == 2.f || ext[i] == 4.f))
        return Fail("version 4: the lattice steps (extension floats 1, 2 = ly, lx) must be 0 or 1 (none), 2 or 4");
    b->ly = ext[1] == 0.f ? 1 : static_cast<int>(ext[1]);
    b->lx = ext[2] == 0.f ? 1 : static_cast<int>(ext[2]);
    if (!(ext[5] == 0.f || ext[5] == 1.f || ext[5] == 2.f || ext[5] == 3.f))
      return Fail("version 4: extension float 5 must be 0, 1 (block mode), 2 (S2D block head) or 3 (row-lattice S2D head)");
    b->blk = ext[5] == 1.f;
    if (ext[5] == 3.f) {                                                    // row-lattice S2D head: floats 1, 2 = (ry, sx); from here
      if (!(b->ly == 2 && b->lx == 2))                                      // on a block (ry, 1) file whose head groups sx z records
        return Fail("version 4, row-lattice S2D head: the block (extension floats 1, 2 = ry, sx) must be 2 x 2, the weights file has " +
                    std::to_string(b->ly) + " x " + std::to_string(b->lx));
      if (ext[3] != 0.f || ext[4] != 0.f)
        return Fail("version 4, row-lattice S2D head: the correction lattice (extension floats 3, 4) must be 0 (the correction is dense)");
      b->hsx = b->lx;
      b->lx = 1;
      b->blk = true;
    }
    if (ext[5] == 2.f) {                                                    // S2D block head: floats 1, 2 = the block (sy, sx); the
      if (!(b->ly == 2 && (b->lx == 1 || b->lx == 2)))                      // z / flag / corr grids stay dense
        return Fail("version 4, S2D block head: the block (extension floats 1, 2 = sy, sx) must be 2 x 2 or 2 x 1, the weights file has " +
                    std::to_string(b->ly) + " x " + std::to_string(b->lx));
      if (ext[3] != 0.f || ext[4] != 0.f)
        return Fail("version 4, S2D block head: the correction lattice (extension floats 3, 4) must be 0 (the correction is dense)");
      b->sy = b->ly;
      b->sx = b->lx;
      b->ly = b->lx = 1;
    }
    if (b->blk) {                                                           // block mode: floats 1, 2 = the block; 2 or 4 pixels
      const int nb = b->ly * b->lx;
      if (nb != 2 && nb != 4)
        return Fail("version 4, block mode: the block (extension floats 1, 2 = by, bx) must have 2 or 4 pixels (2 x 1, 1 x 2, 2 x 2, "
                    "4 x 1, 1 x 4), the weights file has " + std::to_string(b->ly) + " x " + std::to_string(b->lx));
      if (ext[3] != 0.f || ext[4] != 0.f)
        return Fail("version 4, block mode: the correction lattice (extension floats 3, 4) must be 0 (the correction is dense)");
    }
    for (int i = 0; i < 2 && !b->blk; ++i) {                                // the correction lattice: 0 (= the net step), the net step or twice it
      const int n = i ? b->lx : b->ly;
      const float e = ext[3 + i];
      if (!(e == 0.f || e == static_cast<float>(n) || (e == static_cast<float>(2 * n) && 2 * n <= 4)))
        return Fail("version 4: the correction lattice steps (extension floats 3, 4 = cy, cx) must be 0 (= ly, lx), the net lattice step or "
                    "twice it (at most 4); the weights file has cy " + std::to_string(ext[3]) + " cx " + std::to_string(ext[4]) + " for ly " +
                    std::to_string(b->ly) + " lx " + std::to_string(b->lx));
      (i ? b->cx : b->cy) = e == 0.f ? n : static_cast<int>(e);
    }
  }
  const bool lat = !b->blk && (b->cy > 1 || b->cx > 1);                      // lattice mode: the raw correction on a lattice
  const bool two = !b->blk && (b->cy != b->ly || b->cx != b->lx);            // two-level: the correction lattice coarser than the net lattice
  if (lat && !FRF_LATTICE)
    return Fail("weights file with a lattice (version 4, ly " + std::to_string(b->ly) + " lx " + std::to_string(b->lx) +
                (two ? ", correction lattice cy " + std::to_string(b->cy) + " cx " + std::to_string(b->cx) : std::string()) +
                "): this build has no lattice kernels (compiled with FRF_LATTICE=0)");
  const bool hyb = b->hsx > 1;                                               // row-lattice S2D head (FineRefine13)
  if (hyb && !FRF_LATTICE)
    return Fail("weights file with a row-lattice S2D head (version 4, block " + std::to_string(b->ly) + " x " + std::to_string(b->hsx) +
                "): this build has no lattice / block kernels (compiled with FRF_LATTICE=0)");
  if (b->blk && !FRF_LATTICE)
    return Fail("weights file with a block head (version 4, block " + std::to_string(b->ly) + " x " + std::to_string(b->lx) +
                "): this build has no lattice / block kernels (compiled with FRF_LATTICE=0)");
  const bool s2d = b->sy * b->sx > 1;                                        // S2D block head (FineRefine12)
  if (s2d && !FRF_LATTICE)
    return Fail("weights file with an S2D block head (version 4, block " + std::to_string(b->sy) + " x " + std::to_string(b->sx) +
                "): this build has no lattice / block kernels (compiled with FRF_LATTICE=0)");
  b->grey = iv[1]; b->C = iv[2]; b->K = iv[3]; b->J = iv[4]; b->head = iv[5]; b->dwk = iv[6]; b->mid = iv[7]; b->gky = iv[8]; b->gkx = iv[9];
  b->span = fv[0]; b->amp = fv[1]; b->eps = fv[2]; b->geg = fv[3];
  b->smr = iv[11]; b->dky = iv[12]; b->dkx = iv[13]; b->sms = fv[4]; b->smt = fv[5]; b->deg = fv[6];   // zeros (older files): smoothing off
  if (iv[0] == 5 && !(b->smt < 0.f && b->smr > 0)) return Fail("version 5 = value smoothing: needs smt < 0 (header float 5) and r > 0");
  if (iv[0] != 5 && b->smt < 0.f) return Fail("value smoothing (smt < 0, header float 5) needs a version-5 weights file");
  if (b->smr < 0 || b->smr > (lat ? kSmrLat : 3) || (b->smr > 0 && !(b->sms > 0.f)) ||
      (b->smr > 0 && b->deg > 0.f && (b->dky < 1 || b->dkx < 1 || b->dky % 2 == 0 || b->dkx % 2 == 0 || b->dky > 15 || b->dkx > 15)))
    return Fail(lat ? "smoothing: r 0..4 (lattice mode), sigma > 0, no-decrease window odd <= 15"
                    : "smoothing: r 0..3, sigma > 0, no-decrease window odd <= 15");
  for (int k = 0; k < kKmax; ++k) b->offs[k] = fv[8 + k];
  b->nw = static_cast<size_t>(iv[10]);
  if (b->grey != 0 && b->grey != 1) return Fail("enc must be rgb or grey");
  if (b->C != 16 && b->C != 24) return Fail("C must be 16 or 24");
  if (b->K < 2 || b->K > kKmax) return Fail("K must be 2..16");
  if (b->J < 3 || b->J > kJmax) return Fail("span must be <= 2 (J = ceil(2 span) + 2 <= 6)");
  if (b->head < 0 || b->head > 3) return Fail("head must be mlp, ctx, dw or ctx2");
  if (b->head == 2 && b->dwk != 3 && b->dwk != 5 && b->dwk != 7) return Fail("dw head: kernel 3, 5 or 7");
  // version 2 = a ctx2 head with the form word in header int 15: bits 0..7 midb (width of h0b's output, of the third 3x3 layer and of
  // h1; 16, 24, 32), bits 8..11 hdil (dilation of h0b: 1, 2), bits 12..15 head3 (1 = a third 3x3 layer midb -> midb after h0b); every
  // other bit 0. Version 1 (every file before): int 15 = 0, ctx2 = midb mid, hdil 1, head3 0. Older builds read version 1 only, so they
  // refuse every version-2 file.
  // Version 3 (round 25) = version 1 or 2 (by its form word: 0 = none, else a ctx2 form word as in version 2) + an extension of 8 float32
  // after the header: float 0 = prot, the no-decrease protection fraction in (0, 1] (smoothing kernels), floats 1..7 = 0. Builds before
  // round 25 read versions 1 and 2 only, so they refuse every version-3 file; files without the extension keep versions 1 / 2.
  const uint32_t form = static_cast<uint32_t>(iv[15]);
  if (iv[0] == 1 && form != 0) return Fail("header int 15 must be 0 in a version-1 weights file (a ctx2 form word needs version 2)");
  if (iv[0] == 2 && (b->head != 3 || form == 0 || (form >> 16) != 0))
    return Fail("a version-2 weights file must be a ctx2 head (header int 5 = 3) with a valid form word in header int 15");
  // Version 4 (round 26) = version 3 (form word as there) whose extension also carries the LATTICE: float 1 = ly, float 2 = lx (0 or 1 =
  // none, 2, 4), floats 3, 4 = cy, cx (below), floats 5..7 = 0. With a lattice the head runs on the compact grid H / ly x W / lx (the
  // lattice net's dilated 3x3 layers at the lattice pixels) and the lattice smoothing kernel brings the correction to every pixel. A
  // lattice needs: a ctx or ctx2 head without aggregated cues, the smoothing on (smr 1..4), the edge guard off (geg <= 0, or >= 1: it
  // cannot hold for non-negative disparities and is not evaluated). The protection fraction as in version 3 (prot < 1 needs deg > 0).
  // Builds before round 26 read versions 1..3 only, so they refuse every version-4 file; files without a lattice keep versions 1..3.
  // TWO-LEVEL lattice (floats 3, 4 = cy, cx, each the net step or twice it, not both the net step; 0 = the net step: the one-level
  // files): the features and the first 3x3 head layer(s) on the net grid H / ly x W / lx as before (ly = lx = 1: a net WITHOUT a
  // lattice, every pixel), the last 3x3 layer / h1 / h2 / the raw correction only at the pixels y % cy == 0 && x % cx == 0 (the last
  // layer strided by (cy / ly, cx / lx) over the net grid), the lattice smoothing with (cy, cx). Needs a ctx2 head; everything else as
  // for a one-level lattice (which is what cy = ly, cx = lx remains, bit for bit).
  // BLOCK mode (float 5 = 1; FineRefine11): floats 1, 2 = the block (by, bx), nb = by bx = 2 or 4 pixels; floats 3, 4 = 0. Features
  // and head on the compact grid H / by x W / bx as for a lattice (by, bx); the first head layer has nb - 1 more inputs (the block
  // cues, after the 8 cues in the file's channel order) and h2 has 2 nb outputs (delta, gate of block pixel k = iy bx + ix at 2 k,
  // 2 k + 1): the weights are h0 [mid][K + 8 + nb - 1][3][3] and h2 [2 nb][midb] + [2 nb]. The correction is DENSE again and takes the
  // smoothing kernels without a lattice (smr 1..3: required, the block head has no direct update), no edge guard (geg as for a
  // lattice), no aggregated cues, a ctx or ctx2 head, K + nb - 1 <= 16.
  // S2D BLOCK HEAD (float 5 = 2; FineRefine12): floats 1, 2 = the block (sy, sx) = (2, 2) or (2, 1), nb = sy sx; floats 3, 4 = 0. The
  // features WITHOUT a lattice (z and flag of every pixel, as a file without the extension); the head on the compact grid H / sy x
  // W / sx, its first layer on the nb z records of each block: h0 [mid][nb (K + 8)][3][3] (input channel (iy sx + ix) (K + 8) + c, c in
  // the file's channel order: K cosines, 8 cues), h2 [2 nb][midb] + [2 nb] as a block head. Needs the ctx2 form mid 16 / midb 32 (hdil
  // 1, no third layer), no aggregated cues, the smoothing on (smr 1..3: the correction is dense, the kernels without a lattice) and the
  // edge guard off (geg as for a lattice). Builds before this one admit float 5 = 0 or 1 only and refuse such a file.
  // ROW-LATTICE S2D HEAD (float 5 = 3; FineRefine13): floats 1, 2 = (ry, sx) = (2, 2); floats 3, 4 = 0. Features, z and flags as a
  // block (ry, 1) file (cosines / cues at the pixels of the lattice rows y % ry == 0, the ry - 1 block cues of the rows below after
  // the cosines); the head on the compact grid H / ry x W / sx, its first layer on the sx z records of each block: h0 [mid][sx (K + 8 +
  // ry - 1)][3][3] (input channel ix (K + 8 + ry - 1) + c, c in the file's channel order: K cosines, 8 cues, the block cues), h2
  // [2 ry sx][midb] + [2 ry sx] (block pixel k = iy sx + ix). Needs the ctx2 form mid 16 or 32 / midb 32 (hdil 1, no third layer), no
  // aggregated cues, K + ry - 1 <= 16, the smoothing on (smr 1..3) and the edge guard off. Builds before this one admit float 5 = 0, 1
  // or 2 only and refuse such a file.
  if ((iv[0] == 3 || iv[0] == 4 || iv[0] == 5) && form != 0 && (b->head != 3 || (form >> 16) != 0))
    return Fail("a version-" + std::to_string(iv[0]) + " form word (header int 15) needs a ctx2 head (header int 5 = 3) and bits 16..31 = 0");
  b->version = iv[0];
  b->form2 = form != 0;
  b->midb = b->form2 ? static_cast<int>(form & 255u) : b->mid;
  b->hdil = b->form2 ? static_cast<int>((form >> 8) & 15u) : 1;
  b->head3 = b->form2 ? static_cast<int>((form >> 12) & 15u) : 0;
  b->hdy = b->hdx = b->hdil;
  if (!b->form2 && b->mid != 16 && b->mid != 32)
    return Fail("mid (head width) must be 16 or 32, the weights file has " + std::to_string(b->mid));
  size_t woff = kHeader;
  b->prot = 1.f;
  if (iv[0] == 3) {
    if (bytes < kHeader + kExt3) return Fail("version-3 weights file too small for its header extension");
    float ext[8];
    memcpy(ext, c + kHeader, sizeof ext);
    if (!(ext[0] > 0.f && ext[0] <= 1.f)) return Fail("version 3: the protection fraction (extension float 0) must be in (0, 1]");
    for (int i = 1; i < 8; ++i)
      if (ext[i] != 0.f) return Fail("version 3: extension floats 1..7 must be 0");
    if (!(b->smr > 0 && b->deg > 0.f)) return Fail("version 3: the protection fraction needs smoothing with the no-decrease test (smr > 0, deg > 0)");
    b->prot = ext[0];
    woff += kExt3;
  }
  if (iv[0] == 4 || iv[0] == 5) {                                           // (size and lattice steps checked above)
    float ext[8];
    memcpy(ext, c + kHeader, sizeof ext);
    if (!(ext[0] > 0.f && ext[0] <= 1.f)) return Fail("version 4: the protection fraction (extension float 0) must be in (0, 1]");
    // floats 6, 7 = the dilation (dy, dx) of the SECOND 3x3 head layer on the head's grid where it is not the form word's hdil both
    // ways (FineRefine11 hdyx; 0, 0 = every other file): (1, 2) with the block 2 x 1 head (float 5 = 1, floats 1, 2 = 2, 1) of the ctx2
    // form mid 16 or 32 / midb 32 (form word hdil 1, no third layer): on the compact grid H / 2 x W that layer's taps are then 2 px
    // apart both ways. Builds before this one want floats 6, 7 = 0 and refuse such a file.
    if (ext[6] != 0.f || ext[7] != 0.f) {
      if (!(ext[6] == 1.f && ext[7] == 2.f))
        return Fail("version 4: extension floats 6, 7 (the dilation (dy, dx) of the second 3x3 head layer; 0, 0 = the form word's hdil) must "
                    "be 0, 0 or 1, 2: no kernel for another pair, the weights file has " + std::to_string(ext[6]) + ", " +
                    std::to_string(ext[7]));
      const std::string dn = "second 3x3 head layer dilated by (dy, dx) = (1, 2) (version 4, extension floats 6, 7)";
      if (!(b->blk && !hyb && b->ly == 2 && b->lx == 1))
        return Fail(dn + " needs block mode with the block 2 x 1 (extension float 5 = 1, floats 1, 2 = 2, 1): no kernel for another head");
      if (b->head != 3 || (b->mid != 16 && b->mid != 32) || b->midb != 32 || b->hdil != 1 || b->head3 != 0)
        return Fail(dn + " needs the ctx2 form mid 16 / midb 32 or mid 32 / midb 32 (form word hdil 1, no third layer): no kernel for "
                    "another head");
      b->hdy = 1;
      b->hdx = 2;
    }
    if (ext[0] < 1.f && !(b->smr > 0 && b->deg > 0.f))
      return Fail("version 4: a protection fraction < 1 needs smoothing with the no-decrease test (smr > 0, deg > 0)");
    if (lat) {
      if (b->head != 1 && b->head != 3)
        return Fail("lattice mode (version 4, ly " + std::to_string(b->ly) + " lx " + std::to_string(b->lx) + ") needs a ctx or ctx2 head");
      if (two && b->head != 3)
        return Fail("a two-level lattice (version 4, net lattice ly " + std::to_string(b->ly) + " lx " + std::to_string(b->lx) +
                    ", correction lattice cy " + std::to_string(b->cy) + " cx " + std::to_string(b->cx) + ") needs a ctx2 head");
      if (iv[14] != 0) return Fail("lattice mode (version 4) does not support the aggregated cues (header int 14 must be 0)");
      if (!(b->smr > 0))
        return Fail("lattice mode (version 4) needs the correction smoothing (smr 1..4): it brings the lattice correction to every pixel");
      if (b->geg > 0.f && b->geg < 1.f)
        return Fail("lattice mode (version 4) needs the edge guard off (geg <= 0, or >= 1), the weights file has geg " + std::to_string(b->geg));
    }
    if (hyb) {
      const std::string bn = "row-lattice S2D head (version 4, block " + std::to_string(b->ly) + " x " + std::to_string(b->hsx) + ")";
      if (b->head != 3 || (b->mid != 16 && b->mid != 32) || b->midb != 32 || b->hdil != 1 || b->head3 != 0)
        return Fail(bn + " needs the ctx2 form mid 16 / midb 32 or mid 32 / midb 32 (hdil 1, no third layer): no kernel for another head");
      if (iv[14] != 0) return Fail(bn + " does not support the aggregated cues (header int 14 must be 0)");
      if (!(b->smr > 0)) return Fail(bn + " needs the correction smoothing (smr 1..3): its head writes the raw correction only");
      if (b->geg > 0.f && b->geg < 1.f)
        return Fail(bn + " needs the edge guard off (geg <= 0, or >= 1), the weights file has geg " + std::to_string(b->geg));
      if (b->K + b->ly - 1 > kKmax)
        return Fail(bn + ": K + ry - 1 must be <= 16 (the block cues follow the cosines in the z record)");
    }
    if (b->blk && !hyb) {
      if (b->head != 1 && b->head != 3)
        return Fail("block mode (version 4, block " + std::to_string(b->ly) + " x " + std::to_string(b->lx) + ") needs a ctx or ctx2 head");
      if (iv[14] != 0) return Fail("block mode (version 4) does not support the aggregated cues (header int 14 must be 0)");
      if (!(b->smr > 0))
        return Fail("block mode (version 4) needs the correction smoothing (smr 1..3): the block head writes the raw correction only");
      if (b->geg > 0.f && b->geg < 1.f)
        return Fail("block mode (version 4) needs the edge guard off (geg <= 0, or >= 1), the weights file has geg " + std::to_string(b->geg));
      if (b->K + b->ly * b->lx - 1 > kKmax)
        return Fail("block mode (version 4): K + by bx - 1 must be <= 16 (the block cues follow the cosines in the z record)");
    }
    if (s2d) {
      const std::string bn = "S2D block head (version 4, block " + std::to_string(b->sy) + " x " + std::to_string(b->sx) + ")";
      if (b->head != 3 || !b->form2 || b->mid != 16 || b->midb != 32 || b->hdil != 1 || b->head3 != 0)
        return Fail(bn + " needs the ctx2 form mid 16 / midb 32 (hdil 1, no third layer): no kernel for another head");
      if (iv[14] != 0) return Fail(bn + " does not support the aggregated cues (header int 14 must be 0)");
      if (!(b->smr > 0)) return Fail(bn + " needs the correction smoothing (smr 1..3): the block head writes the raw correction only");
      if (b->geg > 0.f && b->geg < 1.f)
        return Fail(bn + " needs the edge guard off (geg <= 0, or >= 1), the weights file has geg " + std::to_string(b->geg));
    }
    b->prot = ext[0];
    woff += kExt3;
  }
  if (b->form2 && !C2Supported(b->mid, b->midb, b->hdil, b->head3))
    return Fail("ctx2 form mid " + std::to_string(b->mid) + " midb " + std::to_string(b->midb) + " hdil " + std::to_string(b->hdil) +
                " head3 " + std::to_string(b->head3) + " not supported (two 3x3 layers mid / midb 16/16, 32/32, 16/32, 24/16, 32/16, 24/24; "
                "16/16 and 16/32 with hdil 2; 16/16 with head3 1)");
  if (b->form2 && C2Round26(b->mid, b->midb, b->hdil, b->head3) && !FRF_LATTICE)
    return Fail("ctx2 form mid 16 midb 32 hdil 2: this build has no kernels for it (compiled with FRF_LATTICE=0; its kernels are built "
                "with the lattice kernels)");
  if (b->head == 2 && b->mid != 32) return Fail("dw heads support mid (head width) 32 only, the weights file has " + std::to_string(b->mid));
  if (b->gky < 1 || b->gkx < 1 || b->gky % 2 == 0 || b->gkx % 2 == 0 || b->gky > 15 || b->gkx > 15) return Fail("guard window must be odd, <= 15");
  b->aggk = iv[14]; b->beta = fv[7];                                       // zeros (files without aggregated cues): off
  if (b->aggk != 0 && (b->aggk < 1 || b->aggk > 2 * kAR + 1 || b->aggk % 2 == 0))
    return Fail("aggregated cues: window aggk must be odd, 1..9 (0 = off), the weights file has " + std::to_string(b->aggk));
  if (b->aggk > 0 && !(b->beta > 0.f && b->beta <= 1e30f)) return Fail("aggregated cues: beta must be positive and finite");
  if (b->aggk > 0 && b->K + 10 > kZp) return Fail("aggregated cues need K <= 14 (8 cues + K cosines + 2 aggregated cues <= 24 head inputs)");
  const int cin = b->grey ? 4 : 12, kh = (b->head == 1 || b->head == 3) ? 3 : 1;
  const size_t M = static_cast<size_t>(b->mid), MB = static_cast<size_t>(b->midb);   // (MB = M except for the version-2 ctx2 forms)
  const size_t nbs = static_cast<size_t>(b->sy * b->sx);                     // S2D block head: pixels per block (else 1)
  const size_t nbk = hyb ? static_cast<size_t>(b->ly * b->hsx)               // pixels per block = h2's (delta, gate) pairs: row-lattice
                         : (b->blk ? static_cast<size_t>(b->ly * b->lx) : nbs);   // S2D head ry sx | block mode by bx | S2D sy sx
  const size_t nin = hyb ? static_cast<size_t>(b->hsx) * (static_cast<size_t>(b->K) + 8 + b->ly - 1)   // head inputs: row-lattice S2D
                   : s2d ? nbs * (static_cast<size_t>(b->K) + 8)             // head: sx records of K cosines, 8 cues, ry - 1 block cues;
                         : static_cast<size_t>(b->K) + 8 + (b->aggk > 0 ? 2 : 0) + (nbk - 1);   // else K cosines, 8 cues (, 2 aggregated
                                                                             // cues | the nb - 1 block cues | S2D: of nb pixels)
  const size_t need = static_cast<size_t>(b->C) * cin * 9 + b->C + b->C * b->C + b->C + M * nin * kh * kh + M +
                      (b->head == 2 ? M * b->dwk * b->dwk + M : 0) + (b->head == 3 ? MB * M * 9 + MB : 0) +
                      (b->head == 3 && b->head3 ? MB * MB * 9 + MB : 0) + MB * MB + MB + nbk * (2 * MB + 2);
  if (b->nw != need) return Fail("weights file holds " + std::to_string(b->nw) + " values, the configuration needs " + std::to_string(need));
  if (bytes < woff + need * 4) return Fail("weights file truncated");
  b->w = reinterpret_cast<const float*>(c + woff);
  return 0;
}

// B operand fragments of a K x N matrix B(k, n) (n tile nt, k chunk [k0, k0 + ks), ks = 16 | 8) in mma's per-lane order
template <class F>
void PutFrag(std::vector<unsigned char>& out, size_t off, int k0, int ks, int n0, F B, bool low = false) {
  for (int lane = 0; lane < 32; ++lane) {
    const int g = lane >> 2, t = lane & 3;
    const int nreg = ks == 16 ? 2 : 1;
    for (int r = 0; r < nreg; ++r) {
      const int k = k0 + 2 * t + 8 * r;
      // low = true: the fp16 rounding residual of the value (hi + lo split of the weights)
      auto q = [&](float v) { return low ? __float2half_rn(v - __half2float(__float2half_rn(v))) : __float2half_rn(v); };
      const __half lo = q(B(k, n0 + g)), hi = q(B(k + 1, n0 + g));
      uint16_t l16, h16;
      memcpy(&l16, &lo, 2);
      memcpy(&h16, &hi, 2);
      const uint32_t u = static_cast<uint32_t>(l16) | (static_cast<uint32_t>(h16) << 16);
      memcpy(out.data() + off + (static_cast<size_t>(lane) * nreg + r) * 4, &u, 4);
    }
  }
}
void PutF(std::vector<unsigned char>& out, size_t off, const float* v, int n) { memcpy(out.data() + off, v, static_cast<size_t>(n) * 4); }

template <int CIN, int C>
std::vector<unsigned char> BuildA(const Blob& b) {
  using L = LayA<CIN, C>;
  std::vector<unsigned char> out(L::BYTES, 0);
  const float* e0w = b.w;                                                   // [C][CIN][3][3]
  const float* e0b = e0w + C * CIN * 9;
  const float* e2w = e0b + C;                                               // [C][C]
  const float* e2b = e2w + C * C;
  const int nt = L::NT;
  for (int dy = 0; dy < 3; ++dy) {
    auto B = [&](int k, int n) -> float {                                   // k = dx * CIN + c (3 pixels contiguous), padding 0
      if (k >= 3 * CIN) return 0.f;
      const int dx = k / CIN, c = k % CIN;
      return e0w[((n * CIN + c) * 3 + dy) * 3 + dx];
    };
    const size_t base = L::E0 + static_cast<size_t>(dy) * L::DYB;
    for (int n = 0; n < nt; ++n) {
      PutFrag(out, base + n * 256, 0, 16, 8 * n, B);
      if (CIN == 4) PutFrag(out, L::E0L + static_cast<size_t>(dy) * L::DYB + n * 256, 0, 16, 8 * n, B, true);
      if (CIN == 12) {
        PutFrag(out, base + nt * 256 + n * 256, 16, 16, 8 * n, B);
        PutFrag(out, base + 2 * nt * 256 + n * 128, 32, 8, 8 * n, B);
      }
    }
  }
  PutF(out, L::E0B, e0b, C);
  auto B2 = [&](int k, int n) -> float { return e2w[n * C + k]; };
  for (int n = 0; n < nt; ++n) {
    PutFrag(out, L::E2 + n * 256, 0, 16, 8 * n, B2);
    if (C == 24) PutFrag(out, L::E2 + nt * 256 + n * 128, 16, 8, 8 * n, B2);
  }
  PutF(out, L::E2B, e2b, C);
  return out;
}

template <int HEAD, int DWK, int MID>
std::vector<unsigned char> BuildB(const Blob& b) {
  using L = LayB<HEAD, DWK, MID>;
  constexpr int NT = L::NT, KC = L::KC;
  std::vector<unsigned char> out(L::BYTES, 0);
  const int nb = b.blk ? b.ly * b.lx : 1;                                   // block mode: pixels per block (the block cues, h2's outputs)
  const int cin = b.grey ? 4 : 12, C = b.C, K = b.K, kh = (HEAD == 1 || HEAD == 3) ? 3 : 1, Z = K + 8 + (b.aggk > 0 ? 2 : 0) + nb - 1;
  const float* h0w = b.w + C * cin * 9 + C + C * C + C;                    // [MID][Z][kh][kh], PyTorch channel order (cosines, cues (, agg))
  const float* h0b = h0w + MID * Z * kh * kh;
  const float* hdw = h0b + MID;                                             // dw: depthwise weights [MID][DWK][DWK], bias [MID]
  const float* hdb = hdw + (HEAD == 2 ? MID * DWK * DWK : 0);
  const float* c2w = hdb + (HEAD == 2 ? MID : 0);                           // ctx2: h0b weights [MID][MID][3][3], bias [MID]
  const float* c2b = c2w + (HEAD == 3 ? MID * MID * 9 : 0);
  const float* h1w = c2b + (HEAD == 3 ? MID : 0);
  const float* h1b = h1w + MID * MID;
  const float* h2w = h1b + MID;
  const float* h2b = h2w + 2 * nb * MID;
  for (int tap = 0; tap < L::T; ++tap) {
    const int dy = tap / kh, dx = tap % kh;
    auto B = [&](int k, int n) -> float {                                   // kernel z order: 8 cues, then the cosines k = K-1 .. 0
      int tc;                                                               // (aggregated cues: slots 22, 23 = PyTorch channels K+8, K+9)
      if (k < 8) tc = K + k;
      else if (k < 8 + K) tc = K - 1 - (k - 8);
      else if (nb > 1 && k < 8 + K + nb - 1) tc = k;                        // (block cues: slots 8 + K .. = channels K + 8 ..)
      else if (nb == 1 && Z > K + 8 && k >= kZp - 2) tc = K + 8 + (k - (kZp - 2));
      else return 0.f;
      return h0w[((n * Z + tc) * kh + dy) * kh + dx];
    };
    for (int n = 0; n < NT; ++n) {
      PutFrag(out, L::H0 + tap * L::H0T + n * 256, 0, 16, 8 * n, B);
      PutFrag(out, L::H0 + tap * L::H0T + NT * 256 + n * 128, 16, 8, 8 * n, B);
    }
  }
  PutF(out, L::H0B, h0b, MID);
  if (HEAD == 2) {
    PutF(out, L::HD, hdw, MID * DWK * DWK);
    PutF(out, L::HDB, hdb, MID);
  }
  auto B1 = [&](int k, int n) -> float { return h1w[n * MID + k]; };
  for (int c = 0; c < KC; ++c)
    for (int n = 0; n < NT; ++n) PutFrag(out, L::H1 + (c * NT + n) * 256, 16 * c, 16, 8 * n, B1);
  PutF(out, L::H1B, h1b, MID);
  if (L::FOLD) {                                                            // h1 o depthwise -> one 3x3 conv (fp32 products, then fp16)
    for (int tap = 0; tap < 9; ++tap) {
      auto BF = [&](int k, int n) -> float { return h1w[n * MID + k] * hdw[k * 9 + tap]; };
      for (int c = 0; c < KC; ++c)
        for (int n = 0; n < NT; ++n) PutFrag(out, L::H1F + ((tap * KC + c) * NT + n) * 256, 16 * c, 16, 8 * n, BF);
    }
    float bf[MID];
    for (int n = 0; n < MID; ++n) {
      double a = h1b[n];
      for (int k = 0; k < MID; ++k) a += static_cast<double>(h1w[n * MID + k]) * hdb[k];
      bf[n] = static_cast<float>(a);
    }
    PutF(out, L::H1B, bf, MID);
  }
  if (HEAD == 3) {                                                          // ctx2: h0b per tap and k chunk (input channel k, output n)
    for (int tap = 0; tap < 9; ++tap) {
      const int dy = tap / 3, dx = tap % 3;
      auto B2 = [&](int k, int n) -> float { return c2w[((n * MID + k) * 3 + dy) * 3 + dx]; };
      for (int c = 0; c < KC; ++c)
        for (int n = 0; n < NT; ++n) PutFrag(out, L::H1F + ((tap * KC + c) * NT + n) * 256, 16 * c, 16, 8 * n, B2);
    }
    PutF(out, L::HBB, c2b, MID);
  }
  if (nb > 1) {                                                             // block mode: h2 [2 nb][MID] + bias [2 nb] in the extension
    out.resize(L::BYTES + ((static_cast<size_t>(nb) * (2 * MID * 4 + 2 * 4) + 15) & ~static_cast<size_t>(15)), 0);
    PutF(out, L::BYTES, h2w, 2 * nb * MID);
    PutF(out, L::BYTES + static_cast<size_t>(2 * nb * MID) * 4, h2b, 2 * nb);
    return out;
  }
  PutF(out, L::H2W, h2w, 2 * MID);
  PutF(out, L::H2B, h2b, 2);
  return out;
}

// ctx2 heads (LayC; for (16, 16, 2) / (32, 32, 2) the bytes of the round-24 BuildB<3, 1, MID>): h0 as ctx's 3x3 layer, h0b (MIDA -> MIDB)
// and, for NL 3, h0c (MIDB -> MIDB) per tap and k chunk (16 channels; the k8 chunk of a 24-wide input after them), h1 (k chunks likewise)
template <int MIDA, int MIDB, int NL>
std::vector<unsigned char> BuildC(const Blob& b) {
  using L = LayC<MIDA, MIDB, NL>;
  constexpr int NTA = L::NTA, NTB = L::NTB;
  std::vector<unsigned char> out(L::BYTES, 0);
  const int nb = b.blk ? b.ly * b.lx : 1;                                   // block mode: pixels per block (the block cues, h2's outputs)
  const int cin = b.grey ? 4 : 12, C = b.C, K = b.K, Z = K + 8 + (b.aggk > 0 ? 2 : 0) + nb - 1;
  const float* h0w = b.w + C * cin * 9 + C + C * C + C;                    // [MIDA][Z][3][3], PyTorch channel order (cosines, cues (, agg))
  const float* h0b = h0w + MIDA * Z * 9;
  const float* c2w = h0b + MIDA;                                            // h0b weights [MIDB][MIDA][3][3], bias [MIDB]
  const float* c2b = c2w + MIDB * MIDA * 9;
  const float* c3w = c2b + MIDB;                                            // NL 3: h0c weights [MIDB][MIDB][3][3], bias [MIDB]
  const float* c3b = c3w + (NL == 3 ? MIDB * MIDB * 9 : 0);
  const float* h1w = c3b + (NL == 3 ? MIDB : 0);
  const float* h1b = h1w + MIDB * MIDB;
  const float* h2w = h1b + MIDB;
  const float* h2b = h2w + 2 * nb * MIDB;
  for (int tap = 0; tap < 9; ++tap) {
    const int dy = tap / 3, dx = tap % 3;
    auto B = [&](int k, int n) -> float {                                   // kernel z order: 8 cues, then the cosines k = K-1 .. 0
      int tc;                                                               // (aggregated cues: slots 22, 23 = PyTorch channels K+8, K+9)
      if (k < 8) tc = K + k;
      else if (k < 8 + K) tc = K - 1 - (k - 8);
      else if (nb > 1 && k < 8 + K + nb - 1) tc = k;                        // (block cues: slots 8 + K .. = channels K + 8 ..)
      else if (nb == 1 && Z > K + 8 && k >= kZp - 2) tc = K + 8 + (k - (kZp - 2));
      else return 0.f;
      return h0w[((n * Z + tc) * 3 + dy) * 3 + dx];
    };
    for (int n = 0; n < NTA; ++n) {
      PutFrag(out, L::H0 + tap * L::H0T + n * 256, 0, 16, 8 * n, B);
      PutFrag(out, L::H0 + tap * L::H0T + NTA * 256 + n * 128, 16, 8, 8 * n, B);
    }
  }
  PutF(out, L::H0B, h0b, MIDA);
  auto B1 = [&](int k, int n) -> float { return h1w[n * MIDB + k]; };
  for (int c = 0; c < L::KCB; ++c)
    for (int n = 0; n < NTB; ++n) PutFrag(out, L::H1 + (c * NTB + n) * 256, 16 * c, 16, 8 * n, B1);
  if (L::K8B)
    for (int n = 0; n < NTB; ++n) PutFrag(out, L::H1 + L::KCB * NTB * 256 + n * 128, 16 * L::KCB, 8, 8 * n, B1);
  PutF(out, L::H1B, h1b, MIDB);
  for (int tap = 0; tap < 9; ++tap) {                                       // h0b per tap and k chunk (input channel k, output n)
    const int dy = tap / 3, dx = tap % 3;
    auto B2 = [&](int k, int n) -> float { return c2w[((n * MIDA + k) * 3 + dy) * 3 + dx]; };
    for (int c = 0; c < L::KCA; ++c)
      for (int n = 0; n < NTB; ++n) PutFrag(out, L::H1F + tap * L::TBA + (c * NTB + n) * 256, 16 * c, 16, 8 * n, B2);
    if (L::K8A)
      for (int n = 0; n < NTB; ++n) PutFrag(out, L::H1F + tap * L::TBA + L::KCA * NTB * 256 + n * 128, 16 * L::KCA, 8, 8 * n, B2);
    if (NL == 3) {                                                          // h0c likewise
      auto B3 = [&](int k, int n) -> float { return c3w[((n * MIDB + k) * 3 + dy) * 3 + dx]; };
      for (int c = 0; c < L::KCB; ++c)
        for (int n = 0; n < NTB; ++n) PutFrag(out, L::HCF + tap * L::TBB + (c * NTB + n) * 256, 16 * c, 16, 8 * n, B3);
      if (L::K8B)
        for (int n = 0; n < NTB; ++n) PutFrag(out, L::HCF + tap * L::TBB + L::KCB * NTB * 256 + n * 128, 16 * L::KCB, 8, 8 * n, B3);
    }
  }
  PutF(out, L::HBB, c2b, MIDB);
  if (NL == 3) PutF(out, L::HCB, c3b, MIDB);
  if (nb > 1) {                                                             // block mode: h2 [2 nb][MIDB] + bias [2 nb] in the extension
    out.resize(L::BYTES + ((static_cast<size_t>(nb) * (2 * MIDB * 4 + 2 * 4) + 15) & ~static_cast<size_t>(15)), 0);
    PutF(out, L::BYTES, h2w, 2 * nb * MIDB);
    PutF(out, L::BYTES + static_cast<size_t>(2 * nb * MIDB) * 4, h2b, 2 * nb);
    return out;
  }
  PutF(out, L::H2W, h2w, 2 * MIDB);
  PutF(out, L::H2B, h2b, 2);
  return out;
}

// the B fragments of the n tiles 0 .. nt - 1 of one k chunk, INTERLEAVED per lane (lane l: its ks / 2 bytes of n tile 0, then of n tile
// 1, ...): one load per lane gives them all
template <class F>
void PutFragI(std::vector<unsigned char>& out, size_t off, int k0, int ks, int nt, F B) {
  const size_t wb = ks == 16 ? 8 : 4;                                       // bytes per lane and n tile
  std::vector<unsigned char> one(32 * wb);
  for (int n = 0; n < nt; ++n) {
    PutFrag(one, 0, k0, ks, 8 * n, B);
    for (size_t lane = 0; lane < 32; ++lane) memcpy(out.data() + off + (lane * nt + n) * wb, one.data() + lane * wb, wb);
  }
}

// S2D block head (ctx2 16 / 32): the weight blocks of its two kernels, one after the other. frf_s2dh_kernel's (S2G): h0 per window row r
// = (ky, iy) and k chunk over the row's 3 SX contiguous z records (k = 24 j + slot: record j = (kx, ix), slot in the kernel z order: 8
// cues, then the cosines K - 1 .. 0; the record's free slots get zero weights), bias; then frf_s2dt_kernel's: LayC<16, 32, 2> with h0b,
// h1 and their biases as BuildC writes them (the h0 / h2 areas stay zero) + the extension h2 [2 nb][32], bias [2 nb].
template <int SY, int SX>
std::vector<unsigned char> BuildS(const Blob& b) {
  constexpr int MIDA = 16, MIDB = 32;
  using G = S2G<SY, SX, MIDA>;
  using L = LayC<MIDA, MIDB, 2>;
  constexpr int NB = G::NB, NTA = G::NTA, NTB = L::NTB;
  std::vector<unsigned char> out(static_cast<size_t>(G::BYTES) + L::BYTES + BlkX<MIDB, G::LAT>::BYTES, 0);
  const int cin = b.grey ? 4 : 12, C = b.C, K = b.K, Z = K + 8, ZN = NB * Z;
  const float* h0w = b.w + C * cin * 9 + C + C * C + C;                    // [MIDA][NB (K + 8)][3][3], channel (iy SX + ix) (K + 8) + c
  const float* h0b = h0w + MIDA * ZN * 9;
  const float* c2w = h0b + MIDA;                                            // h0b weights [MIDB][MIDA][3][3], bias [MIDB]
  const float* c2b = c2w + MIDB * MIDA * 9;
  const float* h1w = c2b + MIDB;
  const float* h1b = h1w + MIDB * MIDB;
  const float* h2w = h1b + MIDB;                                            // [2 NB][MIDB], bias [2 NB]
  const float* h2b = h2w + 2 * NB * MIDB;
  for (int r = 0; r < G::WR; ++r) {
    const int ky = r / SY, iy = r % SY;
    auto B = [&](int k, int n) -> float {
      const int j = k / kZp, sl = k - j * kZp, kx = j / SX, ix = j - kx * SX;
      int tc;
      if (sl < 8) tc = K + sl;
      else if (sl < 8 + K) tc = K - 1 - (sl - 8);
      else return 0.f;
      return h0w[((n * ZN + (iy * SX + ix) * Z + tc) * 3 + ky) * 3 + kx];
    };
    const size_t base = static_cast<size_t>(r) * G::ROWB;
    for (int c = 0; c < G::NK16; ++c) PutFragI(out, base + c * NTA * 256, 16 * c, 16, NTA, B);
    if (G::NK8) PutFragI(out, base + G::NK16 * NTA * 256, 16 * G::NK16, 8, NTA, B);
  }
  PutF(out, G::H0B, h0b, MIDA);
  const size_t o = G::BYTES;                                                // the tail kernel's block
  auto B1 = [&](int k, int n) -> float { return h1w[n * MIDB + k]; };
  for (int c = 0; c < L::KCB; ++c)
    for (int n = 0; n < NTB; ++n) PutFrag(out, o + L::H1 + (c * NTB + n) * 256, 16 * c, 16, 8 * n, B1);
  PutF(out, o + L::H1B, h1b, MIDB);
  for (int tap = 0; tap < 9; ++tap) {
    const int dy = tap / 3, dx = tap % 3;
    auto B2 = [&](int k, int n) -> float { return c2w[((n * MIDA + k) * 3 + dy) * 3 + dx]; };
    for (int c = 0; c < L::KCA; ++c)
      for (int n = 0; n < NTB; ++n) PutFrag(out, o + L::H1F + tap * L::TBA + (c * NTB + n) * 256, 16 * c, 16, 8 * n, B2);
  }
  PutF(out, o + L::HBB, c2b, MIDB);
  PutF(out, o + L::BYTES, h2w, 2 * NB * MIDB);
  PutF(out, o + L::BYTES + static_cast<size_t>(2 * NB * MIDB) * 4, h2b, 2 * NB);
  return out;
}

// Row-lattice S2D head (FineRefine13, ry 2, sx 2; ctx2 MIDA / 32): the weight blocks of its two kernels. frf_s2dh_kernel<1, 2, MIDA>'s
// (S2G<1, 2, MIDA>): h0 per window row r = ky and k chunk over the row's 3 SX = 6 contiguous z records (k = 24 j + slot: record j =
// (kx, ix), slot in the kernel z order: 8 cues, the cosines K - 1 .. 0, then the RY - 1 block cues; PyTorch channel ix (K + 8 + RY -
// 1) + c; the record's free slots get zero weights), bias. Then frf_s2dt_kernel<2, 2, MIDA, 32>'s block AT THE OFFSET THAT KERNEL
// READS, S2G<2, 2, MIDA>::BYTES (for MIDA 16 it is the S2D 2 x 2 head's tail kernel itself; the bytes between the two blocks stay
// zero and no kernel reads them): LayC<MIDA, 32, 2> with h0b, h1 and their biases as BuildC writes them + the extension h2 [8][32],
// bias [8].
template <int MIDA>
std::vector<unsigned char> BuildY(const Blob& b) {
  constexpr int MIDB = 32, RY = 2, SX = 2, NB = RY * SX;
  using G = S2G<1, SX, MIDA>;
  using L = LayC<MIDA, MIDB, 2>;
  constexpr int NTA = G::NTA, NTB = L::NTB, LAT = G::LAT;
  static_assert(G::NK8 == 0 && G::WR == 3 && G::NB == SX && LAT == 6 && LAT == S2G<RY, SX, MIDA>::LAT,
                "row-lattice S2D head: window rows = ky, k16 chunks only, SX z records and 4 pixels per block");
  const size_t o = S2G<RY, SX, MIDA>::BYTES;                                // the tail kernel's block
  std::vector<unsigned char> out(o + L::BYTES + BlkX<MIDB, LAT>::BYTES, 0);
  const int cin = b.grey ? 4 : 12, C = b.C, K = b.K, Z = K + 8 + RY - 1, ZN = SX * Z;
  const float* h0w = b.w + C * cin * 9 + C + C * C + C;                    // [MIDA][SX (K + 8 + RY - 1)][3][3], channel ix Z + c
  const float* h0b = h0w + MIDA * ZN * 9;
  const float* c2w = h0b + MIDA;                                            // h0b weights [MIDB][MIDA][3][3], bias [MIDB]
  const float* c2b = c2w + MIDB * MIDA * 9;
  const float* h1w = c2b + MIDB;
  const float* h1b = h1w + MIDB * MIDB;
  const float* h2w = h1b + MIDB;                                            // [2 NB][MIDB], bias [2 NB]
  const float* h2b = h2w + 2 * NB * MIDB;
  for (int r = 0; r < G::WR; ++r) {                                         // (window row r = ky)
    auto B = [&](int k, int n) -> float {
      const int j = k / kZp, sl = k - j * kZp, kx = j / SX, ix = j - kx * SX;
      int tc;
      if (sl < 8) tc = K + sl;
      else if (sl < 8 + K) tc = K - 1 - (sl - 8);
      else if (sl < 8 + K + RY - 1) tc = sl;                                // (block cues: slots 8 + K .. = channels K + 8 ..)
      else return 0.f;
      return h0w[((n * ZN + ix * Z + tc) * 3 + r) * 3 + kx];
    };
    for (int c = 0; c < G::NK16; ++c) PutFragI(out, static_cast<size_t>(r) * G::ROWB + c * NTA * 256, 16 * c, 16, NTA, B);
  }
  PutF(out, G::H0B, h0b, MIDA);
  auto B1 = [&](int k, int n) -> float { return h1w[n * MIDB + k]; };
  for (int c = 0; c < L::KCB; ++c)
    for (int n = 0; n < NTB; ++n) PutFrag(out, o + L::H1 + (c * NTB + n) * 256, 16 * c, 16, 8 * n, B1);
  PutF(out, o + L::H1B, h1b, MIDB);
  for (int tap = 0; tap < 9; ++tap) {
    const int dy = tap / 3, dx = tap % 3;
    auto B2 = [&](int k, int n) -> float { return c2w[((n * MIDA + k) * 3 + dy) * 3 + dx]; };
    for (int c = 0; c < L::KCA; ++c)
      for (int n = 0; n < NTB; ++n) PutFrag(out, o + L::H1F + tap * L::TBA + (c * NTB + n) * 256, 16 * c, 16, 8 * n, B2);
  }
  PutF(out, o + L::HBB, c2b, MIDB);
  PutF(out, o + L::BYTES, h2w, 2 * NB * MIDB);
  PutF(out, o + L::BYTES + static_cast<size_t>(2 * NB * MIDB) * 4, h2b, 2 * NB);
  return out;
}

using LaunchFn = void (*)(const FrfDev&, int grid, size_t smem, cudaStream_t st);
// The kernel function and the launch of an instantiation (LAT >= 1: the lattice-mode instantiations). EXT (the two-unit build, FRF_LATTICE
// 2): the lattice instantiations are compiled in src/fine_refine_lat.cu and reached through frf_lat::, this unit instantiates none.
template <int CIN, int C, int KQ, int LAT, bool EXT = (FRF_LATTICE == 2 && LAT >= 1)>
struct FnA {
  static const void* fn() { return reinterpret_cast<const void*>(frf_feat_kernel<CIN, C, KQ, LAT>); }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_feat_kernel<CIN, C, KQ, LAT><<<grid, kTA, smem, st>>>(p); }
};
template <int HEAD, int DWK, int MID, int LAT, bool EXT = (FRF_LATTICE == 2 && LAT >= 1)>
struct FnB {
  static const void* fn() { return reinterpret_cast<const void*>(frf_head_kernel<HEAD, DWK, MID, LAT>); }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_head_kernel<HEAD, DWK, MID, LAT><<<grid, kTB, smem, st>>>(p); }
};
// (the round-26 form (16, 32, 2, 2): every instantiation, LAT 0 included, is one of the second unit's)
template <int MIDA, int MIDB, int DIL, int NL, int LAT, bool EXT = (FRF_LATTICE == 2 && (LAT >= 1 || C2Round26(MIDA, MIDB, DIL, NL == 3)))>
struct FnB2 {
  static const void* fn() { return reinterpret_cast<const void*>(frf_head2_kernel<MIDA, MIDB, DIL, NL, LAT>); }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) {
    frf_head2_kernel<MIDA, MIDB, DIL, NL, LAT><<<grid, kTB, smem, st>>>(p);
  }
};
#if FRF_LATTICE == 2
template <int CIN, int C, int KQ, int LAT>
struct FnA<CIN, C, KQ, LAT, true> {
  static_assert(LAT == 1 || LAT == 2, "feature kernel: LAT 0, 1 (lattice) or 2 (block mode)");
  static const void* fn() { return frf_lat::feat(CIN, C, KQ, LAT).fn; }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_lat::feat(CIN, C, KQ, LAT).launch(&p, grid, smem, st); }
};
template <int HEAD, int DWK, int MID, int LAT>
struct FnB<HEAD, DWK, MID, LAT, true> {
  static_assert(HEAD == 1 && DWK == 1 && (LAT == 1 || LAT == 5 || LAT == 6), "lattice / block mode of frf_head_kernel: the ctx heads");
  static const void* fn() { return frf_lat::head(MID, LAT).fn; }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_lat::head(MID, LAT).launch(&p, grid, smem, st); }
};
template <int MIDA, int MIDB, int DIL, int NL, int LAT>
struct FnB2<MIDA, MIDB, DIL, NL, LAT, true> {
  static const void* fn() { return frf_lat::head2(MIDA, MIDB, DIL, NL, LAT).fn; }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) {
    frf_lat::head2(MIDA, MIDB, DIL, NL, LAT).launch(&p, grid, smem, st);
  }
};
#endif
#if FRF_LATTICE == 2                             // frf_head2s_kernel<16, 32>: the sweep arrangement of the dense form (16, 32, 2, 2)
struct FnB2S {
  static const void* fn() { return frf_lat::head2(16, 32, 2, 2, 7).fn; }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_lat::head2(16, 32, 2, 2, 7).launch(&p, grid, smem, st); }
};
#elif FRF_LATTICE == 1
struct FnB2S {
  static const void* fn() { return reinterpret_cast<const void*>(frf_head2s_kernel<16, 32>); }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_head2s_kernel<16, 32><<<grid, kTB, smem, st>>>(p); }
};
#endif
// S2D block head (SY, SX) with ctx2 16 / 32: WHICH 0 = frf_s2dh_kernel<SY, SX, 16>, 1 = frf_s2dt_kernel<SY, SX, 16, 32>
#if FRF_LATTICE == 2
template <int SY, int SX, int WHICH>
struct FnS {
  static const void* fn() { return frf_lat::s2d(SY, SX, WHICH).fn; }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_lat::s2d(SY, SX, WHICH).launch(&p, grid, smem, st); }
};
#elif FRF_LATTICE == 1
template <int SY, int SX, int WHICH>
struct FnS {
  static const void* fn() {
    return WHICH ? reinterpret_cast<const void*>(frf_s2dt_kernel<SY, SX, 16, 32>) : reinterpret_cast<const void*>(frf_s2dh_kernel<SY, SX, 16>);
  }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) {
    if (WHICH) frf_s2dt_kernel<SY, SX, 16, 32><<<grid, kTB, smem, st>>>(p);
    else frf_s2dh_kernel<SY, SX, 16><<<grid, kTB, smem, st>>>(p);
  }
};
#endif
// Row-lattice S2D head (ry 2, sx 2) with ctx2 MIDA / 32: WHICH 0 = frf_s2dh_kernel<1, 2, MIDA>, 1 = frf_s2dt_kernel<2, 2, MIDA, 32>
#if FRF_LATTICE == 2
template <int MIDA, int WHICH>
struct FnY {
  static const void* fn() { return frf_lat::hyb(MIDA, WHICH).fn; }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_lat::hyb(MIDA, WHICH).launch(&p, grid, smem, st); }
};
#elif FRF_LATTICE == 1
template <int MIDA, int WHICH>
struct FnY {
  static const void* fn() {
    return WHICH ? reinterpret_cast<const void*>(frf_s2dt_kernel<2, 2, MIDA, 32>) : reinterpret_cast<const void*>(frf_s2dh_kernel<1, 2, MIDA>);
  }
  static void launch(const FrfDev& p, int grid, size_t smem, cudaStream_t st) {
    if (WHICH) frf_s2dt_kernel<2, 2, MIDA, 32><<<grid, kTB, smem, st>>>(p);
    else frf_s2dh_kernel<1, 2, MIDA><<<grid, kTB, smem, st>>>(p);
  }
};
#endif
template <int KA>
void LaunchC(const FrfDev& p, int grid, size_t smem, cudaStream_t st) { frf_agg_kernel<KA><<<grid, kAT, smem, st>>>(p); }

template <int CIN, int C>
size_t SmemA(int W) {
  const size_t rs = static_cast<size_t>(W + 4) * CIN;
  const size_t reg = static_cast<size_t>(W) * kFS * 2 + static_cast<size_t>(kTA / 32) * 16 * kCS * 4;
  const size_t inb = (CIN == 4 && FRF_GREY_SPLIT ? 12 : 6) * rs * 2;
  const size_t regb = al16(inb > reg ? inb : reg);
  return LayA<CIN, C>::BYTES + regb + static_cast<size_t>(W + 1) * kFS * 2 + static_cast<size_t>(W) * (8 * 4 + 2);
}
template <int HEAD, int DWK, int MID, int LAT = 0>                          // (block mode, LAT 5 / 6: + the h2 extension of the weights)
size_t SmemB() {
  using L = LayB<HEAD, DWK, MID>;
  constexpr int HZ = HEAD == 1 ? 1 : (HEAD == 2 ? DWK / 2 : 0);
  constexpr int NP = (kTY + 2 * HZ) * (kTX + 2 * HZ);
  const size_t zb = al16(static_cast<size_t>(NP) * kZp * 2), ab = al16(static_cast<size_t>(kTY) * kTX * kAS * 2);
  constexpr size_t nb = HEAD != 2 ? 2 : 1;                                  // z buffers (as frf_head_kernel's DB)
  if (HEAD != 2) return L::BYTES + BlkX<MID, LAT>::BYTES + nb * zb;
  const size_t zr = L::FOLD ? zb : (zb > ab ? zb : ab);
  return L::BYTES + nb * zr + al16(static_cast<size_t>(NP) * kAS * 2);
}
template <int MIDA, int MIDB, int DIL, int NL, int LAT = 0>
size_t SmemB2() {                                                           // ctx2: weights, one z tile (+ halo), h planes (+ NL 3: h0b planes)
  using G = C2T<MIDA, MIDB, DIL, NL>;
  return LayC<MIDA, MIDB, NL>::BYTES + BlkX<MIDB, LAT>::BYTES + G::SMEM_Z + G::SMEM_H + G::SMEM_B;
}

struct KernA {
  const void* fn;
  LaunchFn launch;
  size_t (*smem)(int);
  std::vector<unsigned char> (*build)(const Blob&);
};
struct KernB {
  const void* fn;
  LaunchFn launch;
  size_t (*smem)();
  std::vector<unsigned char> (*build)(const Blob&);
  size_t wbytes;                                                            // weight block (LayB::BYTES / LayC::BYTES) in the workspace
  int mid;                                                                  // head width of this instantiation
  int ty;                                                                   // head tile rows (x 32 columns)
};
// (LAT 1: the lattice-mode instantiation; the same weights, shared-memory layout (the feature kernel: plus the hand-over records, added
// in frf_create) and tile as LAT 0)
template <int CIN, int C, int KQ, int LAT = 0>
KernA MakeA() {
  return {FnA<CIN, C, KQ, LAT>::fn(), FnA<CIN, C, KQ, LAT>::launch, SmemA<CIN, C>, BuildA<CIN, C>};
}
template <int HEAD, int DWK, int MID, int LAT = 0>
KernB MakeB() {
  return {FnB<HEAD, DWK, MID, LAT>::fn(), FnB<HEAD, DWK, MID, LAT>::launch, SmemB<HEAD, DWK, MID, LAT>,
          BuildB<HEAD, DWK, MID>, static_cast<size_t>(LayB<HEAD, DWK, MID>::BYTES + BlkX<MID, LAT>::BYTES), MID, kTY};
}
template <int MIDA, int MIDB, int DIL, int NL, int LAT = 0>
KernB MakeB2() {
  return {FnB2<MIDA, MIDB, DIL, NL, LAT>::fn(), FnB2<MIDA, MIDB, DIL, NL, LAT>::launch,
          SmemB2<MIDA, MIDB, DIL, NL, LAT>, BuildC<MIDA, MIDB, NL>,
          static_cast<size_t>(LayC<MIDA, MIDB, NL>::BYTES + BlkX<MIDB, LAT>::BYTES), MIDA, C2T<MIDA, MIDB, DIL, NL>::TY};
}

#if FRF_LATTICE
// the dense form (16, 32, 2, 2) in the sweep arrangement (frf_head2s_kernel): weights, h planes and tile of frf_head2_kernel<16, 32,
// 2, 2>, another order of the tiles, a smaller z buffer
size_t SmemB2S() { return LayC<16, 32, 2>::BYTES + C2S<16, 32>::SMEM_Z + C2T<16, 32, 2, 2>::SMEM_H; }
KernB MakeB2S() {
  return {FnB2S::fn(), FnB2S::launch, SmemB2S, BuildC<16, 32, 2>, static_cast<size_t>(LayC<16, 32, 2>::BYTES), 16, C2T<16, 32, 2, 2>::TY};
}
// (two-unit build: this unit sizes the form's buffers but compiles none of its kernels, which alone use these members of its geometry)
static_assert(C2T<16, 32, 2, 2>::ZT > 0 && C2T<16, 32, 2, 2>::MT > 0 && C2T<16, 32, 2, 2>::MPW > 0 && C2T<16, 32, 2, 2>::MTB > 0 &&
              C2T<16, 32, 2, 2>::MPWB > 0, "ctx2 tile geometry of the form (16, 32, 2, 2)");
// The S2D block head (SY, SX) with ctx2 16 / 32: the first-layer kernel as the stage's head kernel (KernB: both kernels' weights in
// one block, tile rows of the first layer) and the tail kernel next to it (KernT)
struct KernT {
  const void* fn;
  LaunchFn launch;
  size_t smem;
  int tx1;                                                                  // strip width of the first-layer kernel (compact pixels)
};
template <int SY, int SX>
size_t SmemSH() { return static_cast<size_t>(S2G<SY, SX, 16>::BYTES) + S2G<SY, SX, 16>::SMEM_Z; }
template <int SY, int SX>
KernB MakeSH() {
  return {FnS<SY, SX, 0>::fn(), FnS<SY, SX, 0>::launch, SmemSH<SY, SX>, BuildS<SY, SX>,
          static_cast<size_t>(S2G<SY, SX, 16>::BYTES) + LayC<16, 32, 2>::BYTES + BlkX<32, S2G<SY, SX, 16>::LAT>::BYTES, 16,
          S2G<SY, SX, 16>::SR};
}
template <int SY, int SX>
KernT MakeST() {
  return {FnS<SY, SX, 1>::fn(), FnS<SY, SX, 1>::launch,
          static_cast<size_t>(LayC<16, 32, 2>::BYTES) + BlkX<32, S2G<SY, SX, 16>::LAT>::BYTES + 2 * S2T<16>::HB, S2G<SY, SX, 16>::TXC};
}
// (two-unit build: this unit sizes the buffers but compiles none of the kernels, which alone use these members)
static_assert(S2G<2, 2, 16>::NM > 0 && S2G<2, 2, 16>::NS > 0 && S2G<2, 2, 16>::ZT > 0 && S2G<2, 2, 16>::NFT > 0 && S2G<2, 1, 16>::NM > 0 &&
              S2G<2, 1, 16>::NS > 0 && S2G<2, 1, 16>::ZT > 0 && S2G<2, 1, 16>::NFT > 0 && S2T<16>::NCH > 0 && S2T<16>::TY > 0,
              "S2D block head geometry");
// The row-lattice S2D head (ry 2, sx 2) with ctx2 MIDA / 32: frf_s2dh_kernel<1, 2, MIDA> on the row-compact z map as the stage's head
// kernel (KernB: both kernels' weights in one block, the tail's at S2G<2, 2, MIDA>::BYTES; tile rows = its step) and
// frf_s2dt_kernel<2, 2, MIDA, 32> as its tail kernel (MIDA 16: the S2D 2 x 2 head's kernel, the same shared memory)
template <int MIDA>
size_t SmemYH() { return static_cast<size_t>(S2G<1, 2, MIDA>::BYTES) + S2G<1, 2, MIDA>::SMEM_Z; }
template <int MIDA>
KernB MakeYH() {
  return {FnY<MIDA, 0>::fn(), FnY<MIDA, 0>::launch, SmemYH<MIDA>, BuildY<MIDA>,
          static_cast<size_t>(S2G<2, 2, MIDA>::BYTES) + LayC<MIDA, 32, 2>::BYTES + BlkX<32, S2G<2, 2, MIDA>::LAT>::BYTES, MIDA,
          S2G<1, 2, MIDA>::SR};
}
template <int MIDA>
KernT MakeYT() {
  return {FnY<MIDA, 1>::fn(), FnY<MIDA, 1>::launch,
          static_cast<size_t>(LayC<MIDA, 32, 2>::BYTES) + BlkX<32, S2G<2, 2, MIDA>::LAT>::BYTES + 2 * S2T<MIDA>::HB, S2G<1, 2, MIDA>::TXC};
}
// (its geometry; two blocks per SM on sm_87 leave 83968 B of shared memory per block: the 32-wide tail kernel takes 77616 B)
// (two-unit build: this unit compiles none of the kernels, which alone use some of these members; of S2G<2, 2, 32> the tail kernel
// uses BYTES and LAT only)
static_assert(S2G<1, 2, 16>::NM == 2 && S2G<1, 2, 16>::NS == 1 && S2G<1, 2, 32>::NM == 2 && S2G<1, 2, 32>::NS == 1 && S2G<1, 2, 16>::ZT > 0 &&
              S2G<1, 2, 32>::ZT > 0 && S2G<1, 2, 16>::NFT > 0 && S2G<1, 2, 32>::NFT > 0 && S2G<1, 2, 16>::RR == 18 &&
              S2G<1, 2, 16>::BYTES == 13888 && S2G<1, 2, 32>::BYTES == 27776 && S2G<2, 2, 32>::BYTES == 55424 && S2G<2, 2, 32>::LAT == 6 &&
              S2G<2, 2, 32>::NM > 0 && S2G<2, 2, 32>::NS > 0 && S2G<2, 2, 32>::NFT > 0 && S2G<2, 2, 32>::ZT > 0 && S2G<2, 2, 32>::SMEM_Z > 0 &&
              S2T<32>::NCH > 0 &&
              static_cast<size_t>(S2G<1, 2, 32>::BYTES) + S2G<1, 2, 32>::SMEM_Z == 58880 &&
              static_cast<size_t>(LayC<32, 32, 2>::BYTES) + BlkX<32, 6>::BYTES + 2 * S2T<32>::HB == 77616, "row-lattice S2D head geometry");
#endif

bool Quarter(const Blob& b) {                // delta_k = -span + k/4 exactly and K = 8 span + 1 (every round-23 variant)
  if (static_cast<float>(b.K - 1) != 8.f * b.span) return false;
  for (int k = 0; k < b.K; ++k)
    if (b.offs[k] != -b.span + 0.25f * static_cast<float>(k)) return false;
  return true;
}
bool Block(const Blob& b) { return b.blk; }                                // block mode: head on the compact grid, dense flags / corr
bool S2D(const Blob& b) { return b.sy * b.sx > 1; }                        // S2D block head: z / flag / corr dense, head on H / sy x W / sx
bool Hyb(const Blob& b) { return b.hsx > 1; }                              // row-lattice S2D head: a block (ly, 1) file (Block() holds)
                                                                           // whose head runs on H / ly x W / hsx (the S2D head kernels)
bool Lattice(const Blob& b) { return !b.blk && (b.cy > 1 || b.cx > 1); }   // lattice mode (version-4 files): the correction on a lattice
bool NetLattice(const Blob& b) { return b.ly > 1 || b.lx > 1; }            // z / h0 on a compact grid (the LAT 1 / 2 feature kernels)
bool TwoLevel(const Blob& b) { return !b.blk && (b.cy != b.ly || b.cx != b.lx); }   // correction lattice coarser than the net's (ctx2)
#if FRF_LATTICE
// the head kernels' LAT of a lattice file: 1 = one level, 2 / 3 / 4 = last layer strided by (1, 2) / (2, 1) / (2, 2) over the net grid;
// of a block file: 5 / 6 = 2 / 4 pixels per block
int HeadLat(const Blob& b) { return b.blk ? (b.ly * b.lx == 2 ? 5 : 6) : 1 + (b.cx != b.lx ? 1 : 0) + (b.cy != b.ly ? 2 : 0); }
#endif
template <int CIN, int C, int LAT>
KernA PickK(const Blob& b) {
  if (Quarter(b) && b.K == 13) return MakeA<CIN, C, 13, LAT>();
  if (Quarter(b) && b.K == 9) return MakeA<CIN, C, 9, LAT>();
  return MakeA<CIN, C, 0, LAT>();
}
template <int LAT>
KernA PickAL(const Blob& b) {
  if (b.grey) return b.C == 24 ? PickK<4, 24, LAT>(b) : PickK<4, 16, LAT>(b);
  return b.C == 24 ? PickK<12, 24, LAT>(b) : PickK<12, 16, LAT>(b);
}
#if FRF_LATTICE
KernA PickA(const Blob& b) {                 // (two-level on a net without a lattice: LAT 0; block mode: LAT 2)
  return Block(b) ? PickAL<2>(b) : (NetLattice(b) ? PickAL<1>(b) : PickAL<0>(b));
}
#else
KernA PickA(const Blob& b) { return PickAL<0>(b); }
#endif
template <int LAT>
KernB PickC2(const Blob& b) {                // ctx2 forms (ParseBlob admits the kC2Forms only)
  if (b.head3) return MakeB2<16, 16, 1, 3, LAT>();
#if FRF_LATTICE
  if (b.hdil == 2 && b.midb == 32) return MakeB2<16, 32, 2, 2, LAT>();      // (round 26; ParseBlob refuses it without FRF_LATTICE)
#endif
  if (b.hdil == 2) return MakeB2<16, 16, 2, 2, LAT>();
  if (b.mid == 16) return b.midb == 16 ? MakeB2<16, 16, 1, 2, LAT>() : MakeB2<16, 32, 1, 2, LAT>();
  if (b.mid == 24) return b.midb == 16 ? MakeB2<24, 16, 1, 2, LAT>() : MakeB2<24, 24, 1, 2, LAT>();
  return b.midb == 32 ? MakeB2<32, 32, 1, 2, LAT>() : MakeB2<32, 16, 1, 2, LAT>();
}
#if FRF_LATTICE
// The dense form (16, 32, 2, 2) runs the sweep kernel (same outputs, bit for bit, as frf_head2_kernel<16, 32, 2, 2>, which the debug
// variable FRF_HEAD2_PLAIN selects instead in a -DFRF_DEBUG_ENV build)
bool SweepHead(const Blob& b) {
#ifdef FRF_DEBUG_ENV
  if (getenv("FRF_HEAD2_PLAIN")) return false;
#endif
  return !b.blk && !S2D(b) && b.cy == 1 && b.cx == 1 && b.head == 3 && C2Round26(b.mid, b.midb, b.hdil, b.head3);
}
#endif
#if FRF_LATTICE
KernT PickT(const Blob& b) {                 // S2D block head: its tail kernel (ParseBlob admits (2, 2) and (2, 1) with ctx2 16 / 32)
  if (Hyb(b)) return b.mid == 16 ? MakeYT<16>() : MakeYT<32>();             // row-lattice S2D head ((2, 2) with ctx2 16 / 32, 32 / 32)
  return b.sx == 2 ? MakeST<2, 2>() : MakeST<2, 1>();
}
#endif
KernB PickB(const Blob& b) {                 // (ParseBlob admits mid 16 | 32, and 32 only for dw; ctx2: the kC2Forms)
#if FRF_LATTICE
  if (Hyb(b)) return b.mid == 16 ? MakeYH<16>() : MakeYH<32>();             // row-lattice S2D head: its first-layer kernel
  if (S2D(b)) return b.sx == 2 ? MakeSH<2, 2>() : MakeSH<2, 1>();           // S2D block head: its first-layer kernel
  if (SweepHead(b)) return MakeB2S();
  if (Block(b)) {                            // block mode (ctx / ctx2 heads): the compact grid, h2 with 2 nb outputs
    if (HeadLat(b) == 5) {
      if (b.head == 1) return b.mid == 16 ? MakeB<1, 1, 16, 5>() : MakeB<1, 1, 32, 5>();
      // (the second layer dilated by (1, 2): ParseBlob admits the block 2 x 1 with ctx2 16 / 32 or 32 / 32 only)
      if (b.hdy != b.hdx) return b.mid == 16 ? MakeB2<16, 32, 12, 2, 5>() : MakeB2<32, 32, 12, 2, 5>();
      return PickC2<5>(b);
    }
    if (b.head == 1) return b.mid == 16 ? MakeB<1, 1, 16, 6>() : MakeB<1, 1, 32, 6>();
    return PickC2<6>(b);
  }
  if (Lattice(b)) {                          // lattice mode (ParseBlob admits ctx / ctx2 heads only): the kernels on the compact grid
    const int lat = HeadLat(b);              // (two-level: ctx2 heads only, the last layer strided)
    if (lat == 2) return PickC2<2>(b);
    if (lat == 3) return PickC2<3>(b);
    if (lat == 4) return PickC2<4>(b);
    if (b.head == 1) return b.mid == 16 ? MakeB<1, 1, 16, 1>() : MakeB<1, 1, 32, 1>();
    return PickC2<1>(b);
  }
#endif
  if (b.head == 0) return b.mid == 16 ? MakeB<0, 1, 16>() : MakeB<0, 1, 32>();
  if (b.head == 1) return b.mid == 16 ? MakeB<1, 1, 16>() : MakeB<1, 1, 32>();
  if (b.head == 3) return PickC2<0>(b);                                     // ctx2 (frf_head2_kernel)
  return b.dwk == 3 ? MakeB<2, 3, 32>() : (b.dwk == 5 ? MakeB<2, 5, 32>() : MakeB<2, 7, 32>());
}
struct KernC {                               // aggregated-cue kernel (models with aggk > 0)
  const void* fn;
  LaunchFn launch;
};
template <int KA>
KernC MakeC() { return {reinterpret_cast<const void*>(frf_agg_kernel<KA>), LaunchC<KA>}; }
KernC PickC(const Blob& b) {
  if (Quarter(b) && b.K == 13) return MakeC<13>();
  if (Quarter(b) && b.K == 9) return MakeC<9>();
  return MakeC<0>();
}

// --------------------------------------------------------------------------------- round 30: protection-mask detector --
// Round 30 (work/design_r30/learn/thin_det30.py Det with C = 8; weights file .fpd from scripts/export_protect.py; frf_set_protect): a
// small net predicts where the no-decrease rule has to keep protecting (thin structures). With a detector set, the smoothing kernels
// drop a negative average only where the rule's tests hold AND the mask is set (pmask[q] != 0); pmask null = everywhere (as before).
// Inputs per run-grid pixel (d0 = disp where finite and > 0, at least 1e-3, else 0; window max / min over the image part only):
//   d0 / max(mx, 1e-3), mn / max(mx, 1e-3), d0 / max(mxw, 1e-3), log(max(d0, 0.05)) / 3, cand, conf, occ, vl, then the 2 x 2 space-to-
//   depth of the grey fine left image (mean of the 3 colours of lr; channel 2 iy + ix). mx / mn = max / min of d0 over 5 x 9 (rows x
//   columns), mxw = max over 15 x 15; cand = mx - mn > 0.3 max(mx, 1e-3) and d0 >= mx - 0.65 (mx - mn) and vl and d0 > 0 (the rule's
//   edge and protection tests with deg 0.3 / prot 0.65 on d0).
// Net: 3x3 (12 -> 8), ReLU, 3x3 dilation 2 (8 -> 8), ReLU, 3x3 dilation 4, ReLU, 3x3, ReLU, 1x1 (8 -> 1), zero padding at the grid border
// for every 3x3 layer; mask = logit > log(thr / (1 - thr)) (= sigmoid(logit) > thr).
// v2 (round 30): early tile test before the feature stage, batched loads, register row passes (see the kernel); same mask as v1.
// v3 (round 30): the tile test as a separate light kernel + persistent blocks over the listed tiles (frf_det_test_kernel).
// frf_det_kernel: one block per kDTY x kDTX output tile of a run (grid (W / kDTX, H / kDTY, runs)), 256 threads. The 12 inputs on the
// tile + an 8-pixel halo (the net's receptive-field radius) into shared memory (fp16; plane 0 = inputs 0..7, plane 1 = the 4 grey inputs
// and 4 zeros; 0 outside the grid), then each layer's output on the tile + its remaining halo (7, 5, 1, 0) on the tensor cores
// (mma.sync m16n8k16, fp16 operands by ldmatrix from shared memory, fp32 accumulation starting at the bias; B fragments in registers;
// an m tile = 16 consecutive pixels of the layer's region in row order; layer 1: one tap per k16 chunk, the two planes = k 0..7 / 8..15;
// layers 2..4: taps 2c and 2c + 1 per chunk, tap 9 = zero weights), ReLU, fp16 into shared memory (0 outside the grid); the last
// layer's result in fp32 through the 1x1 output layer (quad sums) -> pmask. A tile without a rule candidate skips the net and writes 1
// (= the full rule; the smoothing reads the mask only where the rule's tests hold, i.e. at candidates, so the value is not read there).
constexpr int kDTY = 16, kDTX = 32, kDT = 256;                            // output tile, threads
constexpr int kDH0 = 8, kDH1 = 7, kDH2 = 5, kDH3 = 1;                     // halo of the inputs, after layers 1, 2, 3 (layer 4: 0)
constexpr int kDHD = kDH0 + 7;                                            // halo of d0 (the 15 x 15 window)
template <int HL>
struct DReg {                                                             // a layer's region: the tile + HL pixels on every side
  static constexpr int R = kDTY + 2 * HL, C = kDTX + 2 * HL, N = R * C;
};
constexpr int kDPlane = DReg<kDH0>::N * 16;                               // bytes of one 8-channel fp16 plane of the input region
constexpr int kDDP = 65;                                                  // pitch (floats) of the d0 region: 64 columns x0 - 16 .. x0 + 47
constexpr int kDRP = DReg<kDH0>::C + 1;                                   // pitch of the row-pass buffers (48 columns + 1: no bank conflicts)
constexpr int kAP = 41, kAXP = 33;                                        // early tile test: d0 window 20 x 40, its row pass 20 x 32 (pitches)
constexpr int kDR9 = DReg<kDH0>::R + 4;                                   // rows of the 5 x 9 row pass (input rows +- 2)
constexpr int kDR15 = kDTY + 2 * kDHD;                                    // rows of the 15 x 15 row pass = rows of the d0 region
constexpr int kDStage = (2 * kDR9 + kDR15) * kDRP * 4;                    // row-pass buffers (fp32)
constexpr int kDA1 = DReg<kDH1>::N * 16;                                  // layer 1's output (one plane)
constexpr int kDSmemB = kDStage > kDA1 ? kDStage : kDA1;
constexpr int kDSmem = 2 * kDPlane + kDSmemB;                             // dynamic shared memory per block
static_assert(kDR15 * kDDP * 4 <= kDPlane, "the d0 region lives in the input region's plane 1 until the grey inputs");
static_assert((20 * kAP + 40 * kAXP) * 4 <= kDSmemB, "the early tile test's buffers fit the row-pass space");
static_assert(DReg<kDH2>::N * 16 <= 2 * kDPlane && DReg<kDH3>::N * 16 <= kDSmemB, "layer outputs 2 / 3 reuse the buffers");
static_assert(DReg<4>::N * 16 <= kDSmemB && DReg<2>::N * 16 <= 2 * kDPlane && DReg<1>::N * 16 <= kDSmemB, "dilations 4 / 2 / 1 / 1 fit too");
static_assert(DReg<0>::N % 16 == 0, "the output tile is a whole number of m tiles");

struct DetW {                    // device weights of the detector (frf_set_protect): B fragments per lane, then fp32 values
  uint2 f1[9][32];               // layer 1, chunk = tap: k 0..7 = inputs 0..7, k 8..11 = inputs 8..11, k 12..15 = 0
  uint2 f2[5][32], f3[5][32], f4[5][32];   // layers 2..4, chunk c = taps 2c (k 0..7) and 2c + 1 (k 8..15; tap 9: zero weights)
  float b[4][8];                 // biases of layers 1..4
  float wo[8];                   // output layer (8 -> 1)
  float bo, thr;                 // its bias; the logit threshold log(thr / (1 - thr))
  float thr2;                    // round 34: the second logit threshold of the dense two-mask run (frf_protect_external; else = thr)
};

__device__ __forceinline__ void det_ldsm4(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

// One 3x3 layer: output region (halo HO) from the input region (halo HI) at dilation DL; NCH = 9 (layer 1: tap per chunk, planes 0 / 1)
// or 5 (taps 2c / 2c + 1 of plane 0). Two m tiles per step (warp, warp + 8, then + 16 ...). LAST: + the output layer -> pmask.
template <int HI, int HO, int DL, int NCH, bool LAST, int OM = 0>      // OM 1 (round 34): two masks, bit 0 = logit > thr, bit 1 = > thr2
__device__ __forceinline__ void det_layer(uint32_t sin, unsigned char* out, const uint2 (&bf)[NCH], float b0, float b1, const DetW* wt,
                                          int y0, int x0, int H, int W, uint8_t* pm, size_t base, int warp, int lane) {
  using RI = DReg<HI>;
  using RO = DReg<HO>;
  const int g = lane >> 2, t = lane & 3, mat = lane >> 3, rr = lane & 7;
  constexpr int MT = (RO::N + 15) / 16;                                  // m tiles of 16 pixels of the output region
  float w0 = 0.f, w1 = 0.f, bo = 0.f, thr = 0.f, thr2 = 0.f;
  if (LAST) { w0 = wt->wo[2 * t]; w1 = wt->wo[2 * t + 1]; bo = wt->bo; thr = wt->thr; }
  if (LAST && OM) thr2 = wt->thr2;
  for (int m0 = warp; m0 < MT; m0 += 16) {
    const int nm = m0 + 8 < MT ? 2 : 1;
    uint32_t cad[2];                                                      // this lane's ldmatrix row: its pixel's centre tap
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int j = 16 * (m0 + 8 * i) + rr + 8 * (mat & 1);
      j = j < RO::N ? j : RO::N - 1;                                      // (beyond the region: the last pixel again, not stored)
      const int jy = j / RO::C, jx = j - jy * RO::C;
      cad[i] = sin + static_cast<uint32_t>(((jy + HI - HO) * RI::C + jx + HI - HO) * 16);
    }
    float acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) { acc[i][0] = b0; acc[i][1] = b1; acc[i][2] = b0; acc[i][3] = b1; }
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      int tap, plane;
      if (NCH == 9) { tap = c; plane = mat >> 1; }
      else { tap = 2 * c + (mat >> 1); tap = tap > 8 ? 8 : tap; plane = 0; }
      const int off = plane * kDPlane + ((tap / 3 - 1) * DL * RI::C + (tap % 3 - 1) * DL) * 16;
      uint32_t a[2][4];
      det_ldsm4(a[0], cad[0] + off);
      if (nm == 2) det_ldsm4(a[1], cad[1] + off);
      mma16(acc[0], a[0], bf[c]);
      if (nm == 2) mma16(acc[1], a[1], bf[c]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (i >= nm) break;
      const int mt = m0 + 8 * i;
      if (LAST) {                                                         // the output layer: pixel 16 mt + g (+ 8), channels 2t, 2t + 1
        float s0 = fmaxf(acc[i][0], 0.f) * w0 + fmaxf(acc[i][1], 0.f) * w1;
        float s1 = fmaxf(acc[i][2], 0.f) * w0 + fmaxf(acc[i][3], 0.f) * w1;
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (t < 2) {
          const int jo = 16 * mt + g + 8 * t, oy = jo / kDTX, ox = jo - oy * kDTX, y = y0 + oy, x = x0 + ox;
          if (OM == 0) {
            if (y < H && x < W) pm[base + static_cast<size_t>(y) * W + x] = ((t ? s1 : s0) + bo <= thr) ? 0 : 1;   // NaN: 1
          } else if (y < H && x < W) {
            const float v = (t ? s1 : s0) + bo;
            pm[base + static_cast<size_t>(y) * W + x] = static_cast<uint8_t>((v <= thr ? 0 : 1) | (v <= thr2 ? 0 : 2));   // NaN: 3
          }
        }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int jo = 16 * mt + g + 8 * h;
          if (jo < RO::N) {
            const int oy = jo / RO::C, ox = jo - oy * RO::C, y = y0 - HO + oy, x = x0 - HO + ox;
            const bool in = y >= 0 && y < H && x >= 0 && x < W;
            const float v0 = in ? fmaxf(acc[i][2 * h], 0.f) : 0.f, v1 = in ? fmaxf(acc[i][2 * h + 1], 0.f) : 0.f;
            *reinterpret_cast<uint32_t*>(out + jo * 16 + 4 * t) = pack2(v0, v1);
          }
        }
      }
    }
  }
}

// v3 (round 30): the early tile test as its own light kernel (8.6 KB static shared memory: many blocks per SM) that lists the
// tiles with a candidate (atomic counter, zeroed by frf_run_part) and writes 1 (the full rule) to the mask of the others; frf_det_kernel then runs
// as persistent blocks (2 per SM) over that list only. Per tile the same code as v2: the same mask.
__global__ void __launch_bounds__(kDT) frf_det_test_kernel(const FrfDev p, uint8_t* __restrict__ pm, int* __restrict__ cnt, int* __restrict__ list,
                                                          int vec) {
  __shared__ float sAs[20 * kAP + 40 * kAXP];
  const int H = p.H, W = p.W, run = blockIdx.z, x0 = blockIdx.x * kDTX, y0 = blockIdx.y * kDTY, tid = threadIdx.x;
  const size_t base = static_cast<size_t>(run) * H * W;
  const float qnan = __int_as_float(0x7fc00000);
  // ---- A: early tile test. d0 rows y0 - 2 .. y0 + 17, columns x0 - 4 .. x0 + 35 (NaN outside the grid); candidates of the tile's pixels
  {
    float* sA = sAs;                                                      // [20][kAP]
    float* sAx = sA + 20 * kAP;                                           // [20][kAXP] row max over 9 columns
    float* sAn = sAx + 20 * kAXP;                                         // row min
    const int ar = tid >> 5, ac = tid & 31;                               // this thread's tile pixels (ar, ac) and (ar + 8, ac)
    uint8_t vq0 = 0, vq1 = 0;
    if (y0 + ar < H && x0 + ac < W) vq0 = p.vl[base + static_cast<size_t>(y0 + ar) * W + x0 + ac];
    if (y0 + ar + 8 < H && x0 + ac < W) vq1 = p.vl[base + static_cast<size_t>(y0 + ar + 8) * W + x0 + ac];
    if (tid < 200) {
      const int ty = tid / 10, j = tid - ty * 10, y = y0 - 2 + ty, x = x0 - 4 + 4 * j;
      float e[4] = {qnan, qnan, qnan, qnan};
      if (y >= 0 && y < H) {
        const float* src = p.disp + base + static_cast<size_t>(y) * W;
        if (vec) {
          if (x >= 0 && x + 3 < W) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(src + x));
            e[0] = (isfinite(a.x) && a.x > 0.f) ? fmaxf(a.x, 1e-3f) : 0.f;
            e[1] = (isfinite(a.y) && a.y > 0.f) ? fmaxf(a.y, 1e-3f) : 0.f;
            e[2] = (isfinite(a.z) && a.z > 0.f) ? fmaxf(a.z, 1e-3f) : 0.f;
            e[3] = (isfinite(a.w) && a.w > 0.f) ? fmaxf(a.w, 1e-3f) : 0.f;
          }
        } else {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (x + k >= 0 && x + k < W) {
              const float d = src[x + k];
              e[k] = (isfinite(d) && d > 0.f) ? fmaxf(d, 1e-3f) : 0.f;
            }
          }
        }
      }
      float* o = sA + ty * kAP + 4 * j;
      o[0] = e[0]; o[1] = e[1]; o[2] = e[2]; o[3] = e[3];
    }
    __syncthreads();
    if (tid < 80) {                                                       // row r, tile columns 8 s .. 8 s + 7 (window columns c .. c + 8)
      const int r = tid % 20, s = tid / 20;
      float v[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) v[k] = sA[r * kAP + 8 * s + k];
#pragma unroll
      for (int o = 0; o < 8; ++o) {
        float mx = -INFINITY, mn = INFINITY;
#pragma unroll
        for (int k = 0; k < 9; ++k) { mx = fmaxf(mx, v[o + k]); mn = fminf(mn, v[o + k]); }
        sAx[r * kAXP + 8 * s + o] = mx;
        sAn[r * kAXP + 8 * s + o] = mn;
      }
    }
    __syncthreads();
    int any = 0;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = ar + 8 * hh;
      if (y0 + r < H && x0 + ac < W) {
        float mx = -INFINITY, mn = INFINITY;
#pragma unroll
        for (int k = 0; k < 5; ++k) { mx = fmaxf(mx, sAx[(r + k) * kAXP + ac]); mn = fminf(mn, sAn[(r + k) * kAXP + ac]); }
        const float d0 = sA[(r + 2) * kAP + ac + 4];
        const float mxc = fmaxf(mx, 1e-3f);
        const uint8_t vq = hh ? vq1 : vq0;
        if ((mx - mn > __fmul_rn(0.3f, mxc)) && (d0 >= mx - __fmul_rn(0.65f, mx - mn)) && vq != 0 && d0 > 0.f) any = 1;
      }
    }
    if (!__syncthreads_or(any)) {                                         // no candidate in the tile: the mask is not read here (the
      for (int i = tid; i < kDTY * kDTX; i += kDT) {                      // stage's rule = this test, frf_set_protect); 1 = the full rule
        const int r = i / kDTX, c = i - r * kDTX, y = y0 + r, x = x0 + c;
        if (y < H && x < W) pm[base + static_cast<size_t>(y) * W + x] = 1;
      }
      return;
    }
    if (tid == 0) list[atomicAdd(cnt, 1)] = (run * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  }
}

// Round 34 (refinement 4): frf_det_test_kernel's tile test, but a tile is also listed where force[tile] != 0 (the side choice marks the
// tiles its veto window reads; tile index (run * gy + by) * gx + bx, tiles of kDTY x kDTX). Same code otherwise; skipped tiles get 1.
__global__ void __launch_bounds__(kDT) frf_det_test_or_kernel(const FrfDev p, uint8_t* __restrict__ pm, int* __restrict__ cnt, int* __restrict__ list,
                                                             int vec, const uint8_t* __restrict__ force) {
  __shared__ float sAs[20 * kAP + 40 * kAXP];
  const int H = p.H, W = p.W, run = blockIdx.z, x0 = blockIdx.x * kDTX, y0 = blockIdx.y * kDTY, tid = threadIdx.x;
  const size_t base = static_cast<size_t>(run) * H * W;
  const float qnan = __int_as_float(0x7fc00000);
  // ---- A: early tile test. d0 rows y0 - 2 .. y0 + 17, columns x0 - 4 .. x0 + 35 (NaN outside the grid); candidates of the tile's pixels
  {
    float* sA = sAs;                                                      // [20][kAP]
    float* sAx = sA + 20 * kAP;                                           // [20][kAXP] row max over 9 columns
    float* sAn = sAx + 20 * kAXP;                                         // row min
    const int ar = tid >> 5, ac = tid & 31;                               // this thread's tile pixels (ar, ac) and (ar + 8, ac)
    uint8_t vq0 = 0, vq1 = 0;
    if (y0 + ar < H && x0 + ac < W) vq0 = p.vl[base + static_cast<size_t>(y0 + ar) * W + x0 + ac];
    if (y0 + ar + 8 < H && x0 + ac < W) vq1 = p.vl[base + static_cast<size_t>(y0 + ar + 8) * W + x0 + ac];
    if (tid < 200) {
      const int ty = tid / 10, j = tid - ty * 10, y = y0 - 2 + ty, x = x0 - 4 + 4 * j;
      float e[4] = {qnan, qnan, qnan, qnan};
      if (y >= 0 && y < H) {
        const float* src = p.disp + base + static_cast<size_t>(y) * W;
        if (vec) {
          if (x >= 0 && x + 3 < W) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(src + x));
            e[0] = (isfinite(a.x) && a.x > 0.f) ? fmaxf(a.x, 1e-3f) : 0.f;
            e[1] = (isfinite(a.y) && a.y > 0.f) ? fmaxf(a.y, 1e-3f) : 0.f;
            e[2] = (isfinite(a.z) && a.z > 0.f) ? fmaxf(a.z, 1e-3f) : 0.f;
            e[3] = (isfinite(a.w) && a.w > 0.f) ? fmaxf(a.w, 1e-3f) : 0.f;
          }
        } else {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (x + k >= 0 && x + k < W) {
              const float d = src[x + k];
              e[k] = (isfinite(d) && d > 0.f) ? fmaxf(d, 1e-3f) : 0.f;
            }
          }
        }
      }
      float* o = sA + ty * kAP + 4 * j;
      o[0] = e[0]; o[1] = e[1]; o[2] = e[2]; o[3] = e[3];
    }
    __syncthreads();
    if (tid < 80) {                                                       // row r, tile columns 8 s .. 8 s + 7 (window columns c .. c + 8)
      const int r = tid % 20, s = tid / 20;
      float v[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) v[k] = sA[r * kAP + 8 * s + k];
#pragma unroll
      for (int o = 0; o < 8; ++o) {
        float mx = -INFINITY, mn = INFINITY;
#pragma unroll
        for (int k = 0; k < 9; ++k) { mx = fmaxf(mx, v[o + k]); mn = fminf(mn, v[o + k]); }
        sAx[r * kAXP + 8 * s + o] = mx;
        sAn[r * kAXP + 8 * s + o] = mn;
      }
    }
    __syncthreads();
    int any = 0;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = ar + 8 * hh;
      if (y0 + r < H && x0 + ac < W) {
        float mx = -INFINITY, mn = INFINITY;
#pragma unroll
        for (int k = 0; k < 5; ++k) { mx = fmaxf(mx, sAx[(r + k) * kAXP + ac]); mn = fminf(mn, sAn[(r + k) * kAXP + ac]); }
        const float d0 = sA[(r + 2) * kAP + ac + 4];
        const float mxc = fmaxf(mx, 1e-3f);
        const uint8_t vq = hh ? vq1 : vq0;
        if ((mx - mn > __fmul_rn(0.3f, mxc)) && (d0 >= mx - __fmul_rn(0.65f, mx - mn)) && vq != 0 && d0 > 0.f) any = 1;
      }
    }
    if (force[(run * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x]) any = 1;   // round 34: a tile the side choice's veto reads
    if (!__syncthreads_or(any)) {                                         // no candidate in the tile: the mask is not read here (the
      for (int i = tid; i < kDTY * kDTX; i += kDT) {                      // stage's rule = this test, frf_set_protect); 1 = the full rule
        const int r = i / kDTX, c = i - r * kDTX, y = y0 + r, x = x0 + c;
        if (y < H && x < W) pm[base + static_cast<size_t>(y) * W + x] = 1;
      }
      return;
    }
    if (tid == 0) list[atomicAdd(cnt, 1)] = (run * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  }
}

template <int ARCH, int OM = 0>                                           // ARCH 0: dilations 1 / 2 / 4 / 1 (halos 7 / 5 / 1), 1: 4 / 2 / 1 / 1 (4 / 2 / 1)
__global__ void __launch_bounds__(kDT, 2) frf_det_kernel(const FrfDev p, const DetW* __restrict__ wt, uint8_t* __restrict__ pm,
                                                       const int* __restrict__ cnt, const int* __restrict__ list, int gx, int gy, int vec) {
  // v2's feature stage + net for the tiles listed by frf_det_test_kernel (persistent blocks: tile = list[blockIdx.x + k gridDim.x]).
  extern __shared__ __align__(16) unsigned char smem[];
  using F0 = DReg<kDH0>;
  const int H = p.H, W = p.W;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = lane & 3;
  unsigned char* sIn = smem;                                              // [2 planes][F0::N][8] fp16
  unsigned char* sB = smem + 2 * kDPlane;                                 // row passes, then layer 1's / layer 3's output
  float* sD0 = reinterpret_cast<float*>(sIn + kDPlane);                   // [kDR15][kDDP] d0, columns x0 - 16 .. x0 + 47 (plane 1's space)
  float* sR9x = reinterpret_cast<float*>(sB);                             // [kDR9][kDRP] row max over 9 columns
  float* sR9n = sR9x + kDR9 * kDRP;                                       // row min over 9 columns
  float* sR15 = sR9n + kDR9 * kDRP;                                       // [kDR15][kDRP] row max over 15 columns
  const float qnan = __int_as_float(0x7fc00000);
  const int n = *cnt;
  for (int it = blockIdx.x; it < n; it += gridDim.x) {
  const int tile = list[it], run = tile / (gx * gy), by = (tile / gx) % gy, bx = tile % gx, x0 = bx * kDTX, y0 = by * kDTY;
  const size_t base = static_cast<size_t>(run) * H * W;
  __syncthreads();                                                        // the previous tile's last layer still reads sB
  // ---- B1: d0 on the tile + 15 rows / + 16 and + 15 columns (rows y0 - 15 .. y0 + 30, columns x0 - 16 .. x0 + 47; NaN outside the grid)
  {
    float4 v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int q = tid + kDT * k, ty = q >> 4, j = q & 15, y = y0 - kDHD + ty, x = x0 - 16 + 4 * j;
      v[k] = make_float4(qnan, qnan, qnan, qnan);
      if (q < kDR15 * 16 && y >= 0 && y < H) {
        const float* src = p.disp + base + static_cast<size_t>(y) * W;
        if (vec) {
          if (x >= 0 && x + 3 < W) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(src + x));
            v[k].x = (isfinite(a.x) && a.x > 0.f) ? fmaxf(a.x, 1e-3f) : 0.f;
            v[k].y = (isfinite(a.y) && a.y > 0.f) ? fmaxf(a.y, 1e-3f) : 0.f;
            v[k].z = (isfinite(a.z) && a.z > 0.f) ? fmaxf(a.z, 1e-3f) : 0.f;
            v[k].w = (isfinite(a.w) && a.w > 0.f) ? fmaxf(a.w, 1e-3f) : 0.f;
          }
        } else {
          float e[4] = {qnan, qnan, qnan, qnan};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (x + i >= 0 && x + i < W) {
              const float d = src[x + i];
              e[i] = (isfinite(d) && d > 0.f) ? fmaxf(d, 1e-3f) : 0.f;
            }
          }
          v[k] = make_float4(e[0], e[1], e[2], e[3]);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int q = tid + kDT * k;
      if (q < kDR15 * 16) {
        float* o = sD0 + (q >> 4) * kDDP + 4 * (q & 15);
        o[0] = v[k].x; o[1] = v[k].y; o[2] = v[k].z; o[3] = v[k].w;
      }
    }
  }
  __syncthreads();
  // ---- B2: row passes over the input region's columns c = 0 .. 47 (x = x0 - 8 + c = d0 column c + 8); 12 columns per thread
  if (tid < kDR15 * 4) {
    const int r = tid % kDR15, s = tid / kDR15;                           // consecutive threads: consecutive rows (pitch 65: no conflicts)
    float v[26];
#pragma unroll
    for (int k = 0; k < 26; ++k) v[k] = sD0[r * kDDP + 12 * s + 1 + k];   // d0 columns 12 s + 1 .. 12 s + 26
#pragma unroll
    for (int o = 0; o < 12; ++o) {                                        // input column 12 s + o: d0 columns + 1 .. + 15 = v[o .. o + 14]
      float m15 = -INFINITY;
#pragma unroll
      for (int k = 0; k < 15; ++k) m15 = fmaxf(m15, v[o + k]);
      sR15[r * kDRP + 12 * s + o] = m15;
    }
    const int r9 = r - (kDHD - kDH0 - 2);                                 // d0 rows 5 .. 40 = the input rows +- 2
    if (r9 >= 0 && r9 < kDR9) {
#pragma unroll
      for (int o = 0; o < 12; ++o) {                                      // input column +- 4 = v[o + 3 .. o + 11]
        float mx = -INFINITY, mn = INFINITY;
#pragma unroll
        for (int k = 3; k < 12; ++k) { mx = fmaxf(mx, v[o + k]); mn = fminf(mn, v[o + k]); }
        sR9x[r9 * kDRP + 12 * s + o] = mx;
        sR9n[r9 * kDRP + 12 * s + o] = mn;
      }
    }
  }
  __syncthreads();
  // ---- B3: inputs 0..7 (plane 0); one thread = input column c, rows 8 g .. 8 g + 7 (the global loads first)
  if (tid < F0::C * 4) {
    const int c = tid % F0::C, g = tid / F0::C, r0 = 8 * g, x = x0 - kDH0 + c;
    uint8_t vq[8];
    float cf[8], oc[8];
#pragma unroll
    for (int o = 0; o < 8; ++o) {
      const int y = y0 - kDH0 + r0 + o;
      vq[o] = 0; cf[o] = 0.f; oc[o] = 0.f;
      if (y >= 0 && y < H && x >= 0 && x < W) {
        const size_t q = base + static_cast<size_t>(y) * W + x;
        vq[o] = p.vl[q]; cf[o] = p.conf[q]; oc[o] = p.occ[q];
      }
    }
    float r9x[12], r9n[12], r15[22];
#pragma unroll
    for (int k = 0; k < 12; ++k) { r9x[k] = sR9x[(r0 + k) * kDRP + c]; r9n[k] = sR9n[(r0 + k) * kDRP + c]; }
#pragma unroll
    for (int k = 0; k < 22; ++k) r15[k] = sR15[(r0 + k) * kDRP + c];
#pragma unroll
    for (int o = 0; o < 8; ++o) {
      const int r = r0 + o, y = y0 - kDH0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (y >= 0 && y < H && x >= 0 && x < W) {
        float mx = -INFINITY, mn = INFINITY, mw = -INFINITY;
#pragma unroll
        for (int k = 0; k < 5; ++k) { mx = fmaxf(mx, r9x[o + k]); mn = fminf(mn, r9n[o + k]); }
#pragma unroll
        for (int k = 0; k < 15; ++k) mw = fmaxf(mw, r15[o + k]);
        const float d0 = sD0[(r + kDHD - kDH0) * kDDP + c + 8];
        const float mxc = fmaxf(mx, 1e-3f);
        const bool cand = (mx - mn > __fmul_rn(0.3f, mxc)) && (d0 >= mx - __fmul_rn(0.65f, mx - mn)) && vq[o] != 0 && d0 > 0.f;
        v.x = pack2(d0 / mxc, mn / mxc);
        v.y = pack2(d0 / fmaxf(mw, 1e-3f), logf(fmaxf(d0, 0.05f)) / 3.f);
        v.z = pack2(cand ? 1.f : 0.f, cf[o]);
        v.w = pack2(oc[o], vq[o] != 0 ? 1.f : 0.f);
      }
      *reinterpret_cast<uint4*>(sIn + static_cast<size_t>(r * F0::C + c) * 16) = v;
    }
  }
  __syncthreads();                                                        // d0 (plane 1's space) is dead from here
  // ---- B4: inputs 8..11 (plane 1): the grey fine left image, 2 x 2 space-to-depth; one thread = one lr cell = run pixels 2 x 2
  uint2 f1[9], f2[5], f3[5], f4[5];                                       // the weights' B fragments of this lane (needed from layer 1 on)
#pragma unroll
  for (int c = 0; c < 9; ++c) f1[c] = wt->f1[c][lane];
#pragma unroll
  for (int c = 0; c < 5; ++c) { f2[c] = wt->f2[c][lane]; f3[c] = wt->f3[c][lane]; f4[c] = wt->f4[c][lane]; }
  for (int it = tid; it < (F0::R / 2) * (F0::C / 2); it += kDT) {
    const int cy = it / (F0::C / 2), cx = it - cy * (F0::C / 2);
    const int yb = y0 - kDH0 + 2 * cy, xb = x0 - kDH0 + 2 * cx;            // the cell's first run pixel (even: H, W even, checked)
    uint4 v[4] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    if (yb >= 0 && yb < H && xb >= 0 && xb < W) {
      const __half* cell = p.lr + ((static_cast<size_t>(run) * (H >> 1) + (yb >> 1)) * (W >> 1) + (xb >> 1)) * 48;
      unsigned int wd[24];                                                // the cell's 48 halves as 24 words: word ch 8 + fy 2 + fx / 2
      if (vec) {
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          const uint4 q = __ldg(reinterpret_cast<const uint4*>(cell) + k);
          wd[4 * k] = q.x; wd[4 * k + 1] = q.y; wd[4 * k + 2] = q.z; wd[4 * k + 3] = q.w;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 24; ++k) wd[k] = __ldg(reinterpret_cast<const unsigned int*>(cell) + k);
      }
#pragma unroll
      for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
            const float2 u = unpack2(wd[ch * 8 + 4 * a + b]);             // fine row 2 a of the cell, columns 2 b, 2 b + 1
            const float2 l = unpack2(wd[ch * 8 + 4 * a + 2 + b]);         // fine row 2 a + 1
            s0 += u.x; s1 += u.y; s2 += l.x; s3 += l.y;
          }
          v[2 * a + b].x = pack2(s0 * (1.f / 3.f), s1 * (1.f / 3.f));
          v[2 * a + b].y = pack2(s2 * (1.f / 3.f), s3 * (1.f / 3.f));
        }
      }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < 2; ++b)
        *reinterpret_cast<uint4*>(sIn + kDPlane + static_cast<size_t>((2 * cy + a) * F0::C + 2 * cx + b) * 16) = v[2 * a + b];
  }
  __syncthreads();
  const uint32_t aIn = static_cast<uint32_t>(__cvta_generic_to_shared(sIn)), aB = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
  if (ARCH == 0) {
    det_layer<kDH0, kDH1, 1, 9, false>(aIn, sB, f1, wt->b[0][2 * t], wt->b[0][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
    __syncthreads();
    det_layer<kDH1, kDH2, 2, 5, false>(aB, sIn, f2, wt->b[1][2 * t], wt->b[1][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
    __syncthreads();
    det_layer<kDH2, kDH3, 4, 5, false>(aIn, sB, f3, wt->b[2][2 * t], wt->b[2][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
    __syncthreads();
    det_layer<kDH3, 0, 1, 5, true, OM>(aB, nullptr, f4, wt->b[3][2 * t], wt->b[3][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
  } else {                                                                // dilations 4 / 2 / 1 / 1: halos 4 / 2 / 1 after layers 1 / 2 / 3
    det_layer<kDH0, 4, 4, 9, false>(aIn, sB, f1, wt->b[0][2 * t], wt->b[0][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
    __syncthreads();
    det_layer<4, 2, 2, 5, false>(aB, sIn, f2, wt->b[1][2 * t], wt->b[1][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
    __syncthreads();
    det_layer<2, 1, 1, 5, false>(aIn, sB, f3, wt->b[2][2 * t], wt->b[2][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
    __syncthreads();
    det_layer<1, 0, 1, 5, true, OM>(aB, nullptr, f4, wt->b[3][2 * t], wt->b[3][2 * t + 1], wt, y0, x0, H, W, pm, base, warp, lane);
  }
  }
}

// The .fpd weights file (scripts/export_protect.py): 16 x 32-bit header words, then float32 weights in PyTorch order
//   word 0 = 0x31445046 ("FPD1"), 1 = version 1, 2 = C (8), 3 = inputs (12), 4..7 = the dilations (1, 2, 4, 1 or 4, 2, 1, 1), 8 = thr (float, the
//   default threshold), 9 = deg (float 0.3), 10 = prot (float 0.65), 11 / 12 = the rule window rows / columns (5, 9), 13 = the wide
//   window (15), 14 / 15 = 0; weights: body.0 [8][12][3][3] + [8], body.2 / body.4 / body.6 [8][8][3][3] + [8], body.8 [1][8] + [1].
constexpr int kDetNW = 8 * 12 * 9 + 8 + 3 * (8 * 8 * 9 + 8) + 8 + 1;
constexpr float kDetDeg = 0.3f, kDetProt = 0.65f;                          // the detector's candidate test (frf_det_test_kernel, header
constexpr int kDetKY = 5, kDetKX = 9;                                      // words 9 - 12): the stage's rule must be the same
int ParseDet(const void* blob, size_t bytes, const float** w, float* thr, int* arch = nullptr) {
  if (!blob || bytes < 64) return Fail("protection detector: file too short");
  int32_t h[16];
  memcpy(h, blob, 64);
  float hf[16];
  memcpy(hf, blob, 64);
  if (h[0] != 0x31445046) return Fail("protection detector: not an .fpd file (export it with scripts/export_protect.py)");
  if (h[1] != 1) return Fail("protection detector: version " + std::to_string(h[1]) + " (this build reads version 1)");
  const bool d1241 = h[4] == 1 && h[5] == 2 && h[6] == 4 && h[7] == 1, d4211 = h[4] == 4 && h[5] == 2 && h[6] == 1 && h[7] == 1;
  if (h[2] != 8 || h[3] != 12 || !(d1241 || d4211))
    return Fail("protection detector: this build runs C 8, 12 inputs, dilations 1 / 2 / 4 / 1 or 4 / 2 / 1 / 1 only");
  if (arch) *arch = d4211 ? 1 : 0;
  if (hf[9] != kDetDeg || hf[10] != kDetProt || h[11] != kDetKY || h[12] != kDetKX || h[13] != 15 || h[14] != 0 || h[15] != 0)
    return Fail("protection detector: candidate test deg 0.3 / prot 0.65 / window 5 x 9 / wide window 15 only");
  if (!(hf[8] > 0.f && hf[8] < 1.f)) return Fail("protection detector: threshold must be in (0, 1)");
  if (bytes != 64 + static_cast<size_t>(kDetNW) * 4) return Fail("protection detector: file size does not match C 8");
  const unsigned char* wb = static_cast<const unsigned char*>(blob) + 64;
  for (int i = 0; i < kDetNW; ++i) {                                      // a damaged file must not switch the protection off unnoticed
    float v;
    memcpy(&v, wb + 4 * static_cast<size_t>(i), 4);
    if (!isfinite(v)) return Fail("protection detector: weight " + std::to_string(i) + " is not finite (damaged file?)");
  }
  *w = reinterpret_cast<const float*>(wb);
  *thr = hf[8];
  return 0;
}

std::vector<unsigned char> BuildDet(const float* w, float thr) {
  std::vector<unsigned char> out(sizeof(DetW), 0);
  const float* l1w = w;                     // [8][12][3][3]
  const float* l1b = l1w + 8 * 12 * 9;
  const float* lw[3];
  const float* lb[3];
  const float* q = l1b + 8;
  for (int l = 0; l < 3; ++l) { lw[l] = q; lb[l] = q + 8 * 8 * 9; q = lb[l] + 8; }
  const float* wo = q;
  const float* bo = q + 8;
  for (int c = 0; c < 9; ++c)               // layer 1: chunk = tap c
    PutFrag(out, offsetof(DetW, f1) + static_cast<size_t>(c) * 256, 0, 16, 0,
            [&](int k, int n) { return k < 12 ? l1w[(n * 12 + k) * 9 + c] : 0.f; });
  const size_t offs[3] = {offsetof(DetW, f2), offsetof(DetW, f3), offsetof(DetW, f4)};
  for (int l = 0; l < 3; ++l)
    for (int c = 0; c < 5; ++c)
      PutFrag(out, offs[l] + static_cast<size_t>(c) * 256, 0, 16, 0, [&](int k, int n) {
        const int tap = 2 * c + (k >> 3), ic = k & 7;
        return tap < 9 ? lw[l][(n * 8 + ic) * 9 + tap] : 0.f;
      });
  DetW* d = reinterpret_cast<DetW*>(out.data());
  for (int n = 0; n < 8; ++n) {
    d->b[0][n] = l1b[n];
    for (int l = 0; l < 3; ++l) d->b[l + 1][n] = lb[l][n];
    d->wo[n] = wo[n];
  }
  d->bo = bo[0];
  d->thr = logf(thr / (1.f - thr));
  d->thr2 = d->thr;
  return out;
}

struct Handle {
  Blob blob;
  FrfDev p;
  KernA ka;
  KernB kb;
  KernC kc{nullptr, nullptr};
  size_t smem_a = 0, smem_b = 0, z_bytes = 0, f_bytes = 0;
  size_t d_bytes = 0;                                                       // disp / dout: runs x H x W float32 (the smoothing copy)
  int grid_a = 0, grid_b = 0, grid_c = 0;
  bool lat = false;                                                         // lattice mode (z / flag / corr on the compact grid)
  bool netlat = false, two = false;                                         // a net lattice (LAT 1 feature kernel); a two-level lattice
  bool blk = false;                                                         // block mode (z compact; flag / corr dense; dense smoothing)
  bool s2d = false;                                                         // S2D block head / row-lattice S2D head (then blk as well):
  const void* kt_fn = nullptr;                                              // kb = its first-layer kernel, then the tail kernel (fn,
                                                                            // launch, shared memory, blocks)
  LaunchFn kt_launch = nullptr;
  size_t smem_t = 0;
  int grid_t = 0;
  DetW* det_w = nullptr;                                                    // round 30: the protection detector (frf_set_protect;
  uint8_t* det_mask = nullptr;                                              // in the caller's workspace) and its mask; det_run = this
  bool det_run = false;                                                     // handle computes it (frf_share_protect: reads another's)
  int det_nb = 0;                                                           // v3: persistent blocks of frf_det_kernel (2 per SM)
  int det_arch = 0;                                                         // dilation order of the detector (0: 1 2 4 1, 1: 4 2 1 1)
  int* det_cnt = nullptr;                                                   // v3: number of listed tiles (zeroed per run) and the list
  int* det_list = nullptr;
  bool det_ext = false;                                                     // round 34: dense two-mask run by frf_detect (frf_protect_external)
  int det_nb1 = 0;                                                          // its persistent blocks
  cudaStream_t det_st = nullptr;                                            // v5: the detector's own stream (frf_run: forked from the caller's
  cudaEvent_t det_fork = nullptr, det_join = nullptr;                       // stream before the head, joined before the smoothing)
  int s2d_part = 0;                                                         // timing builds (-DFRF_DEBUG_ENV -DFRF_S2D_TIMING) only: 1 / 2 = only the
                                                                            // first / second head kernel; always 0 otherwise
  bool nocopy = false;                                                      // round 37: the smoothed result stays in dout (frf_output)
  std::string desc;
  Handle() = default;
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() {
    if (det_fork) cudaEventDestroy(det_fork);
    if (det_join) cudaEventDestroy(det_join);
    if (det_st) cudaStreamDestroy(det_st);
  }
};

struct WsLayout {
  size_t wa, wb, hm, z, flag, corr, flagc, dout, total;
};
WsLayout Layout(const Blob& b, int H, int W, int runs) {
  WsLayout L{};
  size_t abytes;
  if (b.grey) abytes = b.C == 24 ? LayA<4, 24>::BYTES : LayA<4, 16>::BYTES;
  else abytes = b.C == 24 ? LayA<12, 24>::BYTES : LayA<12, 16>::BYTES;
  const size_t bbytes = PickB(b).wbytes;                                    // head weights: per head type, dw kernel and mid
  const size_t npx = static_cast<size_t>(runs) * H * W;
  const size_t npc = static_cast<size_t>(runs) * (H / b.ly) * (W / b.lx);   // z / flag / corr: the compact grid (= npx without a lattice)
  const size_t ncc = static_cast<size_t>(runs) * (H / b.cy) * (W / b.cx);   // two-level lattice: corr / flagc on the correction grid
                                                                            // (block mode: cy = cx = 1, the dense corr)
  L.wa = 0;
  L.wb = al16(L.wa + abytes);
  L.hm = al16(L.wb + bbytes);                                               // S2D block head: the first head layer's output, 2 planes
  L.z = S2D(b) ? al16(L.hm + 2 * static_cast<size_t>(runs) * (H / b.sy) * (W / b.sx) * 16) : L.hm;   // [runs, H / sy, W / sx][8] fp16
  if (Hyb(b))                                                               // row-lattice S2D head: mid / 8 planes [runs, H / ly, W / hsx][8]
    L.z = al16(L.hm + static_cast<size_t>(b.mid / 8) * runs * (H / b.ly) * (W / b.hsx) * 16);
  L.flag = al16(L.z + npc * kZp * 2);
  L.corr = al16(L.flag + (Block(b) ? npx : npc));                           // (block mode: the flags of every pixel)
  L.flagc = al16(L.corr + ncc * 4);                                          // (ncc = npc unless two-level; flagc only then)
  L.dout = TwoLevel(b) ? al16(L.flagc + ncc) : L.flagc;
  L.total = al16(L.dout + npx * 4);
  return L;
}

int CheckGrid(int H, int W, int runs) {
  if (H != kH) return Fail("H must be 224 (the feature kernel is compiled for the F7 grid)");
  if (W != kW) return Fail("W must be " + std::to_string(kW) + " (the feature kernel is compiled for that grid width)");
  if (runs <= 0) return Fail("runs must be positive");
  return 0;
}
static_assert(kH % 4 == 0 && kW % 4 == 0 && kSY % 4 == 0 && kSX % 4 == 0, "lattice steps 1, 2, 4 divide the grid and the smoothing tile");
#endif  // FRF_UNIT_MAIN

}  // namespace

#if FRF_UNIT_MAIN
extern "C" {

const char* frf_last_error(void) { return g_err.c_str(); }

size_t frf_workspace_bytes(const void* blob, size_t blob_bytes, int H, int W, int runs) {
  Blob b{};
  if (ParseBlob(blob, blob_bytes, &b) != 0 || CheckGrid(H, W, runs) != 0) return 0;
  return Layout(b, H, W, runs).total;
}

void* frf_create(const void* blob, size_t blob_bytes, void* ws, size_t ws_bytes, int H, int W, int runs) {
  Blob b{};
  if (ParseBlob(blob, blob_bytes, &b) != 0 || CheckGrid(H, W, runs) != 0) return nullptr;
  const WsLayout L = Layout(b, H, W, runs);
  if (!ws || ws_bytes < L.total) {
    Fail("workspace too small (" + std::to_string(ws_bytes) + " < " + std::to_string(L.total) + " bytes)");
    return nullptr;
  }
  Handle* h = new Handle();
  h->blob = b;
  h->ka = PickA(b);
  h->kb = PickB(b);
  const bool hyb = Hyb(b);                                                  // row-lattice S2D head: the two S2D head kernels as well
  const bool s2d = S2D(b) || hyb;                                           // S2D block head: kb = the first-layer kernel, + the tail kernel
  int tx1 = kTX;                                                            // (tile columns of the first-layer kernel)
#if FRF_LATTICE
  if (s2d) {
    const KernT kt = PickT(b);
    h->kt_fn = kt.fn; h->kt_launch = kt.launch; h->smem_t = kt.smem;
    tx1 = kt.tx1;
  }
#endif
  h->s2d = s2d;
  if (!h->ka.fn || !h->kb.fn || (s2d && !h->kt_fn)) {                       // (two-unit build: a form the lattice unit does not hold)
    Fail("frf_create: no kernel for this weights file in this build");
    delete h;
    return nullptr;
  }
  unsigned char* w = static_cast<unsigned char*>(ws);
  const std::vector<unsigned char> wa = h->ka.build(b), wb = h->kb.build(b);
  cudaError_t e = cudaMemcpy(w + L.wa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaMemcpy(w + L.wb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaMemset(w + L.hm, 0, L.total - L.hm);        // (hm = z unless the file has an S2D block head)
  const bool lat = Lattice(b);                                              // lattice mode: z / flag / corr on the compact grid Hc x Wc
  const int Hc = H / b.ly, Wc = W / b.lx;                                   // (two-level: the NET grid; corr on the correction grid)
  const bool netlat = NetLattice(b), two = TwoLevel(b), blk = Block(b);
  h->lat = lat;
  h->netlat = netlat;
  h->two = two;
  h->blk = blk;
  // (+ the hand-over records sCC [Wc][kCCS]; sized for the widest compact row, lx 1, whatever the lattice: the limit below belongs to
  // the kernel FUNCTION, which every lattice of this encoder shares, so two stages in one process must ask for the same size)
  h->smem_a = h->ka.smem(W) + (netlat ? al16(static_cast<size_t>(W) * kCCS * 4) : 0);
  h->smem_b = h->kb.smem();
  if (e == cudaSuccess) e = cudaFuncSetAttribute(h->ka.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(h->smem_a));
  if (e == cudaSuccess) e = cudaFuncSetAttribute(h->kb.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(h->smem_b));
  int dev = 0, sms = 0, occ_a = 0, occ_b = 0;
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_a, h->ka.fn, kTA, h->smem_a);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_b, h->kb.fn, kTB, h->smem_b);
#ifdef FRF_DEBUG_ENV
  const bool occ_free = getenv("FRF_S2D_OCC") != nullptr;                   // debug builds only: FRF_S2D_OCC lifts the two caps below
#else
  const bool occ_free = false;                                              // (the package build: the caps always hold)
#endif
  if (hyb && e == cudaSuccess && !occ_free) {
    // The row-lattice form's first-layer kernel is small (16 wide: 45 KB of shared memory): where an SM has little shared memory (the
    // desktop GPUs: 100 KB) it would get MORE blocks per SM than every other head kernel does there (the default head's 72944 B: one;
    // on sm_87, 164 KB: two for all of them). It takes at most as many blocks per SM as blocks of the default head's size fit into an
    // SM's shared memory, so the head kernels of all forms run with the same number of blocks per SM and their desktop timings stay
    // comparable; the debug variable FRF_S2D_OCC (-DFRF_DEBUG_ENV builds) lifts this, like the tail kernel's limit below.
    int smsm = 0;
    if (cudaDeviceGetAttribute(&smsm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess && smsm > 0) {
      const int occ_r = static_cast<int>(static_cast<size_t>(smsm) / SmemB2<16, 32, 1, 2>());
      if (occ_r >= 1 && occ_b > occ_r) occ_b = occ_r;
    }
  }
  int occ_t = 1;
  if (s2d) {                                                                // the S2D tail kernel; never more blocks per SM than the
    if (e == cudaSuccess) e = cudaFuncSetAttribute(h->kt_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(h->smem_t));
    if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_t, h->kt_fn, kTB, h->smem_t);   // first-layer kernel
    if (occ_t > occ_b && occ_b >= 1 && !occ_free) occ_t = occ_b;
  }
  int occ_c = 0;
  if (b.aggk > 0) {                                                         // aggregated-cue kernel (only for such models)
    h->kc = PickC(b);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(h->kc.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kAggSmem);
    if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, h->kc.fn, kAT, kAggSmem);
  }
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e != cudaSuccess || occ_a < 1 || occ_b < 1 || occ_t < 1 || (b.aggk > 0 && occ_c < 1)) {
    Fail(std::string("frf_create: ") + (e != cudaSuccess ? cudaGetErrorString(e) : "a kernel does not fit on this GPU"));
    delete h;
    return nullptr;
  }
  const int tyb = h->kb.ty;                                                 // head tile rows (ctx2: per form)
  // (lattice mode: lattice rows; tiles of the compact grid, the last tile row / column may be partial)
  const int Hs = H / (hyb ? b.ly : b.sy), Ws = W / (hyb ? b.hsx : b.sx);    // S2D block head / row-lattice S2D head: the head's compact
                                                                            // grid (else H x W)
  const int rows = runs * Hc, tiles = s2d ? runs * ((Hs + tyb - 1) / tyb) * ((Ws + tx1 - 1) / tx1) :
                                      (lat || blk) ? runs * ((Hc + tyb - 1) / tyb) * ((Wc + kTX - 1) / kTX) : runs * (H / tyb) * (W / kTX);
  const int tiles_t = s2d ? runs * ((Hs + 15) / 16) * ((Ws + 15) / 16) : 0;  // (the S2D tail kernel's 16 x 16 tiles)
  if ((lat || blk) && !hyb) {                                               // (the S2D head kernels take any grid)
    // the head kernels' partial tiles: the tile before a partial one must have its halo inside the grid (halo <= 3; the partial
    // extents of the supported lattices are 8 or 16)
    const int ph = Hc % tyb, pw = Wc % kTX;
    if ((ph != 0 && ph < 4) || (pw != 0 && pw < 4)) {
      Fail("frf_create: lattice grid " + std::to_string(Hc) + " x " + std::to_string(Wc) + " leaves a partial head tile smaller than the halo");
      delete h;
      return nullptr;
    }
  }
  h->grid_a = sms * occ_a < rows ? sms * occ_a : rows;
  h->grid_b = sms * occ_b < tiles ? sms * occ_b : tiles;
#ifdef FRF_DEBUG_ENV                                                        // (debug builds only, never the package's)
  if (const char* ge = getenv("FRF_HEAD_GRID")) {                           // debug / tests: the number of head-kernel blocks, 1 .. tiles
    const int gv = atoi(ge);                                                // (another GPU's count: every head kernel gives the same bits
    if (gv >= 1) h->grid_b = gv < tiles ? gv : tiles;                       // for any count; the sweep kernel's tile ranges depend on it)
  }
#endif
  if (s2d) {
#if defined(FRF_DEBUG_ENV) && defined(FRF_S2D_TIMING)                       // timing builds only: FRF_S2D_PART = 1 | 2 runs one of
    if (const char* pe = getenv("FRF_S2D_PART")) h->s2d_part = atoi(pe);    // the two head kernels alone (the output is then WRONG)
#endif
    h->grid_t = sms * occ_t < tiles_t ? sms * occ_t : tiles_t;
#ifdef FRF_DEBUG_ENV
    if (const char* ge = getenv("FRF_HEAD_GRID")) {                         // (the same count for the tail kernel)
      const int gv = atoi(ge);
      if (gv >= 1) h->grid_t = gv < tiles_t ? gv : tiles_t;
    }
#endif
  }
  h->grid_c = b.aggk > 0 ? runs * (H / kASEG) * (W / kAX) : 0;             // one block per 32 x 56 strip
  FrfDev& p = h->p;
  memset(&p, 0, sizeof p);
  p.wA = w + L.wa;
  p.wB = w + L.wb;
  p.z = reinterpret_cast<__half*>(w + L.z);
  p.flag = w + L.flag;
  p.corr = reinterpret_cast<float*>(w + L.corr);
  if (two) p.flagc = w + L.flagc;                                           // (else null: no kernel reads it)
  p.dout = reinterpret_cast<float*>(w + L.dout);
  p.smr = b.smr; p.dky = b.dky; p.dkx = b.dkx; p.sms = b.sms; p.smt = b.smt; p.deg = b.deg; p.prot = b.prot;
  p.H = H; p.W = W; p.runs = runs; p.K = b.K; p.J = b.J; p.gky = b.gky; p.gkx = b.gkx;
  p.span = b.span; p.amp = b.amp; p.eps = b.eps; p.geg = b.geg;
  for (int k = 0; k < kKmax; ++k) p.offs[k] = b.offs[k];
  p.quarter = Quarter(b) && (b.K == 9 || b.K == 13) ? 1 : 0;              // (informative: the kernel instantiation decides)
  p.aggk = b.aggk; p.beta = b.beta;
  p.ly = b.ly; p.lx = b.lx; p.Hc = Hc; p.Wc = Wc;
  if (s2d) {                                                                // S2D block head: (ly, lx, Hc, Wc) = the block and its compact
    p.ly = b.sy; p.lx = b.sx; p.Hc = Hs; p.Wc = Ws;                         // grid for the two head kernels (no other kernel of such a
    p.hm = reinterpret_cast<__half*>(w + L.hm);                             // file reads them); z / flag / corr stay dense
    if (hyb) {                                                              // row-lattice S2D head: the block (ry, sx) for the two head
      p.ly = b.ly; p.lx = b.hsx;                                            // kernels; its feature kernel gets (ly, lx, Hc, Wc) = (ry, 1,
    }                                                                       // H / ry, W) in frf_run_part (z row-compact, flags dense)
  }
  h->d_bytes = static_cast<size_t>(runs) * H * W * 4;
  h->f_bytes = blk ? static_cast<size_t>(runs) * H * W : static_cast<size_t>(runs) * Hc * Wc;   // (lattice mode: the compact buffers;
  h->z_bytes = static_cast<size_t>(runs) * Hc * Wc * kZp * 2;                                   // block mode: z compact, flags dense)
  static const char* heads[] = {"mlp", "ctx", "dw", "ctx2"};
  const bool form2 = b.form2;                                              // a ctx2 form word (midb, hdil, head3; version 2 or 3)
  char fbuf[64] = "";
  if (form2) snprintf(fbuf, sizeof fbuf, " midb %d%s%s", b.midb, b.hdil == 2 ? " hdil 2" : "", b.head3 ? " head3" : "");
  if (b.hdy != b.hdx) snprintf(fbuf + strlen(fbuf), sizeof fbuf - strlen(fbuf), " hdyx %d,%d", b.hdy, b.hdx);   // (the dilation pair)
  char buf[400];
  snprintf(buf, sizeof buf, "fine refinement: enc %s C%d, K%d span %.2f (J%d), head %s%s mid %d%s, amp %.2f, guard %.2f %dx%d; grid %dx%d x %d runs; "
           "kernels %d x %d thr (%zu B smem, %d/SM), %d x %d thr (%zu B smem, %d/SM)", b.grey ? "grey" : "rgb", b.C, b.K, b.span, b.J, heads[b.head],
           b.head == 2 ? (b.dwk == 3 ? "3" : b.dwk == 5 ? "5" : "7") : "", h->kb.mid, fbuf, b.amp, b.geg, b.gky, b.gkx, H, W, runs, h->grid_a, kTA,
           h->smem_a, occ_a, h->grid_b, kTB, h->smem_b, occ_b);
  h->desc = buf;
  if (b.head == 3 && !s2d) {                                                // the layers with their widths, halos, dilation; tile, z tile
    const int ty = h->kb.ty, hz0 = b.head3 ? 1 + b.hdil : b.hdy, hzx = b.head3 ? 1 + b.hdil : b.hdx, zh = hz0 + 1;
    const int nin = b.K + 8 + (b.aggk > 0 ? 2 : 0);
    char l2[96] = "", hzb[24], dlb[24] = "";                                // (halo rows = columns and one dilation unless hdy != hdx)
    if (hz0 == hzx) snprintf(hzb, sizeof hzb, "%d", hz0);
    else snprintf(hzb, sizeof hzb, "(%d, %d)", hz0, hzx);
    if (b.hdy != b.hdx) snprintf(dlb, sizeof dlb, " dilation (%d, %d)", b.hdy, b.hdx);
    else if (!b.head3 && b.hdil == 2) snprintf(dlb, sizeof dlb, " dilation 2");
    if (b.head3) snprintf(l2, sizeof l2, "3x3%s (%d -> %d) on the tile + 1-pixel halo (%d x %d), ReLU, ", b.hdil == 2 ? " dilation 2" : "", b.mid,
                          b.midb, ty + 2, kTX + 2);
    snprintf(buf, sizeof buf, "; ctx2 head: 3x3 (%d -> %d) on the tile + %s-pixel halo (%d x %d), ReLU, %s3x3%s (%d -> %d), ReLU, 1x1%s, ReLU, 1x1; "
             "tile %d x %d, z tile %d x %d (one buffer)", nin, b.mid, hzb, ty + 2 * hz0, kTX + 2 * hzx, l2, dlb,
             b.head3 ? b.midb : b.mid, b.midb, form2 ? (b.midb == 16 ? " (16 -> 16)" : b.midb == 24 ? " (24 -> 24)" : " (32 -> 32)") : "", ty, kTX,
             ty + 2 * zh, kTX + 2 * (hzx + 1));
    h->desc += buf;
#if FRF_LATTICE
    if (SweepHead(b)) {                                                     // (the z tile above: the region of a tile; its buffer here)
      snprintf(buf, sizeof buf, " (sweep: column-major tile ranges per block, %d h rows carried to the tile below, z buffer %d x %d)",
               C2S<16, 32>::CR, C2S<16, 32>::ZR, kTX + 2 * zh);
      h->desc += buf;
    }
#endif
  }
  if (b.smr > 0) {
    snprintf(buf, sizeof buf, "; smoothing r %d sigma %.2f tau %.3f, no-decrease %.2f %dx%d", b.smr, b.sms, b.smt, b.deg, b.dky, b.dkx);
    h->desc += buf;
    if (b.prot < 1.f) {
      snprintf(buf, sizeof buf, " protecting d0 >= max - %.2f (max - min)", b.prot);
      h->desc += buf;
    }
  }
  if (b.aggk > 0) {
    snprintf(buf, sizeof buf, "; aggregated cues (soft) %dx%d beta %.2f, head inputs %d (K + 10): kernel %d x %d thr (%d B smem, %d/SM)", b.aggk,
             b.aggk, b.beta, b.K + 10, h->grid_c, kAT, kAggSmem, occ_c);
    h->desc += buf;
  }
  if (lat && !two) {
    snprintf(buf, sizeof buf, "; LATTICE %d x %d (y x x): features / head on the compact grid %d x %d (%d rows, %d head tiles per set, "
             "partial tiles %s), lattice smoothing to every pixel, no edge guard", b.ly, b.lx, Hc, Wc, rows, tiles,
             (Hc % tyb || Wc % kTX) ? "yes" : "no");
    h->desc += buf;
  }
  if (hyb) {
    char ybuf[720];                                                         // (this text is longer than buf)
    snprintf(ybuf, sizeof ybuf, "; ROW-LATTICE S2D HEAD %d x %d (y x x): features on the lattice rows = the block %d x 1 feature kernel "
             "(z grid %d x %d, %d rows per set, %d block cue(s)), head on the compact grid %d x %d: first layer (%d -> %d, 3x3 blocks = 3 x %d "
             "z records, stride 1 x %d) by the second kernel above in %d steps of %d x %d per set (strips, z ring) -> h map; "
             "then 3x3 / 1x1 / 1x1 with %d outputs: %d x %d thr (%zu B smem, %d/SM), %d tiles of 16 x 16; dense flags / correction, "
             "smoothing without a lattice, no edge guard", b.ly, b.hsx, b.ly, Hc, Wc, rows, b.ly - 1, Hs, Ws, b.hsx * (b.K + 8 + b.ly - 1),
             b.mid, 3 * b.hsx, b.hsx, tiles, tyb, tx1, 2 * b.ly * b.hsx, h->grid_t, kTB, h->smem_t, occ_t, tiles_t);
    h->desc += ybuf;
  }
  if (blk && !hyb) {
    snprintf(buf, sizeof buf, "; BLOCK HEAD %d x %d (y x x): features / head on the compact grid %d x %d (%d rows, %d head tiles per set, "
             "partial tiles %s), %d block cues, h2 with %d outputs, dense flags / correction, smoothing without a lattice, no edge guard",
             b.ly, b.lx, Hc, Wc, rows, tiles, (Hc % tyb || Wc % kTX) ? "yes" : "no", b.ly * b.lx - 1, 2 * b.ly * b.lx);
    h->desc += buf;
  }
  if (s2d && !hyb) {
    char sbuf[640];                                                         // (this text is longer than buf)
    snprintf(sbuf, sizeof sbuf, "; S2D BLOCK HEAD %d x %d (y x x): features of every pixel, head on the compact grid %d x %d: first layer "
             "(%d -> %d, 3x3 blocks = %d x %d pixels, stride %d x %d) by the first kernel above in %d steps of %d x %d per set (strips, z ring) -> h map; "
             "then 3x3 / 1x1 / 1x1 with %d outputs: %d x %d thr (%zu B smem, %d/SM), %d tiles of 16 x 16; dense flags / correction, "
             "smoothing without a lattice, no edge guard", b.sy, b.sx, Hs, Ws, b.sy * b.sx * (b.K + 8), b.mid, 3 * b.sy, 3 * b.sx, b.sy,
             b.sx, tiles, tyb, tx1, 2 * b.sy * b.sx, h->grid_t, kTB, h->smem_t, occ_t, tiles_t);
    h->desc += sbuf;
  }
  if (two) {
    snprintf(buf, sizeof buf, "; TWO-LEVEL LATTICE (y x x): net %d x %d = features / first head layer%s on the grid %d x %d (%d rows, %d "
             "head tiles per set, partial tiles %s); correction %d x %d = last 3x3 layer at stride %d x %d, h1 / h2 / raw correction on "
             "the grid %d x %d; lattice smoothing to every pixel, no edge guard", b.ly, b.lx, b.head3 ? "s" : "", Hc, Wc, rows, tiles,
             (Hc % tyb || Wc % kTX) ? "yes" : "no", b.cy, b.cx, b.cy / b.ly, b.cx / b.lx, H / b.cy, W / b.cx);
    h->desc += buf;
  }
  return h;
}

void frf_destroy(void* h) { delete static_cast<Handle*>(h); }

const char* frf_describe(void* h) { return h ? static_cast<Handle*>(h)->desc.c_str() : ""; }

int frf_set_smooth(void* hv, int smr, float sms, float smt, float deg, int dky, int dkx) {
  if (!hv) return Fail("null handle");
  const bool lat = static_cast<Handle*>(hv)->lat;
  if (lat && smr < 1) return Fail("lattice mode needs the correction smoothing (r 1..4): it brings the lattice correction to every pixel");
  if ((static_cast<Handle*>(hv)->blk || static_cast<Handle*>(hv)->s2d) && smr < 1)
    return Fail("block mode needs the correction smoothing (r 1..3): the block head writes the raw correction only");
  if (smr < 0 || smr > (lat ? kSmrLat : 3) || (smr > 0 && !(sms > 0.f)) ||
      (smr > 0 && deg > 0.f && (dky < 1 || dkx < 1 || dky % 2 == 0 || dkx % 2 == 0 || dky > 15 || dkx > 15)))
    return Fail(lat ? "smoothing: r 1..4 (lattice mode), sigma > 0, no-decrease window odd <= 15"
                    : "smoothing: r 0..3, sigma > 0, no-decrease window odd <= 15");
  FrfDev& p = static_cast<Handle*>(hv)->p;
  if (p.pmask && (smr < 1 || deg != p.deg || dky != p.dky || dkx != p.dkx))   // round 30: the mask was checked against this rule
    return Fail("frf_set_smooth: a protection mask is attached (frf_set_protect / frf_share_protect): the smoothing and the "
                "no-decrease rule (deg, window) must stay as they are");
  p.smr = smr; p.sms = sms; p.smt = smt; p.deg = deg; p.dky = dky; p.dkx = dkx;
  return 0;
}

int frf_set_guard(void* hv, float geg, int gky, int gkx) {
  if (!hv) return Fail("null handle");
  if (gky < 1 || gkx < 1 || gky % 2 == 0 || gkx % 2 == 0 || gky > 15 || gkx > 15) return Fail("guard window must be odd, <= 15");
  Handle* h = static_cast<Handle*>(hv);
  if ((h->lat || h->blk || h->s2d) && geg > 0.f && geg < 1.f) return Fail("lattice / block mode needs the edge guard off (geg <= 0, or >= 1)");
  h->p.geg = geg;
  h->p.gky = gky;
  h->p.gkx = gkx;
  return 0;
}

size_t frf_protect_bytes(const void* blob, size_t blob_bytes, int H, int W, int runs) {
  const float* w;
  float thr;
  if (ParseDet(blob, blob_bytes, &w, &thr) != 0) return 0;
  if (H <= 0 || W <= 0 || runs <= 0) {
    Fail("frf_protect_bytes: bad grid");
    return 0;
  }
  const size_t tiles = static_cast<size_t>((W + kDTX - 1) / kDTX) * ((H + kDTY - 1) / kDTY) * runs;
  return al16(sizeof(DetW)) + al16(static_cast<size_t>(runs) * H * W) + al16(4 * (tiles + 1));   // weights, mask, v3 tile counter + list
}

int frf_set_protect(void* hv, const void* blob, size_t blob_bytes, float thr, void* ws, size_t ws_bytes) {
  if (!hv) return Fail("null handle");
  Handle* h = static_cast<Handle*>(hv);
  if (h->p.pmask) return Fail("frf_set_protect: this handle already has a protection mask (set it once, at setup)");
  const float* w;
  float fthr;
  int arch = 0;
  if (ParseDet(blob, blob_bytes, &w, &fthr, &arch) != 0) return -1;
  if (thr <= 0.f) thr = fthr;
  if (!(thr < 1.f)) return Fail("frf_set_protect: threshold must be in (0, 1)");
  if (h->lat) return Fail("frf_set_protect: lattice mode is not supported (its smoothing kernels have no mask)");
  if ((h->p.H & 1) || (h->p.W & 1)) return Fail("frf_set_protect: the run grid must have an even height and width (lr cells of 2 x 2)");
  if (!(h->p.smr > 0 && h->p.deg > 0.f)) return Fail("frf_set_protect: needs the smoothing with the no-decrease rule (smr > 0, deg > 0)");
  if (fabsf(h->p.deg - kDetDeg) > 1e-6f || fabsf(h->p.prot - kDetProt) > 1e-6f || h->p.dky != kDetKY || h->p.dkx != kDetKX) {
    char m[400];                                                          // its mask is valid only at its own candidates
    snprintf(m, sizeof(m), "frf_set_protect: the detector was trained for the no-decrease rule deg %.2f / prot %.2f / window %d x %d "
             "(the r28 *_p65 stage files), this stage's file has deg %.3g / prot %.3g / window %d x %d: use a matching refine_model "
             "or turn the mask off (protect_model \"\")", kDetDeg, kDetProt, kDetKY, kDetKX, h->p.deg, h->p.prot, h->p.dky, h->p.dkx);
    return Fail(m);
  }
  const size_t mb = static_cast<size_t>(h->p.runs) * h->p.H * h->p.W;
  const size_t tiles = static_cast<size_t>((h->p.W + kDTX - 1) / kDTX) * ((h->p.H + kDTY - 1) / kDTY) * h->p.runs;
  const size_t need = al16(sizeof(DetW)) + al16(mb) + al16(4 * (tiles + 1));
  if (!ws || ws_bytes < need) return Fail("frf_set_protect: workspace too small (" + std::to_string(ws_bytes) + " < " + std::to_string(need) + ")");
  const std::vector<unsigned char> dw = BuildDet(w, thr);
  unsigned char* base = static_cast<unsigned char*>(ws);
  cudaError_t e = cudaMemcpy(base, dw.data(), dw.size(), cudaMemcpyHostToDevice);
  if (e == cudaSuccess) e = cudaMemset(base + al16(sizeof(DetW)), 1, mb);   // 1 = the full rule until the detector has run
  if (e == cudaSuccess) e = cudaFuncSetAttribute(arch ? frf_det_kernel<1> : frf_det_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDSmem);
  int dev = 0, nsm = 0, per = 0;
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, arch ? frf_det_kernel<1> : frf_det_kernel<0>, kDT, kDSmem);
  if (e != cudaSuccess) return Fail(std::string("frf_set_protect: ") + cudaGetErrorString(e));
  if (per < 1 || nsm < 1) return Fail("frf_set_protect: the detector kernel does not fit on this GPU");
  if (!h->det_st && !getenv("FRF_DET_SERIAL")) {                          // v5: concurrent detector (FRF_DET_SERIAL=1: same stream as before)
    cudaStream_t ds = nullptr;                                            // created before anything of the handle changes; all or none
    cudaEvent_t ef = nullptr, ej = nullptr;
    e = cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ef, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ej, cudaEventDisableTiming);
    if (e != cudaSuccess) {
      if (ej) cudaEventDestroy(ej);
      if (ef) cudaEventDestroy(ef);
      if (ds) cudaStreamDestroy(ds);
      return Fail(std::string("frf_set_protect (detector stream): ") + cudaGetErrorString(e));
    }
    h->det_st = ds; h->det_fork = ef; h->det_join = ej;
  }
  h->det_nb = nsm * per;
  h->det_arch = arch;
  h->det_cnt = reinterpret_cast<int*>(base + al16(sizeof(DetW)) + al16(mb));
  h->det_list = h->det_cnt + 1;
  h->det_w = reinterpret_cast<DetW*>(base);
  h->det_mask = reinterpret_cast<uint8_t*>(base + al16(sizeof(DetW)));
  h->det_run = true;
  h->p.pmask = h->det_mask;
  char buf[96];
  snprintf(buf, sizeof(buf), "; protection mask (detector C 8, dilations %s, thr %.3f%s)", arch ? "4 2 1 1" : "1 2 4 1", thr,
           h->det_st ? ", own stream" : "");
  h->desc += buf;
  return 0;
}

int frf_share_protect(void* hv, void* srcv) {
  if (!hv || !srcv) return Fail("null handle");
  Handle* h = static_cast<Handle*>(hv);
  const Handle* s = static_cast<const Handle*>(srcv);
  if (h == s) return Fail("frf_share_protect: a handle cannot share its own mask");
  if (h->p.pmask) return Fail("frf_share_protect: this handle already has a protection mask (it may be another stage's source)");
  if (!s->det_run || !s->det_mask) return Fail("frf_share_protect: the source handle runs no detector (frf_set_protect it first)");
  if (h->lat) return Fail("frf_share_protect: lattice mode is not supported (its smoothing kernels have no mask)");
  if (!(h->p.smr > 0 && h->p.deg > 0.f)) return Fail("frf_share_protect: needs the smoothing with the no-decrease rule (smr > 0, deg > 0)");
  if (h->p.runs != s->p.runs || h->p.H != s->p.H || h->p.W != s->p.W) return Fail("frf_share_protect: the grids differ");
  if (h->p.deg != s->p.deg || h->p.prot != s->p.prot || h->p.dky != s->p.dky || h->p.dkx != s->p.dkx)
    return Fail("frf_share_protect: the two stages' no-decrease rules differ (the detector was checked against the source's)");
  h->det_run = false;
  h->p.pmask = s->det_mask;
  h->desc += "; protection mask of the first stage";
  return 0;
}

// Round 34 (refinement 4): the protection detector run by the caller, before the stage, on a disparity of its choice (the C5 head output,
// src/side_choice.cu), on the tiles with a rule candidate AND the tiles the caller marks (force_tiles: those the side choice's veto window
// reads), two masks in the one byte: bit 0 = sigmoid > the frf_set_protect threshold (the stage's rule mask, read as before: != 0), bit 1 =
// sigmoid > veto_thr. Other tiles get 1 (= the full rule, no veto): the stage's rule does not block outside its candidates and the veto
// reads no other tile, so both see what a dense run gives. The stage then runs no detector of its own (det_run off) and uses that mask.
int frf_protect_external(void* hv, float veto_thr) {
  if (!hv) return Fail("null handle");
  Handle* h = static_cast<Handle*>(hv);
  if (!h->det_run || !h->det_mask || h->det_ext) return Fail("frf_protect_external: needs a handle with its own detector (frf_set_protect, once)");
  if (!(veto_thr > 0.f && veto_thr < 1.f)) return Fail("frf_protect_external: the veto threshold must be in (0, 1)");
  const float t2 = logf(veto_thr / (1.f - veto_thr));
  cudaError_t e = cudaMemcpy(reinterpret_cast<unsigned char*>(h->det_w) + offsetof(DetW, thr2), &t2, sizeof(float), cudaMemcpyHostToDevice);
  if (e == cudaSuccess)
    e = cudaFuncSetAttribute(h->det_arch ? frf_det_kernel<1, 1> : frf_det_kernel<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDSmem);
  int dev = 0, nsm = 0, per = 0;
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, h->det_arch ? frf_det_kernel<1, 1> : frf_det_kernel<0, 1>, kDT, kDSmem);
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  if (e != cudaSuccess) return Fail(std::string("frf_protect_external: ") + cudaGetErrorString(e));
  if (per < 1 || nsm < 1) return Fail("frf_protect_external: the detector kernel does not fit on this GPU");
  h->det_nb1 = nsm * per;
  h->det_run = false;
  h->det_ext = true;
  char buf[96];
  snprintf(buf, sizeof(buf), "; detector run by the caller before the stage (second mask p > %.2f)", veto_thr);
  h->desc += buf;
  return 0;
}

int frf_detect(void* hv, const void* lr, const void* vl, const void* vr, const void* disp, const void* occ, const void* conf,
               const void* force_tiles, void* stream) {
  if (!hv || !lr || !vl || !disp || !occ || !conf || !force_tiles) return Fail("frf_detect: null argument");
  Handle* h = static_cast<Handle*>(hv);
  if (!h->det_ext) return Fail("frf_detect: frf_protect_external first");
  FrfDev p = h->p;
  p.lr = static_cast<const __half*>(lr);
  p.vl = static_cast<const uint8_t*>(vl);
  p.vr = static_cast<const uint8_t*>(vr);
  p.disp = const_cast<float*>(static_cast<const float*>(disp));
  p.occ = static_cast<const float*>(occ);
  p.conf = static_cast<const float*>(conf);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const dim3 grid((p.W + kDTX - 1) / kDTX, (p.H + kDTY - 1) / kDTY, p.runs);
  const int vec = (p.W % 4 == 0 && (reinterpret_cast<uintptr_t>(p.disp) & 15) == 0 && (reinterpret_cast<uintptr_t>(p.lr) & 15) == 0) ? 1 : 0;
  if (cudaMemsetAsync(h->det_cnt, 0, sizeof(int), st) != cudaSuccess) return Fail("frf_detect: cudaMemsetAsync (tile counter)");
  frf_det_test_or_kernel<<<grid, kDT, 0, st>>>(p, h->det_mask, h->det_cnt, h->det_list, vec, static_cast<const uint8_t*>(force_tiles));
  if (h->det_arch)
    frf_det_kernel<1, 1><<<h->det_nb1, kDT, kDSmem, st>>>(p, h->det_w, h->det_mask, h->det_cnt, h->det_list, static_cast<int>(grid.x),
                                                         static_cast<int>(grid.y), vec);
  else
    frf_det_kernel<0, 1><<<h->det_nb1, kDT, kDSmem, st>>>(p, h->det_w, h->det_mask, h->det_cnt, h->det_list, static_cast<int>(grid.x),
                                                         static_cast<int>(grid.y), vec);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(std::string("frf_detect: ") + cudaGetErrorString(e));
}

void frf_det_tiles(int* rows, int* cols) {
  if (rows) *rows = kDTY;
  if (cols) *cols = kDTX;
}

const void* frf_protect_mask(void* hv) { return hv ? static_cast<Handle*>(hv)->det_mask : nullptr; }

// Round 34 (refinement 4, round 31's second pass, design_r31/learn/plugin_wsm31b.py): the stage's value smoothing WITHOUT a network on
// the stage's output: correction 0, every valid pixel with a finite disparity > 0 is a tap and is smoothed (Gaussian sms x the value test
// |v_j - v_i| <= tau v_i over the (2 smr + 1)^2 window), then the no-decrease rule of the stage file (deg / prot / dky x dkx) WITHOUT the
// protection mask, max(d + c, 0); other pixels keep their value. Uses the stage's corr / flag / dout workspace (free after its run).
__global__ void frf_pass2_prep_kernel(int n, const uint8_t* __restrict__ vl, const float* __restrict__ disp, uint8_t* __restrict__ flag,
                                      float* __restrict__ corr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float d = disp[i];
  flag[i] = (vl[i] != 0 && isfinite(d) && d > 0.f) ? 1 : 0;
  corr[i] = 0.f;
}

int frf_smooth_pass(void* hv, float tau, float sigma, int radius, const void* vl, void* disp, void* stream) {
  if (!hv || !vl || !disp) return Fail("frf_smooth_pass: null argument");
  Handle* h = static_cast<Handle*>(hv);
  if (h->lat) return Fail("frf_smooth_pass: not with a lattice stage (no dense flag / corr buffers)");
  if (!(tau > 0.f) || !(sigma > 0.f) || radius != 2) return Fail("frf_smooth_pass: needs tau > 0, sigma > 0 and radius 2");
  if (!(h->p.deg > 0.f) || h->p.dky != 5 || h->p.dkx != 9) return Fail("frf_smooth_pass: needs a stage file with the 5 x 9 no-decrease rule");
  FrfDev ps = h->p;
  ps.vl = static_cast<const uint8_t*>(vl);
  ps.disp = static_cast<float*>(disp);
  ps.smt = -tau;
  ps.sms = sigma;
  ps.smr = radius;
  ps.pmask = nullptr;
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int n = ps.runs * ps.H * ps.W;
  frf_pass2_prep_kernel<<<(n + 255) / 256, 256, 0, st>>>(n, ps.vl, ps.disp, ps.flag, ps.corr);
  const dim3 grid((ps.W + kSX - 1) / kSX, (ps.H + kSY - 1) / kSY, ps.runs), blk(kSX, kSY);
  frf_smooth_vs_kernel<2, 5, 9><<<grid, blk, 0, st>>>(ps);
  cudaError_t e = cudaMemcpyAsync(ps.disp, ps.dout, h->d_bytes, cudaMemcpyDeviceToDevice, st);
  if (e == cudaSuccess) e = cudaGetLastError();
  return e == cudaSuccess ? 0 : Fail(std::string("frf_smooth_pass: ") + cudaGetErrorString(e));
}

int frf_run_part(void* hv, int part, const void* lr, const void* vl, const void* vr, void* disp, const void* occ, const void* conf,
                 void* stream) {
  if (!hv) return Fail("null handle");
  Handle* h = static_cast<Handle*>(hv);
  FrfDev p = h->p;
  p.lr = static_cast<const __half*>(lr);
  p.vl = static_cast<const uint8_t*>(vl);
  p.vr = static_cast<const uint8_t*>(vr);
  p.disp = static_cast<float*>(disp);
  p.occ = static_cast<const float*>(occ);
  p.conf = static_cast<const float*>(conf);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (part < 0 || part > 6) return Fail("frf_run_part: part must be 0..6");
  // round 30: the protection detector (tile test + listed tiles) reads only this set's disp / lr / vl / occ / conf, which the head and
  // the net leave untouched while the smoothing is on (they write corr; disp changes with the smoothing's copy).
  auto launch_det = [&](cudaStream_t s) -> int {
    const dim3 grid((p.W + kDTX - 1) / kDTX, (p.H + kDTY - 1) / kDTY, p.runs);
    const int vec = (p.W % 4 == 0 && (reinterpret_cast<uintptr_t>(p.disp) & 15) == 0 && (reinterpret_cast<uintptr_t>(p.lr) & 15) == 0) ? 1 : 0;
    if (cudaMemsetAsync(h->det_cnt, 0, sizeof(int), s) != cudaSuccess) return Fail("frf_run_part: cudaMemsetAsync (detector tile counter)");
    frf_det_test_kernel<<<grid, kDT, 0, s>>>(p, h->det_mask, h->det_cnt, h->det_list, vec);   // v3: tile test + list
    if (h->det_arch)
      frf_det_kernel<1><<<h->det_nb, kDT, kDSmem, s>>>(p, h->det_w, h->det_mask, h->det_cnt, h->det_list, static_cast<int>(grid.x),
                                                       static_cast<int>(grid.y), vec);
    else
      frf_det_kernel<0><<<h->det_nb, kDT, kDSmem, s>>>(p, h->det_w, h->det_mask, h->det_cnt, h->det_list, static_cast<int>(grid.x),
                                                       static_cast<int>(grid.y), vec);   // vec: float4 / 16-byte loads allowed
    return 0;
  };
  const bool det_conc = h->det_run && part == 0 && h->det_st && p.smr > 0 && !h->lat;
  struct DetJoin {                                                          // an error return between the fork and the join still joins
    Handle* h;                                                              // det_st back into the caller's stream (graph capture)
    cudaStream_t st;
    bool on;
    DetJoin(Handle* a, cudaStream_t b) : h(a), st(b), on(false) {}
    ~DetJoin() {
      if (on) { cudaEventRecord(h->det_join, h->det_st); cudaStreamWaitEvent(st, h->det_join, 0); }
    }
  } dj(h, st);
  if (det_conc) {                                                           // v5: fork the detector onto its own stream
    if (cudaEventRecord(h->det_fork, st) != cudaSuccess || cudaStreamWaitEvent(h->det_st, h->det_fork, 0) != cudaSuccess)
      return Fail("frf_run_part: detector fork");
    dj.on = true;
    if (launch_det(h->det_st) != 0) return -1;
    if (cudaEventRecord(h->det_join, h->det_st) != cudaSuccess) return Fail("frf_run_part: detector join record");
  }
  if (part == 0 || part == 1) {
    if ((h->lat && !h->netlat) || h->s2d) {                                 // two-level lattice on a net without a lattice, S2D block
      FrfDev pa = p;                                                        // head: the LAT 0 feature kernel; none of these modes
      pa.geg = 0.f;                                                         // evaluates the edge guard (frf_set_guard admits geg >= 1 as "off")
      if (Hyb(h->blob)) {                                                   // row-lattice S2D head: the block (ry, 1) feature kernel
        pa.lx = 1;                                                          // (LAT 2): z on the lattice rows, every column (p holds
        pa.Wc = p.W;                                                        // the head kernels' grid H / ry x W / sx)
      }
      h->ka.launch(pa, h->grid_a, h->smem_a, st);
    } else {
      h->ka.launch(p, h->grid_a, h->smem_a, st);
    }
  }
  if ((part == 0 || part == 1 || part == 3) && p.aggk > 0) h->kc.launch(p, h->grid_c, kAggSmem, st);   // aggregated cues -> z
  if (part == 0 || part == 2 || part == 4) {
    if (h->s2d_part != 2) h->kb.launch(p, h->grid_b, h->smem_b, st);
    if (h->s2d && h->s2d_part != 1) h->kt_launch(p, h->grid_t, h->smem_t, st);   // S2D block head: first layer -> h map, then the tail kernel
  }
  if (h->det_run && (part == 0 || part == 2 || part == 6)) {                // round 30: the protection mask from this set's disp
    if (det_conc) {                                                         // v5: computed on det_st since the head; wait for it
      if (cudaStreamWaitEvent(st, h->det_join, 0) != cudaSuccess) return Fail("frf_run_part: cudaStreamWaitEvent (detector join)");
      dj.on = false;
    } else if (launch_det(st) != 0) {
      return -1;
    }
  }
  if ((part == 0 || part == 2 || part == 5) && p.smr > 0) {
    const dim3 grid((p.W + kSX - 1) / kSX, (p.H + kSY - 1) / kSY, p.runs), blk(kSX, kSY);
    const bool dec59 = p.deg > 0.f && p.dky == 5 && p.dkx == 9, nodec = !(p.deg > 0.f);
    if (h->lat) {                                                           // lattice mode: the compact corr -> every pixel
#if FRF_LATTICE
      FrfDev ps = p;                                                        // (two-level: the smoothing kernels' lattice = the
      if (h->two) {                                                         // correction lattice, with its own compact flags)
        ps.ly = h->blob.cy; ps.lx = h->blob.cx; ps.Hc = p.H / ps.ly; ps.Wc = p.W / ps.lx; ps.flag = p.flagc;
      }
#if FRF_LATTICE == 2
      frf_lat::smooth(&ps, st);                                             // (the kernels of src/fine_refine_lat.cu)
#else
      LaunchSmoothLat(ps, st);
#endif
#endif
    } else if (getenv("FRF_SMOOTH_GENERIC")) frf_smooth_kernel<<<grid, blk, 0, st>>>(p);      // debug: the generic form
    else if (p.smt < 0.f && dec59 && !getenv("FRF_SMOOTH_FAST1") && p.smr >= 1 && p.smr <= 3) {   // R29 E-SM: value smoothing, one
      if (p.smr == 2) frf_smooth_vs_kernel<2, 5, 9><<<grid, blk, 0, st>>>(p);                   // load per tap (FRF_SMOOTH_FAST1:
      else if (p.smr == 1) frf_smooth_vs_kernel<1, 5, 9><<<grid, blk, 0, st>>>(p);              // the round-23 fast kernels below)
      else frf_smooth_vs_kernel<3, 5, 9><<<grid, blk, 0, st>>>(p);
    } else if (p.smr == 2 && dec59) frf_smooth_fast_kernel<2, 5, 9><<<grid, blk, 0, st>>>(p);
    else if (p.smr == 1 && dec59) frf_smooth_fast_kernel<1, 5, 9><<<grid, blk, 0, st>>>(p);
    else if (p.smr == 3 && dec59) frf_smooth_fast_kernel<3, 5, 9><<<grid, blk, 0, st>>>(p);
    else if (p.smr == 2 && nodec) frf_smooth_fast_kernel<2, 0, 0><<<grid, blk, 0, st>>>(p);
    else frf_smooth_kernel<<<grid, blk, 0, st>>>(p);
    if (!h->nocopy) {                                                       // (round 37: frf_set_nocopy: the caller reads frf_output)
      const cudaError_t e2 = cudaMemcpyAsync(p.disp, p.dout, h->d_bytes, cudaMemcpyDeviceToDevice, st);
      if (e2 != cudaSuccess) return Fail(std::string("frf_run (smoothing copy): ") + cudaGetErrorString(e2));
    }
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return Fail(std::string("frf_run: ") + cudaGetErrorString(e));
  return 0;
}

int frf_run(void* h, const void* lr, const void* vl, const void* vr, void* disp, const void* occ, const void* conf, void* stream) {
  return frf_run_part(h, 0, lr, vl, vr, disp, occ, conf, stream);
}

int frf_set_nocopy(void* hv, int on) {
  if (!hv) return Fail("frf_set_nocopy: null handle");
  Handle* h = static_cast<Handle*>(hv);
  if (on && h->p.smr <= 0) return Fail("frf_set_nocopy: needs the smoothing on (its output buffer is what frf_output returns)");
  h->nocopy = on != 0;
  return 0;
}
void* frf_output(void* hv) { return hv ? static_cast<Handle*>(hv)->p.dout : nullptr; }

size_t frf_copy_buffer(void* hv, int which, void* dst, void* stream) {
  if (!hv || (which != 0 && which != 1)) {
    Fail("frf_copy_buffer: bad handle or buffer");
    return 0;
  }
  Handle* h = static_cast<Handle*>(hv);
  const size_t n = which == 0 ? h->z_bytes : h->f_bytes;
  if (!dst) return n;
  const cudaError_t e = cudaMemcpyAsync(dst, which == 0 ? static_cast<const void*>(h->p.z) : static_cast<const void*>(h->p.flag), n,
                                        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
  if (e != cudaSuccess) {
    Fail(std::string("frf_copy_buffer: ") + cudaGetErrorString(e));
    return 0;
  }
  return n;
}

}  // extern "C"
#endif  // FRF_UNIT_MAIN

#if FRF_UNIT_LAT
// ------------------------------------------------------------------------------------ the lattice unit's entry points --
// (src/fine_refine_lat.cu, two-unit build: the lattice instantiations by form, as PickK / PickB / PickC2 of the main unit name them)
namespace {
template <int CIN, int C, int KQ, int LAT>
void LatLaunchA(const void* p, int grid, size_t smem, void* st) {
  frf_feat_kernel<CIN, C, KQ, LAT><<<grid, kTA, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
template <int CIN, int C, int KQ, int LAT>
frf_lat::Kern LatA() { return {reinterpret_cast<const void*>(frf_feat_kernel<CIN, C, KQ, LAT>), LatLaunchA<CIN, C, KQ, LAT>}; }
template <int CIN, int C, int LAT>
frf_lat::Kern LatAK(int kq) { return kq == 13 ? LatA<CIN, C, 13, LAT>() : (kq == 9 ? LatA<CIN, C, 9, LAT>() : LatA<CIN, C, 0, LAT>()); }
template <int LAT>
frf_lat::Kern LatAL(int cin, int c, int kq) {
  if (cin == 4) return c == 24 ? LatAK<4, 24, LAT>(kq) : LatAK<4, 16, LAT>(kq);
  return c == 24 ? LatAK<12, 24, LAT>(kq) : LatAK<12, 16, LAT>(kq);
}
template <int MID, int LAT>
void LatLaunchB(const void* p, int grid, size_t smem, void* st) {
  frf_head_kernel<1, 1, MID, LAT><<<grid, kTB, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
template <int MID, int LAT>
frf_lat::Kern LatB() { return {reinterpret_cast<const void*>(frf_head_kernel<1, 1, MID, LAT>), LatLaunchB<MID, LAT>}; }
template <int LAT>
frf_lat::Kern LatBM(int mid) { return mid == 16 ? LatB<16, LAT>() : (mid == 32 ? LatB<32, LAT>() : frf_lat::Kern{nullptr, nullptr}); }
template <int MIDA, int MIDB, int DIL, int NL, int LAT>
void LatLaunchB2(const void* p, int grid, size_t smem, void* st) {
  frf_head2_kernel<MIDA, MIDB, DIL, NL, LAT><<<grid, kTB, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
template <int MIDA, int MIDB, int DIL, int NL, int LAT>
frf_lat::Kern LatB2() {
  return {reinterpret_cast<const void*>(frf_head2_kernel<MIDA, MIDB, DIL, NL, LAT>), LatLaunchB2<MIDA, MIDB, DIL, NL, LAT>};
}
void LatLaunchB2S(const void* p, int grid, size_t smem, void* st) {
  frf_head2s_kernel<16, 32><<<grid, kTB, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
template <int SY, int SX>
void LatLaunchSH(const void* p, int grid, size_t smem, void* st) {
  frf_s2dh_kernel<SY, SX, 16><<<grid, kTB, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
template <int SY, int SX>
void LatLaunchST(const void* p, int grid, size_t smem, void* st) {
  frf_s2dt_kernel<SY, SX, 16, 32><<<grid, kTB, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
template <int MIDA>                                                           // row-lattice S2D head: its first-layer kernel
void LatLaunchYH(const void* p, int grid, size_t smem, void* st) {
  frf_s2dh_kernel<1, 2, MIDA><<<grid, kTB, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
void LatLaunchYT32(const void* p, int grid, size_t smem, void* st) {         // ... and the 32-wide tail kernel
  frf_s2dt_kernel<2, 2, 32, 32><<<grid, kTB, smem, static_cast<cudaStream_t>(st)>>>(*static_cast<const FrfDev*>(p));
}
template <int LAT>
frf_lat::Kern LatC2(int mida, int midb, int dil, int nl) {                   // the ctx2 forms the main unit asks for (its kC2Forms)
  if (nl == 3 && mida == 16 && midb == 16 && dil == 1) return LatB2<16, 16, 1, 3, LAT>();
  if (nl != 2) return {nullptr, nullptr};
  if (dil == 2 && mida == 16 && midb == 16) return LatB2<16, 16, 2, 2, LAT>();
  if (dil == 2 && mida == 16 && midb == 32) return LatB2<16, 32, 2, 2, LAT>();
  if (dil != 1) return {nullptr, nullptr};
  if (mida == 16 && midb == 16) return LatB2<16, 16, 1, 2, LAT>();
  if (mida == 16 && midb == 32) return LatB2<16, 32, 1, 2, LAT>();
  if (mida == 24 && midb == 16) return LatB2<24, 16, 1, 2, LAT>();
  if (mida == 24 && midb == 24) return LatB2<24, 24, 1, 2, LAT>();
  if (mida == 32 && midb == 32) return LatB2<32, 32, 1, 2, LAT>();
  if (mida == 32 && midb == 16) return LatB2<32, 16, 1, 2, LAT>();
  return {nullptr, nullptr};
}
}  // namespace

namespace frf_lat {
Kern feat(int cin, int c, int kq, int lat) {
  if ((cin != 4 && cin != 12) || (c != 16 && c != 24)) return {nullptr, nullptr};
  return lat == 1 ? LatAL<1>(cin, c, kq) : (lat == 2 ? LatAL<2>(cin, c, kq) : Kern{nullptr, nullptr});
}
Kern head(int mid, int lat) {
  return lat == 1 ? LatBM<1>(mid) : (lat == 5 ? LatBM<5>(mid) : (lat == 6 ? LatBM<6>(mid) : Kern{nullptr, nullptr}));
}
Kern head2(int mida, int midb, int dil, int nl, int lat) {
  // the dilation pair (dy, dx) = (1, 2) (dil 12): the block 2 x 1 head (lat 5) with two 3x3 layers, mid 16 or 32 / midb 32
  if (dil >= 10) {
    if (dil != 12 || lat != 5 || nl != 2 || midb != 32) return {nullptr, nullptr};
    return mida == 32 ? LatB2<32, 32, 12, 2, 5>() : (mida == 16 ? LatB2<16, 32, 12, 2, 5>() : Kern{nullptr, nullptr});
  }
  // the round-26 form (16, 32, 2, 2) without a lattice: lat 0 = frf_head2_kernel<16, 32, 2, 2>, lat 7 = the sweep kernel
  if (lat == 0 || lat == 7) {
    if (!(mida == 16 && midb == 32 && dil == 2 && nl == 2)) return {nullptr, nullptr};
    if (lat == 7) return {reinterpret_cast<const void*>(frf_head2s_kernel<16, 32>), LatLaunchB2S};
    return LatB2<16, 32, 2, 2, 0>();
  }
  if (lat == 1) return LatC2<1>(mida, midb, dil, nl);
  if (lat == 2) return LatC2<2>(mida, midb, dil, nl);
  if (lat == 3) return LatC2<3>(mida, midb, dil, nl);
  if (lat == 4) return LatC2<4>(mida, midb, dil, nl);
  if (lat == 5) return LatC2<5>(mida, midb, dil, nl);
  if (lat == 6) return LatC2<6>(mida, midb, dil, nl);
  return {nullptr, nullptr};
}
void smooth(const void* p, void* stream) { LaunchSmoothLat(*static_cast<const FrfDev*>(p), static_cast<cudaStream_t>(stream)); }
Kern s2d(int sy, int sx, int which) {
  if (sy == 2 && sx == 2)
    return which ? Kern{reinterpret_cast<const void*>(frf_s2dt_kernel<2, 2, 16, 32>), LatLaunchST<2, 2>}
                 : Kern{reinterpret_cast<const void*>(frf_s2dh_kernel<2, 2, 16>), LatLaunchSH<2, 2>};
  if (sy == 2 && sx == 1)
    return which ? Kern{reinterpret_cast<const void*>(frf_s2dt_kernel<2, 1, 16, 32>), LatLaunchST<2, 1>}
                 : Kern{reinterpret_cast<const void*>(frf_s2dh_kernel<2, 1, 16>), LatLaunchSH<2, 1>};
  return {nullptr, nullptr};
}
Kern hyb(int mida, int which) {
  if (mida == 16)                                                             // (tail: the S2D 2 x 2 head's kernel itself)
    return which ? s2d(2, 2, 1) : Kern{reinterpret_cast<const void*>(frf_s2dh_kernel<1, 2, 16>), LatLaunchYH<16>};
  if (mida == 32)
    return which ? Kern{reinterpret_cast<const void*>(frf_s2dt_kernel<2, 2, 32, 32>), LatLaunchYT32}
                 : Kern{reinterpret_cast<const void*>(frf_s2dh_kernel<1, 2, 32>), LatLaunchYH<32>};
  return {nullptr, nullptr};
}
}  // namespace frf_lat
#endif  // FRF_UNIT_LAT

#endif  // FRF_UNIT_MAIN || FRF_UNIT_LAT
