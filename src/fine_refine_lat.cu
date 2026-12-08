// depth_estimation_ros2: second translation unit of the fine refinement stage (round 26). It holds the LATTICE-mode kernels (LAT >= 1 of
// the feature / head kernels, the lattice smoothing kernels) and their entry points frf_lat::, compiled from fine_refine.cu's own lines.
// They live here so that the first unit (fine_refine.cu) contains exactly the kernels it had before round 26, with unchanged machine
// code: nvcc optimises a kernel in the context of its module, and three of the old ctx2 head kernels came out with a few integer
// instructions placed differently for sm_87 when the lattice instantiations shared their unit. See FRF_LATTICE in fine_refine.cu
// (2 = this layout, the default; with 0 or 1 this file compiles to nothing). The S2M2-derived model weights the stage runs are
// CC BY-NC 4.0 (MODEL_LICENSE.md).
#define FRF_LATTICE_TU 1
#include "fine_refine.cu"
