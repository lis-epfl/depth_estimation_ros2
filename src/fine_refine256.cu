// The refinement stage on the centre 256 columns of the grid (= the window of the network at twice the column rate),
// reading the grey fine pair ds_sample writes. The same source as src/fine_refine.cu, compiled a second time under other names
// (include/depth_estimation_ros2/fine_refine256.h).
#define FRF_GRID_W 256
#define FRF_GREY_DIRECT 1
#define FRF_LATTICE 1
#define frf_last_error frf256_last_error
#define frf_workspace_bytes frf256_workspace_bytes
#define frf_create frf256_create
#define frf_destroy frf256_destroy
#define frf_describe frf256_describe
#define frf_set_smooth frf256_set_smooth
#define frf_set_guard frf256_set_guard
#define frf_protect_bytes frf256_protect_bytes
#define frf_set_protect frf256_set_protect
#define frf_share_protect frf256_share_protect
#define frf_protect_external frf256_protect_external
#define frf_detect frf256_detect
#define frf_det_tiles frf256_det_tiles
#define frf_protect_mask frf256_protect_mask
#define frf_smooth_pass frf256_smooth_pass
#define frf_run_part frf256_run_part
#define frf_run frf256_run
#define frf_set_nocopy frf256_set_nocopy
#define frf_output frf256_output
#define frf_copy_buffer frf256_copy_buffer
#define frf_pass2_prep_kernel frf256_pass2_prep_kernel
#include "fine_refine.cu"
