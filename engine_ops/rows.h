// Rows of the network's levels. The kernels of tail/ and attention/ are compiled twice (CMakeLists.txt): for 56 rows of cells (pictures of 448 rows) and, with DEPTH_OPS_ROWS = 72, for 72 (576 rows).
// The second set has the same code with other heights and other names (suffix _r72); the plugins choose by the shape of the tensors.
#pragma once
#ifndef DEPTH_OPS_ROWS
#define DEPTH_OPS_ROWS 56
#endif
#define ROWS_ARE_72 (DEPTH_OPS_ROWS == 72)
constexpr int ROWS0 = DEPTH_OPS_ROWS, ROWS1 = ROWS0 / 2, ROWS2 = ROWS0 / 4, ROWS3 = ROWS0 / 8;
// the set of kernels for a tensor with H rows (of any level): 56, 72 or 0 (none)
constexpr int rows_set(int H) { return H == 56 || H == 28 || H == 14 || H == 7 ? 56 : H == 72 || H == 36 || H == 18 || H == 9 ? 72 : 0; }
#if DEPTH_OPS_ROWS == 72
#define sa sa_r72
#define sf sf_r72
#define sfu_e1 sfu_e1_r72
#define sfu_e2 sfu_e2_r72
#define sfu_d2 sfu_d2_r72
#define sfu_g0 sfu_g0_r72
#define sfu_g1 sfu_g1_r72
#define sfu_g_init sfu_g_init_r72
#define sfu_d1 sfu_d1_r72
#define sfu_d1r sfu_d1r_r72
#define sfu_lin sfu_lin_r72
#define sfu_fuse sfu_fuse_r72
#define sfu_pyr3 sfu_pyr3_r72
#define sfu_p_init sfu_p_init_r72
#define sfu_q_init sfu_q_init_r72
#define sfu_qlin sfu_qlin_r72
#define sfu_qfuse sfu_qfuse_r72
#define sf_init sf_init_r72
#define sf_mrt_weight_bytes sf_mrt_weight_bytes_r72
#define sf_pyr3_weight_bytes sf_pyr3_weight_bytes_r72
#define sf_pyr23_weight_bytes sf_pyr23_weight_bytes_r72
#define sf_fuse_weight_bytes sf_fuse_weight_bytes_r72
#define sf_mrt_workspace_bytes sf_mrt_workspace_bytes_r72
#define sf_fuse_workspace_bytes sf_fuse_workspace_bytes_r72
#define sf_mrt sf_mrt_r72
#define sf_pyr3 sf_pyr3_r72
#define sf_pyr23 sf_pyr23_r72
#define sf_fuse sf_fuse_r72
#define sf_api sf_api_r72
#define st_api st_api_r72
#define st_cat st_cat_r72
#define st_cat_init st_cat_init_r72
#define st_cat_weight_bytes st_cat_weight_bytes_r72
#define st_cat_workspace_bytes st_cat_workspace_bytes_r72
#define st_catf st_catf_r72
#define st_ff st_ff_r72
#define st_ff_init st_ff_init_r72
#define st_ff_sparse st_ff_sparse_r72
#define st_ff_sparse_weight_bytes st_ff_sparse_weight_bytes_r72
#define st_ff_weight_bytes st_ff_weight_bytes_r72
#define st_ff_workspace_bytes st_ff_workspace_bytes_r72
#define st_fuse_go st_fuse_go_r72
#define st_fuse_init st_fuse_init_r72
#define st_fuse_weight_bytes st_fuse_weight_bytes_r72
#define st_gru st_gru_r72
#define st_gru_init st_gru_init_r72
#define st_gru_sparse st_gru_sparse_r72
#define st_gru_sparse_init st_gru_sparse_init_r72
#define st_gru_sparse_weight_bytes st_gru_sparse_weight_bytes_r72
#define st_gru_weight_bytes st_gru_weight_bytes_r72
#define st_gru_workspace_bytes st_gru_workspace_bytes_r72
#define st_head st_head_r72
#define st_head8 st_head8_r72
#define st_head8_init st_head8_init_r72
#define st_head8_weight_bytes st_head8_weight_bytes_r72
#define st_head8_workspace_bytes st_head8_workspace_bytes_r72
#define st_head_init st_head_init_r72
#define st_head_sparse st_head_sparse_r72
#define st_head_sparse_weight_bytes st_head_sparse_weight_bytes_r72
#define st_head_weight_bytes st_head_weight_bytes_r72
#define st_head_workspace_bytes st_head_workspace_bytes_r72
#define st_init st_init_r72
#define st_l3 st_l3_r72
#define st_l3_init st_l3_init_r72
#define st_l3_weight_bytes st_l3_weight_bytes_r72
#define st_l3_workspace_bytes st_l3_workspace_bytes_r72
#define st_rb st_rb_r72
#define st_rb_init st_rb_init_r72
#define st_rb_sparse st_rb_sparse_r72
#define st_rb_sparse_init st_rb_sparse_init_r72
#define st_rb_sparse_weight_bytes st_rb_sparse_weight_bytes_r72
#define st_rb_weight_bytes st_rb_weight_bytes_r72
#define st_rb_workspace_bytes st_rb_workspace_bytes_r72
#define st_refin st_refin_r72
#define st_res st_res_r72
#define st_skip st_skip_r72
#define st_skip_init st_skip_init_r72
#define st_skip_weight_bytes st_skip_weight_bytes_r72
#define st_skip_workspace_bytes st_skip_workspace_bytes_r72
#define st_sparse_init st_sparse_init_r72
#define st_sparse_weight_bytes st_sparse_weight_bytes_r72
#define st_ufuse st_ufuse_r72
#define st_upd st_upd_r72
#define st_upd_init st_upd_init_r72
#define st_upd_weight_bytes st_upd_weight_bytes_r72
#define st_upd_workspace_bytes st_upd_workspace_bytes_r72
#define st_weight_bytes st_weight_bytes_r72
#define st_workspace_bytes st_workspace_bytes_r72
#elif DEPTH_OPS_ROWS != 56
#error "56 or 72 rows"
#endif
