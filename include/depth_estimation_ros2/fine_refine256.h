// The refinement stage on the centre 256 columns (src/fine_refine256.cu = src/fine_refine.cu compiled for that width): the functions
// of fine_refine.h under other names; H x W = 224 x 256, lr = the grey fine pair, fp16 [2 * runs, H, W, 4] (ds_sample's out_grey).
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
const char* frf256_last_error(void);
size_t frf256_workspace_bytes(const void* blob, size_t blob_bytes, int H, int W, int runs);
void* frf256_create(const void* blob, size_t blob_bytes, void* ws, size_t ws_bytes, int H, int W, int runs);
void frf256_destroy(void* h);
const char* frf256_describe(void* h);
int frf256_run(void* h, const void* lr, const void* vl, const void* vr, void* disp, const void* occ, const void* conf, void* stream);
int frf256_run_part(void* h, int part, const void* lr, const void* vl, const void* vr, void* disp, const void* occ, const void* conf, void* stream);
int frf256_set_nocopy(void* h, int on);
void* frf256_output(void* h);
#ifdef __cplusplus
}
#endif
