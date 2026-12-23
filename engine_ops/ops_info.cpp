// The only exported function of libdepth_engine_ops.so: the version of its kernels (ops_version.h). The program and the scripts that load the
// library ask for it, so that they can name the version when an engine does not fit.
#include "ops_version.h"

extern "C" __attribute__((visibility("default"))) const char* depth_engine_ops_version() { return DEPTH_OPS_VERSION; }
