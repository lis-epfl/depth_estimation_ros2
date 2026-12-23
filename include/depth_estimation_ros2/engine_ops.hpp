// Loading of libdepth_engine_ops.so (engine_ops/): the network's own CUDA kernels as TensorRT plugins. An engine with such nodes
// (models/*_ops.*) can only be loaded after this library; every other engine works without it.
#pragma once
#include <string>

namespace depth_estimation {

// Loads the library (once per process: it stays loaded, engines keep pointers into it). path "" = the environment variable
// DEPTH_ENGINE_OPS if it is set, else the folder of the running program. Returns "" or, in words for a log line, what went wrong.
std::string LoadEngineOps(const std::string& path = "");
// The version (engine_ops/ops_version.h) and the file of the loaded library; "" before a successful LoadEngineOps().
std::string EngineOpsVersion();
std::string EngineOpsFile();

}  // namespace depth_estimation
