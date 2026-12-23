# node SphTail, in 8-bit products: the refiner's input side (with the fusion of transformer and pyramid), the gated fusions and the level-0 residual blocks of its
# U-Net, the 1 x 1 branches of its residual blocks, its recurrent unit and its coarsest attention blocks, the last layers of the update heads; the verification
# stage with the up-sampling head; the residual blocks of the feature pyramid (levels 0 and 1)
list(APPEND OPS_SOURCES tail/tail_plugin.cpp)
foreach(unit 1 2 3 4 5 6 7 8 9 10 11 12 _sparse _sparse_rb)
  list(APPEND OPS_SOURCES tail/unit${unit}.cu)
  set_source_files_properties(tail/unit${unit}.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")   # (as the attention kernels)
endforeach()
# On an Orin (sm_87) all weights of these kernels lie in shared memory. Other GPUs allow a block less of it: there the weights pass through a small
# staging area, with the same results but slower
if(NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "87")
  foreach(unit 1 2 3 4 5 6 7 8 9 10 11 12 _sparse _sparse_rb)
    set_property(SOURCE tail/unit${unit}.cu APPEND PROPERTY COMPILE_DEFINITIONS ST_STAGE)
  endforeach()
endif()
