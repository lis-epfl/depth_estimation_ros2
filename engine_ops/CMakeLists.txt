# libdepth_engine_ops.so: parts of the depth network as hand-written CUDA kernels inside TensorRT plugins (IPluginV3). The node, depth_offline and
# scripts/build_engine.py load the library before they load or build an engine whose graph contains these nodes (models/*_ops.*); its static
# constructors register the plugins with TensorRT. Every engine without such nodes works without the library.
#
# One folder per family of kernels; its sources.cmake appends the files to OPS_SOURCES and sets their compile options. ops_version.h
# holds the version that ties engines and graphs to the kernels.
set(OPS_SOURCES ops_info.cpp)
foreach(family match2 attention tail)
  include(${family}/sources.cmake)
endforeach()

# The kernels that are written for a fixed number of rows are compiled a second time for pictures of 576 rows (72 rows of cells, rows.h)
set(OPS_SOURCES_R72 ${OPS_SOURCES})
list(FILTER OPS_SOURCES_R72 INCLUDE REGEX "^(attention/attention_api|(attention|tail)/unit[0-9a-z_]+)\\.(cpp|cu)$")
add_library(depth_engine_ops_r72 OBJECT ${OPS_SOURCES_R72})
target_compile_definitions(depth_engine_ops_r72 PRIVATE DEPTH_OPS_ROWS=72)
set_target_properties(depth_engine_ops_r72 PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(depth_engine_ops_r72 SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

add_library(depth_engine_ops SHARED ${OPS_SOURCES} $<TARGET_OBJECTS:depth_engine_ops_r72>)
set_target_properties(depth_engine_ops PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})          # next to the programs, which look for it there
target_include_directories(depth_engine_ops SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(depth_engine_ops PRIVATE ${TENSORRT_LIBRARY})
target_link_options(depth_engine_ops PRIVATE -Wl,--no-undefined)
install(TARGETS depth_engine_ops DESTINATION lib/${PROJECT_NAME})
