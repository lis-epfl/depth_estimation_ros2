cmake_minimum_required(VERSION 3.16)
# nvcc is often not on PATH in non-interactive shells (e.g. a build started by ansible): use the standard JetPack / CUDA location
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  find_program(_nvcc_on_path nvcc)
  if(NOT _nvcc_on_path AND EXISTS /usr/local/cuda/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
  endif()
endif()
project(depth_estimation_ros2 LANGUAGES C CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(yaml-cpp REQUIRED)
# The CUDA runtime of the same toolkit as the CUDA compiler (a machine may have several CUDA versions installed)
if(NOT CUDAToolkit_ROOT)
  get_filename_component(_nvcc_dir "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  get_filename_component(CUDAToolkit_ROOT "${_nvcc_dir}" DIRECTORY)
endif()
find_package(CUDAToolkit REQUIRED)
message(STATUS "CUDA runtime: ${CUDA_cudart_LIBRARY} (toolkit ${CUDAToolkit_VERSION})")

# TensorRT (part of JetPack). Elsewhere: -DTENSORRT_ROOT=/path/with/include/NvInfer.h and lib/libnvinfer.so
find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT} $ENV{TENSORRT_ROOT} PATH_SUFFIXES include)
find_library(TENSORRT_LIBRARY NAMES nvinfer nvinfer_10 HINTS ${TENSORRT_ROOT} $ENV{TENSORRT_ROOT} PATH_SUFFIXES lib lib64)
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
  message(FATAL_ERROR "TensorRT not found (NvInfer.h / libnvinfer). On a Jetson install nvidia-jetpack; elsewhere set TENSORRT_ROOT.")
endif()
message(STATUS "TensorRT: ${TENSORRT_LIBRARY} (${TENSORRT_INCLUDE_DIR})")

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/GetCameraInfo.srv"
  "msg/CameraInfo.msg"
  DEPENDENCIES geometry_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")

# The kernels rely on IEEE division / rounding: never build them with fast math. Jetson Orin = sm_87; other GPUs: native.
# Never define FRF_DEBUG_ENV (or FRF_S2D_TIMING) here: debug switches of the test libraries (include/depth_estimation_ros2/fine_refine.h).
if(NOT CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(CMAKE_CUDA_ARCHITECTURES 87)
  else()
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
endif()

add_library(f7_depth STATIC
  src/sph_fused.cu
  src/fine_refine.cu
  src/fine_refine_lat.cu
  src/fine_refine256.cu
  src/direct_stages.cu
  src/pair_align.cu
  src/stem_kernel.cu
  src/second_look.cu
  src/side_choice.cu
  src/band_stop.cu
  src/fisheye_pieces.cu
  src/hx_pool.cu
  src/f7_pipeline.cpp
  src/fast_jpeg.cpp
  src/engine_ops.cpp
  src/rig_calibration.cpp
  src/calibration_watch.cpp
)
set_target_properties(f7_depth PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
target_compile_options(f7_depth PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
target_include_directories(f7_depth PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(f7_depth SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS} ${TENSORRT_INCLUDE_DIR})
target_link_libraries(f7_depth PUBLIC ${OpenCV_LIBS} yaml-cpp ${TENSORRT_LIBRARY} CUDA::cudart ${CMAKE_DL_LIBS})

# The kernels of the fast engine (parameter fast_engine) in a library of TensorRT plugins. The programs load it at run time, so a package built
# with -DBUILD_ENGINE_OPS=OFF works too, with the standard engines only.
option(BUILD_ENGINE_OPS "Build libdepth_engine_ops.so, the TensorRT plugins of the fast engine" ON)
if(BUILD_ENGINE_OPS)
  add_subdirectory(engine_ops)
endif()

add_executable(depth_offline src/tools/depth_offline.cpp)
target_link_libraries(depth_offline f7_depth)

add_executable(depth_estimation_node
  src/depth_estimation_node.cpp
  src/depth_estimation.cpp
)
ament_target_dependencies(depth_estimation_node rclcpp rcl_interfaces sensor_msgs geometry_msgs diagnostic_msgs tf2_msgs std_msgs ament_index_cpp)
target_link_libraries(depth_estimation_node f7_depth ${cpp_typesupport_target})
add_dependencies(depth_estimation_node ${PROJECT_NAME})

# The calibration alarm against known truth (no camera, no GPU): calibration_watch_test config/calibration/example_kalibr_imucam_chain.yaml /tmp
option(BUILD_CALIBRATION_WATCH_TEST "Build calibration_watch_test" OFF)
if(BUILD_CALIBRATION_WATCH_TEST)
  add_executable(calibration_watch_test test/calibration_watch_test.cpp)
  target_link_libraries(calibration_watch_test f7_depth)
endif()

# The rule of max_rate_auto against simulated map builders (no ROS, no GPU): map_pace_test
option(BUILD_MAP_PACE_TEST "Build map_pace_test" OFF)
if(BUILD_MAP_PACE_TEST)
  add_executable(map_pace_test test/map_pace_test.cpp)
  target_include_directories(map_pace_test PRIVATE include)
endif()

# The rule of wait_for_pose against simulated poses (no ROS, no GPU): pose_wait_test
option(BUILD_POSE_WAIT_TEST "Build pose_wait_test" OFF)
if(BUILD_POSE_WAIT_TEST)
  add_executable(pose_wait_test test/pose_wait_test.cpp)
  target_include_directories(pose_wait_test PRIVATE include)
endif()

# The cloud rule of network f10 on made-up windows (no ROS, no GPU): sure_or_safe_test
option(BUILD_SURE_OR_SAFE_TEST "Build sure_or_safe_test" OFF)
if(BUILD_SURE_OR_SAFE_TEST)
  add_executable(sure_or_safe_test test/sure_or_safe_test.cpp)
  target_include_directories(sure_or_safe_test PRIVATE include ${OpenCV_INCLUDE_DIRS})
endif()

# The cloud for a map of voxels against a model of the fleet's map builder (no ROS, no GPU): map_cloud_test; the poses it is sorted with: pose_store_test; the drones that are
# taken out, against the map builder's own rule: tracked_drones_test
option(BUILD_MAP_CLOUD_TEST "Build map_cloud_test, pose_store_test and tracked_drones_test" OFF)
if(BUILD_MAP_CLOUD_TEST)
  foreach(name map_cloud_test pose_store_test tracked_drones_test)
    add_executable(${name} test/${name}.cpp)
    target_include_directories(${name} PRIVATE include)
  endforeach()
endif()

add_executable(fake_cameras src/tools/fake_cameras.cpp)
ament_target_dependencies(fake_cameras rclcpp sensor_msgs)
target_link_libraries(fake_cameras ${OpenCV_LIBS})
target_include_directories(fake_cameras SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})

install(TARGETS depth_estimation_node depth_offline fake_cameras DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config models DESTINATION share/${PROJECT_NAME})
install(PROGRAMS
  scripts/download_models.py
  scripts/build_engine.py
  scripts/make_body_masks.py
  scripts/measure_body_turn.py
  scripts/export_refine.py
  scripts/export_protect.py
  scripts/export_side.py
  scripts/obstacle_check.sh
  scripts/obstacle_map_rays.py
  scripts/obstacle_map_sequence.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
