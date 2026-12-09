cmake_minimum_required(VERSION 3.5)
project(local_planner)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(angles REQUIRED)
find_package(pluginlib REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(base_trajectory REQUIRED)
find_package(perception_3d REQUIRED)
find_package(mpc_critics REQUIRED)
find_package(trajectory_generators REQUIRED)
find_package(dddmr_sys_core REQUIRED)
find_package(dddmr_coop_msgs REQUIRED)

find_package(PCL REQUIRED)
find_package(Eigen3 REQUIRED)

# Optional CUDA backend. When nvcc is absent the always-built stub fails closed
# with an explicit error instead of silently executing the CPU path. CUDA
# floating point stays in double precision; -use_fast_math is never enabled.
option(MPPI_ENABLE_CUDA "Build the MPPI CUDA backend when nvcc is available" ON)
set(MPPI_CUDA_AVAILABLE FALSE)
if(MPPI_ENABLE_CUDA)
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
      find_program(_mppi_nvidia_smi nvidia-smi)
      if(_mppi_nvidia_smi)
        execute_process(
          COMMAND ${_mppi_nvidia_smi} --query-gpu=compute_cap --format=csv,noheader
          OUTPUT_VARIABLE _mppi_gpu_caps
          ERROR_QUIET
          RESULT_VARIABLE _mppi_smi_rc
          OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(_mppi_smi_rc EQUAL 0 AND _mppi_gpu_caps MATCHES "([0-9]+)\\.([0-9]+)")
          set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
        endif()
      endif()
      if(NOT CMAKE_CUDA_ARCHITECTURES)
        if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
          set(CMAKE_CUDA_ARCHITECTURES "87;110")
        else()
          set(CMAKE_CUDA_ARCHITECTURES 87)
        endif()
      endif()
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_FLAGS
      "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --ftz=false --prec-div=true --prec-sqrt=true -Xcompiler=-fno-fast-math")
    set(MPPI_CUDA_AVAILABLE TRUE)
    message(STATUS "MPPI CUDA backend enabled (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(STATUS "MPPI CUDA backend disabled: CUDAToolkit/nvcc not found; using fail-closed stub")
  endif()
else()
  message(STATUS "MPPI CUDA backend disabled by MPPI_ENABLE_CUDA=OFF; using fail-closed stub")
endif()

set(dependencies
  rclcpp
  rclcpp_action
  rclcpp_lifecycle
  rclcpp_components
  std_msgs
  std_srvs
  sensor_msgs
  visualization_msgs
  nav_msgs
  geometry_msgs
  builtin_interfaces
  message_filters
  tf2_ros
  tf2
  tf2_geometry_msgs
  tf2_eigen
  pluginlib
  pcl_conversions
  angles
  base_trajectory
  perception_3d
  mpc_critics
  trajectory_generators
  dddmr_sys_core
  dddmr_coop_msgs
)

include_directories(
  include
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${dddmr_sys_core_INCLUDE_DIRS}
)


function(enable_default_optimized_runtime target_name)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND
     NOT CMAKE_CONFIGURATION_TYPES AND
     NOT CMAKE_BUILD_TYPE)
    # Keep real-time targets optimized for the common colcon invocation while
    # preserving explicit Debug/Release and multi-config generator settings.
    target_compile_options(${target_name} PRIVATE -O2)
  endif()
endfunction()

set(MPPI_BACKEND_SOURCES src/mppi_cuda_backend_stub.cpp)
set(MPPI_CRITIC_SOURCES src/mppi_cuda_critics_stub.cpp)
set(MPPI_OBSTACLE_SOURCES src/mppi_cuda_obstacles_stub.cpp)
set(MPPI_GPU_LOCAL_GRID_SOURCES src/mppi_gpu_local_grid_stub.cpp)
if(MPPI_CUDA_AVAILABLE)
  set(MPPI_BACKEND_SOURCES src/mppi_cuda_backend.cu)
  set(MPPI_CRITIC_SOURCES src/mppi_cuda_critics.cu)
  set(MPPI_OBSTACLE_SOURCES src/mppi_cuda_obstacles.cu)
  set(MPPI_GPU_LOCAL_GRID_SOURCES src/mppi_gpu_local_grid.cu)
endif()

add_library(local_planner_mppi_controller SHARED
  src/mppi_critic_manager.cpp
  src/mppi_controller.cpp
  src/mppi_batch_core.cpp
  src/mppi_directed_retreat.cpp
  src/mppi_ackermann_reorientation.cpp
  src/mppi_obstacle_geometry.cpp
  src/mppi_tilted_plane.cpp
  src/mppi_planar_obstacles.cpp
  src/mppi_environment_backend.cpp
  src/mppi_measured_travel.cpp
  ${MPPI_BACKEND_SOURCES}
  ${MPPI_CRITIC_SOURCES}
  ${MPPI_OBSTACLE_SOURCES}
  ${MPPI_GPU_LOCAL_GRID_SOURCES}
)
target_include_directories(local_planner_mppi_controller PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(local_planner_mppi_controller
  ${PCL_LIBRARIES}
)
if(MPPI_CUDA_AVAILABLE)
  target_link_libraries(local_planner_mppi_controller CUDA::cudart)
  target_include_directories(local_planner_mppi_controller PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_definitions(local_planner_mppi_controller PRIVATE
    MPPI_CUDA_ENABLED=1)
endif()
ament_target_dependencies(local_planner_mppi_controller
  ${dependencies}
)
enable_default_optimized_runtime(local_planner_mppi_controller)

# local_planner
add_library(local_planner SHARED
  src/local_planner.cpp
  src/coop_inputs.cpp
  src/mppi_gpu_local_grid_ros.cpp
)
target_link_libraries(local_planner
  local_planner_mppi_controller
  ${PCL_LIBRARIES}
)
ament_target_dependencies(local_planner
  ${dependencies}
)
enable_default_optimized_runtime(local_planner)

#local_planner_node
add_executable(local_planner_node
  src/local_planner_node.cpp
)
target_link_libraries(local_planner_node 
  local_planner
)
ament_target_dependencies(local_planner_node
  ${dependencies}
)

#local_planner_play_ground_node
add_executable(local_planner_play_ground_node
  src/local_planner_play_ground_node.cpp
)
target_link_libraries(local_planner_play_ground_node 
  local_planner
)
ament_target_dependencies(local_planner_play_ground_node
  ${dependencies}
)

install(TARGETS
  local_planner_mppi_controller
  local_planner
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

#install node
install(TARGETS
  local_planner_node
  local_planner_play_ground_node
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include/
)

install(DIRECTORY
  launch
  config
  rviz
  DESTINATION share/${PROJECT_NAME}/
)

# Install Python executables
install(PROGRAMS
  #script/example_client.py
  DESTINATION lib/${PROJECT_NAME}
)


ament_export_include_directories(include)
ament_export_libraries(local_planner_mppi_controller local_planner)
ament_export_dependencies(${dependencies})
ament_package()
