cmake_minimum_required(VERSION 3.16)
project(multilayer_exploration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(dddmr_sys_core REQUIRED)

# Locate grid_global_planner's ROS-independent terrain core directly so we do
# not pull transitive PCL/VTK/rosidl bloat into multilayer_exploration_core.
find_path(GRID_GLOBAL_PLANNER_INCLUDE_DIR
  NAMES grid_global_planner/map_snapshot.h
  PATHS
    "${CMAKE_PREFIX_PATH}"
  PATH_SUFFIXES include
  REQUIRED
)
find_library(GRID_TERRAIN_CORE_LIBRARY
  NAMES grid_terrain_core
  PATHS
    "${CMAKE_PREFIX_PATH}"
  PATH_SUFFIXES lib
  REQUIRED
)

add_library(multilayer_exploration_core SHARED
  src/polar_ground_segmentation.cpp
  src/multilayer_submap_manager.cpp
  src/voxel_occupancy_submap_manager.cpp
  src/traversable_frontier_explorer.cpp
)
target_include_directories(multilayer_exploration_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
  ${GRID_GLOBAL_PLANNER_INCLUDE_DIR}
)
target_link_libraries(multilayer_exploration_core PUBLIC
  Eigen3::Eigen
  ${GRID_TERRAIN_CORE_LIBRARY}
  Threads::Threads
)
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
  target_link_libraries(multilayer_exploration_core PUBLIC CUDA::cudart)
endif()

add_executable(multilayer_explorer_node
  src/multilayer_explorer_node.cpp
)
target_link_libraries(multilayer_explorer_node
  multilayer_exploration_core
)
ament_target_dependencies(multilayer_explorer_node
  rclcpp
  rclcpp_action
  sensor_msgs
  nav_msgs
  geometry_msgs
  std_msgs
  visualization_msgs
  tf2_ros
  dddmr_sys_core
)

install(TARGETS
  multilayer_exploration_core
  EXPORT export_multilayer_exploration_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS
  multilayer_explorer_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include/
)

install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_phase1_submap_mapping
    test/test_phase1_submap_mapping.cpp
  )
  if(TARGET test_phase1_submap_mapping)
    target_link_libraries(test_phase1_submap_mapping
      multilayer_exploration_core
    )
  endif()

  ament_add_gtest(test_phase2_online_grid_integration
    test/test_phase2_online_grid_integration.cpp
  )
  if(TARGET test_phase2_online_grid_integration)
    target_link_libraries(test_phase2_online_grid_integration
      multilayer_exploration_core
    )
  endif()

  ament_add_gtest(test_phase3_frontier_explorer
    test/test_phase3_frontier_explorer.cpp
  )
  if(TARGET test_phase3_frontier_explorer)
    target_link_libraries(test_phase3_frontier_explorer
      multilayer_exploration_core
    )
  endif()

  ament_add_gtest(test_voxel_occupancy_submap
    test/test_voxel_occupancy_submap.cpp
  )
  if(TARGET test_voxel_occupancy_submap)
    target_link_libraries(test_voxel_occupancy_submap
      multilayer_exploration_core
    )
  endif()
endif()

ament_export_include_directories(include)
ament_export_libraries(multilayer_exploration_core)
ament_export_targets(export_multilayer_exploration_core)
ament_export_dependencies(Eigen3)

ament_package()
