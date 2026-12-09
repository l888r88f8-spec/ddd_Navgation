cmake_minimum_required(VERSION 3.5)
project(tare_exploration)

if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(PCL REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(message_filters REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(dddmr_sys_core REQUIRED)

include_directories(
  include
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)

# --- TARE Planner libraries ---
set(tare_ros_deps
  rclcpp
  std_msgs
  nav_msgs
  geometry_msgs
  sensor_msgs
  visualization_msgs
  tf2_ros
  tf2_geometry_msgs
  tf2
  pcl_conversions
  message_filters
)

add_library(lidar_model src/tare_planner/lidar_model/lidar_model.cpp)
ament_target_dependencies(lidar_model ${tare_ros_deps})

add_library(graph src/tare_planner/graph/graph.cpp)
ament_target_dependencies(graph ${tare_ros_deps})

add_library(misc_utils src/tare_planner/utils/misc_utils.cpp)
ament_target_dependencies(misc_utils ${tare_ros_deps})

add_library(pointcloud_utils src/tare_planner/utils/pointcloud_utils.cpp)
ament_target_dependencies(pointcloud_utils ${tare_ros_deps})

add_library(tsp_solver src/tare_planner/tsp_solver/tsp_solver.cpp)
ament_target_dependencies(tsp_solver ${tare_ros_deps})

add_library(viewpoint src/tare_planner/viewpoint/viewpoint.cpp)
ament_target_dependencies(viewpoint ${tare_ros_deps})
target_link_libraries(viewpoint lidar_model)

add_library(rolling_grid src/tare_planner/rolling_grid/rolling_grid.cpp)
ament_target_dependencies(rolling_grid ${tare_ros_deps})
target_link_libraries(rolling_grid misc_utils pointcloud_utils)

add_library(rolling_occupancy_grid src/tare_planner/rolling_occupancy_grid/rolling_occupancy_grid.cpp)
ament_target_dependencies(rolling_occupancy_grid ${tare_ros_deps})

add_library(pointcloud_manager src/tare_planner/pointcloud_manager/pointcloud_manager.cpp)
ament_target_dependencies(pointcloud_manager ${tare_ros_deps})

add_library(exploration_path src/tare_planner/exploration_path/exploration_path.cpp)
ament_target_dependencies(exploration_path ${tare_ros_deps})
target_link_libraries(exploration_path ${PCL_LIBRARIES})

add_library(tare_visualizer src/tare_planner/tare_visualizer/tare_visualizer.cpp)
ament_target_dependencies(tare_visualizer ${tare_ros_deps})
target_link_libraries(tare_visualizer ${PCL_LIBRARIES})

add_library(viewpoint_manager src/tare_planner/viewpoint_manager/viewpoint_manager.cpp)
ament_target_dependencies(viewpoint_manager ${tare_ros_deps})
target_link_libraries(viewpoint_manager rolling_grid viewpoint grid_world)

add_library(keypose_graph src/tare_planner/keypose_graph/keypose_graph.cpp)
ament_target_dependencies(keypose_graph ${tare_ros_deps})
target_link_libraries(keypose_graph ${PCL_LIBRARIES} viewpoint_manager)

add_library(grid_world src/tare_planner/grid_world/grid_world.cpp)
ament_target_dependencies(grid_world ${tare_ros_deps})
target_link_libraries(grid_world viewpoint_manager tsp_solver keypose_graph exploration_path)

add_library(local_coverage_planner src/tare_planner/local_coverage_planner/local_coverage_planner.cpp)
ament_target_dependencies(local_coverage_planner ${tare_ros_deps})
target_link_libraries(local_coverage_planner viewpoint_manager)

add_library(planning_env src/tare_planner/planning_env/planning_env.cpp)
ament_target_dependencies(planning_env ${tare_ros_deps})
target_link_libraries(planning_env ${PCL_LIBRARIES} rolling_occupancy_grid)

add_library(sensor_coverage_planner_ground src/tare_planner/sensor_coverage_planner/sensor_coverage_planner_ground.cpp)
ament_target_dependencies(sensor_coverage_planner_ground ${tare_ros_deps})
target_link_libraries(sensor_coverage_planner_ground
  graph
  planning_env
  keypose_graph
  viewpoint_manager
  pointcloud_manager
  grid_world
  local_coverage_planner
  tare_visualizer
)

# --- Executables ---
add_executable(navigationBoundary src/tare_planner/navigation_boundary_publisher/navigationBoundary.cpp)
ament_target_dependencies(navigationBoundary ${tare_ros_deps})
target_link_libraries(navigationBoundary ${PCL_LIBRARIES})

add_executable(tare_planner_node src/tare_planner/tare_planner_node/tare_planner_node.cpp)
ament_target_dependencies(tare_planner_node ${tare_ros_deps})
target_link_libraries(tare_planner_node sensor_coverage_planner_ground)

add_executable(terrainAnalysis src/terrain_analysis/terrainAnalysis.cpp)
ament_target_dependencies(terrainAnalysis ${tare_ros_deps})
target_link_libraries(terrainAnalysis ${PCL_LIBRARIES})

add_executable(terrainAnalysisExt src/terrain_analysis_ext/terrainAnalysisExt.cpp)
ament_target_dependencies(terrainAnalysisExt ${tare_ros_deps})
target_link_libraries(terrainAnalysisExt ${PCL_LIBRARIES})

add_executable(tare_to_p2p_bridge src/tare_to_p2p_bridge.cpp)
ament_target_dependencies(tare_to_p2p_bridge
  rclcpp
  rclcpp_action
  dddmr_sys_core
  geometry_msgs
  nav_msgs
  std_msgs
)

install(TARGETS
  navigationBoundary
  tare_planner_node
  terrainAnalysis
  terrainAnalysisExt
  tare_to_p2p_bridge
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  include/
  DESTINATION include/
)

install(DIRECTORY
  launch
  config
  rviz
  DESTINATION share/${PROJECT_NAME}/
)

ament_package()
