cmake_minimum_required(VERSION 3.16)
project(dddmr_coop_navigation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(action_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(dddmr_coop_msgs REQUIRED)
find_package(dddmr_sys_core REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_ros REQUIRED)

add_executable(motion_guard src/motion_guard.cpp)
ament_target_dependencies(motion_guard
  action_msgs
  builtin_interfaces
  dddmr_coop_msgs
  geometry_msgs
  nav_msgs
  rcl_interfaces
  rclcpp
  std_srvs
)

add_executable(peer_obstacle_bridge src/peer_obstacle_bridge.cpp)
ament_target_dependencies(peer_obstacle_bridge
  builtin_interfaces
  geometry_msgs
  nav_msgs
  rclcpp
  sensor_msgs
  std_msgs
  tf2_ros
)

add_executable(coop_mission_coordinator src/coordinator.cpp)
ament_target_dependencies(coop_mission_coordinator
  action_msgs
  builtin_interfaces
  dddmr_coop_msgs
  dddmr_sys_core
  geometry_msgs
  nav_msgs
  rcl_interfaces
  rclcpp
  rclcpp_action
  tf2_ros
)

add_executable(process_agent src/process_agent.cpp)
ament_target_dependencies(process_agent
  builtin_interfaces
  dddmr_coop_msgs
  rcl_interfaces
  rclcpp
)
target_link_libraries(process_agent nlohmann_json::nlohmann_json pthread)

add_executable(fault_injector src/fault_injector.cpp)
ament_target_dependencies(fault_injector
  nav_msgs
  rcl_interfaces
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
)
target_link_libraries(fault_injector nlohmann_json::nlohmann_json)

install(TARGETS
  motion_guard
  peer_obstacle_bridge
  coop_mission_coordinator
  process_agent
  fault_injector
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/coop_eval_recorder.py
  scripts/coop_eval_batch.py
  scripts/coop_frontier_coordinator.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
