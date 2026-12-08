#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <rclcpp/rclcpp.hpp>

namespace dddmr_coop
{

inline constexpr std::array<const char *, 2> kRobots = {"diff_drive", "ackermann"};

inline bool isKnownRobot(const std::string & name)
{
  return name == kRobots[0] || name == kRobots[1];
}

inline std::string peerRobotOf(const std::string & name)
{
  return (name == kRobots[0]) ? kRobots[1] : kRobots[0];
}

inline rclcpp::QoS sensorQos()
{
  return rclcpp::QoS(rclcpp::KeepLast(2)).best_effort();
}

inline rclcpp::QoS stateQos()
{
  return rclcpp::QoS(rclcpp::KeepLast(1)).transient_local();
}

inline double monoNowSec()
{
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

inline double stampSec(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
}

inline bool changesTimeMode(
  rclcpp::Node & node, const std::vector<rclcpp::Parameter> & parameters)
{
  const bool current = node.get_parameter("use_sim_time").as_bool();
  for (const auto & param : parameters) {
    if (param.get_name() == "use_sim_time" &&
      param.get_type() == rclcpp::ParameterType::PARAMETER_BOOL &&
      param.as_bool() != current)
    {
      return true;
    }
  }
  return false;
}

inline bool fresh(
  rclcpp::Node & node,
  const builtin_interfaces::msg::Time & stamp,
  double timeout,
  double future = 0.15)
{
  if (stamp.sec < 0 || stamp.nanosec >= 1000000000U) {
    return false;
  }
  const double source = stampSec(stamp);
  const double now = static_cast<double>(node.get_clock()->now().nanoseconds()) * 1e-9;
  const double age = now - source;
  return source > 0.0 && -future <= age && age <= timeout;
}

inline std::optional<double> yawOf(const geometry_msgs::msg::Quaternion & q)
{
  const double norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (!std::isfinite(norm) || norm < 1e-8) {
    return std::nullopt;
  }
  const double x = q.x / norm;
  const double y = q.y / norm;
  const double z = q.z / norm;
  const double w = q.w / norm;
  return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

inline bool poseValid(const geometry_msgs::msg::Pose & pose)
{
  if (!yawOf(pose.orientation).has_value()) {
    return false;
  }
  const auto & p = pose.position;
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

inline double normalizeAngle(double angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

class RobotNode : public rclcpp::Node
{
public:
  explicit RobotNode(const std::string & name)
  : rclcpp::Node(name)
  {
    std::string ns = get_namespace();
    std::string stripped = ns;
    while (!stripped.empty() && stripped.front() == '/') {
      stripped.erase(stripped.begin());
    }
    while (!stripped.empty() && stripped.back() == '/') {
      stripped.pop_back();
    }
    robot_ = declare_parameter<std::string>("robot", stripped);
    if (!isKnownRobot(robot_) || ns != ("/" + robot_)) {
      throw std::invalid_argument("launch under /diff_drive or /ackermann");
    }
  }

protected:
  std::string robot_;
};

}  // namespace dddmr_coop
