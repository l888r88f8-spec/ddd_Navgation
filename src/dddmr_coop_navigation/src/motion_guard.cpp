#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <action_msgs/msg/goal_status.hpp>
#include <action_msgs/msg/goal_status_array.hpp>
#include <action_msgs/srv/cancel_goal.hpp>
#include <dddmr_coop_msgs/msg/coop_role_command.hpp>
#include <dddmr_coop_msgs/msg/motion_state.hpp>
#include <dddmr_coop_msgs/msg/process_status.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/set_bool.hpp>

#include "coop_common.hpp"

namespace dddmr_coop
{

class MotionGuard : public RobotNode
{
public:
  MotionGuard()
  : RobotNode("motion_guard")
  {
    lease_timeout_ = declare_parameter<double>("lease_timeout_sec", 0.6);
    command_timeout_ = declare_parameter<double>("command_timeout_sec", 0.35);
    odom_timeout_ = declare_parameter<double>("odom_timeout_sec", 0.5);
    stop_speed_ = declare_parameter<double>("stop_speed", 0.035);
    if (!positiveFinite(lease_timeout_) || !positiveFinite(command_timeout_) ||
      !positiveFinite(odom_timeout_) || !positiveFinite(stop_speed_))
    {
      throw std::invalid_argument("invalid motion guard timing or stop threshold");
    }
    manual_max_speed_ = declare_parameter<double>("manual_max_speed", 0.5);
    manual_max_yaw_ = declare_parameter<double>("manual_max_yaw_rate", 0.8);
    if (!positiveFinite(manual_max_speed_) || !positiveFinite(manual_max_yaw_)) {
      throw std::invalid_argument("invalid manual command limits");
    }

    output_pub_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 1);
    state_pub_ = create_publisher<dddmr_coop_msgs::msg::MotionState>(
      "coop/motion_state", sensorQos());

    role_sub_ = create_subscription<dddmr_coop_msgs::msg::CoopRoleCommand>(
      "coop/assist_command", 5,
      std::bind(&MotionGuard::receiveRole, this, std::placeholders::_1));
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "odom", sensorQos(),
      std::bind(&MotionGuard::receiveOdom, this, std::placeholders::_1));
    process_status_sub_ = create_subscription<dddmr_coop_msgs::msg::ProcessStatus>(
      "process_agent/status", stateQos(),
      std::bind(&MotionGuard::receiveProcessStatus, this, std::placeholders::_1));
    action_status_sub_ = create_subscription<action_msgs::msg::GoalStatusArray>(
      "p2p_move_base/_action/status", stateQos(),
      std::bind(&MotionGuard::onActionStatus, this, std::placeholders::_1));
    cancel_goal_client_ = create_client<action_msgs::srv::CancelGoal>(
      "p2p_move_base/_action/cancel_goal");
    nav_cmd_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      "coop/cmd_vel_nav", sensorQos(),
      [this](const geometry_msgs::msg::Twist::ConstSharedPtr & msg) {
        onCommand(false, *msg);
      });
    manual_cmd_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      "coop/cmd_vel_manual", sensorQos(),
      [this](const geometry_msgs::msg::Twist::ConstSharedPtr & msg) {
        onCommand(true, *msg);
      });
    manual_nav_srv_ = create_service<std_srvs::srv::SetBool>(
      "coop/manual_navigation",
      std::bind(
        &MotionGuard::onSetManualNav, this,
        std::placeholders::_1, std::placeholders::_2));

    timer_ = create_wall_timer(
      std::chrono::milliseconds(50),
      std::bind(&MotionGuard::tick, this));
    param_cb_handle_ = add_on_set_parameters_callback(
      std::bind(&MotionGuard::checkTimeMode, this, std::placeholders::_1));
  }

  void publishStopOnShutdown()
  {
    if (rclcpp::ok()) {
      output_pub_->publish(geometry_msgs::msg::Twist{});
    }
  }

private:
  static bool positiveFinite(double value)
  {
    return std::isfinite(value) && value > 0.0;
  }

  struct TimedTwist
  {
    TimedTwist() = default;
    bool valid{false};
    geometry_msgs::msg::Twist msg;
    double received{-std::numeric_limits<double>::infinity()};
  };

  void resetCommands()
  {
    nav_cmd_ = TimedTwist{};
    manual_cmd_ = TimedTwist{};
  }

  bool explorationActive(double now) const
  {
    return exploration_running_ && (now - process_status_at_ <= 3.0);
  }

  bool canMove(double now) const
  {
    return !locked_ && (now - last_role_ <= lease_timeout_) &&
           (now - odom_at_ <= odom_timeout_);
  }

  bool measuredStop(double now) const
  {
    return (now - odom_at_ <= odom_timeout_) &&
           quiet_since_.has_value() &&
           (now - *quiet_since_ >= 0.25);
  }

  rcl_interfaces::msg::SetParametersResult checkTimeMode(
    const std::vector<rclcpp::Parameter> & parameters)
  {
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;
    if (changesTimeMode(*this, parameters)) {
      const double now = monoNowSec();
      const bool manual_active = manual_cmd_.valid &&
        (now - manual_cmd_.received <= command_timeout_) &&
        (manual_cmd_.msg.linear.x != 0.0 || manual_cmd_.msg.angular.z != 0.0);
      if (goal_active_ || manual_nav_ || explorationActive(now) ||
        (canMove(now) &&
         (role_ == dddmr_coop_msgs::msg::CoopRoleCommand::NORMAL_TASK || manual_active)))
      {
        res.successful = false;
        res.reason = "请先停止此车的运动指令";
        return res;
      }
      last_role_ = -std::numeric_limits<double>::infinity();
      last_stamp_ = -std::numeric_limits<double>::infinity();
      odom_at_ = -std::numeric_limits<double>::infinity();
      quiet_since_.reset();
      resetCommands();
    }
    return res;
  }

  void receiveRole(const dddmr_coop_msgs::msg::CoopRoleCommand::ConstSharedPtr & msg)
  {
    using Role = dddmr_coop_msgs::msg::CoopRoleCommand;
    if (msg->authority_id == 0 || !fresh(*this, msg->stamp, lease_timeout_) ||
      (msg->role != Role::IDLE && msg->role != Role::NORMAL_TASK &&
       msg->role != Role::DEGRADED_STOP))
    {
      return;
    }
    const double stamp = stampSec(msg->stamp);
    if (msg->authority_id != authority_) {
      if (authority_ != 0 || msg->role == Role::NORMAL_TASK) {
        locked_ = true;
        manual_nav_ = false;
      }
      authority_ = msg->authority_id;
      lease_ = 0;
      resetCommands();
    } else if (stamp < last_stamp_ || msg->lease_id < lease_ ||
      (stamp == last_stamp_ && msg->role == role_ &&
       msg->lease_id == lease_ && !msg->recover))
    {
      return;
    }

    if (msg->role != role_ || msg->lease_id != lease_) {
      resetCommands();
      if (msg->role != Role::IDLE) {
        manual_nav_ = false;
      }
    }
    role_ = msg->role;
    lease_ = msg->lease_id;
    const double now = monoNowSec();
    last_role_ = now;
    last_stamp_ = stamp;
    if (msg->role == Role::DEGRADED_STOP) {
      locked_ = true;
      manual_nav_ = false;
    } else if (msg->recover && msg->role == Role::IDLE && measuredStop(now) && !goal_active_) {
      locked_ = false;
    }
  }

  void receiveOdom(const nav_msgs::msg::Odometry::ConstSharedPtr & msg)
  {
    if (!fresh(*this, msg->header.stamp, odom_timeout_)) {
      return;
    }
    const auto & lin = msg->twist.twist.linear;
    const auto & ang = msg->twist.twist.angular;
    if (!std::isfinite(lin.x) || !std::isfinite(lin.y) || !std::isfinite(ang.z)) {
      odom_at_ = -std::numeric_limits<double>::infinity();
      quiet_since_.reset();
      resetCommands();
      return;
    }
    const double now = monoNowSec();
    odom_at_ = now;
    if (std::hypot(lin.x, lin.y) <= stop_speed_ && std::abs(ang.z) <= stop_speed_) {
      if (!quiet_since_.has_value()) {
        quiet_since_ = now;
      }
    } else {
      quiet_since_.reset();
    }
  }

  void onActionStatus(const action_msgs::msg::GoalStatusArray::ConstSharedPtr & msg)
  {
    using GS = action_msgs::msg::GoalStatus;
    goal_active_ = std::any_of(
      msg->status_list.begin(), msg->status_list.end(), [](const auto & goal) {
        return goal.status == GS::STATUS_ACCEPTED ||
               goal.status == GS::STATUS_EXECUTING ||
               goal.status == GS::STATUS_CANCELING;
      });
    if (manual_nav_ && goal_active_) {
      manual_goal_seen_ = true;
    }
    if (manual_goal_seen_ && !goal_active_) {
      manual_nav_ = false;
      manual_goal_seen_ = false;
      nav_cmd_ = TimedTwist{};
    }
  }

  void onSetManualNav(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response)
  {
    const double now = monoNowSec();
    if (!request->data) {
      manual_nav_ = false;
      manual_goal_seen_ = false;
      nav_cmd_ = TimedTwist{};
      response->success = true;
    } else if (canMove(now) && role_ == dddmr_coop_msgs::msg::CoopRoleCommand::IDLE &&
      measuredStop(now) && !goal_active_ && !manual_nav_)
    {
      manual_nav_ = true;
      response->success = true;
      manual_goal_seen_ = goal_active_;
      manual_goal_deadline_ = now + 2.0;
      resetCommands();
    } else {
      response->success = false;
      response->message = "vehicle is not ready for manual navigation";
    }
  }

  void receiveProcessStatus(const dddmr_coop_msgs::msg::ProcessStatus::ConstSharedPtr & msg)
  {
    if (msg->robot_id != robot_) {
      return;
    }
    process_status_at_ = monoNowSec();
    exploration_running_ = std::any_of(
      msg->targets.begin(), msg->targets.end(), [](const auto & item) {
        return item.target == "exploration" && item.running;
      });
  }

  void onCommand(bool is_manual, geometry_msgs::msg::Twist msg)
  {
    TimedTwist & slot = is_manual ? manual_cmd_ : nav_cmd_;
    if (!std::isfinite(msg.linear.x) || !std::isfinite(msg.linear.y) ||
      !std::isfinite(msg.linear.z) || !std::isfinite(msg.angular.x) ||
      !std::isfinite(msg.angular.y) || !std::isfinite(msg.angular.z))
    {
      slot = TimedTwist{};
      return;
    }
    const double now = monoNowSec();
    if (is_manual) {
      const bool already_manual = manual_cmd_.valid &&
        (now - manual_cmd_.received <= command_timeout_) &&
        (manual_cmd_.msg.linear.x != 0.0 || manual_cmd_.msg.angular.z != 0.0);
      if (role_ != dddmr_coop_msgs::msg::CoopRoleCommand::IDLE || manual_nav_ || goal_active_ ||
        (!measuredStop(now) && !already_manual))
      {
        return;
      }
      msg.linear.x = std::clamp(msg.linear.x, -manual_max_speed_, manual_max_speed_);
      msg.angular.z = std::clamp(msg.angular.z, -manual_max_yaw_, manual_max_yaw_);
      msg.linear.y = 0.0;
      msg.linear.z = 0.0;
      msg.angular.x = 0.0;
      msg.angular.y = 0.0;
    }
    slot.valid = true;
    slot.msg = msg;
    slot.received = now;
  }

  void tick()
  {
    using Role = dddmr_coop_msgs::msg::CoopRoleCommand;
    const double now = monoNowSec();
    if (goal_active_ && count_publishers("p2p_move_base/_action/status") == 0) {
      onActionStatus(std::make_shared<action_msgs::msg::GoalStatusArray>());
    }
    if (last_stamp_ > -std::numeric_limits<double>::infinity() && !locked_ &&
      (now - last_role_ > lease_timeout_))
    {
      locked_ = true;
      manual_nav_ = false;
      resetCommands();
    }
    if (manual_nav_ && !manual_goal_seen_ && now > manual_goal_deadline_) {
      manual_nav_ = false;
    }

    const bool nav = canMove(now) && (
      role_ == Role::NORMAL_TASK ||
      manual_nav_ ||
      (role_ == Role::IDLE && explorationActive(now)));
    const bool manual = canMove(now) && role_ == Role::IDLE && !nav && !goal_active_;

    const TimedTwist & slot = nav ? nav_cmd_ : manual_cmd_;
    const bool available = slot.valid && (now - slot.received <= command_timeout_);
    geometry_msgs::msg::Twist command;
    if (available && (nav || manual)) {
      command = slot.msg;
    }
    const bool manual_active = manual && available &&
      (command.linear.x != 0.0 || command.angular.z != 0.0);

    output_pub_->publish(command);

    dddmr_coop_msgs::msg::MotionState st;
    st.stamp = get_clock()->now();
    st.authority_id = authority_;
    st.lease_id = lease_;
    st.locked = locked_;
    st.stopped = measuredStop(now) && !manual_active;
    st.nav_permitted = nav;
    st.manual_active = manual_active;
    state_pub_->publish(st);

    if (locked_ && goal_active_ && (now - last_cancel_ >= 0.5) &&
      cancel_goal_client_->service_is_ready())
    {
      cancel_goal_client_->async_send_request(
        std::make_shared<action_msgs::srv::CancelGoal::Request>());
      last_cancel_ = now;
    }
  }

  double lease_timeout_{0.6};
  double command_timeout_{0.35};
  double odom_timeout_{0.5};
  double stop_speed_{0.035};
  double manual_max_speed_{0.5};
  double manual_max_yaw_{0.8};

  std::uint64_t authority_{0};
  std::uint64_t lease_{0};
  std::uint8_t role_{dddmr_coop_msgs::msg::CoopRoleCommand::IDLE};
  double last_role_{-std::numeric_limits<double>::infinity()};
  double last_stamp_{-std::numeric_limits<double>::infinity()};
  bool locked_{false};
  std::optional<double> quiet_since_;
  double odom_at_{-std::numeric_limits<double>::infinity()};
  TimedTwist nav_cmd_;
  TimedTwist manual_cmd_;
  bool goal_active_{false};
  double last_cancel_{-std::numeric_limits<double>::infinity()};
  bool manual_nav_{false};
  double manual_goal_deadline_{-std::numeric_limits<double>::infinity()};
  bool manual_goal_seen_{false};
  bool exploration_running_{false};
  double process_status_at_{-std::numeric_limits<double>::infinity()};

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr output_pub_;
  rclcpp::Publisher<dddmr_coop_msgs::msg::MotionState>::SharedPtr state_pub_;
  rclcpp::Subscription<dddmr_coop_msgs::msg::CoopRoleCommand>::SharedPtr role_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<dddmr_coop_msgs::msg::ProcessStatus>::SharedPtr process_status_sub_;
  rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr action_status_sub_;
  rclcpp::Client<action_msgs::srv::CancelGoal>::SharedPtr cancel_goal_client_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr nav_cmd_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr manual_cmd_sub_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr manual_nav_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;
};

}  // namespace dddmr_coop

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<dddmr_coop::MotionGuard>();
  rclcpp::spin(node);
  node->publishStopOnShutdown();
  rclcpp::shutdown();
  return 0;
}
