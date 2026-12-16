#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <action_msgs/msg/goal_status.hpp>
#include <dddmr_coop_msgs/msg/coop_role_command.hpp>
#include <dddmr_coop_msgs/msg/mission_state.hpp>
#include <dddmr_coop_msgs/msg/mission_task.hpp>
#include <dddmr_coop_msgs/msg/motion_state.hpp>
#include <dddmr_coop_msgs/msg/mppi_safety_scale.hpp>
#include <dddmr_coop_msgs/msg/robot_health_status.hpp>
#include <dddmr_coop_msgs/msg/robot_summary.hpp>
#include <dddmr_coop_msgs/srv/mission_control.hpp>
#include <dddmr_coop_msgs/srv/set_mission.hpp>
#include <dddmr_sys_core/action/p_to_p_move_base.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "coop_common.hpp"
#include "mission.hpp"

namespace dddmr_coop
{

class Coordinator : public rclcpp::Node
{
public:
  using PToPMoveBase = dddmr_sys_core::action::PToPMoveBase;
  using GoalHandle = rclcpp_action::ClientGoalHandle<PToPMoveBase>;

  Coordinator()
  : rclcpp::Node("coop_mission_coordinator")
  {
    timeout_ = declare_parameter<double>("comms_timeout_sec", 3.0);
    skew_warn_ = declare_parameter<double>("clock_skew_warn_sec", 0.15);
    if (!std::isfinite(timeout_) || timeout_ <= 0.0 ||
      !std::isfinite(skew_warn_) || skew_warn_ <= 0.0)
    {
      throw std::invalid_argument("invalid mission timing parameters");
    }
    force_stop_ = declare_parameter<bool>("publish_force_stop", true);
    use_tf_fallback_ = declare_parameter<bool>("use_tf_fallback", false);

    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<std::uint64_t> dist(1ULL, (1ULL << 63) - 1ULL);
    authority_ = dist(gen);

    if (use_tf_fallback_) {
      tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
    }

    for (const char * cname : kRobots) {
      const std::string name(cname);
      vehicles_[name] = Vehicle{};
      const std::string prefix = "/" + name;
      action_clients_[name] = rclcpp_action::create_client<PToPMoveBase>(
        this, prefix + "/p2p_move_base");
      role_pubs_[name] = create_publisher<dddmr_coop_msgs::msg::CoopRoleCommand>(
        prefix + "/coop/assist_command", 5);
      scale_pubs_[name] = create_publisher<dddmr_coop_msgs::msg::MppiSafetyScale>(
        prefix + "/coop/mppi_safety_scale", 5);
      odom_subs_.push_back(create_subscription<nav_msgs::msg::Odometry>(
        prefix + "/localization/odometry", sensorQos(),
        [this, name](const nav_msgs::msg::Odometry::ConstSharedPtr & msg) {
          vehicles_[name].odom = msg;
        }));
      health_subs_.push_back(create_subscription<dddmr_coop_msgs::msg::RobotHealthStatus>(
        prefix + "/coop/health_status", sensorQos(),
        [this, name](const dddmr_coop_msgs::msg::RobotHealthStatus::ConstSharedPtr & msg) {
          if (msg->robot_id == name) {
            vehicles_[name].health = msg;
          }
        }));
      motion_subs_.push_back(create_subscription<dddmr_coop_msgs::msg::MotionState>(
        prefix + "/coop/motion_state", sensorQos(),
        [this, name](const dddmr_coop_msgs::msg::MotionState::ConstSharedPtr & msg) {
          if (msg->authority_id == authority_ && fresh(*this, msg->stamp, timeout_)) {
            vehicles_[name].motion = msg;
            vehicles_[name].motion_at = monoNowSec();
          }
        }));
    }

    state_pub_ = create_publisher<dddmr_coop_msgs::msg::MissionState>(
      "/coop/mission_state", stateQos());

    set_tasks_srv_ = create_service<dddmr_coop_msgs::srv::SetMission>(
      "/coop/mission/set_tasks",
      [this](
        const std::shared_ptr<dddmr_coop_msgs::srv::SetMission::Request> req,
        std::shared_ptr<dddmr_coop_msgs::srv::SetMission::Response> res) {
        onSetTasks(req, res, false);
      });
    append_tasks_srv_ = create_service<dddmr_coop_msgs::srv::SetMission>(
      "/coop/mission/append_tasks",
      [this](
        const std::shared_ptr<dddmr_coop_msgs::srv::SetMission::Request> req,
        std::shared_ptr<dddmr_coop_msgs::srv::SetMission::Response> res) {
        onSetTasks(req, res, true);
      });
    control_srv_ = create_service<dddmr_coop_msgs::srv::MissionControl>(
      "/coop/mission/control",
      std::bind(&Coordinator::onControl, this, std::placeholders::_1, std::placeholders::_2));

    timer_ = create_wall_timer(
      std::chrono::milliseconds(100),
      std::bind(&Coordinator::tick, this));
    param_cb_handle_ = add_on_set_parameters_callback(
      std::bind(&Coordinator::checkTimeMode, this, std::placeholders::_1));
  }

private:
  struct Vehicle
  {
    nav_msgs::msg::Odometry::ConstSharedPtr odom;
    dddmr_coop_msgs::msg::RobotHealthStatus::ConstSharedPtr health;
    dddmr_coop_msgs::msg::MotionState::ConstSharedPtr motion;
    double motion_at{-std::numeric_limits<double>::infinity()};
    std::optional<geometry_msgs::msg::PoseStamped> pose;
    std::uint64_t lease{0};
    bool recover{false};
    bool seen{false};
    bool handshook{false};
    bool manual_lock{false};
    double healthy_since{-1.0};
    std::deque<double> auto_recover_times;
  };

  struct Flight
  {
    std::uint32_t task_id{0};
    double started{0.0};
    GoalHandle::SharedPtr handle;
    std::string disposition;
    double disposition_at{0.0};
    bool terminal{false};
    double cancel_at{-std::numeric_limits<double>::infinity()};
  };

  Task * findTask(std::uint32_t task_id)
  {
    for (auto & task : mission_.tasks) {
      if (task.id == task_id) {
        return &task;
      }
    }
    return nullptr;
  }

  rcl_interfaces::msg::SetParametersResult checkTimeMode(
    const std::vector<rclcpp::Parameter> & parameters)
  {
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;
    if (changesTimeMode(*this, parameters)) {
      if (mission_.running || !flights_.empty()) {
        res.successful = false;
        res.reason = "请先停止协同任务和活动导航目标";
        return res;
      }
      for (auto & [name, v] : vehicles_) {
        v.odom.reset();
        v.health.reset();
        v.motion.reset();
        v.pose.reset();
        v.motion_at = -std::numeric_limits<double>::infinity();
        v.seen = false;
      }
      last_state_sig_.reset();
    }
    return res;
  }

  void setStatus(std::uint8_t status)
  {
    status_ = status;
    mission_.running = (status == dddmr_coop_msgs::msg::MissionState::RUNNING);
  }

  void onSetTasks(
    const std::shared_ptr<dddmr_coop_msgs::srv::SetMission::Request> & req,
    std::shared_ptr<dddmr_coop_msgs::srv::SetMission::Response> & res,
    bool append)
  {
    using MS = dddmr_coop_msgs::msg::MissionState;
    if (mission_.running || !flights_.empty()) {
      res->ok = false;
      res->message = "pause or cancel and wait for current goals to stop";
      return;
    }
    const bool keep_existing = append && (status_ == MS::IDLE || status_ == MS::PAUSED);
    std::vector<Task> previous = keep_existing ? mission_.tasks : std::vector<Task>{};
    if (req->tasks.empty() || previous.size() + req->tasks.size() > 500) {
      res->ok = false;
      res->message = "provide between 1 and 500 tasks";
      return;
    }

    std::set<std::uint32_t> ids;
    for (const auto & t : previous) {
      ids.insert(t.id);
    }

    std::vector<Task> added;
    added.reserve(req->tasks.size());
    for (const auto & item : req->tasks) {
      const auto & pose = item.target_pose.pose;
      const std::string preferred = item.preferred_robot.empty() ? "auto" : item.preferred_robot;
      const bool valid_pref = (preferred == "auto" || isKnownRobot(preferred));
      const auto yaw_opt = yawOf(pose.orientation);
      if (item.task_id == 0 || ids.count(item.task_id) > 0 ||
        item.target_pose.header.frame_id != "map" || !valid_pref ||
        !poseValid(pose) || !yaw_opt.has_value())
      {
        res->ok = false;
        res->message = "each task needs a unique ID and valid map pose";
        return;
      }
      ids.insert(item.task_id);
      Task t;
      t.id = item.task_id;
      t.x = pose.position.x;
      t.y = pose.position.y;
      t.z = pose.position.z;
      t.yaw = *yaw_opt;
      t.preferred = preferred;
      added.push_back(std::move(t));
    }

    mission_.tasks = std::move(previous);
    mission_.tasks.insert(mission_.tasks.end(), added.begin(), added.end());
    if (req->auto_start) {
      setStatus(MS::RUNNING);
    } else if (!keep_existing) {
      setStatus(MS::IDLE);
    }
    publishState(true);
    res->ok = true;
    res->message = append ?
      ("协同任务共有 " + std::to_string(mission_.tasks.size()) + " 个航点") :
      "mission accepted";
  }

  void onControl(
    const std::shared_ptr<dddmr_coop_msgs::srv::MissionControl::Request> req,
    std::shared_ptr<dddmr_coop_msgs::srv::MissionControl::Response> res)
  {
    using MC = dddmr_coop_msgs::srv::MissionControl::Request;
    using MS = dddmr_coop_msgs::msg::MissionState;
    const auto cmd = req->command;
    const std::string & name = req->target_robot;

    if (cmd == MC::START || cmd == MC::RESUME) {
      const std::uint8_t expected = (cmd == MC::START) ? MS::IDLE : MS::PAUSED;
      if (status_ != expected || mission_.tasks.empty() || !flights_.empty()) {
        res->ok = false;
        res->message = "mission unavailable or vehicles still stopping";
        return;
      }
      setStatus(MS::RUNNING);
    } else if (cmd == MC::PAUSE || cmd == MC::CANCEL) {
      const bool pause = (cmd == MC::PAUSE);
      if (pause && !mission_.running) {
        res->ok = false;
        res->message = "mission is not running";
        return;
      }
      setStatus(pause ? MS::PAUSED : MS::CANCELED);
      for (auto & [rname, flight] : flights_) {
        if (!pause || flight->disposition.empty()) {
          const std::string new_disp = pause ? "pause" : "cancel";
          if (flight->disposition != new_disp) {
            flight->disposition_at = monoNowSec();
          }
          flight->disposition = new_disp;
        }
      }
      if (!pause) {
        for (auto & task : mission_.tasks) {
          if (task.status == TASK_PENDING || task.status == TASK_REASSIGNED) {
            task.status = TASK_CANCELED;
          }
        }
      }
    } else if (cmd == MC::CLEAR) {
      if (!flights_.empty()) {
        res->ok = false;
        res->message = "wait for current goals to stop";
        return;
      }
      mission_.tasks.clear();
      setStatus(MS::IDLE);
      for (const char * cname : kRobots) {
        tryRecover(cname);
      }
    } else if (cmd == MC::TRIGGER_TAKEOVER && vehicles_.count(name) > 0) {
      fault(name, true);
    } else if (cmd == MC::RECOVER_ROBOT && vehicles_.count(name) > 0) {
      if (!tryRecover(name, true)) {
        res->ok = false;
        res->message = "vehicle must be healthy and confirmed stopped";
        return;
      }
    } else {
      res->ok = false;
      res->message = "invalid command or vehicle";
      return;
    }

    publishRoles();
    publishState(true);
    res->ok = true;
    res->message = "command accepted";
  }

  dddmr_coop_msgs::msg::RobotHealthStatus::ConstSharedPtr externalHealth(const Vehicle & v)
  {
    if (v.health && fresh(*this, v.health->stamp, timeout_)) {
      return v.health;
    }
    return nullptr;
  }

  bool stopped(const std::string & name) const
  {
    const auto & v = vehicles_.at(name);
    if (!v.motion) {
      return false;
    }
    return (monoNowSec() - v.motion_at < timeout_) &&
           v.motion->lease_id == v.lease &&
           v.motion->stopped &&
           !v.motion->nav_permitted;
  }

  bool tryRecover(const std::string & name, bool manual = true)
  {
    using HS = dddmr_coop_msgs::msg::RobotHealthStatus;
    auto & v = vehicles_.at(name);
    const auto health = externalHealth(v);
    const bool health_ok = !health ||
      health->health_state == HS::HEALTHY ||
      health->health_state == HS::CAMERA_LOST;
    if (!health_ok || !stopped(name) || flights_.count(name) > 0) {
      return false;
    }
    if (manual) {
      v.manual_lock = false;
      v.auto_recover_times.clear();
    }
    v.healthy_since = -1.0;
    v.recover = true;
    return true;
  }

  void fault(const std::string & name, bool manual = false)
  {
    mission_.robots.at(name).locked = true;
    auto & v = vehicles_.at(name);
    v.recover = false;
    v.handshook = true;
    v.healthy_since = -1.0;
    if (manual) {
      v.manual_lock = true;
    }
    auto it = flights_.find(name);
    if (it != flights_.end() && it->second->disposition != "cancel") {
      auto & flight = it->second;
      if (flight->disposition != "takeover") {
        flight->disposition_at = monoNowSec();
      }
      flight->disposition = "takeover";
      if (Task * task = findTask(flight->task_id)) {
        task->waiting_for_stop = true;
        task->note = "waiting for the previous vehicle to stop";
      }
    }
    mission_.reassignPinned(name);
  }

  std::optional<geometry_msgs::msg::PoseStamped> readPose(
    const std::string & name, const Vehicle & v)
  {
    if (v.odom && v.odom->header.frame_id == "map" &&
      (v.odom->child_frame_id.empty() || v.odom->child_frame_id == name + "/base_link") &&
      fresh(*this, v.odom->header.stamp, timeout_))
    {
      geometry_msgs::msg::PoseStamped ps;
      ps.header = v.odom->header;
      ps.pose = v.odom->pose.pose;
      return ps;
    }
    if (tf_buffer_) {
      try {
        const auto tf = tf_buffer_->lookupTransform("map", name + "/base_link", tf2::TimePointZero);
        if (fresh(*this, tf.header.stamp, timeout_)) {
          geometry_msgs::msg::PoseStamped ps;
          ps.header = tf.header;
          ps.pose.position.x = tf.transform.translation.x;
          ps.pose.position.y = tf.transform.translation.y;
          ps.pose.position.z = tf.transform.translation.z;
          ps.pose.orientation = tf.transform.rotation;
          return ps;
        }
      } catch (const tf2::TransformException &) {
      }
    }
    return std::nullopt;
  }

  void updateVehicle(const std::string & name)
  {
    using HS = dddmr_coop_msgs::msg::RobotHealthStatus;
    auto & robot = mission_.robots.at(name);
    auto & v = vehicles_.at(name);
    const auto pose = readPose(name, v);
    robot.pose_valid = pose.has_value() && poseValid(pose->pose);
    v.pose = robot.pose_valid ? pose : std::nullopt;
    if (robot.pose_valid) {
      robot.x = pose->pose.position.x;
      robot.y = pose->pose.position.y;
      robot.yaw = *yawOf(pose->pose.orientation);
    }

    const auto health = externalHealth(v);
    robot.online = robot.pose_valid || (health && health->health_state != HS::COMMS_LOST);
    robot.healthy = robot.online && (!health ||
      health->health_state == HS::HEALTHY || health->health_state == HS::CAMERA_LOST);
    v.seen = v.seen || robot.online;

    const bool lease_ok = v.motion && (monoNowSec() - v.motion_at < timeout_);
    if (lease_ok && !v.motion->locked) {
      v.handshook = true;
      if (v.recover) {
        robot.locked = false;
        v.recover = false;
        v.manual_lock = false;
        v.healthy_since = -1.0;
      }
    }

    const bool startup_authority_lock = !v.handshook && !robot.locked &&
      flights_.count(name) == 0 && lease_ok && v.motion->locked;
    if (startup_authority_lock) {
      if (v.motion->stopped && !v.motion->nav_permitted && !v.motion->manual_active &&
        (!health || health->health_state == HS::HEALTHY ||
         health->health_state == HS::CAMERA_LOST))
      {
        v.recover = true;
      }
      return;
    }

    const bool in_flight_fault = flights_.count(name) > 0 &&
      (!robot.healthy || !robot.pose_valid || !lease_ok ||
       !action_clients_.at(name)->action_server_is_ready());
    const bool idle_fault = !robot.locked &&
      ((v.seen && !robot.online) || (lease_ok && v.motion->locked));
    if (in_flight_fault || idle_fault) {
      fault(name, false);
      return;
    }

    if (robot.locked && !v.recover && !v.manual_lock) {
      const bool ready_to_recover = robot.healthy && robot.pose_valid &&
        stopped(name) && flights_.count(name) == 0 &&
        v.motion && !v.motion->manual_active;
      if (!ready_to_recover) {
        v.healthy_since = -1.0;
      } else {
        const double now = monoNowSec();
        if (v.healthy_since < 0.0) {
          v.healthy_since = now;
        } else if (now - v.healthy_since >= kAutoRecoverStableSec) {
          while (!v.auto_recover_times.empty() &&
            now - v.auto_recover_times.front() > kAutoRecoverWindowSec)
          {
            v.auto_recover_times.pop_front();
          }
          if (v.auto_recover_times.size() >= kAutoRecoverMaxRetries) {
            v.manual_lock = true;
            v.healthy_since = -1.0;
            RCLCPP_WARN(
              get_logger(),
              "%s exceeded %zu auto-recoveries within %.0f s; escalating to manual lock",
              name.c_str(), kAutoRecoverMaxRetries, kAutoRecoverWindowSec);
          } else {
            v.auto_recover_times.push_back(now);
            v.recover = true;
            v.healthy_since = -1.0;
            RCLCPP_INFO(
              get_logger(),
              "%s stayed healthy and localized for %.1f s after transient fault; "
              "auto-recovering into scheduling (%zu/%zu)",
              name.c_str(), kAutoRecoverStableSec,
              v.auto_recover_times.size(), kAutoRecoverMaxRetries);
          }
        }
      }
    } else if (!robot.locked) {
      v.healthy_since = -1.0;
    }
  }

  geometry_msgs::msg::PoseStamped targetPose(const Task & task)
  {
    geometry_msgs::msg::PoseStamped target;
    target.header.frame_id = "map";
    target.header.stamp = get_clock()->now();
    target.pose.position.x = task.x;
    target.pose.position.y = task.y;
    target.pose.position.z = task.z;
    target.pose.orientation.z = std::sin(task.yaw * 0.5);
    target.pose.orientation.w = std::cos(task.yaw * 0.5);
    return target;
  }

  void dispatch(const std::string & name, Task & task)
  {
    PToPMoveBase::Goal goal;
    goal.target_pose = targetPose(task);

    auto flight = std::make_shared<Flight>();
    flight->task_id = task.id;
    flight->started = monoNowSec();

    task.status = TASK_ACTIVE;
    task.assigned = name;
    task.note.clear();
    vehicles_.at(name).lease += 1;
    flights_[name] = flight;

    rclcpp_action::Client<PToPMoveBase>::SendGoalOptions options;
    options.goal_response_callback =
      [this, name, flight](const GoalHandle::SharedPtr & handle) {
        if (!handle) {
          finishFlight(name, flight, action_msgs::msg::GoalStatus::STATUS_ABORTED);
          return;
        }
        flight->handle = handle;
        auto it = flights_.find(name);
        if (it == flights_.end() || it->second != flight) {
          action_clients_.at(name)->async_cancel_goal(handle);
        }
      };
    options.result_callback =
      [this, name, flight](const GoalHandle::WrappedResult & wrapped) {
        std::int8_t status = action_msgs::msg::GoalStatus::STATUS_ABORTED;
        if (wrapped.code == rclcpp_action::ResultCode::SUCCEEDED) {
          status = action_msgs::msg::GoalStatus::STATUS_SUCCEEDED;
        } else if (wrapped.code == rclcpp_action::ResultCode::CANCELED) {
          status = action_msgs::msg::GoalStatus::STATUS_CANCELED;
        }
        finishFlight(name, flight, status);
      };
    action_clients_.at(name)->async_send_goal(goal, options);
  }

  void finishFlight(
    const std::string & name, const std::shared_ptr<Flight> & flight, std::int8_t status)
  {
    auto it = flights_.find(name);
    if (it == flights_.end() || it->second != flight) {
      return;
    }
    flight->terminal = true;
    Task * task = findTask(flight->task_id);
    if (status == action_msgs::msg::GoalStatus::STATUS_SUCCEEDED) {
      if (task != nullptr) {
        task->status = TASK_COMPLETED;
        task->waiting_for_stop = false;
        task->note.clear();
      }
      flights_.erase(it);
      return;
    }
    if (flight->disposition.empty()) {
      if (task != nullptr) {
        mission_.fail(*task, name);
      }
      flights_.erase(it);
    }
  }

  void settle(const std::string & name, const std::shared_ptr<Flight> & flight)
  {
    const double now = monoNowSec();
    if (flight->disposition.empty() && !flight->handle && (now - flight->started > timeout_)) {
      fault(name);
    }
    if (flight->disposition.empty()) {
      return;
    }
    if (!flight->terminal && flight->handle && (now - flight->cancel_at > 0.5)) {
      action_clients_.at(name)->async_cancel_goal(flight->handle);
      flight->cancel_at = now;
    }

    const auto & v = vehicles_.at(name);
    auto & robot = mission_.robots.at(name);
    const bool motion_fresh = v.motion && (now - v.motion_at < timeout_);
    const bool grace_expired = flight->disposition_at > 0.0 &&
      (now - flight->disposition_at >= std::max(2.0, timeout_ * 2.0));
    const bool unresponsive = !robot.online || !motion_fresh || grace_expired;

    if (flight->disposition == "takeover") {
      const bool safe_locked = stopped(name) && v.motion && v.motion->locked && robot.pose_valid;
      if (!safe_locked && !unresponsive) {
        return;
      }
      if (!safe_locked) {
        robot.locked = true;
      }
    } else {
      const bool clean_stop = stopped(name) &&
        (flight->terminal || (!flight->handle && (now - flight->started > timeout_)));
      if (!clean_stop && !unresponsive) {
        return;
      }
    }

    if (Task * task = findTask(flight->task_id)) {
      task->assigned.clear();
      task->waiting_for_stop = false;
      task->note = flight->disposition;
      if (flight->disposition == "pause") {
        task->status = TASK_PENDING;
      } else if (flight->disposition == "cancel") {
        task->status = TASK_CANCELED;
      } else {
        task->status = TASK_REASSIGNED;
        task->failed.insert(name);
      }
    }
    flights_.erase(name);
  }

  std::uint8_t roleOf(const std::string & name) const
  {
    using Role = dddmr_coop_msgs::msg::CoopRoleCommand;
    if (mission_.robots.at(name).locked && !vehicles_.at(name).recover) {
      return Role::DEGRADED_STOP;
    }
    auto it = flights_.find(name);
    return (it != flights_.end() && it->second->disposition.empty()) ?
      Role::NORMAL_TASK : Role::IDLE;
  }

  void publishRoles()
  {
    using Role = dddmr_coop_msgs::msg::CoopRoleCommand;
    const auto stamp = get_clock()->now();
    for (const char * cname : kRobots) {
      const std::string name(cname);
      const auto & v = vehicles_.at(name);
      const auto r = roleOf(name);
      Role msg;
      msg.stamp = stamp;
      msg.role = r;
      msg.peer_robot_id = peerRobotOf(name);
      msg.authority_id = authority_;
      msg.lease_id = v.lease;
      msg.recover = v.recover;
      role_pubs_.at(name)->publish(msg);

      if (force_stop_) {
        dddmr_coop_msgs::msg::MppiSafetyScale scale;
        scale.stamp = stamp;
        scale.force_stop = (r == Role::DEGRADED_STOP);
        scale_pubs_.at(name)->publish(scale);
      }
    }
  }

  std::string stateSignature() const
  {
    std::ostringstream oss;
    oss << static_cast<int>(status_) << '|';
    for (const auto & t : mission_.tasks) {
      oss << t.id << ':' << static_cast<int>(t.status) << ':' << t.assigned << ':' << t.note << ';';
    }
    oss << '|';
    for (const char * cname : kRobots) {
      const auto & r = mission_.robots.at(cname);
      oss << r.online << r.locked << r.healthy << ',';
    }
    return oss.str();
  }

  void publishState(bool force = false)
  {
    using HS = dddmr_coop_msgs::msg::RobotHealthStatus;
    const double now = monoNowSec();
    const std::string sig = stateSignature();
    if (!force && last_state_sig_.has_value() && *last_state_sig_ == sig &&
      (now - last_publish_ < 1.0))
    {
      return;
    }

    dddmr_coop_msgs::msg::MissionState state;
    state.stamp = get_clock()->now();
    state.mission_status = status_;

    double newest = 0.0;
    for (const auto & [name, v] : vehicles_) {
      if (v.pose.has_value()) {
        newest = std::max(newest, stampSec(v.pose->header.stamp));
      }
    }

    for (const char * cname : kRobots) {
      const std::string name(cname);
      const auto & robot = mission_.robots.at(name);
      const auto & v = vehicles_.at(name);
      const auto health = externalHealth(v);
      const double skew = v.pose.has_value() ? (newest - stampSec(v.pose->header.stamp)) : 0.0;

      dddmr_coop_msgs::msg::RobotSummary summary;
      summary.robot_id = name;
      summary.online = robot.online;
      summary.pose_valid = robot.pose_valid;
      summary.role = roleOf(name);
      summary.health_state = health ? health->health_state :
        (robot.online ? HS::HEALTHY : HS::COMMS_LOST);
      summary.confidence = health ? health->confidence : (robot.healthy ? 1.0f : 0.0f);
      summary.clock_skew_sec = health ? health->clock_skew_sec : static_cast<float>(skew);
      auto fit = flights_.find(name);
      summary.active_task_id = (fit != flights_.end()) ? fit->second->task_id : 0U;
      std::uint32_t completed = 0;
      for (const auto & t : mission_.tasks) {
        if (t.status == TASK_COMPLETED && t.assigned == name) {
          ++completed;
        }
      }
      summary.completed_count = completed;
      if (v.pose.has_value()) {
        summary.pose = *v.pose;
      }
      if (std::abs(summary.clock_skew_sec) > skew_warn_ && (now - last_warning_ >= 5.0)) {
        RCLCPP_WARN(
          get_logger(), "%s localization timestamp lag is %.3f s",
          name.c_str(), summary.clock_skew_sec);
        last_warning_ = now;
      }
      state.vehicles.push_back(std::move(summary));
    }

    state.tasks.reserve(mission_.tasks.size());
    for (const auto & t : mission_.tasks) {
      dddmr_coop_msgs::msg::MissionTask mt;
      mt.task_id = t.id;
      mt.target_pose = targetPose(t);
      mt.preferred_robot = t.preferred;
      mt.assigned_robot = t.assigned;
      mt.status = t.status;
      mt.failed_robots.assign(t.failed.begin(), t.failed.end());
      mt.note = t.note;
      state.tasks.push_back(std::move(mt));
    }

    state_pub_->publish(state);
    last_state_sig_ = sig;
    last_publish_ = now;
  }

  void tick()
  {
    using MS = dddmr_coop_msgs::msg::MissionState;
    for (const char * cname : kRobots) {
      updateVehicle(cname);
    }

    std::vector<std::pair<std::string, std::shared_ptr<Flight>>> snapshot(
      flights_.begin(), flights_.end());
    for (const auto & [name, flight] : snapshot) {
      settle(name, flight);
    }

    if (mission_.running) {
      std::vector<std::string> ready;
      for (const char * cname : kRobots) {
        const std::string name(cname);
        if (flights_.count(name) == 0 && stopped(name) &&
          action_clients_.at(name)->action_server_is_ready())
        {
          ready.push_back(name);
        }
      }
      for (const auto & [name, task_ptr] : mission_.chooseAssignments(ready)) {
        if (task_ptr != nullptr) {
          dispatch(name, *task_ptr);
        }
      }
      if (flights_.empty() && !mission_.tasks.empty()) {
        const bool all_done = std::all_of(
          mission_.tasks.begin(), mission_.tasks.end(), [](const Task & t) {
            return t.status == TASK_COMPLETED || t.status == TASK_FAILED ||
                   t.status == TASK_CANCELED;
          });
        if (all_done) {
          const bool all_ok = std::all_of(
            mission_.tasks.begin(), mission_.tasks.end(), [](const Task & t) {
              return t.status == TASK_COMPLETED;
            });
          setStatus(all_ok ? MS::COMPLETED : MS::FAILED);
        }
      }
    }

    publishRoles();
    publishState(false);
  }

  static constexpr double kAutoRecoverStableSec = 3.0;
  static constexpr double kAutoRecoverWindowSec = 600.0;
  static constexpr std::size_t kAutoRecoverMaxRetries = 3;

  double timeout_{3.0};
  double skew_warn_{0.15};
  bool force_stop_{true};
  bool use_tf_fallback_{false};
  std::uint64_t authority_{1};
  Mission mission_;
  std::uint8_t status_{dddmr_coop_msgs::msg::MissionState::IDLE};
  std::map<std::string, Vehicle> vehicles_;
  std::map<std::string, std::shared_ptr<Flight>> flights_;

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::map<std::string, rclcpp_action::Client<PToPMoveBase>::SharedPtr> action_clients_;
  std::map<std::string, rclcpp::Publisher<dddmr_coop_msgs::msg::CoopRoleCommand>::SharedPtr>
  role_pubs_;
  std::map<std::string, rclcpp::Publisher<dddmr_coop_msgs::msg::MppiSafetyScale>::SharedPtr>
  scale_pubs_;
  std::vector<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr> odom_subs_;
  std::vector<rclcpp::Subscription<dddmr_coop_msgs::msg::RobotHealthStatus>::SharedPtr>
  health_subs_;
  std::vector<rclcpp::Subscription<dddmr_coop_msgs::msg::MotionState>::SharedPtr> motion_subs_;

  rclcpp::Publisher<dddmr_coop_msgs::msg::MissionState>::SharedPtr state_pub_;
  rclcpp::Service<dddmr_coop_msgs::srv::SetMission>::SharedPtr set_tasks_srv_;
  rclcpp::Service<dddmr_coop_msgs::srv::SetMission>::SharedPtr append_tasks_srv_;
  rclcpp::Service<dddmr_coop_msgs::srv::MissionControl>::SharedPtr control_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

  std::optional<std::string> last_state_sig_;
  double last_publish_{-std::numeric_limits<double>::infinity()};
  double last_warning_{-std::numeric_limits<double>::infinity()};
};

}  // namespace dddmr_coop

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<dddmr_coop::Coordinator>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
