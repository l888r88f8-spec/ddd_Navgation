#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <dddmr_sys_core/action/get_plan.hpp>
#include <dddmr_sys_core/action/p_to_p_move_base.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/quaternion.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/bool.hpp>

namespace
{
using GetPlan = dddmr_sys_core::action::GetPlan;
using PToPMoveBase = dddmr_sys_core::action::PToPMoveBase;
using GetPlanGoalHandle = rclcpp_action::ServerGoalHandle<GetPlan>;
using P2PGoalHandle = rclcpp_action::ClientGoalHandle<PToPMoveBase>;
using Point3 = std::array<double, 3>;
using Pose4 = std::array<double, 4>;

geometry_msgs::msg::Quaternion yawToQuaternion(double yaw)
{
  const double half = 0.5 * yaw;
  geometry_msgs::msg::Quaternion q;
  q.x = 0.0;
  q.y = 0.0;
  q.z = std::sin(half);
  q.w = std::cos(half);
  return q;
}

double quaternionToYaw(const geometry_msgs::msg::Quaternion & q)
{
  const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
  const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  return std::atan2(siny_cosp, cosy_cosp);
}

double dist2d(const Point3 & a, const Point3 & b)
{
  return std::hypot(a[0] - b[0], a[1] - b[1]);
}

double dist3d(const Point3 & a, const Point3 & b)
{
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  const double dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double pathLength2d(const std::vector<Point3> & seq)
{
  double total = 0.0;
  for (std::size_t i = 0; i + 1 < seq.size(); ++i) {
    total += dist2d(seq[i], seq[i + 1]);
  }
  return total;
}

double monoNowSec()
{
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
}  // namespace

class TareToP2PBridge : public rclcpp::Node
{
public:
  TareToP2PBridge()
  : Node("tare_to_p2p_bridge")
  {
    global_frame_ = declare_parameter<std::string>("global_frame", "diff_drive/map_local");
    robot_base_frame_ = declare_parameter<std::string>(
      "robot_base_frame", "diff_drive/base_link");
    const auto way_point_topic = declare_parameter<std::string>("way_point_topic", "way_point");
    const auto local_path_topic = declare_parameter<std::string>("local_path_topic", "local_path");
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "pgo/base_odom");
    const auto finish_topic = declare_parameter<std::string>(
      "exploration_finish_topic", "exploration_finish");
    const auto route_action_name = declare_parameter<std::string>("route_action_name", "get_plan");
    const auto p2p_action_name = declare_parameter<std::string>(
      "p2p_action_name", "p2p_move_base");

    min_goal_change_m_ = std::max(0.1, declare_parameter<double>("min_goal_change_m", 0.6));
    min_goal_interval_sec_ = std::max(0.1, declare_parameter<double>("min_goal_interval_sec", 1.0));
    path_sample_step_m_ = std::max(0.05, declare_parameter<double>("path_sample_step_m", 0.20));
    local_path_max_age_sec_ = std::max(
      0.2, declare_parameter<double>("local_path_max_age_sec", 3.0));
    local_path_match_radius_m_ = std::max(
      0.5, declare_parameter<double>("local_path_match_radius_m", 2.5));

    waypoint_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
      way_point_topic, 10,
      std::bind(&TareToP2PBridge::onWaypoint, this, std::placeholders::_1));
    local_path_sub_ = create_subscription<nav_msgs::msg::Path>(
      local_path_topic, 5,
      std::bind(&TareToP2PBridge::onLocalPath, this, std::placeholders::_1));
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      odom_topic, 10,
      std::bind(&TareToP2PBridge::onOdom, this, std::placeholders::_1));
    finish_sub_ = create_subscription<std_msgs::msg::Bool>(
      finish_topic, 5,
      std::bind(&TareToP2PBridge::onExplorationFinish, this, std::placeholders::_1));

    get_plan_server_ = rclcpp_action::create_server<GetPlan>(
      this, route_action_name,
      [](const rclcpp_action::GoalUUID &, std::shared_ptr<const GetPlan::Goal>) {
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](std::shared_ptr<GetPlanGoalHandle>) {
        return rclcpp_action::CancelResponse::ACCEPT;
      },
      std::bind(&TareToP2PBridge::executeGetPlan, this, std::placeholders::_1));

    p2p_client_ = rclcpp_action::create_client<PToPMoveBase>(this, p2p_action_name);

    dispatch_timer_ = create_wall_timer(
      std::chrono::milliseconds(200),
      std::bind(&TareToP2PBridge::onDispatchTimer, this));

    RCLCPP_INFO(
      get_logger(),
      "tare_to_p2p_bridge (C++) ready: way_point=%s local_path=%s odom=%s "
      "get_plan=%s p2p=%s min_change=%.2f m min_interval=%.2f s",
      way_point_topic.c_str(), local_path_topic.c_str(), odom_topic.c_str(),
      route_action_name.c_str(), p2p_action_name.c_str(),
      min_goal_change_m_, min_goal_interval_sec_);
  }

private:
  void onOdom(const nav_msgs::msg::Odometry::ConstSharedPtr & msg)
  {
    const auto & p = msg->pose.pose.position;
    const auto & q = msg->pose.pose.orientation;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
      !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w))
    {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    odom_pose_ = Pose4{p.x, p.y, p.z, quaternionToYaw(q)};
  }

  void onLocalPath(const nav_msgs::msg::Path::ConstSharedPtr & msg)
  {
    std::vector<Point3> pts;
    pts.reserve(msg->poses.size());
    for (const auto & pose : msg->poses) {
      const auto & p = pose.pose.position;
      if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
        pts.push_back(Point3{p.x, p.y, p.z});
      }
    }
    if (pts.size() >= 2) {
      std::lock_guard<std::mutex> lock(mutex_);
      local_path_pts_ = std::move(pts);
      local_path_mono_ = monoNowSec();
    }
  }

  void onWaypoint(const geometry_msgs::msg::PointStamped::ConstSharedPtr & msg)
  {
    const auto & p = msg->point;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    latest_waypoint_ = Point3{p.x, p.y, p.z};
    latest_waypoint_mono_ = monoNowSec();
  }

  void onExplorationFinish(const std_msgs::msg::Bool::ConstSharedPtr & msg)
  {
    bool newly_finished = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      newly_finished = msg->data && !exploration_finished_;
      exploration_finished_ = msg->data;
    }
    if (newly_finished) {
      RCLCPP_INFO(get_logger(), "TARE reported exploration finished.");
    }
  }

  std::vector<Point3> interpolatePolyline(const std::vector<Point3> & waypoints) const
  {
    if (waypoints.empty()) {
      return {};
    }
    std::vector<Point3> dense;
    dense.push_back(waypoints.front());
    for (std::size_t idx = 1; idx < waypoints.size(); ++idx) {
      const Point3 prev = dense.back();
      const Point3 curr = waypoints[idx];
      const double seg_len = dist3d(prev, curr);
      if (seg_len < 1e-4) {
        continue;
      }
      const int steps = std::max(1, static_cast<int>(std::ceil(seg_len / path_sample_step_m_)));
      for (int s = 1; s <= steps; ++s) {
        const double alpha = static_cast<double>(s) / static_cast<double>(steps);
        dense.push_back(Point3{
          prev[0] + alpha * (curr[0] - prev[0]),
          prev[1] + alpha * (curr[1] - prev[1]),
          prev[2] + alpha * (curr[2] - prev[2]),
        });
      }
    }
    if (dense.size() == 1) {
      dense.push_back(waypoints.back());
    }
    return dense;
  }

  std::optional<std::vector<Point3>> extractTareSegment(
    const Point3 & start_xyz, const Point3 & goal_xyz)
  {
    std::vector<Point3> pts;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (local_path_pts_.empty() ||
        monoNowSec() - local_path_mono_ > local_path_max_age_sec_)
      {
        return std::nullopt;
      }
      pts = local_path_pts_;
    }

    if (pts.size() < 2) {
      return std::nullopt;
    }

    const bool is_closed_loop = pts.size() >= 4 && dist2d(pts.front(), pts.back()) <= 1.5;
    if (is_closed_loop && dist2d(pts.front(), pts.back()) < 0.05) {
      pts.pop_back();
    }

    std::size_t start_idx = 0;
    std::size_t goal_idx = 0;
    double min_start = dist2d(pts[0], start_xyz);
    double min_goal = dist2d(pts[0], goal_xyz);
    for (std::size_t i = 1; i < pts.size(); ++i) {
      const double ds = dist2d(pts[i], start_xyz);
      if (ds < min_start) {
        min_start = ds;
        start_idx = i;
      }
      const double dg = dist2d(pts[i], goal_xyz);
      if (dg < min_goal) {
        min_goal = dg;
        goal_idx = i;
      }
    }

    if (min_start > local_path_match_radius_m_ || min_goal > local_path_match_radius_m_) {
      return std::nullopt;
    }
    if (start_idx == goal_idx) {
      return std::vector<Point3>{start_xyz, goal_xyz};
    }

    std::vector<Point3> chosen;
    if (is_closed_loop) {
      const std::size_t n = pts.size();
      std::vector<Point3> fwd;
      for (std::size_t idx = start_idx; ; idx = (idx + 1) % n) {
        fwd.push_back(pts[idx]);
        if (idx == goal_idx) {
          break;
        }
      }
      std::vector<Point3> bwd;
      for (std::size_t idx = start_idx; ; idx = (idx + n - 1) % n) {
        bwd.push_back(pts[idx]);
        if (idx == goal_idx) {
          break;
        }
      }
      chosen = (pathLength2d(fwd) <= pathLength2d(bwd)) ? std::move(fwd) : std::move(bwd);
    } else if (goal_idx > start_idx) {
      chosen.assign(pts.begin() + static_cast<std::ptrdiff_t>(start_idx),
        pts.begin() + static_cast<std::ptrdiff_t>(goal_idx + 1));
    } else {
      chosen.assign(pts.begin() + static_cast<std::ptrdiff_t>(goal_idx),
        pts.begin() + static_cast<std::ptrdiff_t>(start_idx + 1));
      std::reverse(chosen.begin(), chosen.end());
    }

    std::vector<Point3> segment;
    segment.reserve(chosen.size() + 2);
    segment.push_back(start_xyz);
    for (const auto & pt : chosen) {
      if (dist3d(segment.back(), pt) >= 0.05) {
        segment.push_back(pt);
      }
    }
    if (dist3d(segment.back(), goal_xyz) >= 0.05 || segment.size() == 1) {
      segment.push_back(goal_xyz);
    }
    return segment;
  }

  nav_msgs::msg::Path buildNavPath(
    const Point3 & start_xyz, const Point3 & goal_xyz, double fallback_yaw)
  {
    auto raw_pts = extractTareSegment(start_xyz, goal_xyz);
    if (!raw_pts.has_value()) {
      raw_pts = std::vector<Point3>{start_xyz, goal_xyz};
    }
    const auto dense_pts = interpolatePolyline(*raw_pts);

    nav_msgs::msg::Path path;
    path.header.frame_id = global_frame_;
    path.header.stamp = get_clock()->now();
    path.poses.reserve(dense_pts.size());

    const std::size_t n = dense_pts.size();
    for (std::size_t i = 0; i < n; ++i) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header = path.header;
      pose.pose.position.x = dense_pts[i][0];
      pose.pose.position.y = dense_pts[i][1];
      pose.pose.position.z = dense_pts[i][2];
      double yaw = fallback_yaw;
      if (n >= 2) {
        const double dx = (i + 1 < n) ? (dense_pts[i + 1][0] - dense_pts[i][0]) :
          (dense_pts[i][0] - dense_pts[i - 1][0]);
        const double dy = (i + 1 < n) ? (dense_pts[i + 1][1] - dense_pts[i][1]) :
          (dense_pts[i][1] - dense_pts[i - 1][1]);
        if (std::hypot(dx, dy) > 1e-4) {
          yaw = std::atan2(dy, dx);
        }
      }
      pose.pose.orientation = yawToQuaternion(yaw);
      path.poses.push_back(std::move(pose));
    }
    return path;
  }

  void executeGetPlan(const std::shared_ptr<GetPlanGoalHandle> goal_handle)
  {
    const double t_start = monoNowSec();
    const auto request = goal_handle->get_goal();
    auto result = std::make_shared<GetPlan::Result>();

    if (!request->activate_threading) {
      goal_handle->succeed(result);
      return;
    }

    std::optional<Pose4> robot_pose;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      robot_pose = odom_pose_;
    }

    Point3 start_xyz{};
    double fallback_yaw = 0.0;
    if (!request->start.header.frame_id.empty()) {
      const auto & sp = request->start.pose.position;
      start_xyz = Point3{sp.x, sp.y, sp.z};
      fallback_yaw = quaternionToYaw(request->start.pose.orientation);
    } else if (robot_pose.has_value()) {
      start_xyz = Point3{(*robot_pose)[0], (*robot_pose)[1], (*robot_pose)[2]};
      fallback_yaw = (*robot_pose)[3];
    } else {
      RCLCPP_WARN(get_logger(), "get_plan aborted: no start pose and no odom available.");
      goal_handle->abort(result);
      return;
    }

    const auto & gp = request->goal.pose.position;
    const Point3 goal_xyz{gp.x, gp.y, gp.z};
    result->path = buildNavPath(start_xyz, goal_xyz, fallback_yaw);

    const double elapsed = std::max(0.0, monoNowSec() - t_start);
    const auto sec = static_cast<std::int32_t>(elapsed);
    result->planning_time.sec = sec;
    result->planning_time.nanosec = static_cast<std::uint32_t>((elapsed - sec) * 1e9);

    goal_handle->succeed(result);
  }

  void onDispatchTimer()
  {
    if (!p2p_client_->action_server_is_ready()) {
      return;
    }

    std::optional<Pose4> robot_pose;
    std::optional<Point3> waypoint;
    bool finished = false;
    bool goal_active = false;
    std::optional<Point3> last_goal;
    double last_sent_mono = 0.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      robot_pose = odom_pose_;
      waypoint = latest_waypoint_;
      finished = exploration_finished_;
      goal_active = goal_active_;
      last_goal = last_sent_goal_;
      last_sent_mono = last_sent_mono_;
    }

    if (!robot_pose.has_value() || !waypoint.has_value()) {
      return;
    }

    const Point3 robot_xyz{(*robot_pose)[0], (*robot_pose)[1], (*robot_pose)[2]};
    if (finished && dist2d(robot_xyz, *waypoint) < 0.5) {
      return;
    }

    const double now = monoNowSec();
    if (goal_active) {
      if (last_goal.has_value() && dist2d(*waypoint, *last_goal) < min_goal_change_m_) {
        return;
      }
      if (now - last_sent_mono < min_goal_interval_sec_) {
        return;
      }
    } else {
      if (now - last_sent_mono < 0.5) {
        return;
      }
      if (finished && last_goal.has_value() && dist2d(*waypoint, *last_goal) < 0.35) {
        return;
      }
    }

    const double dx = (*waypoint)[0] - (*robot_pose)[0];
    const double dy = (*waypoint)[1] - (*robot_pose)[1];
    const double yaw = (std::hypot(dx, dy) > 0.1) ? std::atan2(dy, dx) : (*robot_pose)[3];

    PToPMoveBase::Goal goal_msg;
    goal_msg.target_pose.header.frame_id = global_frame_;
    goal_msg.target_pose.header.stamp = get_clock()->now();
    goal_msg.target_pose.pose.position.x = (*waypoint)[0];
    goal_msg.target_pose.pose.position.y = (*waypoint)[1];
    goal_msg.target_pose.pose.position.z = (*waypoint)[2];
    goal_msg.target_pose.pose.orientation = yawToQuaternion(yaw);

    std::uint64_t seq = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      seq = ++goal_seq_;
      last_sent_goal_ = *waypoint;
      last_sent_mono_ = now;
      goal_active_ = true;
    }

    RCLCPP_INFO(
      get_logger(), "Sending exploration goal #%lu: (%.2f, %.2f, %.2f)",
      static_cast<unsigned long>(seq), (*waypoint)[0], (*waypoint)[1], (*waypoint)[2]);

    rclcpp_action::Client<PToPMoveBase>::SendGoalOptions options;
    options.goal_response_callback =
      [this, seq](const P2PGoalHandle::SharedPtr & handle) {
        if (!handle) {
          RCLCPP_WARN(get_logger(), "P2P goal #%lu rejected.", static_cast<unsigned long>(seq));
          std::lock_guard<std::mutex> lock(mutex_);
          if (seq == goal_seq_) {
            goal_active_ = false;
          }
        }
      };
    options.result_callback =
      [this, seq](const P2PGoalHandle::WrappedResult & wrapped) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (seq == goal_seq_) {
          goal_active_ = false;
        }
        RCLCPP_DEBUG(
          get_logger(), "P2P goal #%lu finished (code=%d).",
          static_cast<unsigned long>(seq), static_cast<int>(wrapped.code));
      };
    p2p_client_->async_send_goal(goal_msg, options);
  }

  std::string global_frame_;
  std::string robot_base_frame_;
  double min_goal_change_m_{0.6};
  double min_goal_interval_sec_{1.0};
  double path_sample_step_m_{0.20};
  double local_path_max_age_sec_{3.0};
  double local_path_match_radius_m_{2.5};

  std::mutex mutex_;
  std::optional<Pose4> odom_pose_;
  std::vector<Point3> local_path_pts_;
  double local_path_mono_{0.0};
  std::optional<Point3> latest_waypoint_;
  double latest_waypoint_mono_{0.0};
  bool exploration_finished_{false};

  std::optional<Point3> last_sent_goal_;
  double last_sent_mono_{0.0};
  bool goal_active_{false};
  std::uint64_t goal_seq_{0};

  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr waypoint_sub_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr local_path_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr finish_sub_;
  rclcpp_action::Server<GetPlan>::SharedPtr get_plan_server_;
  rclcpp_action::Client<PToPMoveBase>::SharedPtr p2p_client_;
  rclcpp::TimerBase::SharedPtr dispatch_timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<TareToP2PBridge>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
