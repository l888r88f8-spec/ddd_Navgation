#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "coop_common.hpp"

namespace dddmr_coop
{
namespace
{
constexpr std::size_t kMaxExternalCloudPoints = 256;
using Point3 = std::array<double, 3>;

std::vector<Point3> buildSurface(
  const std::vector<double> & bounds, double inflation, int nx = 4, int ny = 4)
{
  if (bounds.size() != 6 || !std::isfinite(inflation) || inflation < 0.0) {
    throw std::invalid_argument("invalid peer cuboid");
  }
  for (double v : bounds) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("invalid peer cuboid");
    }
  }
  if (bounds[0] >= bounds[1] || bounds[2] >= bounds[3] || bounds[4] >= bounds[5]) {
    throw std::invalid_argument("invalid peer cuboid");
  }
  const double x_lo = bounds[0] - inflation;
  const double x_hi = bounds[1] + inflation;
  const double y_lo = bounds[2] - inflation;
  const double y_hi = bounds[3] + inflation;
  std::vector<double> xs(nx), ys(ny);
  for (int i = 0; i < nx; ++i) {
    xs[i] = x_lo + i * (x_hi - x_lo) / std::max(1, nx - 1);
  }
  for (int j = 0; j < ny; ++j) {
    ys[j] = y_lo + j * (y_hi - y_lo) / std::max(1, ny - 1);
  }

  std::vector<double> z_levels;
  const double z_lo = std::max(bounds[4], 0.15);
  const double z_hi = std::min(bounds[5], 0.45);
  if (z_hi <= z_lo + 1e-3) {
    z_levels.push_back(0.5 * (bounds[4] + bounds[5]));
  } else {
    z_levels.push_back(z_lo);
    z_levels.push_back(z_hi);
  }

  std::vector<Point3> pts;
  for (int i = 0; i < nx; ++i) {
    for (int j = 0; j < ny; ++j) {
      if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
        for (double z : z_levels) {
          pts.push_back(Point3{xs[i], ys[j], z});
        }
      }
    }
  }
  return pts;
}

std::vector<Point3> transformPoints(
  const std::vector<Point3> & points, const geometry_msgs::msg::Pose & pose)
{
  const auto & q = pose.orientation;
  const auto & p = pose.position;
  const double mag = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (mag < 1e-8 || !std::isfinite(mag) ||
    !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
  {
    return {};
  }
  const double x = q.x / mag;
  const double y = q.y / mag;
  const double z = q.z / mag;
  const double w = q.w / mag;

  std::vector<Point3> out;
  out.reserve(points.size());
  for (const auto & pt : points) {
    const double a = pt[0], b = pt[1], c = pt[2];
    const double u = 2.0 * (y * c - z * b);
    const double v = 2.0 * (z * a - x * c);
    const double s = 2.0 * (x * b - y * a);
    out.push_back(Point3{
      p.x + a + w * u + y * s - z * v,
      p.y + b + w * v + z * u - x * s,
      p.z + c + w * s + x * v - y * u,
    });
  }
  return out;
}

void appendTransformed2d(
  const std::vector<Point3> & points,
  double x0, double y0, double z0, double yaw,
  std::vector<Point3> & out)
{
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  for (const auto & pt : points) {
    out.push_back(Point3{
      x0 + c * pt[0] - s * pt[1],
      y0 + s * pt[0] + c * pt[1],
      z0 + pt[2],
    });
  }
}

sensor_msgs::msg::PointCloud2 createCloudXyz32(
  const std_msgs::msg::Header & header, const std::vector<Point3> & points)
{
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header = header;
  cloud.height = 1;
  cloud.width = static_cast<std::uint32_t>(points.size());
  cloud.is_bigendian = false;
  cloud.is_dense = true;
  cloud.point_step = 12;
  cloud.row_step = cloud.point_step * cloud.width;

  const char * names[3] = {"x", "y", "z"};
  cloud.fields.resize(3);
  for (int i = 0; i < 3; ++i) {
    cloud.fields[i].name = names[i];
    cloud.fields[i].offset = static_cast<std::uint32_t>(i * 4);
    cloud.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    cloud.fields[i].count = 1;
  }

  cloud.data.resize(cloud.row_step);
  auto * dst = cloud.data.data();
  for (const auto & pt : points) {
    const float xyz[3] = {
      static_cast<float>(pt[0]),
      static_cast<float>(pt[1]),
      static_cast<float>(pt[2]),
    };
    std::memcpy(dst, xyz, sizeof(xyz));
    dst += 12;
  }
  return cloud;
}
}  // namespace

class PeerObstacleBridge : public rclcpp::Node
{
public:
  PeerObstacleBridge()
  : rclcpp::Node("peer_obstacle_bridge")
  {
    timeout_ = declare_parameter<double>("peer_pose_timeout_sec", 1.5);
    skew_ = declare_parameter<double>("clock_skew_warn_sec", 0.5);
    const double inflation = declare_parameter<double>("safety_inflation_m", 0.18);
    prediction_horizon_ = declare_parameter<double>("prediction_horizon_sec", 1.8);
    prediction_step_ = declare_parameter<double>("prediction_step_sec", 0.36);
    max_prediction_dist_ = declare_parameter<double>("max_prediction_distance_m", 2.8);
    right_pass_bias_ = declare_parameter<double>("right_pass_bias_m", 0.25);
    head_on_range_ = declare_parameter<double>("head_on_range_m", 8.0);
    const double publish_rate_hz = declare_parameter<double>("publish_rate_hz", 20.0);
    use_tf_fallback_ = declare_parameter<bool>("use_tf_fallback", false);

    if (!posFin(timeout_) || !posFin(skew_) || !posFin(prediction_step_) ||
      !posFin(publish_rate_hz) || !nonNegFin(prediction_horizon_) ||
      !nonNegFin(max_prediction_dist_) || !nonNegFin(right_pass_bias_) ||
      !nonNegFin(head_on_range_))
    {
      throw std::invalid_argument("invalid peer bridge parameters");
    }

    const std::map<std::string, std::vector<double>> defaults = {
      {"ackermann", {-0.38, 0.50, -0.32, 0.32, -0.10, 0.55}},
      {"diff_drive", {-0.39, 0.39, -0.25, 0.25, -0.10, 0.55}},
    };

    for (const char * cname : kRobots) {
      const std::string name(cname);
      const auto bounds = declare_parameter<std::vector<double>>(
        name + ".cuboid", defaults.at(name));
      shells_[name] = buildSurface(bounds, inflation, 5, 4);
      pred_shells_[name] = buildSurface(bounds, inflation + 0.04, 4, 3);
      cloud_pubs_[name] = create_publisher<sensor_msgs::msg::PointCloud2>(
        "/" + name + "/coop/external_obstacles", sensorQos());
      tf_vel_[name] = {0.0, 0.0};

      loc_odom_subs_.push_back(create_subscription<nav_msgs::msg::Odometry>(
        "/" + name + "/localization/odometry", sensorQos(),
        [this, name](const nav_msgs::msg::Odometry::ConstSharedPtr & msg) {
          loc_odoms_[name] = msg;
        }));
      chassis_odom_subs_.push_back(create_subscription<nav_msgs::msg::Odometry>(
        "/" + name + "/odom", sensorQos(),
        [this, name](const nav_msgs::msg::Odometry::ConstSharedPtr & msg) {
          chassis_odoms_[name] = msg;
        }));
    }

    if (use_tf_fallback_) {
      tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
    }

    const auto period_ms = std::max<int64_t>(
      1, static_cast<int64_t>(std::llround(1000.0 / publish_rate_hz)));
    timer_ = create_wall_timer(
      std::chrono::milliseconds(period_ms),
      std::bind(&PeerObstacleBridge::tick, this));
  }

private:
  static bool posFin(double v) {return std::isfinite(v) && v > 0.0;}
  static bool nonNegFin(double v) {return std::isfinite(v) && v >= 0.0;}

  struct PrevPose
  {
    double stamp{0.0};
    double x{0.0};
    double y{0.0};
    double yaw{0.0};
  };

  std::optional<geometry_msgs::msg::PoseStamped> readPose(const std::string & name)
  {
    auto it = loc_odoms_.find(name);
    if (it != loc_odoms_.end() && it->second != nullptr) {
      const auto & odom = *it->second;
      if (odom.header.frame_id == "map" &&
        (odom.child_frame_id.empty() || odom.child_frame_id == name + "/base_link") &&
        fresh(*this, odom.header.stamp, timeout_, skew_) &&
        poseValid(odom.pose.pose))
      {
        geometry_msgs::msg::PoseStamped ps;
        ps.header = odom.header;
        ps.pose = odom.pose.pose;
        return ps;
      }
    }
    if (tf_buffer_) {
      try {
        const auto tf = tf_buffer_->lookupTransform("map", name + "/base_link", tf2::TimePointZero);
        if (fresh(*this, tf.header.stamp, timeout_, skew_)) {
          geometry_msgs::msg::PoseStamped ps;
          ps.header = tf.header;
          ps.pose.position.x = tf.transform.translation.x;
          ps.pose.position.y = tf.transform.translation.y;
          ps.pose.position.z = tf.transform.translation.z;
          ps.pose.orientation = tf.transform.rotation;
          if (poseValid(ps.pose)) {
            return ps;
          }
        }
      } catch (const tf2::TransformException &) {
      }
    }
    return std::nullopt;
  }

  void updatePoseVelocity(const std::string & name, const geometry_msgs::msg::PoseStamped & ps)
  {
    const double stamp = stampSec(ps.header.stamp);
    const auto yaw_opt = yawOf(ps.pose.orientation);
    if (!yaw_opt.has_value()) {
      return;
    }
    const double yaw = *yaw_opt;
    const auto & p = ps.pose.position;
    auto it = prev_pose_.find(name);
    if (it != prev_pose_.end()) {
      const double dt = stamp - it->second.stamp;
      if (dt >= 0.02 && dt <= 1.0) {
        const double dx = p.x - it->second.x;
        const double dy = p.y - it->second.y;
        double vx = (dx * std::cos(yaw) + dy * std::sin(yaw)) / dt;
        double wz = normalizeAngle(yaw - it->second.yaw) / dt;
        if (std::isfinite(vx) && std::isfinite(wz)) {
          vx = std::clamp(vx, -2.5, 2.5);
          wz = std::clamp(wz, -2.5, 2.5);
          auto & cur = tf_vel_[name];
          cur.first = 0.5 * cur.first + 0.5 * vx;
          cur.second = 0.5 * cur.second + 0.5 * wz;
        }
        it->second = PrevPose{stamp, p.x, p.y, yaw};
      } else if (dt > 1.0 || dt < 0.0) {
        tf_vel_[name] = {0.0, 0.0};
        it->second = PrevPose{stamp, p.x, p.y, yaw};
      }
    } else {
      prev_pose_[name] = PrevPose{stamp, p.x, p.y, yaw};
    }
  }

  std::pair<double, double> velocityOf(const std::string & name)
  {
    auto it = chassis_odoms_.find(name);
    if (it != chassis_odoms_.end() && it->second != nullptr &&
      fresh(*this, it->second->header.stamp, timeout_, skew_))
    {
      const double vx = it->second->twist.twist.linear.x;
      const double wz = it->second->twist.twist.angular.z;
      if (std::isfinite(vx) && std::isfinite(wz)) {
        return {std::clamp(vx, -2.5, 2.5), std::clamp(wz, -2.5, 2.5)};
      }
    }
    return tf_vel_[name];
  }

  double headOnFactor(
    const geometry_msgs::msg::PoseStamped & peer_ps,
    const geometry_msgs::msg::PoseStamped * target_ps,
    double peer_vx, double target_vx) const
  {
    if (target_ps == nullptr || right_pass_bias_ <= 0.0) {
      return 0.0;
    }
    const auto & pp = peer_ps.pose.position;
    const auto & tp = target_ps->pose.position;
    const double dx = tp.x - pp.x;
    const double dy = tp.y - pp.y;
    const double dist = std::hypot(dx, dy);
    if (!std::isfinite(dist) || dist < 0.5 || dist > head_on_range_) {
      return 0.0;
    }
    const auto peer_yaw = yawOf(peer_ps.pose.orientation);
    const auto target_yaw = yawOf(target_ps->pose.orientation);
    if (!peer_yaw.has_value() || !target_yaw.has_value()) {
      return 0.0;
    }
    const double ux = dx / dist;
    const double uy = dy / dist;
    const double peer_facing = std::cos(*peer_yaw) * ux + std::sin(*peer_yaw) * uy;
    const double target_facing = -(std::cos(*target_yaw) * ux + std::sin(*target_yaw) * uy);
    if (peer_facing < 0.35 || target_facing < 0.35) {
      return 0.0;
    }
    const double closing = std::max(0.0, peer_vx) * peer_facing +
      std::max(0.0, target_vx) * target_facing;
    if (closing < 0.15) {
      return 0.0;
    }
    return std::min(1.0, (head_on_range_ - dist) / std::max(1.0, head_on_range_ * 0.5));
  }

  void appendPredictedCorridor(
    const std::string & peer,
    const geometry_msgs::msg::PoseStamped & peer_ps,
    const std::string & target,
    const geometry_msgs::msg::PoseStamped * target_ps,
    std::vector<Point3> & out)
  {
    if (prediction_horizon_ <= 0.0 || max_prediction_dist_ <= 0.0) {
      return;
    }
    const auto [vx, wz] = velocityOf(peer);
    if (std::abs(vx) < 0.08) {
      return;
    }
    const double target_vx = (target_ps != nullptr) ? velocityOf(target).first : 0.0;
    const auto yaw_opt = yawOf(peer_ps.pose.orientation);
    if (!yaw_opt.has_value()) {
      return;
    }
    double x = peer_ps.pose.position.x;
    double y = peer_ps.pose.position.y;
    const double z = peer_ps.pose.position.z;
    double yaw = *yaw_opt;

    const double head_on = headOnFactor(peer_ps, target_ps, vx, target_vx);
    const auto & shell = pred_shells_.at(peer);
    double traveled = 0.0;
    double t = 0.0;
    for (int step = 0; step < 5; ++step) {
      double dt = std::min(prediction_step_, prediction_horizon_ - t);
      if (dt <= 1e-3) {
        break;
      }
      double step_dist = std::abs(vx) * dt;
      if (traveled + step_dist > max_prediction_dist_) {
        dt = std::max(0.0, (max_prediction_dist_ - traveled) / std::abs(vx));
        if (dt <= 1e-3) {
          break;
        }
        step_dist = std::abs(vx) * dt;
      }
      const double mid_yaw = yaw + 0.5 * wz * dt;
      x += vx * std::cos(mid_yaw) * dt;
      y += vx * std::sin(mid_yaw) * dt;
      yaw = normalizeAngle(yaw + wz * dt);
      t += dt;
      traveled += step_dist;

      const double bias = right_pass_bias_ * head_on *
        std::min(1.0, t / std::max(0.5, prediction_horizon_));
      const double bx = x + std::sin(yaw) * bias;
      const double by = y - std::cos(yaw) * bias;
      appendTransformed2d(shell, bx, by, z, yaw, out);
    }
  }

  void tick()
  {
    std::map<std::string, geometry_msgs::msg::PoseStamped> poses;
    for (const char * cname : kRobots) {
      const std::string name(cname);
      if (auto ps = readPose(name)) {
        updatePoseVelocity(name, *ps);
        poses[name] = std::move(*ps);
      }
    }

    const bool skewed = poses.size() == 2 &&
      std::abs(
        stampSec(poses.at(kRobots[0]).header.stamp) -
        stampSec(poses.at(kRobots[1]).header.stamp)) > skew_;
    const bool ready = !poses.empty() && !skewed;
    if (!available_.has_value() || *available_ != ready) {
      if (!ready) {
        RCLCPP_WARN(get_logger(), "peer obstacles incomplete or skewed across vehicles");
      }
      available_ = ready;
    }

    const std::array<std::pair<std::string, std::string>, 2> pairs = {{
      {kRobots[0], kRobots[1]},
      {kRobots[1], kRobots[0]},
    }};
    for (const auto & [target, peer] : pairs) {
      std_msgs::msg::Header header;
      header.frame_id = "map";
      header.stamp = get_clock()->now();
      std::vector<Point3> points;
      auto peer_it = poses.find(peer);
      if (peer_it != poses.end()) {
        header.stamp = peer_it->second.header.stamp;
        points = transformPoints(shells_.at(peer), peer_it->second.pose);
        auto target_it = poses.find(target);
        const auto * target_ptr = (target_it != poses.end()) ? &target_it->second : nullptr;
        appendPredictedCorridor(peer, peer_it->second, target, target_ptr, points);
        if (points.size() > kMaxExternalCloudPoints) {
          points.resize(kMaxExternalCloudPoints);
        }
      }
      cloud_pubs_.at(target)->publish(createCloudXyz32(header, points));
    }
  }

  double timeout_{1.5};
  double skew_{0.5};
  double prediction_horizon_{1.8};
  double prediction_step_{0.36};
  double max_prediction_dist_{2.8};
  double right_pass_bias_{0.25};
  double head_on_range_{8.0};
  bool use_tf_fallback_{false};

  std::map<std::string, std::vector<Point3>> shells_;
  std::map<std::string, std::vector<Point3>> pred_shells_;
  std::map<std::string, rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr> cloud_pubs_;
  std::map<std::string, nav_msgs::msg::Odometry::ConstSharedPtr> loc_odoms_;
  std::map<std::string, nav_msgs::msg::Odometry::ConstSharedPtr> chassis_odoms_;
  std::vector<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr> loc_odom_subs_;
  std::vector<rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr> chassis_odom_subs_;
  std::map<std::string, PrevPose> prev_pose_;
  std::map<std::string, std::pair<double, double>> tf_vel_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::optional<bool> available_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace dddmr_coop

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<dddmr_coop::PeerObstacleBridge>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
