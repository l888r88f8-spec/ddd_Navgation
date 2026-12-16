#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nav_msgs/msg/odometry.hpp>
#include <nlohmann/json.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>

#include "coop_common.hpp"

namespace dddmr_coop
{
namespace
{

constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

bool isValidMode(const std::string & mode)
{
  return mode == "none" ||
         mode == "lidar_drop" ||
         mode == "lidar_noise" ||
         mode == "gradual_drift" ||
         mode == "low_cost_mask" ||
         mode == "weak_network";
}

struct XyzOffsets
{
  int x{-1};
  int y{-1};
  int z{-1};
  bool valid() const {return x >= 0 && y >= 0 && z >= 0;}
};

XyzOffsets findFloat32XyzOffsets(const sensor_msgs::msg::PointCloud2 & cloud)
{
  XyzOffsets off;
  for (const auto & field : cloud.fields) {
    if (field.datatype != sensor_msgs::msg::PointField::FLOAT32 || field.count < 1) {
      continue;
    }
    if (field.offset + sizeof(float) > cloud.point_step) {
      continue;
    }
    if (field.name == "x") {
      off.x = static_cast<int>(field.offset);
    } else if (field.name == "y") {
      off.y = static_cast<int>(field.offset);
    } else if (field.name == "z") {
      off.z = static_cast<int>(field.offset);
    }
  }
  return off;
}

void rotateQuaternionByYaw(geometry_msgs::msg::Quaternion & q, double delta_yaw)
{
  const double half = 0.5 * delta_yaw;
  const double cz = std::cos(half);
  const double sz = std::sin(half);
  // q_out = q_z(delta_yaw) * q
  const double w = cz * q.w - sz * q.z;
  const double x = cz * q.x - sz * q.y;
  const double y = cz * q.y + sz * q.x;
  const double z = cz * q.z + sz * q.w;
  const double norm = std::sqrt(w * w + x * x + y * y + z * z);
  if (std::isfinite(norm) && norm > 1e-8) {
    q.w = w / norm;
    q.x = x / norm;
    q.y = y / norm;
    q.z = z / norm;
  }
}

template<typename MsgT>
struct DelayedPacket
{
  double deliver_sec{0.0};
  std::uint64_t seq{0};
  MsgT msg;

  bool operator>(const DelayedPacket & other) const
  {
    if (deliver_sec != other.deliver_sec) {
      return deliver_sec > other.deliver_sec;
    }
    return seq > other.seq;
  }
};

}  // namespace

class FaultInjector : public rclcpp::Node
{
public:
  FaultInjector()
  : rclcpp::Node("fault_injector")
  {
    std::string ns = get_namespace();
    while (!ns.empty() && ns.front() == '/') {
      ns.erase(ns.begin());
    }
    while (!ns.empty() && ns.back() == '/') {
      ns.pop_back();
    }
    robot_ = declare_parameter<std::string>("robot", ns.empty() ? "robot" : ns);

    cfg_.active = declare_parameter<bool>("active", false);
    cfg_.fault_mode = declare_parameter<std::string>("fault_mode", "none");
    cfg_.comms_degrade_enabled = declare_parameter<bool>("comms_degrade_enabled", false);
    cfg_.trigger_after_sec = declare_parameter<double>("trigger_after_sec", -1.0);
    cfg_.duration_sec = declare_parameter<double>("duration_sec", -1.0);
    cfg_.seed = declare_parameter<std::int64_t>("seed", 42);

    cfg_.lidar_drop_rate = declare_parameter<double>("lidar_drop_rate", 1.0);
    cfg_.lidar_noise_stddev_m = declare_parameter<double>("lidar_noise_stddev_m", 0.35);
    cfg_.lidar_outlier_ratio = declare_parameter<double>("lidar_outlier_ratio", 0.05);
    cfg_.lidar_outlier_range_m = declare_parameter<double>("lidar_outlier_range_m", 6.0);

    cfg_.low_cost_full_mask = declare_parameter<bool>("low_cost_full_mask", true);
    cfg_.low_cost_publish_empty = declare_parameter<bool>("low_cost_publish_empty", false);
    cfg_.low_cost_max_range_m = declare_parameter<double>("low_cost_max_range_m", 3.5);
    cfg_.low_cost_fov_deg = declare_parameter<double>("low_cost_fov_deg", 70.0);

    cfg_.drift_rate_x_mps = declare_parameter<double>("drift_rate_x_mps", 0.08);
    cfg_.drift_rate_y_mps = declare_parameter<double>("drift_rate_y_mps", 0.04);
    cfg_.drift_rate_z_mps = declare_parameter<double>("drift_rate_z_mps", 0.0);
    cfg_.drift_rate_yaw_rps = declare_parameter<double>("drift_rate_yaw_rps", 0.03);
    cfg_.drift_max_xy_m = declare_parameter<double>("drift_max_xy_m", 3.0);
    cfg_.drift_max_yaw_rad = declare_parameter<double>("drift_max_yaw_rad", 0.8);
    cfg_.odom_noise_xy_m = declare_parameter<double>("odom_noise_xy_m", 0.0);
    cfg_.odom_noise_yaw_rad = declare_parameter<double>("odom_noise_yaw_rad", 0.0);

    cfg_.comms_drop_rate = declare_parameter<double>("comms_drop_rate", 0.25);
    cfg_.comms_burst_loss_prob = declare_parameter<double>("comms_burst_loss_prob", 0.02);
    cfg_.comms_burst_duration_sec = declare_parameter<double>("comms_burst_duration_sec", 0.8);
    cfg_.comms_latency_ms = declare_parameter<double>("comms_latency_ms", 150.0);
    cfg_.comms_jitter_ms = declare_parameter<double>("comms_jitter_ms", 50.0);
    cfg_.comms_max_hz = declare_parameter<double>("comms_max_hz", 0.0);
    cfg_.comms_max_queue = declare_parameter<int>("comms_max_queue", 256);

    validateConfigOrThrow(cfg_);
    rng_.seed(static_cast<std::uint64_t>(cfg_.seed));

    lidar_in_topic_ = declare_parameter<std::string>("lidar_in_topic", "lidar/points");
    lidar_out_topic_ = declare_parameter<std::string>("lidar_out_topic", "lidar/points_injected");
    odom_in_topic_ = declare_parameter<std::string>("odom_in_topic", "localization/odometry_raw");
    odom_out_topic_ = declare_parameter<std::string>("odom_out_topic", "localization/odometry");
    comms_cloud_in_topic_ = declare_parameter<std::string>(
      "comms_cloud_in_topic", "coop/external_obstacles_raw");
    comms_cloud_out_topic_ = declare_parameter<std::string>(
      "comms_cloud_out_topic", "coop/external_obstacles");
    comms_odom_in_topic_ = declare_parameter<std::string>("comms_odom_in_topic", "");
    comms_odom_out_topic_ = declare_parameter<std::string>("comms_odom_out_topic", "");
    status_topic_ = declare_parameter<std::string>("status_topic", "coop/fault_injector/status");

    if (!lidar_in_topic_.empty() && !lidar_out_topic_.empty()) {
      lidar_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(lidar_out_topic_, sensorQos());
      lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        lidar_in_topic_, sensorQos(),
        std::bind(&FaultInjector::onLidar, this, std::placeholders::_1));
    }

    if (!odom_in_topic_.empty() && !odom_out_topic_.empty()) {
      odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
        odom_out_topic_, rclcpp::QoS(5).reliable());
      odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_in_topic_, sensorQos(),
        std::bind(&FaultInjector::onOdom, this, std::placeholders::_1));
    }

    if (!comms_cloud_in_topic_.empty() && !comms_cloud_out_topic_.empty()) {
      comms_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        comms_cloud_out_topic_, sensorQos());
      comms_cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        comms_cloud_in_topic_, sensorQos(),
        std::bind(&FaultInjector::onCommsCloud, this, std::placeholders::_1));
    }

    if (!comms_odom_in_topic_.empty() && !comms_odom_out_topic_.empty()) {
      comms_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
        comms_odom_out_topic_, sensorQos());
      comms_odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        comms_odom_in_topic_, sensorQos(),
        std::bind(&FaultInjector::onCommsOdom, this, std::placeholders::_1));
    }

    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, stateQos());
    reset_srv_ = create_service<std_srvs::srv::Trigger>(
      "coop/fault_injector/reset",
      std::bind(&FaultInjector::onReset, this, std::placeholders::_1, std::placeholders::_2));

    param_cb_handle_ = add_on_set_parameters_callback(
      std::bind(&FaultInjector::onSetParameters, this, std::placeholders::_1));

    flush_timer_ = create_wall_timer(
      std::chrono::milliseconds(5),
      std::bind(&FaultInjector::onFlushTick, this));
    status_timer_ = create_wall_timer(
      std::chrono::milliseconds(500),
      std::bind(&FaultInjector::publishStatus, this));

    RCLCPP_INFO(
      get_logger(),
      "fault_injector ready (robot=%s, mode=%s, active=%s, comms_degrade=%s)",
      robot_.c_str(), cfg_.fault_mode.c_str(),
      cfg_.active ? "true" : "false",
      cfg_.comms_degrade_enabled ? "true" : "false");
    publishStatus();
  }

private:
  struct Config
  {
    bool active{false};
    std::string fault_mode{"none"};
    bool comms_degrade_enabled{false};
    double trigger_after_sec{-1.0};
    double duration_sec{-1.0};
    std::int64_t seed{42};

    double lidar_drop_rate{1.0};
    double lidar_noise_stddev_m{0.35};
    double lidar_outlier_ratio{0.05};
    double lidar_outlier_range_m{6.0};

    bool low_cost_full_mask{true};
    bool low_cost_publish_empty{false};
    double low_cost_max_range_m{3.5};
    double low_cost_fov_deg{70.0};

    double drift_rate_x_mps{0.08};
    double drift_rate_y_mps{0.04};
    double drift_rate_z_mps{0.0};
    double drift_rate_yaw_rps{0.03};
    double drift_max_xy_m{3.0};
    double drift_max_yaw_rad{0.8};
    double odom_noise_xy_m{0.0};
    double odom_noise_yaw_rad{0.0};

    double comms_drop_rate{0.25};
    double comms_burst_loss_prob{0.02};
    double comms_burst_duration_sec{0.8};
    double comms_latency_ms{150.0};
    double comms_jitter_ms{50.0};
    double comms_max_hz{0.0};
    int comms_max_queue{256};
  };

  struct Stats
  {
    std::uint64_t lidar_in{0};
    std::uint64_t lidar_out{0};
    std::uint64_t lidar_dropped{0};
    std::uint64_t odom_in{0};
    std::uint64_t odom_out{0};
    std::uint64_t comms_in{0};
    std::uint64_t comms_out{0};
    std::uint64_t comms_dropped{0};
    std::uint64_t comms_bytes_out{0};
    double last_drift_x{0.0};
    double last_drift_y{0.0};
    double last_drift_z{0.0};
    double last_drift_yaw{0.0};
  };

  static std::string validateConfig(const Config & c)
  {
    if (!isValidMode(c.fault_mode)) {
      return "fault_mode must be one of: none, lidar_drop, lidar_noise, gradual_drift, low_cost_mask, weak_network";
    }
    const auto inUnit = [](double v) {return std::isfinite(v) && v >= 0.0 && v <= 1.0;};
    const auto nonNeg = [](double v) {return std::isfinite(v) && v >= 0.0;};
    if (!inUnit(c.lidar_drop_rate) || !inUnit(c.lidar_outlier_ratio) ||
      !inUnit(c.comms_drop_rate) || !inUnit(c.comms_burst_loss_prob))
    {
      return "rate/ratio parameters must be within [0.0, 1.0]";
    }
    if (!nonNeg(c.lidar_noise_stddev_m) || !nonNeg(c.lidar_outlier_range_m) ||
      !nonNeg(c.low_cost_max_range_m) || !nonNeg(c.low_cost_fov_deg) ||
      c.low_cost_fov_deg > 360.0 ||
      !nonNeg(c.drift_max_xy_m) || !nonNeg(c.drift_max_yaw_rad) ||
      !nonNeg(c.odom_noise_xy_m) || !nonNeg(c.odom_noise_yaw_rad) ||
      !nonNeg(c.comms_burst_duration_sec) || !nonNeg(c.comms_latency_ms) ||
      !nonNeg(c.comms_jitter_ms) || !nonNeg(c.comms_max_hz) ||
      c.comms_max_queue < 1)
    {
      return "invalid negative or out-of-range fault parameter";
    }
    if (!std::isfinite(c.drift_rate_x_mps) || !std::isfinite(c.drift_rate_y_mps) ||
      !std::isfinite(c.drift_rate_z_mps) || !std::isfinite(c.drift_rate_yaw_rps) ||
      !std::isfinite(c.trigger_after_sec) || !std::isfinite(c.duration_sec))
    {
      return "non-finite drift or schedule parameter";
    }
    return "";
  }

  static void validateConfigOrThrow(const Config & c)
  {
    const auto err = validateConfig(c);
    if (!err.empty()) {
      throw std::invalid_argument(err);
    }
  }

  double nowSec()
  {
    const auto ros_ns = get_clock()->now().nanoseconds();
    if (ros_ns > 0) {
      return static_cast<double>(ros_ns) * 1e-9;
    }
    return monoNowSec();
  }

  bool updateScheduleLocked(double now, double & elapsed_fault)
  {
    if (!schedule_origin_sec_.has_value()) {
      schedule_origin_sec_ = now;
    }
    bool effective = cfg_.active;
    if (!effective && cfg_.trigger_after_sec > 0.0 && !auto_triggered_) {
      if ((now - *schedule_origin_sec_) >= cfg_.trigger_after_sec) {
        effective = true;
        auto_triggered_ = true;
        cfg_.active = true;
      }
    }
    if (effective) {
      if (!fault_start_sec_.has_value()) {
        fault_start_sec_ = now;
      }
      elapsed_fault = std::max(0.0, now - *fault_start_sec_);
      if (cfg_.duration_sec > 0.0 && elapsed_fault >= cfg_.duration_sec) {
        cfg_.active = false;
        effective = false;
        fault_start_sec_.reset();
        elapsed_fault = 0.0;
      }
    } else {
      fault_start_sec_.reset();
      elapsed_fault = 0.0;
    }
    return effective;
  }

  rcl_interfaces::msg::SetParametersResult onSetParameters(
    const std::vector<rclcpp::Parameter> & params)
  {
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;

    std::lock_guard<std::mutex> lock(mu_);
    const bool time_mode_changed = changesTimeMode(*this, params);
    Config next = cfg_;
    bool seed_changed = false;
    bool mode_or_active_changed = false;

    for (const auto & p : params) {
      const auto & name = p.get_name();
      try {
        if (name == "active") {
          const bool v = p.as_bool();
          if (v != next.active) {
            mode_or_active_changed = true;
          }
          next.active = v;
        } else if (name == "fault_mode") {
          const std::string v = p.as_string();
          if (v != next.fault_mode) {
            mode_or_active_changed = true;
          }
          next.fault_mode = v;
        } else if (name == "comms_degrade_enabled") {
          next.comms_degrade_enabled = p.as_bool();
        } else if (name == "trigger_after_sec") {
          next.trigger_after_sec = p.as_double();
          auto_triggered_ = false;
          schedule_origin_sec_ = nowSec();
        } else if (name == "duration_sec") {
          next.duration_sec = p.as_double();
        } else if (name == "seed") {
          next.seed = p.as_int();
          seed_changed = true;
        } else if (name == "lidar_drop_rate") {
          next.lidar_drop_rate = p.as_double();
        } else if (name == "lidar_noise_stddev_m") {
          next.lidar_noise_stddev_m = p.as_double();
        } else if (name == "lidar_outlier_ratio") {
          next.lidar_outlier_ratio = p.as_double();
        } else if (name == "lidar_outlier_range_m") {
          next.lidar_outlier_range_m = p.as_double();
        } else if (name == "low_cost_full_mask") {
          next.low_cost_full_mask = p.as_bool();
        } else if (name == "low_cost_publish_empty") {
          next.low_cost_publish_empty = p.as_bool();
        } else if (name == "low_cost_max_range_m") {
          next.low_cost_max_range_m = p.as_double();
        } else if (name == "low_cost_fov_deg") {
          next.low_cost_fov_deg = p.as_double();
        } else if (name == "drift_rate_x_mps") {
          next.drift_rate_x_mps = p.as_double();
        } else if (name == "drift_rate_y_mps") {
          next.drift_rate_y_mps = p.as_double();
        } else if (name == "drift_rate_z_mps") {
          next.drift_rate_z_mps = p.as_double();
        } else if (name == "drift_rate_yaw_rps") {
          next.drift_rate_yaw_rps = p.as_double();
        } else if (name == "drift_max_xy_m") {
          next.drift_max_xy_m = p.as_double();
        } else if (name == "drift_max_yaw_rad") {
          next.drift_max_yaw_rad = p.as_double();
        } else if (name == "odom_noise_xy_m") {
          next.odom_noise_xy_m = p.as_double();
        } else if (name == "odom_noise_yaw_rad") {
          next.odom_noise_yaw_rad = p.as_double();
        } else if (name == "comms_drop_rate") {
          next.comms_drop_rate = p.as_double();
        } else if (name == "comms_burst_loss_prob") {
          next.comms_burst_loss_prob = p.as_double();
        } else if (name == "comms_burst_duration_sec") {
          next.comms_burst_duration_sec = p.as_double();
        } else if (name == "comms_latency_ms") {
          next.comms_latency_ms = p.as_double();
        } else if (name == "comms_jitter_ms") {
          next.comms_jitter_ms = p.as_double();
        } else if (name == "comms_max_hz") {
          next.comms_max_hz = p.as_double();
        } else if (name == "comms_max_queue") {
          next.comms_max_queue = static_cast<int>(p.as_int());
        }
      } catch (const std::exception & ex) {
        res.successful = false;
        res.reason = ex.what();
        return res;
      }
    }

    const auto err = validateConfig(next);
    if (!err.empty()) {
      res.successful = false;
      res.reason = err;
      return res;
    }

    cfg_ = next;
    if (time_mode_changed) {
      schedule_origin_sec_.reset();
      fault_start_sec_.reset();
      burst_until_sec_ = -std::numeric_limits<double>::infinity();
      last_comms_cloud_emit_sec_ = -std::numeric_limits<double>::infinity();
      last_comms_odom_emit_sec_ = -std::numeric_limits<double>::infinity();
      while (!delayed_clouds_.empty()) {
        delayed_clouds_.pop();
      }
      while (!delayed_odoms_.empty()) {
        delayed_odoms_.pop();
      }
      status_dirty_ = true;
    }
    if (seed_changed) {
      rng_.seed(static_cast<std::uint64_t>(cfg_.seed));
    }
    if (mode_or_active_changed) {
      if (cfg_.active) {
        fault_start_sec_ = nowSec();
      } else {
        fault_start_sec_.reset();
        stats_.last_drift_x = 0.0;
        stats_.last_drift_y = 0.0;
        stats_.last_drift_z = 0.0;
        stats_.last_drift_yaw = 0.0;
      }
      status_dirty_ = true;
    }
    return res;
  }

  void onReset(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> res)
  {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stats_ = Stats{};
      fault_start_sec_.reset();
      schedule_origin_sec_ = nowSec();
      auto_triggered_ = false;
      burst_until_sec_ = -std::numeric_limits<double>::infinity();
      last_comms_cloud_emit_sec_ = -std::numeric_limits<double>::infinity();
      last_comms_odom_emit_sec_ = -std::numeric_limits<double>::infinity();
      while (!delayed_clouds_.empty()) {
        delayed_clouds_.pop();
      }
      while (!delayed_odoms_.empty()) {
        delayed_odoms_.pop();
      }
      rng_.seed(static_cast<std::uint64_t>(cfg_.seed));
      status_dirty_ = true;
    }
    publishStatus();
    res->success = true;
    res->message = "fault_injector state reset";
  }

  void onLidar(const sensor_msgs::msg::PointCloud2::ConstSharedPtr & msg)
  {
    const double now = nowSec();
    bool drop = false;
    bool publish_original = false;
    sensor_msgs::msg::PointCloud2 out;

    {
      std::lock_guard<std::mutex> lock(mu_);
      ++stats_.lidar_in;
      double elapsed = 0.0;
      const bool active = updateScheduleLocked(now, elapsed);
      if (!active || cfg_.fault_mode == "none" ||
        cfg_.fault_mode == "gradual_drift" || cfg_.fault_mode == "weak_network")
      {
        publish_original = true;
        ++stats_.lidar_out;
      } else if (cfg_.fault_mode == "lidar_drop") {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        if (u01(rng_) < cfg_.lidar_drop_rate) {
          drop = true;
          ++stats_.lidar_dropped;
        } else {
          publish_original = true;
          ++stats_.lidar_out;
        }
      } else if (cfg_.fault_mode == "low_cost_mask") {
        if (cfg_.low_cost_full_mask) {
          if (cfg_.low_cost_publish_empty) {
            out.header = msg->header;
            out.height = 1;
            out.width = 0;
            out.fields = msg->fields;
            out.is_bigendian = msg->is_bigendian;
            out.point_step = msg->point_step;
            out.row_step = 0;
            out.is_dense = true;
            ++stats_.lidar_out;
          } else {
            drop = true;
            ++stats_.lidar_dropped;
          }
        } else {
          out = filterLowCostFov(*msg);
          ++stats_.lidar_out;
        }
      } else if (cfg_.fault_mode == "lidar_noise") {
        out = applyLidarNoise(*msg);
        ++stats_.lidar_out;
      }
    }

    if (drop) {
      return;
    }
    if (publish_original) {
      lidar_pub_->publish(*msg);
    } else {
      lidar_pub_->publish(out);
    }
  }

  sensor_msgs::msg::PointCloud2 applyLidarNoise(const sensor_msgs::msg::PointCloud2 & in)
  {
    sensor_msgs::msg::PointCloud2 out = in;
    const auto off = findFloat32XyzOffsets(out);
    if (!off.valid() || out.point_step == 0 || out.data.empty()) {
      return out;
    }
    const std::size_t n_pts = out.data.size() / out.point_step;
    std::normal_distribution<float> gauss(0.0f, static_cast<float>(cfg_.lidar_noise_stddev_m));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<float> outlier(
      -static_cast<float>(cfg_.lidar_outlier_range_m),
      static_cast<float>(cfg_.lidar_outlier_range_m));

    auto * base = out.data.data();
    for (std::size_t i = 0; i < n_pts; ++i) {
      auto * ptr = base + i * out.point_step;
      float x = 0.0f, y = 0.0f, z = 0.0f;
      std::memcpy(&x, ptr + off.x, sizeof(float));
      std::memcpy(&y, ptr + off.y, sizeof(float));
      std::memcpy(&z, ptr + off.z, sizeof(float));
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        continue;
      }
      if (cfg_.lidar_outlier_ratio > 0.0 && u01(rng_) < cfg_.lidar_outlier_ratio) {
        x += outlier(rng_);
        y += outlier(rng_);
        z += 0.25f * outlier(rng_);
      } else if (cfg_.lidar_noise_stddev_m > 0.0) {
        x += gauss(rng_);
        y += gauss(rng_);
        z += 0.5f * gauss(rng_);
      }
      std::memcpy(ptr + off.x, &x, sizeof(float));
      std::memcpy(ptr + off.y, &y, sizeof(float));
      std::memcpy(ptr + off.z, &z, sizeof(float));
    }
    return out;
  }

  sensor_msgs::msg::PointCloud2 filterLowCostFov(const sensor_msgs::msg::PointCloud2 & in)
  {
    sensor_msgs::msg::PointCloud2 out;
    out.header = in.header;
    out.height = 1;
    out.fields = in.fields;
    out.is_bigendian = in.is_bigendian;
    out.point_step = in.point_step;
    out.is_dense = true;

    const auto off = findFloat32XyzOffsets(in);
    if (!off.valid() || in.point_step == 0 || in.data.empty()) {
      out.width = 0;
      out.row_step = 0;
      return out;
    }

    const double max_r2 = cfg_.low_cost_max_range_m * cfg_.low_cost_max_range_m;
    const double half_fov_rad = 0.5 * cfg_.low_cost_fov_deg * kDegToRad;
    const std::size_t n_pts = in.data.size() / in.point_step;
    out.data.reserve(in.data.size() / 4);

    const auto * base = in.data.data();
    std::uint32_t kept = 0;
    for (std::size_t i = 0; i < n_pts; ++i) {
      const auto * ptr = base + i * in.point_step;
      float x = 0.0f, y = 0.0f, z = 0.0f;
      std::memcpy(&x, ptr + off.x, sizeof(float));
      std::memcpy(&y, ptr + off.y, sizeof(float));
      std::memcpy(&z, ptr + off.z, sizeof(float));
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        continue;
      }
      const double r2 = static_cast<double>(x) * x + static_cast<double>(y) * y;
      if (r2 > max_r2) {
        continue;
      }
      const double bearing = std::atan2(static_cast<double>(y), static_cast<double>(x));
      if (std::abs(bearing) > half_fov_rad) {
        continue;
      }
      const std::size_t old_sz = out.data.size();
      out.data.resize(old_sz + in.point_step);
      std::memcpy(out.data.data() + old_sz, ptr, in.point_step);
      ++kept;
    }
    out.width = kept;
    out.row_step = kept * out.point_step;
    return out;
  }

  void onOdom(const nav_msgs::msg::Odometry::ConstSharedPtr & msg)
  {
    const double now = nowSec();
    bool passthrough = false;
    nav_msgs::msg::Odometry out;

    {
      std::lock_guard<std::mutex> lock(mu_);
      ++stats_.odom_in;
      double elapsed = 0.0;
      const bool active = updateScheduleLocked(now, elapsed);
      if (!active || cfg_.fault_mode != "gradual_drift") {
        passthrough = true;
        stats_.last_drift_x = 0.0;
        stats_.last_drift_y = 0.0;
        stats_.last_drift_z = 0.0;
        stats_.last_drift_yaw = 0.0;
      } else {
        out = *msg;
        double dx = cfg_.drift_rate_x_mps * elapsed;
        double dy = cfg_.drift_rate_y_mps * elapsed;
        const double dz = cfg_.drift_rate_z_mps * elapsed;
        const double xy = std::hypot(dx, dy);
        if (cfg_.drift_max_xy_m > 0.0 && xy > cfg_.drift_max_xy_m) {
          const double s = cfg_.drift_max_xy_m / xy;
          dx *= s;
          dy *= s;
        }
        double dyaw = cfg_.drift_rate_yaw_rps * elapsed;
        if (cfg_.drift_max_yaw_rad > 0.0) {
          dyaw = std::clamp(dyaw, -cfg_.drift_max_yaw_rad, cfg_.drift_max_yaw_rad);
        }
        if (cfg_.odom_noise_xy_m > 0.0) {
          std::normal_distribution<double> nxy(0.0, cfg_.odom_noise_xy_m);
          dx += nxy(rng_);
          dy += nxy(rng_);
        }
        if (cfg_.odom_noise_yaw_rad > 0.0) {
          std::normal_distribution<double> nyaw(0.0, cfg_.odom_noise_yaw_rad);
          dyaw += nyaw(rng_);
        }
        out.pose.pose.position.x += dx;
        out.pose.pose.position.y += dy;
        out.pose.pose.position.z += dz;
        rotateQuaternionByYaw(out.pose.pose.orientation, dyaw);
        stats_.last_drift_x = dx;
        stats_.last_drift_y = dy;
        stats_.last_drift_z = dz;
        stats_.last_drift_yaw = dyaw;
      }
      ++stats_.odom_out;
    }

    if (passthrough) {
      odom_pub_->publish(*msg);
    } else {
      odom_pub_->publish(out);
    }
  }

  bool shouldDropOrComputeDelayLocked(
    double now, double & last_emit_sec, bool & should_drop, double & delay_sec)
  {
    double elapsed = 0.0;
    const bool active = updateScheduleLocked(now, elapsed);
    const bool comms_active =
      active && (cfg_.fault_mode == "weak_network" || cfg_.comms_degrade_enabled);
    if (!comms_active) {
      should_drop = false;
      delay_sec = 0.0;
      return false;
    }

    if (cfg_.comms_max_hz > 0.0) {
      const double min_dt = 1.0 / cfg_.comms_max_hz;
      if ((now - last_emit_sec) < min_dt) {
        should_drop = true;
        return true;
      }
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (now < burst_until_sec_) {
      should_drop = true;
      return true;
    }
    if (cfg_.comms_burst_loss_prob > 0.0 && u01(rng_) < cfg_.comms_burst_loss_prob) {
      burst_until_sec_ = now + cfg_.comms_burst_duration_sec;
      should_drop = true;
      return true;
    }
    if (cfg_.comms_drop_rate > 0.0 && u01(rng_) < cfg_.comms_drop_rate) {
      should_drop = true;
      return true;
    }

    last_emit_sec = now;
    should_drop = false;
    double latency_ms = cfg_.comms_latency_ms;
    if (cfg_.comms_jitter_ms > 0.0) {
      std::uniform_real_distribution<double> jitter(-cfg_.comms_jitter_ms, cfg_.comms_jitter_ms);
      latency_ms = std::max(0.0, latency_ms + jitter(rng_));
    }
    delay_sec = latency_ms * 1e-3;
    return true;
  }

  void onCommsCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr & msg)
  {
    const double now = nowSec();
    bool immediate = false;

    {
      std::lock_guard<std::mutex> lock(mu_);
      ++stats_.comms_in;
      bool drop = false;
      double delay_sec = 0.0;
      const bool degraded = shouldDropOrComputeDelayLocked(
        now, last_comms_cloud_emit_sec_, drop, delay_sec);
      if (!degraded || delay_sec <= 1e-4) {
        if (drop) {
          ++stats_.comms_dropped;
          return;
        }
        immediate = true;
        ++stats_.comms_out;
        stats_.comms_bytes_out += estimateCloudBytes(*msg);
      } else {
        if (drop) {
          ++stats_.comms_dropped;
          return;
        }
        if (static_cast<int>(delayed_clouds_.size()) >= cfg_.comms_max_queue) {
          ++stats_.comms_dropped;
          return;
        }
        delayed_clouds_.push(DelayedPacket<sensor_msgs::msg::PointCloud2>{
          now + delay_sec, ++pkt_seq_, *msg});
      }
    }

    if (immediate) {
      comms_cloud_pub_->publish(*msg);
    }
  }

  void onCommsOdom(const nav_msgs::msg::Odometry::ConstSharedPtr & msg)
  {
    const double now = nowSec();
    bool immediate = false;

    {
      std::lock_guard<std::mutex> lock(mu_);
      ++stats_.comms_in;
      bool drop = false;
      double delay_sec = 0.0;
      const bool degraded = shouldDropOrComputeDelayLocked(
        now, last_comms_odom_emit_sec_, drop, delay_sec);
      if (!degraded || delay_sec <= 1e-4) {
        if (drop) {
          ++stats_.comms_dropped;
          return;
        }
        immediate = true;
        ++stats_.comms_out;
        stats_.comms_bytes_out += sizeof(nav_msgs::msg::Odometry);
      } else {
        if (drop) {
          ++stats_.comms_dropped;
          return;
        }
        if (static_cast<int>(delayed_odoms_.size()) >= cfg_.comms_max_queue) {
          ++stats_.comms_dropped;
          return;
        }
        delayed_odoms_.push(DelayedPacket<nav_msgs::msg::Odometry>{
          now + delay_sec, ++pkt_seq_, *msg});
      }
    }

    if (immediate) {
      comms_odom_pub_->publish(*msg);
    }
  }

  static std::uint64_t estimateCloudBytes(const sensor_msgs::msg::PointCloud2 & cloud)
  {
    return 64ULL + cloud.fields.size() * 24ULL + cloud.data.size();
  }

  void onFlushTick()
  {
    const double now = nowSec();
    std::vector<sensor_msgs::msg::PointCloud2> ready_clouds;
    std::vector<nav_msgs::msg::Odometry> ready_odoms;
    bool need_status = false;

    {
      std::lock_guard<std::mutex> lock(mu_);
      double elapsed = 0.0;
      const bool was_active = cfg_.active;
      const bool active = updateScheduleLocked(now, elapsed);
      if (active != was_active || status_dirty_) {
        status_dirty_ = false;
        need_status = true;
      }

      while (!delayed_clouds_.empty() && delayed_clouds_.top().deliver_sec <= now) {
        ready_clouds.push_back(delayed_clouds_.top().msg);
        stats_.comms_bytes_out += estimateCloudBytes(ready_clouds.back());
        ++stats_.comms_out;
        delayed_clouds_.pop();
      }
      while (!delayed_odoms_.empty() && delayed_odoms_.top().deliver_sec <= now) {
        ready_odoms.push_back(delayed_odoms_.top().msg);
        stats_.comms_bytes_out += sizeof(nav_msgs::msg::Odometry);
        ++stats_.comms_out;
        delayed_odoms_.pop();
      }
    }

    for (const auto & cloud : ready_clouds) {
      if (comms_cloud_pub_) {
        comms_cloud_pub_->publish(cloud);
      }
    }
    for (const auto & odom : ready_odoms) {
      if (comms_odom_pub_) {
        comms_odom_pub_->publish(odom);
      }
    }
    if (need_status) {
      publishStatus();
    }
  }

  void publishStatus()
  {
    const double now = nowSec();
    nlohmann::json j;
    {
      std::lock_guard<std::mutex> lock(mu_);
      double elapsed = 0.0;
      const bool active = updateScheduleLocked(now, elapsed);
      j["stamp_sec"] = now;
      j["robot"] = robot_;
      j["active"] = active;
      j["fault_mode"] = cfg_.fault_mode;
      j["comms_degrade_enabled"] =
        active && (cfg_.fault_mode == "weak_network" || cfg_.comms_degrade_enabled);
      j["elapsed_fault_sec"] = elapsed;
      j["drift_xy_m"] = std::hypot(stats_.last_drift_x, stats_.last_drift_y);
      j["drift_x_m"] = stats_.last_drift_x;
      j["drift_y_m"] = stats_.last_drift_y;
      j["drift_z_m"] = stats_.last_drift_z;
      j["drift_yaw_rad"] = stats_.last_drift_yaw;
      j["lidar_in_frames"] = stats_.lidar_in;
      j["lidar_out_frames"] = stats_.lidar_out;
      j["lidar_dropped_frames"] = stats_.lidar_dropped;
      j["odom_in_frames"] = stats_.odom_in;
      j["odom_out_frames"] = stats_.odom_out;
      j["comms_in_frames"] = stats_.comms_in;
      j["comms_out_frames"] = stats_.comms_out;
      j["comms_dropped_frames"] = stats_.comms_dropped;
      j["comms_bytes_out"] = stats_.comms_bytes_out;
      j["comms_queued_frames"] = delayed_clouds_.size() + delayed_odoms_.size();
    }

    std_msgs::msg::String msg;
    msg.data = j.dump();
    status_pub_->publish(msg);
  }

  std::string robot_;
  std::string lidar_in_topic_;
  std::string lidar_out_topic_;
  std::string odom_in_topic_;
  std::string odom_out_topic_;
  std::string comms_cloud_in_topic_;
  std::string comms_cloud_out_topic_;
  std::string comms_odom_in_topic_;
  std::string comms_odom_out_topic_;
  std::string status_topic_;

  std::mutex mu_;
  Config cfg_;
  Stats stats_;
  std::mt19937_64 rng_{42};
  std::optional<double> schedule_origin_sec_;
  std::optional<double> fault_start_sec_;
  bool auto_triggered_{false};
  bool status_dirty_{false};
  double burst_until_sec_{-std::numeric_limits<double>::infinity()};
  double last_comms_cloud_emit_sec_{-std::numeric_limits<double>::infinity()};
  double last_comms_odom_emit_sec_{-std::numeric_limits<double>::infinity()};
  std::uint64_t pkt_seq_{0};

  std::priority_queue<
    DelayedPacket<sensor_msgs::msg::PointCloud2>,
    std::vector<DelayedPacket<sensor_msgs::msg::PointCloud2>>,
    std::greater<DelayedPacket<sensor_msgs::msg::PointCloud2>>> delayed_clouds_;
  std::priority_queue<
    DelayedPacket<nav_msgs::msg::Odometry>,
    std::vector<DelayedPacket<nav_msgs::msg::Odometry>>,
    std::greater<DelayedPacket<nav_msgs::msg::Odometry>>> delayed_odoms_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_pub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr comms_cloud_pub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr comms_cloud_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr comms_odom_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr comms_odom_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
  rclcpp::TimerBase::SharedPtr flush_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;
};

}  // namespace dddmr_coop

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<dddmr_coop::FaultInjector>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
