"""Broadcast a sparse, time-validated cuboid and motion-predicted corridor around each peer."""
import math

from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

from .mission import ROBOTS
from .ros_util import SENSOR_QOS, fresh, spin, stamp_sec, yaw_of

MAX_EXTERNAL_CLOUD_POINTS = 256


def surface(bounds, inflation, nx=4, ny=4, z_levels=None):
    if (len(bounds) != 6 or not math.isfinite(inflation) or inflation < 0
            or any(not math.isfinite(value) for value in bounds)
            or any(bounds[i] >= bounds[i + 1] for i in (0, 2, 4))):
        raise ValueError("invalid peer cuboid")
    x_lo, x_hi = bounds[0] - inflation, bounds[1] + inflation
    y_lo, y_hi = bounds[2] - inflation, bounds[3] + inflation
    xs = [x_lo + i * (x_hi - x_lo) / max(1, nx - 1) for i in range(nx)]
    ys = [y_lo + j * (y_hi - y_lo) / max(1, ny - 1) for j in range(ny)]
    if z_levels is None:
        z_lo = max(bounds[4], 0.15)
        z_hi = min(bounds[5], 0.45)
        if z_hi <= z_lo + 1e-3:
            z_levels = (0.5 * (bounds[4] + bounds[5]),)
        else:
            z_levels = (z_lo, z_hi)
    perimeter = [(x, y) for i, x in enumerate(xs) for j, y in enumerate(ys)
                 if i in (0, nx - 1) or j in (0, ny - 1)]
    return [(x, y, z) for x, y in perimeter for z in z_levels]


def transform_points(points, t):
    q = t.rotation
    magnitude = math.hypot(q.x, q.y, q.z, q.w)
    p = t.translation
    if magnitude < 1e-8 or not all(math.isfinite(v) for v in (magnitude, p.x, p.y, p.z)):
        return []
    x, y, z, w = (q.x / magnitude, q.y / magnitude, q.z / magnitude, q.w / magnitude)
    transformed = []
    for a, b, c in points:
        u, v, s = 2 * (y * c - z * b), 2 * (z * a - x * c), 2 * (x * b - y * a)
        transformed.append((p.x + a + w * u + y * s - z * v,
                            p.y + b + w * v + z * u - x * s,
                            p.z + c + w * s + x * v - y * u))
    return transformed


def transform_points_2d(points, x0, y0, z0, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x0 + c * a - s * b, y0 + s * a + c * b, z0 + c_z) for a, b, c_z in points]


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class PeerObstacleBridge(Node):
    def __init__(self):
        super().__init__("peer_obstacle_bridge")
        self.timeout = self.declare_parameter("peer_pose_timeout_sec", 1.5).value
        self.skew = self.declare_parameter("clock_skew_warn_sec", 0.5).value
        inflation = self.declare_parameter("safety_inflation_m", 0.18).value
        self.prediction_horizon = self.declare_parameter("prediction_horizon_sec", 1.8).value
        self.prediction_step = self.declare_parameter("prediction_step_sec", 0.36).value
        self.max_prediction_dist = self.declare_parameter("max_prediction_distance_m", 2.8).value
        self.right_pass_bias = self.declare_parameter("right_pass_bias_m", 0.25).value
        self.head_on_range = self.declare_parameter("head_on_range_m", 8.0).value
        publish_rate_hz = self.declare_parameter("publish_rate_hz", 20.0).value
        if (not all(math.isfinite(v) and v > 0 for v in (
                self.timeout, self.skew, self.prediction_step, publish_rate_hz))
                or not all(math.isfinite(v) and v >= 0 for v in (
                    self.prediction_horizon, self.max_prediction_dist,
                    self.right_pass_bias, self.head_on_range))):
            raise ValueError("invalid peer bridge parameters")
        defaults = {
            "ackermann": [-0.38, 0.50, -0.32, 0.32, -0.10, 0.55],
            "diff_drive": [-0.39, 0.39, -0.25, 0.25, -0.10, 0.55],
        }
        self.shells = {}
        self.pred_shells = {}
        for name in ROBOTS:
            bounds = self.declare_parameter(name + ".cuboid", defaults[name]).value
            self.shells[name] = surface(bounds, inflation, nx=5, ny=4)
            self.pred_shells[name] = surface(bounds, inflation + 0.04, nx=4, ny=3)
        self.cloud_publishers = {name: self.create_publisher(
            PointCloud2, "/" + name + "/coop/external_obstacles", SENSOR_QOS) for name in ROBOTS}
        self.odoms = {name: None for name in ROBOTS}
        self.prev_pose = {}
        self.tf_vel = {name: (0.0, 0.0) for name in ROBOTS}
        for name in ROBOTS:
            self.create_subscription(
                Odometry, "/" + name + "/odom",
                lambda msg, n=name: self.odoms.__setitem__(n, msg), SENSOR_QOS)
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.available = None
        self.create_timer(1.0 / publish_rate_hz, self.tick)

    def _update_tf_velocity(self, name, transform):
        stamp = stamp_sec(transform.header.stamp)
        p = transform.transform.translation
        try:
            yaw = yaw_of(transform.transform.rotation)
        except ValueError:
            return
        prev = self.prev_pose.get(name)
        if prev is not None:
            dt = stamp - prev[0]
            if 0.02 <= dt <= 1.0:
                dx, dy = p.x - prev[1], p.y - prev[2]
                vx = (dx * math.cos(yaw) + dy * math.sin(yaw)) / dt
                wz = normalize_angle(yaw - prev[3]) / dt
                if math.isfinite(vx) and math.isfinite(wz):
                    vx = max(-2.5, min(2.5, vx))
                    wz = max(-2.5, min(2.5, wz))
                    old_vx, old_wz = self.tf_vel[name]
                    self.tf_vel[name] = (0.5 * old_vx + 0.5 * vx, 0.5 * old_wz + 0.5 * wz)
                self.prev_pose[name] = (stamp, p.x, p.y, yaw)
            elif dt > 1.0 or dt < 0.0:
                self.tf_vel[name] = (0.0, 0.0)
                self.prev_pose[name] = (stamp, p.x, p.y, yaw)
        else:
            self.prev_pose[name] = (stamp, p.x, p.y, yaw)

    def _velocity(self, name):
        odom = self.odoms.get(name)
        if odom is not None and fresh(self, odom.header.stamp, self.timeout, self.skew):
            vx = odom.twist.twist.linear.x
            wz = odom.twist.twist.angular.z
            if math.isfinite(vx) and math.isfinite(wz):
                return max(-2.5, min(2.5, vx)), max(-2.5, min(2.5, wz))
        return self.tf_vel.get(name, (0.0, 0.0))

    def _head_on_factor(self, peer_tf, target_tf, peer_vx, target_vx):
        if target_tf is None or self.right_pass_bias <= 0.0:
            return 0.0
        pp = peer_tf.transform.translation
        tp = target_tf.transform.translation
        dx, dy = tp.x - pp.x, tp.y - pp.y
        dist = math.hypot(dx, dy)
        if not math.isfinite(dist) or dist < 0.5 or dist > self.head_on_range:
            return 0.0
        try:
            peer_yaw = yaw_of(peer_tf.transform.rotation)
            target_yaw = yaw_of(target_tf.transform.rotation)
        except ValueError:
            return 0.0
        ux, uy = dx / dist, dy / dist
        peer_facing = math.cos(peer_yaw) * ux + math.sin(peer_yaw) * uy
        target_facing = -(math.cos(target_yaw) * ux + math.sin(target_yaw) * uy)
        if peer_facing < 0.35 or target_facing < 0.35:
            return 0.0
        closing = max(0.0, peer_vx) * peer_facing + max(0.0, target_vx) * target_facing
        if closing < 0.15:
            return 0.0
        return min(1.0, (self.head_on_range - dist) / max(1.0, self.head_on_range * 0.5))

    def _predict_corridor(self, peer, peer_tf, target, target_tf):
        if self.prediction_horizon <= 0.0 or self.max_prediction_dist <= 0.0:
            return []
        vx, wz = self._velocity(peer)
        if abs(vx) < 0.08:
            return []
        target_vx = self._velocity(target)[0] if target_tf is not None else 0.0
        try:
            yaw = yaw_of(peer_tf.transform.rotation)
        except ValueError:
            return []
        p = peer_tf.transform.translation
        x, y, z = p.x, p.y, p.z
        head_on = self._head_on_factor(peer_tf, target_tf, vx, target_vx)
        shell = self.pred_shells[peer]
        predicted = []
        traveled = 0.0
        t = 0.0
        max_steps = 5
        for _ in range(max_steps):
            dt = min(self.prediction_step, self.prediction_horizon - t)
            if dt <= 1e-3:
                break
            step_dist = abs(vx) * dt
            if traveled + step_dist > self.max_prediction_dist:
                dt = max(0.0, (self.max_prediction_dist - traveled) / abs(vx))
                if dt <= 1e-3:
                    break
                step_dist = abs(vx) * dt
            mid_yaw = yaw + 0.5 * wz * dt
            x += vx * math.cos(mid_yaw) * dt
            y += vx * math.sin(mid_yaw) * dt
            yaw = normalize_angle(yaw + wz * dt)
            t += dt
            traveled += step_dist
            # In ROS base_link (+X fwd, +Y left), peer's RIGHT is -Y. Shifting peer's
            # predicted corridor slightly toward peer's right models right-hand passing
            # and nudges the observing vehicle smoothly onto its own right side.
            bias = self.right_pass_bias * head_on * min(1.0, t / max(0.5, self.prediction_horizon))
            bx = x + math.sin(yaw) * bias
            by = y - math.cos(yaw) * bias
            predicted.extend(transform_points_2d(shell, bx, by, z, yaw))
        return predicted

    def tick(self):
        transforms = {}
        for name in ROBOTS:
            try:
                transform = self.tf.lookup_transform("map", name + "/base_link", Time())
                if fresh(self, transform.header.stamp, self.timeout, self.skew):
                    transforms[name] = transform
                    self._update_tf_velocity(name, transform)
            except TransformException:
                pass
        skewed = (len(transforms) == 2 and abs(
            stamp_sec(transforms[ROBOTS[0]].header.stamp) -
            stamp_sec(transforms[ROBOTS[1]].header.stamp)) > self.skew)
        ready = len(transforms) > 0 and not skewed
        if ready != self.available:
            if not ready:
                self.get_logger().warning("peer obstacles incomplete or skewed across vehicles")
            self.available = ready
        for target, peer in (ROBOTS, ROBOTS[::-1]):
            header = Header(frame_id="map", stamp=self.get_clock().now().to_msg())
            points = []
            if peer in transforms:
                peer_tf = transforms[peer]
                header.stamp = peer_tf.header.stamp
                points = transform_points(self.shells[peer], peer_tf.transform)
                points.extend(self._predict_corridor(peer, peer_tf, target, transforms.get(target)))
                if len(points) > MAX_EXTERNAL_CLOUD_POINTS:
                    points = points[:MAX_EXTERNAL_CLOUD_POINTS]
            self.cloud_publishers[target].publish(create_cloud_xyz32(header, points))


def main(args=None):
    spin(PeerObstacleBridge, args)
