#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "coop_common.hpp"

namespace dddmr_coop
{

enum TaskStatus : std::uint8_t
{
  TASK_PENDING = 0,
  TASK_ACTIVE = 1,
  TASK_COMPLETED = 2,
  TASK_REASSIGNED = 3,
  TASK_FAILED = 4,
  TASK_CANCELED = 5,
};

inline constexpr double kCrossingPenaltyM = 8.0;
inline constexpr std::size_t kMaxPairCandidates = 25;

struct Task
{
  std::uint32_t id{0};
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
  std::string preferred{"auto"};
  double z{0.0};
  std::uint8_t status{TASK_PENDING};
  std::string assigned;
  std::set<std::string> failed;
  std::string note;
  bool waiting_for_stop{false};
};

struct Robot
{
  std::string name;
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
  bool online{false};
  bool healthy{false};
  bool locked{false};
  bool pose_valid{true};
};

inline double orient2d(double ax, double ay, double bx, double by, double cx, double cy)
{
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

inline bool onSegment2d(
  double ax, double ay, double bx, double by, double px, double py, double eps = 1e-6)
{
  return std::min(ax, bx) - eps <= px && px <= std::max(ax, bx) + eps &&
         std::min(ay, by) - eps <= py && py <= std::max(ay, by) + eps;
}

inline bool segmentsIntersect(
  std::pair<double, double> a1,
  std::pair<double, double> a2,
  std::pair<double, double> b1,
  std::pair<double, double> b2,
  double eps = 1e-6)
{
  const double ax1 = a1.first, ay1 = a1.second;
  const double ax2 = a2.first, ay2 = a2.second;
  const double bx1 = b1.first, by1 = b1.second;
  const double bx2 = b2.first, by2 = b2.second;
  if (std::hypot(ax2 - ax1, ay2 - ay1) < 0.05 || std::hypot(bx2 - bx1, by2 - by1) < 0.05) {
    return false;
  }
  if (std::max(ax1, ax2) < std::min(bx1, bx2) - eps ||
    std::max(bx1, bx2) < std::min(ax1, ax2) - eps ||
    std::max(ay1, ay2) < std::min(by1, by2) - eps ||
    std::max(by1, by2) < std::min(ay1, ay2) - eps)
  {
    return false;
  }
  const double o1 = orient2d(ax1, ay1, ax2, ay2, bx1, by1);
  const double o2 = orient2d(ax1, ay1, ax2, ay2, bx2, by2);
  const double o3 = orient2d(bx1, by1, bx2, by2, ax1, ay1);
  const double o4 = orient2d(bx1, by1, bx2, by2, ax2, ay2);
  if (((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps)) &&
    ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps)))
  {
    return true;
  }
  if (std::abs(o1) <= eps && onSegment2d(ax1, ay1, ax2, ay2, bx1, by1, eps)) {
    return true;
  }
  if (std::abs(o2) <= eps && onSegment2d(ax1, ay1, ax2, ay2, bx2, by2, eps)) {
    return true;
  }
  if (std::abs(o3) <= eps && onSegment2d(bx1, by1, bx2, by2, ax1, ay1, eps)) {
    return true;
  }
  if (std::abs(o4) <= eps && onSegment2d(bx1, by1, bx2, by2, ax2, ay2, eps)) {
    return true;
  }
  return false;
}

inline double taskCost(const Robot & robot, const Task & task)
{
  const double distance = std::hypot(robot.x - task.x, robot.y - task.y);
  const double heading = std::atan2(task.y - robot.y, task.x - robot.x);
  const double initial = std::abs(std::remainder(heading - robot.yaw, 2.0 * M_PI));
  const double final_ang = std::abs(std::remainder(task.yaw - heading, 2.0 * M_PI));
  double turn_penalty = 0.0;
  if (robot.name == "ackermann") {
    turn_penalty = 1.6 * initial + 0.35 * final_ang / (1.0 + distance);
  } else {
    turn_penalty = 0.15 * initial;
  }
  return distance + turn_penalty;
}

class Mission
{
public:
  std::vector<Task> tasks;
  std::map<std::string, Robot> robots;
  bool running{false};

  Mission()
  {
    for (const char * name : kRobots) {
      Robot r;
      r.name = name;
      robots.emplace(name, std::move(r));
    }
  }

  static bool eligible(const Robot & robot)
  {
    return robot.online && robot.healthy && !robot.locked && robot.pose_valid;
  }

  Task * activeTask(const std::string & name)
  {
    for (auto & task : tasks) {
      if (task.status == TASK_ACTIVE && task.assigned == name) {
        return &task;
      }
    }
    return nullptr;
  }

  std::vector<Task *> candidates(const std::string & name)
  {
    std::vector<Task *> result;
    for (auto & task : tasks) {
      if ((task.status == TASK_PENDING || task.status == TASK_REASSIGNED) &&
        !task.waiting_for_stop && task.failed.count(name) == 0 &&
        (task.preferred == "auto" || task.preferred == name ||
         (robots.count(task.preferred) && robots.at(task.preferred).locked)))
      {
        result.push_back(&task);
      }
    }
    return result;
  }

  using Segment2d = std::pair<std::pair<double, double>, std::pair<double, double>>;

  std::vector<Segment2d> activePeerSegments(const std::string & exclude_name)
  {
    std::vector<Segment2d> segments;
    for (const auto & [peer_name, peer] : robots) {
      if (peer_name == exclude_name || !peer.pose_valid) {
        continue;
      }
      Task * active = activeTask(peer_name);
      if (active != nullptr) {
        segments.push_back({{peer.x, peer.y}, {active->x, active->y}});
      }
    }
    return segments;
  }

  double peerCrossingCost(
    const Robot & robot, const Task & task, const std::vector<Segment2d> & peer_segments) const
  {
    double penalty = 0.0;
    for (const auto & peer_seg : peer_segments) {
      if (segmentsIntersect({robot.x, robot.y}, {task.x, task.y}, peer_seg.first, peer_seg.second)) {
        penalty += kCrossingPenaltyM;
      }
    }
    return penalty;
  }

  Task * choose(const std::string & name)
  {
    const auto & robot = robots.at(name);
    if (!running || !eligible(robot) || activeTask(name) != nullptr) {
      return nullptr;
    }
    auto cands = candidates(name);
    if (cands.empty()) {
      return nullptr;
    }
    const auto peer_segments = activePeerSegments(name);
    Task * best = nullptr;
    std::tuple<bool, double, std::uint32_t> best_key{};
    for (Task * t : cands) {
      const double cost = taskCost(robot, *t) + peerCrossingCost(robot, *t, peer_segments);
      const auto key = std::make_tuple(t->preferred != name, cost, t->id);
      if (best == nullptr || key < best_key) {
        best = t;
        best_key = key;
      }
    }
    return best;
  }

  std::map<std::string, Task *> chooseAssignments(const std::vector<std::string> & ready_robots)
  {
    std::map<std::string, Task *> out;
    if (!running) {
      return out;
    }
    std::vector<std::string> ready;
    for (const auto & name : ready_robots) {
      auto it = robots.find(name);
      if (it != robots.end() && eligible(it->second) && activeTask(name) == nullptr) {
        ready.push_back(name);
      }
    }
    if (ready.empty()) {
      return out;
    }
    if (ready.size() == 1) {
      if (Task * chosen = choose(ready[0])) {
        out[ready[0]] = chosen;
      }
      return out;
    }

    const std::string & r0 = ready[0];
    const std::string & r1 = ready[1];
    const Robot & rob0 = robots.at(r0);
    const Robot & rob1 = robots.at(r1);
    auto cand0 = candidates(r0);
    auto cand1 = candidates(r1);
    if (cand0.empty() && cand1.empty()) {
      return out;
    }
    if (cand0.empty()) {
      if (Task * chosen = choose(r1)) {
        out[r1] = chosen;
      }
      return out;
    }
    if (cand1.empty()) {
      if (Task * chosen = choose(r0)) {
        out[r0] = chosen;
      }
      return out;
    }

    std::map<std::uint32_t, double> cost0, cost1;
    for (Task * t : cand0) {
      cost0[t->id] = taskCost(rob0, *t);
    }
    for (Task * t : cand1) {
      cost1[t->id] = taskCost(rob1, *t);
    }

    auto prune = [](std::vector<Task *> cands, const std::string & name,
        const std::map<std::uint32_t, double> & costs) {
        std::sort(cands.begin(), cands.end(), [&](const Task * a, const Task * b) {
          return std::make_tuple(a->preferred != name, costs.at(a->id), a->id) <
                 std::make_tuple(b->preferred != name, costs.at(b->id), b->id);
        });
        if (cands.size() <= kMaxPairCandidates) {
          return cands;
        }
        std::size_t pinned_count = 0;
        for (const Task * t : cands) {
          if (t->preferred == name) {
            ++pinned_count;
          }
        }
        cands.resize(std::max(kMaxPairCandidates, pinned_count));
        return cands;
      };

    auto top0 = prune(std::move(cand0), r0, cost0);
    auto top1 = prune(std::move(cand1), r1, cost1);

    bool found_pair = false;
    std::tuple<int, double, std::uint32_t, std::uint32_t> best_key{};
    std::pair<Task *, Task *> best_pair{nullptr, nullptr};
    for (Task * t0 : top0) {
      for (Task * t1 : top1) {
        if (t0->id == t1->id) {
          continue;
        }
        const int unpref = static_cast<int>(t0->preferred != r0) +
          static_cast<int>(t1->preferred != r1);
        const double cross = segmentsIntersect(
          {rob0.x, rob0.y}, {t0->x, t0->y},
          {rob1.x, rob1.y}, {t1->x, t1->y}) ? kCrossingPenaltyM : 0.0;
        const auto key = std::make_tuple(unpref, cost0[t0->id] + cost1[t1->id] + cross, t0->id, t1->id);
        if (!found_pair || key < best_key) {
          found_pair = true;
          best_key = key;
          best_pair = {t0, t1};
        }
      }
    }

    if (found_pair) {
      out[r0] = best_pair.first;
      out[r1] = best_pair.second;
      return out;
    }

    Task * only_task = top0.front();
    const auto k0 = std::make_tuple(only_task->preferred != r0, cost0[only_task->id], 0);
    const auto k1 = std::make_tuple(only_task->preferred != r1, cost1[only_task->id], 1);
    if (k0 <= k1) {
      out[r0] = only_task;
    } else {
      out[r1] = only_task;
    }
    return out;
  }

  void fail(Task & task, const std::string & robot_name)
  {
    task.failed.insert(robot_name);
    task.assigned.clear();
    bool eligible_peer = false;
    for (const auto & [name, robot] : robots) {
      if (name != robot_name && task.failed.count(name) == 0 && eligible(robot)) {
        eligible_peer = true;
        break;
      }
    }
    task.status = (task.preferred == "auto" && eligible_peer) ? TASK_REASSIGNED : TASK_FAILED;
    task.note = "goal rejected or aborted by " + robot_name;
  }

  void reassignPinned(const std::string & name)
  {
    for (auto & task : tasks) {
      if (task.preferred == name &&
        (task.status == TASK_PENDING || task.status == TASK_REASSIGNED))
      {
        task.status = TASK_REASSIGNED;
        task.note = "preferred vehicle unavailable";
      }
    }
  }
};

}  // namespace dddmr_coop
