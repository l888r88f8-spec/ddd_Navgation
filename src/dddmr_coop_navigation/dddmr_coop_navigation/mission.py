"""Mission task selection, independent of ROS transport."""

from dataclasses import dataclass, field
import math

ROBOTS = ("diff_drive", "ackermann")
PENDING, ACTIVE, COMPLETED, REASSIGNED, FAILED, CANCELED = range(6)
CROSSING_PENALTY_M = 8.0
MAX_PAIR_CANDIDATES = 25


@dataclass
class Task:
    id: int
    x: float
    y: float
    yaw: float = 0.0
    preferred: str = "auto"
    z: float = 0.0
    status: int = PENDING
    assigned: str = ""
    failed: set[str] = field(default_factory=set)
    note: str = ""
    waiting_for_stop: bool = False


@dataclass
class Robot:
    name: str
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    online: bool = False
    healthy: bool = False
    locked: bool = False
    pose_valid: bool = True


def _orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax, ay, bx, by, px, py, eps=1e-6):
    return (min(ax, bx) - eps <= px <= max(ax, bx) + eps
            and min(ay, by) - eps <= py <= max(ay, by) + eps)


def segments_intersect(a1, a2, b1, b2, eps=1e-6):
    """Return True if 2D line segments a1->a2 and b1->b2 cross or overlap."""
    ax1, ay1 = a1
    ax2, ay2 = a2
    bx1, by1 = b1
    bx2, by2 = b2
    if math.hypot(ax2 - ax1, ay2 - ay1) < 0.05 or math.hypot(bx2 - bx1, by2 - by1) < 0.05:
        return False
    if (max(ax1, ax2) < min(bx1, bx2) - eps or max(bx1, bx2) < min(ax1, ax2) - eps
            or max(ay1, ay2) < min(by1, by2) - eps or max(by1, by2) < min(ay1, ay2) - eps):
        return False
    o1 = _orient(ax1, ay1, ax2, ay2, bx1, by1)
    o2 = _orient(ax1, ay1, ax2, ay2, bx2, by2)
    o3 = _orient(bx1, by1, bx2, by2, ax1, ay1)
    o4 = _orient(bx1, by1, bx2, by2, ax2, ay2)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
            (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)):
        return True
    if abs(o1) <= eps and _on_segment(ax1, ay1, ax2, ay2, bx1, by1, eps):
        return True
    if abs(o2) <= eps and _on_segment(ax1, ay1, ax2, ay2, bx2, by2, eps):
        return True
    if abs(o3) <= eps and _on_segment(bx1, by1, bx2, by2, ax1, ay1, eps):
        return True
    if abs(o4) <= eps and _on_segment(bx1, by1, bx2, by2, ax2, ay2, eps):
        return True
    return False


def task_cost(robot, task):
    distance = math.hypot(robot.x - task.x, robot.y - task.y)
    heading = math.atan2(task.y - robot.y, task.x - robot.x)
    initial = abs(math.remainder(heading - robot.yaw, 2 * math.pi))
    final = abs(math.remainder(task.yaw - heading, 2 * math.pi))
    if robot.name == "ackermann":
        # Initial heading turnaround costs extra arc length proportional to R_min (~1.6m)
        # regardless of target distance; final alignment stays mild.
        turn_penalty = 1.6 * initial + 0.35 * final / (1.0 + distance)
    else:
        turn_penalty = 0.15 * initial
    return distance + turn_penalty


class Mission:
    def __init__(self):
        self.tasks: list[Task] = []
        self.robots = {name: Robot(name) for name in ROBOTS}
        self.running = False

    @staticmethod
    def eligible(robot):
        return robot.online and robot.healthy and not robot.locked and robot.pose_valid

    def _active_task(self, name):
        for task in self.tasks:
            if task.status == ACTIVE and task.assigned == name:
                return task
        return None

    def _candidates(self, name):
        return [
            task for task in self.tasks
            if task.status in (PENDING, REASSIGNED)
            and not task.waiting_for_stop and name not in task.failed
            and (task.preferred in ("auto", name) or self.robots[task.preferred].locked)
        ]

    def _active_peer_segments(self, exclude_name):
        segments = []
        for peer_name, peer in self.robots.items():
            if peer_name == exclude_name or not peer.pose_valid:
                continue
            active = self._active_task(peer_name)
            if active is not None:
                segments.append(((peer.x, peer.y), (active.x, active.y)))
        return segments

    def _peer_crossing_cost(self, robot, task, peer_segments):
        seg = ((robot.x, robot.y), (task.x, task.y))
        penalty = 0.0
        for peer_seg in peer_segments:
            if segments_intersect(seg[0], seg[1], peer_seg[0], peer_seg[1]):
                penalty += CROSSING_PENALTY_M
        return penalty

    def choose(self, name):
        robot = self.robots[name]
        if not self.running or not self.eligible(robot):
            return None
        if self._active_task(name) is not None:
            return None
        peer_segments = self._active_peer_segments(name)

        def priority(task):
            cost = task_cost(robot, task) + self._peer_crossing_cost(robot, task, peer_segments)
            return task.preferred != name, cost, task.id

        return min(self._candidates(name), key=priority, default=None)

    def choose_assignments(self, ready_robots=ROBOTS):
        """Jointly assign tasks to ready idle robots to minimize total cost and crossings."""
        if not self.running:
            return {}
        ready = [
            name for name in ready_robots
            if name in self.robots and self.eligible(self.robots[name])
            and self._active_task(name) is None
        ]
        if not ready:
            return {}
        if len(ready) == 1:
            chosen = self.choose(ready[0])
            return {ready[0]: chosen} if chosen is not None else {}

        r0, r1 = ready[0], ready[1]
        rob0, rob1 = self.robots[r0], self.robots[r1]
        cand0 = self._candidates(r0)
        cand1 = self._candidates(r1)
        if not cand0 and not cand1:
            return {}
        if not cand0:
            chosen = self.choose(r1)
            return {r1: chosen} if chosen is not None else {}
        if not cand1:
            chosen = self.choose(r0)
            return {r0: chosen} if chosen is not None else {}

        cost0 = {t.id: task_cost(rob0, t) for t in cand0}
        cost1 = {t.id: task_cost(rob1, t) for t in cand1}

        def prune(cands, name, costs):
            ordered = sorted(cands, key=lambda t: (t.preferred != name, costs[t.id], t.id))
            if len(ordered) <= MAX_PAIR_CANDIDATES:
                return ordered
            pinned = [t for t in ordered if t.preferred == name]
            rest = [t for t in ordered if t.preferred != name]
            return (pinned + rest)[:max(MAX_PAIR_CANDIDATES, len(pinned))]

        top0 = prune(cand0, r0, cost0)
        top1 = prune(cand1, r1, cost1)

        best_key = None
        best_pair = None
        for t0 in top0:
            for t1 in top1:
                if t0.id == t1.id:
                    continue
                unpref = int(t0.preferred != r0) + int(t1.preferred != r1)
                cross = CROSSING_PENALTY_M if segments_intersect(
                    (rob0.x, rob0.y), (t0.x, t0.y),
                    (rob1.x, rob1.y), (t1.x, t1.y),
                ) else 0.0
                key = (unpref, cost0[t0.id] + cost1[t1.id] + cross, t0.id, t1.id)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (t0, t1)

        if best_pair is not None:
            return {r0: best_pair[0], r1: best_pair[1]}

        # Only a single shared candidate remains: assign it to the lower-cost robot.
        only_task = top0[0]
        k0 = (only_task.preferred != r0, cost0[only_task.id], 0)
        k1 = (only_task.preferred != r1, cost1[only_task.id], 1)
        return {r0: only_task} if k0 <= k1 else {r1: only_task}

    def fail(self, task, robot_name):
        task.failed.add(robot_name)
        task.assigned = ""
        eligible_peer = any(
            name != robot_name and name not in task.failed and self.eligible(robot)
            for name, robot in self.robots.items()
        )
        task.status = REASSIGNED if task.preferred == "auto" and eligible_peer else FAILED
        task.note = "goal rejected or aborted by " + robot_name

    def reassign_pinned(self, name):
        for task in self.tasks:
            if task.preferred == name and task.status in (PENDING, REASSIGNED):
                task.status = REASSIGNED
                task.note = "preferred vehicle unavailable"
