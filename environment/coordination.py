
from collections import deque


class CoordinationMonitor:

    def __init__(
        self,
        detection_steps=3,
        recovery_duration=2,
        conflict_radius=3
    ):

        self.detection_steps = detection_steps
        self.recovery_duration = recovery_duration
        self.conflict_radius = conflict_radius

        self.reset()

    def reset(self):

        self.history = {}

        self.deadlock_count = 0
        self.livelock_count = 0
        self.recovery_count = 0

        self.recovery_remaining = 0
        self.priority_robot = None
        self.yielding_robots = set()

        self.priority_index = 0
        self.last_observed_step = None

    def observe(self, env):

        # Record each simulation state only once
        if self.last_observed_step == env.step_count:
            return

        self.last_observed_step = env.step_count

        for robot_id, robot in env.robots.items():

            if robot_id not in self.history:

                self.history[robot_id] = deque(
                    maxlen=max(
                        self.detection_steps + 1, 6
                    )
                )

            self.history[robot_id].append(
                (robot.position, robot.task_state)
            )

    def detect_deadlocks(self, env):

        suspects = set()

        for robot_id, robot in env.robots.items():

            if robot.delivered:
                continue

            history = list(
                self.history.get(robot_id, [])
            )

            required = self.detection_steps + 1

            if len(history) < required:
                continue

            recent = history[-required:]

            if len(set(recent)) == 1:

                suspects.add(robot_id)

        return suspects

    def detect_livelocks(self, env):

        suspects = set()

        for robot_id, robot in env.robots.items():

            if robot.delivered:
                continue

            history = list(
                self.history.get(robot_id, [])
            )

            # Detect A-B-A-B oscillation
            if len(history) >= 4:

                a, b, c, d = history[-4:]

                if a == c and b == d and a != b:

                    suspects.add(robot_id)
                    continue

            # Detect repeated three-state cycles
            if len(history) >= 6:

                first = history[-6:-3]
                second = history[-3:]

                if (
                    first == second
                    and len(set(first)) > 1
                ):

                    suspects.add(robot_id)

        return suspects

    def nearby_robots(self, env, robot_id):

        nearby = set()

        x, y = env.robots[robot_id].position

        for other_id, other in env.robots.items():

            if robot_id == other_id:
                continue

            ox, oy = other.position

            distance = (
                abs(x - ox) + abs(y - oy)
            )

            if distance <= self.conflict_radius:

                nearby.add(other_id)

        return nearby

    def start_recovery(
        self, env, suspects, planned_actions
    ):

        candidates = sorted(
            robot_id
            for robot_id in suspects
            if not env.robots[robot_id].delivered
            and planned_actions.get(robot_id, 0) != 0
            and self.nearby_robots(env, robot_id)
        )

        # A nearby robot may need to move first
        if not candidates:

            nearby = set()

            for robot_id in suspects:

                nearby.update(
                    self.nearby_robots(env, robot_id)
                )

            candidates = sorted(
                robot_id
                for robot_id in nearby
                if not env.robots[robot_id].delivered
                and planned_actions.get(robot_id, 0) != 0
            )

        if not candidates:
            return False

        index = (
            self.priority_index % len(candidates)
        )

        self.priority_robot = candidates[index]

        self.priority_index += 1

        self.yielding_robots = self.nearby_robots(
            env,
            self.priority_robot
        )

        self.recovery_remaining = (
            self.recovery_duration
        )

        self.recovery_count += 1

        print(
            f"Recovery {self.recovery_count}: "
            f"Priority = {self.priority_robot}, "
            f"Yielding = "
            f"{sorted(self.yielding_robots)}"
        )

        return True

    def coordinate(self, env, planned_actions):

        self.observe(env)

        actions = planned_actions.copy()

        # Check for new coordination problems
        if self.recovery_remaining == 0:

            deadlocks = self.detect_deadlocks(env)
            livelocks = self.detect_livelocks(env)

            suspects = deadlocks | livelocks

            # Ignore isolated stationary robots
            suspects = {
                robot_id
                for robot_id in suspects
                if self.nearby_robots(env, robot_id)
            }

            if suspects:

                started = self.start_recovery(
                    env,
                    suspects,
                    planned_actions
                )

                if started:

                    if deadlocks & suspects:
                        self.deadlock_count += 1

                    if livelocks & suspects:
                        self.livelock_count += 1

        # Apply temporary priority
        if self.recovery_remaining > 0:

            for robot_id in self.yielding_robots:

                actions[robot_id] = 0

            self.recovery_remaining -= 1

            if self.recovery_remaining == 0:

                print(
                    "Recovery completed. "
                    "Resuming parallel movement."
                )

                self.priority_robot = None
                self.yielding_robots = set()

                # Avoid immediately detecting
                # the same old movement pattern
                self.history.clear()

        return actions

    def get_metrics(self):

        return {
            "deadlocks_detected": self.deadlock_count,
            "livelocks_detected": self.livelock_count,
            "recovery_attempts": self.recovery_count,
            "recovery_remaining":
                self.recovery_remaining,
            "priority_robot": self.priority_robot
        }
