
import numpy as np

from environment.navigation import shortest_path_distance


class ObservationBuilder:

    def __init__(self, radius=2, observation_mode="local"):

        if observation_mode not in ("local", "navigation"):
            raise ValueError("Unknown observation mode")
        self.observation_mode = observation_mode

        self.radius = radius
        self.view_size = 2 * radius + 1

        self.observation_size = (
            13 + 2 * self.view_size ** 2
            + (5 if observation_mode == "navigation" else 0)
        )

    def get_local_maps(self, env, robot_id):

        robot = env.robots[robot_id]

        x, y = robot.position

        obstacles = np.zeros(
            (self.view_size, self.view_size),
            dtype=np.float32
        )

        robots = np.zeros(
            (self.view_size, self.view_size),
            dtype=np.float32
        )

        occupied = {
            other.position
            for other_id, other in env.robots.items()
            if other_id != robot_id
        }

        for dy in range(-self.radius, self.radius + 1):

            for dx in range(-self.radius, self.radius + 1):

                gx = x + dx
                gy = y + dy

                row = dy + self.radius
                col = dx + self.radius

                # Warehouse boundaries
                if not (
                    0 <= gx < env.width
                    and 0 <= gy < env.height
                ):

                    obstacles[row, col] = 1.0

                    continue

                # Storage racks and unassigned pending packages
                if env.is_obstacle((gx, gy), robot_id):

                    obstacles[row, col] = 1.0

                # Other robots
                if (gx, gy) in occupied:

                    robots[row, col] = 1.0

        return obstacles, robots

    def get_navigation_features(self, env, robot_id):
        """Distance and directional progress, ignoring transient robot occupancy."""
        robot = env.robots[robot_id]
        if robot.delivered:
            return np.zeros(5, dtype=np.float32)

        target = robot.get_current_target()
        obstacles = frozenset(env.walls | env.get_package_obstacles(robot_id))
        limit = env.width * env.height

        def distance(position):
            return shortest_path_distance(
                position, target, env.width, env.height, obstacles
            )

        current = distance(robot.position)
        features = [current / limit]
        x, y = robot.position
        for action in (1, 2, 3, 4):
            dx, dy = env.actions[action]
            candidate = (x + dx, y + dy)
            if (not (0 <= candidate[0] < env.width
                     and 0 <= candidate[1] < env.height)
                    or candidate in obstacles):
                features.append(0.0)
                continue
            next_distance = distance(candidate)
            if current == limit or next_distance == limit:
                features.append(0.0)
            else:
                features.append(float(np.clip(current - next_distance, -1, 1)))
        return np.asarray(features, dtype=np.float32)

    def get_observation(self, env, robot_id):

        robot = env.robots[robot_id]

        x, y = robot.position

        tx, ty = robot.get_current_target()

        max_x = max(env.width - 1, 1)
        max_y = max(env.height - 1, 1)

        max_distance = max_x + max_y

        # Encode the current task state
        task_state = [
            float(robot.task_state == "GO_TO_PICKUP"),
            float(robot.task_state == "GO_TO_DELIVERY"),
            float(robot.task_state == "DELIVERED")
        ]

        features = [

            # Current position
            x / max_x,
            y / max_y,

            # Current target
            tx / max_x,
            ty / max_y,

            # Relative target direction
            (tx - x) / max_x,
            (ty - y) / max_y,

            # Manhattan distance
            robot.distance_to_target() / max_distance,

            # Task state
            *task_state,

            # Package status
            float(robot.carrying),

            # Delivery status
            float(robot.delivered),

            # Normalized idle steps
            min(robot.idle_steps, 10) / 10.0
        ]

        obstacles, robots = self.get_local_maps(
            env, robot_id
        )

        observation = np.concatenate([
            np.array(features, dtype=np.float32),
            obstacles.flatten(),
            robots.flatten()
        ])

        if self.observation_mode == "navigation":
            observation = np.concatenate([
                observation, self.get_navigation_features(env, robot_id)
            ])
        return observation.astype(np.float32)

    def get_all_observations(self, env):

        return {
            robot_id: self.get_observation(
                env, robot_id
            )
            for robot_id in env.robots
        }

    def get_global_state(self, env):

        state = []

        max_x = max(env.width - 1, 1)
        max_y = max(env.height - 1, 1)

        max_distance = max_x + max_y

        # Information about all robots
        for robot_id in sorted(env.robots):

            robot = env.robots[robot_id]

            x, y = robot.position
            tx, ty = robot.get_current_target()

            state.extend([

                x / max_x,
                y / max_y,

                tx / max_x,
                ty / max_y,

                (tx - x) / max_x,
                (ty - y) / max_y,

                robot.distance_to_target() / max_distance,

                float(
                    robot.task_state == "GO_TO_PICKUP"
                ),

                float(
                    robot.task_state == "GO_TO_DELIVERY"
                ),

                float(
                    robot.task_state == "DELIVERED"
                ),

                float(robot.carrying),
                float(robot.delivered),

                min(robot.idle_steps, 10) / 10.0
            ])

        # Global static obstacle map. Pending packages are encoded
        # by each robot's current target and task state.
        obstacle_map = np.zeros(
            (env.height, env.width),
            dtype=np.float32
        )

        for x, y in env.walls:

            obstacle_map[y, x] = 1.0

        state.extend(obstacle_map.flatten())

        return np.array(
            state,
            dtype=np.float32
        )
