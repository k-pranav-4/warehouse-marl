from environment.robot import Robot
from environment.rewards import RewardFunction
from environment.observations import ObservationBuilder
from environment.navigation import shortest_path_distance

class Warehouse:

    def __init__(self, observation_mode="local"):

        # Warehouse dimensions
        self.width = 12
        self.height = 12
        self.num_robots = 4

        # Robot starting positions
        self.start_positions = {
            "robot_0": (1, 1),
            "robot_1": (1, 10),
            "robot_2": (10, 1),
            "robot_3": (10, 10)
        }

        # Robot destinations
        self.goals = {
            "robot_0": (10, 10),
            "robot_1": (10, 1),
            "robot_2": (1, 10),
            "robot_3": (1, 1)
        }

        # Pickup locations
        self.pickup_positions = {
            "robot_0": (3, 3),
            "robot_1": (3, 8),
            "robot_2": (8, 3),
            "robot_3": (8, 8)
        }

        # Task statistics
        self.total_pickups = 0
        self.total_deliveries = 0


        # Create individual robot objects
        
        self.robots = {}

        for robot_id in self.start_positions:

            self.robots[robot_id] = Robot(
                robot_id,
                self.start_positions[robot_id],
                self.goals[robot_id],
                self.pickup_positions[robot_id]
            )


        # Storage rack obstacles
        self.walls = set()

        for y in range(1, 11):

            if y not in (3, 8):

                self.walls.add((4, y))
                self.walls.add((7, y))

        # Movement definitions
        self.actions = {
            0: (0, 0),    # Stay
            1: (0, -1),   # Up
            2: (1, 0),    # Right
            3: (0, 1),    # Down
            4: (-1, 0)    # Left
        }

        # Global simulation step counter
        self.step_count = 0
        self.reward_function = RewardFunction()

        # Navigation reward configuration
        self.navigation_reward_mode = "manhattan"
    
        self.last_rewards = {
            robot_id: 0.0
            for robot_id in self.robots
        }

        self.episode_reward = 0.0
        # Observation system
        self.observation_builder = ObservationBuilder(
            radius=2, observation_mode=observation_mode
        )

        self.observation_size = (
            self.observation_builder.observation_size
        )

        self.action_size = len(self.actions)

        self.global_state_size = len(
            self.observation_builder.get_global_state(self)
        )
    @property
    def positions(self):

        return {
            robot_id: robot.position
            for robot_id, robot in self.robots.items()
        }

    
    def reset(self):

        for robot in self.robots.values():
            robot.reset()

        self.step_count = 0
        self.total_pickups = 0
        self.total_deliveries = 0

        self.episode_reward = 0.0

        self.last_rewards = {
            robot_id: 0.0
            for robot_id in self.robots
        }

        return self.positions



    
    def step(self, actions):

        # Validate supplied actions
        for robot_id, action in actions.items():

            if robot_id not in self.robots:
                raise ValueError(
                    f"Unknown robot: {robot_id}"
                )

            if action not in self.actions:
                raise ValueError(
                    f"Invalid action: {action}"
                )

        self.step_count += 1

        old_positions = self.positions
        proposed = {}
        
        old_targets = {}
        old_distances = {}
        old_safety_metrics = {}
        previously_delivered = {}

        for robot_id, robot in self.robots.items():

            old_targets[robot_id] = (
                robot.get_current_target()
            )

            old_distances[robot_id] = (
                robot.distance_to_target()
            )

            old_safety_metrics[robot_id] = (
                robot.get_safety_metrics()
            )

            previously_delivered[robot_id] = (
                robot.delivered
            )
        # Snapshot navigation obstacles before movement.
        navigation_obstacles = {}

        if self.navigation_reward_mode == "bfs":

            for robot_id, robot in self.robots.items():

                if robot.delivered:
                    continue

                navigation_obstacles[robot_id] = (
                    frozenset(
                        self.walls
                        | self.get_package_obstacles(robot_id)
                    )
                )

                old_distances[robot_id] = (
                    shortest_path_distance(
                        start=robot.position,
                        target=old_targets[robot_id],
                        width=self.width,
                        height=self.height,
                        obstacles=navigation_obstacles[
                            robot_id
                        ]
                    )
                )
        # Completed robots must remain stationary.
        actions = actions.copy()

        for robot_id, robot in self.robots.items():

            if robot.delivered:

                actions[robot_id] = 0

        # Phase 1: Calculate proposed movements
        for robot_id, robot in self.robots.items():

            action = actions.get(robot_id, 0)

            x, y = robot.position
            dx, dy = self.actions[action]

            nx, ny = x + dx, y + dy

            new_position = (nx, ny)

            # Boundary violation
            if not (
                0 <= nx < self.width
                and 0 <= ny < self.height
            ):

                robot.register_boundary_violation()

                new_position = (x, y)

            # Storage rack or unassigned package violation
            elif self.is_obstacle(new_position, robot_id):

                robot.register_obstacle_violation()

                new_position = (x, y)

            proposed[robot_id] = new_position

        # Phase 2: Detect conflicts
        blocked = set()

        vertex_conflicts = set()
        edge_conflicts = set()
        occupancy_conflicts = set()

        for robot_a in proposed:

            for robot_b in proposed:

                if robot_a >= robot_b:
                    continue

                pos_a = proposed[robot_a]
                pos_b = proposed[robot_b]

                old_a = old_positions[robot_a]
                old_b = old_positions[robot_b]

                # Vertex conflict
                if pos_a == pos_b:

                    blocked.update([robot_a, robot_b])

                    if pos_a != old_a:
                        vertex_conflicts.add(robot_a)

                    if pos_b != old_b:
                        vertex_conflicts.add(robot_b)

                # Edge conflict
                if pos_a == old_b and pos_b == old_a:

                    blocked.update([robot_a, robot_b])

                    edge_conflicts.update(
                        [robot_a, robot_b]
                    )

        # Conservative occupancy rule
        for robot_id, new_position in proposed.items():

            for other_id, old_position in old_positions.items():

                if (
                    robot_id != other_id
                    and new_position == old_position
                ):

                    blocked.add(robot_id)
                    occupancy_conflicts.add(robot_id)

        # Phase 3: Record safety metrics
        for robot_id in vertex_conflicts:

            self.robots[
                robot_id
            ].register_vertex_conflict()

        for robot_id in edge_conflicts:

            self.robots[
                robot_id
            ].register_edge_conflict()

        for robot_id in occupancy_conflicts:

            self.robots[
                robot_id
            ].register_occupancy_conflict()

        # Phase 4: Apply safe movements
        for robot_id, robot in self.robots.items():

            if robot_id in blocked:

                if proposed[robot_id] != old_positions[robot_id]:

                    robot.register_collision()

                robot.move(old_positions[robot_id])

            else:

                robot.move(proposed[robot_id])
        
        
        # Phase 5: Update task states
        task_events = {}

        for robot_id, robot in self.robots.items():

            event = robot.update_task()

            task_events[robot_id] = event

            if event == "pickup":
                self.total_pickups += 1

            elif event == "delivery":
                self.total_deliveries += 1

        # Phase 6: Calculate rewards
        for robot_id, robot in self.robots.items():

            tx, ty = old_targets[robot_id]
            x, y = robot.position

            new_distance = (
                abs(x - tx) + abs(y - ty)
            )
            
             # Obstacle-aware navigation progress.
            if (
                self.navigation_reward_mode == "bfs"
                and not previously_delivered[robot_id]
            ):

                new_distance = shortest_path_distance(
                    start=robot.position,
                    target=old_targets[robot_id],
                    width=self.width,
                    height=self.height,
                    obstacles=navigation_obstacles[
                        robot_id
                    ]
                )

            previous = old_safety_metrics[robot_id]
            current = robot.get_safety_metrics()

            collision = (
                current["collision_attempts"]
                > previous["collision_attempts"]
            )

            obstacle = (
                current["obstacle_violations"]
                > previous["obstacle_violations"]
            )

            boundary = (
                current["boundary_violations"]
                > previous["boundary_violations"]
            )

            reward = self.reward_function.calculate(
                old_distance=old_distances[robot_id],
                new_distance=new_distance,
                event=task_events[robot_id],
                collision=collision,
                obstacle=obstacle,
                boundary=boundary,
                already_delivered=previously_delivered[
                    robot_id
                ]
            )

            robot.add_reward(reward)

            self.last_rewards[robot_id] = reward

        self.episode_reward += sum(
            self.last_rewards.values()
        )

        return self.positions



    def render(self):

        grid = [
            ["." for _ in range(self.width)]
            for _ in range(self.height)
        ]

        # Draw obstacles
        for x, y in self.walls:
            grid[y][x] = "#"

        # Draw destinations
        for robot_id, (x, y) in self.goals.items():
            grid[y][x] = "G"

        
        # Draw pending pickup locations
        for robot in self.robots.values():

            if (robot.task_state == "GO_TO_PICKUP"
                and robot.pickup_position is not None):

                x, y = robot.pickup_position

                grid[y][x] = "P"

        # Draw robots
        for robot_id, robot in self.robots.items():

            x, y = robot.position

            grid[y][x] = robot_id[-1]

        print("\nWarehouse:")

        for row in grid:
            print(" ".join(row))

        print()

    
    def all_delivered(self):

        return all(
            robot.delivered
            for robot in self.robots.values()
        )


    def print_robot_status(self):

        print("\nRobot Status:")

        for robot in self.robots.values():

            print(
                f"{robot.robot_id} | "
                f"Position: {robot.position} | "
                f"Goal: {robot.goal} | "
                f"Distance: {robot.distance_to_goal()} | "
                f"Collisions: {robot.collision_count} | "
                f"Idle: {robot.idle_steps} | "
                f"Reward: {robot.total_reward:.2f}"
            )

    
    def get_safety_metrics(self):

        metrics = {
            "collision_attempts": 0,
            "vertex_conflicts": 0,
            "edge_conflicts": 0,
            "obstacle_violations": 0,
            "boundary_violations": 0,
            "occupancy_conflicts": 0,
            "distance_travelled": 0,
            "simulation_steps": self.step_count
        }

        for robot in self.robots.values():

            robot_metrics = robot.get_safety_metrics()

            for key, value in robot_metrics.items():

                metrics[key] += value

            metrics["distance_travelled"] += (
                robot.distance_travelled
            )

        return metrics
    
    def get_task_metrics(self):

        return {
            "total_pickups": self.total_pickups,
            "total_deliveries": self.total_deliveries,
            "pending_deliveries": (
                self.num_robots - self.total_deliveries
            ),
            "completion_rate": (
                self.total_deliveries / self.num_robots
            )
        }
    
    def get_reward_metrics(self):

        return {

            "last_rewards": self.last_rewards.copy(),

            "individual_rewards": {
                robot_id: robot.total_reward
                for robot_id, robot in self.robots.items()
            },

            "episode_reward": self.episode_reward,

            "mean_robot_reward": (
                self.episode_reward / self.num_robots
            )
        }
    
    def get_observation(self, robot_id):

        return self.observation_builder.get_observation(
            self, robot_id
        )

    def get_observations(self):

        return self.observation_builder.get_all_observations(
            self
        )

    def get_global_state(self):

        return self.observation_builder.get_global_state(
            self
        )

    def get_package_obstacles(self, robot_id):

        obstacles = set()

        for other_id, robot in self.robots.items():

            if other_id == robot_id:
                continue

            if (
                robot.task_state == "GO_TO_PICKUP"
                and robot.pickup_position is not None
            ):

                obstacles.add(robot.pickup_position)

        return obstacles

    def is_obstacle(self, position, robot_id):

        return (
            position in self.walls
            or position in self.get_package_obstacles(
                robot_id
            )
        )
