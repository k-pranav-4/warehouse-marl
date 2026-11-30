
class Robot:

    
    def __init__(
        self,
        robot_id,
        start_position,
        goal,
        pickup_position=None
    ):

        self.robot_id = robot_id
        self.start_position = start_position
        self.goal = goal
        self.pickup_position = pickup_position

        self.reset()


    def reset(self):

        self.position = self.start_position

        # Task information
        self.carrying = False
        self.delivered = False
        
        self.pickup_step = None
        self.delivery_step = None

        if self.pickup_position is None:
            self.task_state = "GO_TO_DELIVERY"
        else:
            self.task_state = "GO_TO_PICKUP"

        # Performance metrics
        self.total_reward = 0.0
        self.steps = 0
        self.idle_steps = 0
        self.distance_travelled = 0

        # Safety metrics
        self.collision_count = 0
        self.vertex_conflicts = 0
        self.edge_conflicts = 0
        self.obstacle_violations = 0
        self.boundary_violations = 0
        self.occupancy_conflicts = 0

    def move(self, new_position):

        if new_position == self.position:

            self.idle_steps += 1

        else:

            self.idle_steps = 0

            x, y = self.position
            nx, ny = new_position

            self.distance_travelled += (
                abs(nx - x) + abs(ny - y)
            )

        self.position = new_position
        self.steps += 1

    def distance_to_goal(self):

        x, y = self.position
        gx, gy = self.goal

        return abs(x - gx) + abs(y - gy)

    def reached_goal(self):

        return self.position == self.goal

    def add_reward(self, reward):

        self.total_reward += reward

    def register_collision(self):

        self.collision_count += 1

    def register_vertex_conflict(self):

        self.vertex_conflicts += 1

    def register_edge_conflict(self):

        self.edge_conflicts += 1

    def register_obstacle_violation(self):

        self.obstacle_violations += 1

    def register_boundary_violation(self):

        self.boundary_violations += 1

    def register_occupancy_conflict(self):

        self.occupancy_conflicts += 1

    def get_safety_metrics(self):

        return {
            "collision_attempts": self.collision_count,
            "vertex_conflicts": self.vertex_conflicts,
            "edge_conflicts": self.edge_conflicts,
            "obstacle_violations": self.obstacle_violations,
            "boundary_violations": self.boundary_violations,
            "occupancy_conflicts": self.occupancy_conflicts
        }

    def __repr__(self):

        return (
            f"Robot(id={self.robot_id}, "
            f"position={self.position}, "
            f"goal={self.goal}, "
            f"reward={self.total_reward})"
        )
    
    def get_current_target(self):

        if self.task_state == "GO_TO_PICKUP":
            return self.pickup_position

        return self.goal

    def distance_to_target(self):

        x, y = self.position
        tx, ty = self.get_current_target()

        return abs(x - tx) + abs(y - ty)

    def update_task(self):

        if self.delivered:
            return None

        # Pickup phase
        if self.task_state == "GO_TO_PICKUP":

            if self.position == self.pickup_position:

                self.carrying = True
                self.task_state = "GO_TO_DELIVERY"
                self.pickup_step = self.steps

                return "pickup"

        # Delivery phase
        elif self.task_state == "GO_TO_DELIVERY":

            if self.position == self.goal:

                self.carrying = False
                self.delivered = True
                self.task_state = "DELIVERED"
                self.delivery_step = self.steps

                return "delivery"

        return None
