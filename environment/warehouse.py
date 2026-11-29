
class Warehouse:

    def __init__(self):

        # Warehouse dimensions
        self.width = 12
        self.height = 12

        # Number of robots
        self.num_robots = 4

        # Robot starting positions: (x, y)
        self.positions = {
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

    def reset(self):

        self.positions = {
            "robot_0": (1, 1),
            "robot_1": (1, 10),
            "robot_2": (10, 1),
            "robot_3": (10, 10)
        }

        return self.positions

    def step(self, actions):

        # Calculate proposed positions
        proposed = {}

        for robot, action in actions.items():

            if robot not in self.positions:
                raise ValueError(f"Unknown robot: {robot}")

            if action not in self.actions:
                raise ValueError(f"Invalid action: {action}")

            x, y = self.positions[robot]
            dx, dy = self.actions[action]

            new_position = (x + dx, y + dy)

            nx, ny = new_position

            # Check warehouse boundaries
            if not (0 <= nx < self.width and
                    0 <= ny < self.height):

                new_position = (x, y)

            # Check storage racks
            if new_position in self.walls:

                new_position = (x, y)

            proposed[robot] = new_position

        # Check conflicts between robots
        blocked = set()

        for robot_a in proposed:

            for robot_b in proposed:

                if robot_a >= robot_b:
                    continue

                pos_a = proposed[robot_a]
                pos_b = proposed[robot_b]

                # Two robots cannot occupy the same cell
                if pos_a == pos_b:
                    blocked.add(robot_a)
                    blocked.add(robot_b)

                # Prevent direct position swapping
                old_a = self.positions[robot_a]
                old_b = self.positions[robot_b]

                if pos_a == old_b and pos_b == old_a:
                    blocked.add(robot_a)
                    blocked.add(robot_b)

        # Conservative occupancy rule:
        # A robot cannot enter a cell currently
        # occupied by another robot.
        for robot, new_position in proposed.items():

            for other_robot, old_position in self.positions.items():

                if robot != other_robot and new_position == old_position:
                    blocked.add(robot)

        # Apply movements
        for robot in proposed:

            if robot not in blocked:
                self.positions[robot] = proposed[robot]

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
        for robot, (x, y) in self.goals.items():
            grid[y][x] = "G"

        # Draw robots
        for robot, (x, y) in self.positions.items():
            grid[y][x] = robot[-1]

        print("\nWarehouse:")

        for row in grid:
            print(" ".join(row))

        print()

    def all_delivered(self):

        return all(
            self.positions[robot] == self.goals[robot]
            for robot in self.positions
        )
