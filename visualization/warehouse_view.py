
import pygame


class WarehouseView:

    def __init__(self, env):

        pygame.init()

        self.env = env

        self.cell_size = 40
        self.margin = 40
        self.panel_width = 320

        self.grid_width = env.width * self.cell_size
        self.grid_height = env.height * self.cell_size

        self.width = (
            self.grid_width
            + self.panel_width
            + 3 * self.margin
        )

        self.height = self.grid_height + 120

        self.screen = pygame.display.set_mode(
            (self.width, self.height)
        )

        pygame.display.set_caption(
            "Warehouse MARL Simulator"
        )

        self.font = pygame.font.SysFont(
            "Arial", 17
        )

        self.small_font = pygame.font.SysFont(
            "Arial", 14
        )

        self.title_font = pygame.font.SysFont(
            "Arial", 24, bold=True
        )

        self.background = (15, 23, 42)
        self.floor = (30, 41, 59)
        self.grid_color = (51, 65, 85)
        self.wall_color = (100, 116, 139)
        self.pickup_color = (234, 179, 8)
        self.goal_color = (34, 197, 94)
        self.white = (248, 250, 252)

        self.robot_colors = {
            "robot_0": (59, 130, 246),
            "robot_1": (20, 184, 166),
            "robot_2": (168, 85, 247),
            "robot_3": (249, 115, 22)
        }

    def draw_text(
        self, text, x, y, color=None, font=None
    ):

        if color is None:
            color = self.white

        if font is None:
            font = self.font

        surface = font.render(
            str(text), True, color
        )

        self.screen.blit(surface, (x, y))

    def cell_rect(self, x, y):

        return pygame.Rect(
            self.margin + x * self.cell_size,
            70 + y * self.cell_size,
            self.cell_size,
            self.cell_size
        )

    def draw_grid(self):

        for y in range(self.env.height):

            for x in range(self.env.width):

                rect = self.cell_rect(x, y)

                pygame.draw.rect(
                    self.screen,
                    self.floor,
                    rect
                )

                pygame.draw.rect(
                    self.screen,
                    self.grid_color,
                    rect,
                    1
                )

        # Coordinate labels
        for x in range(self.env.width):

            self.draw_text(
                x,
                self.margin + x * self.cell_size + 14,
                48,
                font=self.small_font
            )

        for y in range(self.env.height):

            self.draw_text(
                y,
                12,
                70 + y * self.cell_size + 12,
                font=self.small_font
            )

    def draw_walls(self):

        for x, y in self.env.walls:

            rect = self.cell_rect(x, y)

            pygame.draw.rect(
                self.screen,
                self.wall_color,
                rect.inflate(-4, -4),
                border_radius=3
            )

            # Storage rack details
            for offset in (10, 20, 30):

                pygame.draw.line(
                    self.screen,
                    (148, 163, 184),
                    (rect.x + 6, rect.y + offset),
                    (rect.right - 6, rect.y + offset),
                    2
                )

    def draw_goals(self):

        for robot_id, position in self.env.goals.items():

            x, y = position

            rect = self.cell_rect(x, y)

            pygame.draw.rect(
                self.screen,
                (20, 83, 45),
                rect.inflate(-6, -6),
                border_radius=4
            )

            pygame.draw.rect(
                self.screen,
                self.goal_color,
                rect.inflate(-6, -6),
                2,
                border_radius=4
            )

            self.draw_text(
                "G" + robot_id[-1],
                rect.x + 9,
                rect.y + 10,
                font=self.small_font
            )

    def draw_pickups(self):

        for robot_id, robot in self.env.robots.items():

            # Only pending physical packages appear on the floor.
            if (
                robot.task_state != "GO_TO_PICKUP"
                or robot.pickup_position is None
            ):
                continue

            x, y = robot.pickup_position

            rect = self.cell_rect(x, y)

            pygame.draw.rect(
                self.screen,
                self.pickup_color,
                rect.inflate(-8, -8),
                border_radius=4
            )

            self.draw_text(
                "P" + robot_id[-1],
                rect.x + 9,
                rect.y + 10,
                (40, 30, 0),
                self.small_font
            )

    def draw_robots(self):

        for robot_id, robot in self.env.robots.items():

            x, y = robot.position

            rect = self.cell_rect(x, y)

            color = self.robot_colors[robot_id]

            # Left and right wheels
            pygame.draw.rect(
                self.screen,
                (5, 10, 20),
                (rect.x + 3, rect.y + 9, 7, 23),
                border_radius=3
            )

            pygame.draw.rect(
                self.screen,
                (5, 10, 20),
                (rect.x + 30, rect.y + 9, 7, 23),
                border_radius=3
            )

            # Robot body
            pygame.draw.rect(
                self.screen,
                color,
                (rect.x + 8, rect.y + 5, 24, 30),
                border_radius=6
            )

            self.draw_text(
                robot_id[-1],
                rect.x + 15,
                rect.y + 10
            )

            # Yellow package when carrying an item
            if robot.carrying:

                pygame.draw.rect(
                    self.screen,
                    self.pickup_color,
                    (rect.x + 13, rect.y + 3, 14, 9),
                    border_radius=2
                )

            # Green outline after successful delivery
            if robot.delivered:

                pygame.draw.rect(
                    self.screen,
                    self.goal_color,
                    rect.inflate(-2, -2),
                    2,
                    border_radius=5
                )

    def draw_panel(self, paused, speed, mode):

        x = self.grid_width + 2 * self.margin
        y = 70

        safety = self.env.get_safety_metrics()
        tasks = self.env.get_task_metrics()

        self.draw_text(
            "LIVE STATISTICS",
            x, y,
            font=self.title_font
        )

        y += 38

        statistics = [
            f"Step: {self.env.step_count}",
            f"Policy: {mode}",
            f"Speed: {speed} steps/sec",
            f"Pickups: {tasks['total_pickups']} / 4",
            f"Deliveries: {tasks['total_deliveries']} / 4",
            f"Completion: {tasks['completion_rate']:.0%}",
            f"Collisions attempted: {safety['collision_attempts']}",
            f"Obstacle violations: {safety['obstacle_violations']}",
            f"Boundary violations: {safety['boundary_violations']}",
            f"Total reward: {self.env.episode_reward:.2f}"
        ]

        for text in statistics:

            self.draw_text(text, x, y)
            y += 23

        y += 12

        self.draw_text(
            "ROBOT STATUS",
            x, y,
            font=self.title_font
        )

        y += 35

        for robot_id, robot in self.env.robots.items():

            color = self.robot_colors[robot_id]

            self.draw_text(
                f"{robot_id}: {robot.position}",
                x, y, color
            )

            state = robot.task_state.replace("_", " ")
            state += f" | R: {robot.total_reward:.1f}"
            self.draw_text(
                state,
                x + 12,
                y + 20,
                font=self.small_font
            )

            y += 45

    def render(
        self,
        paused=False,
        speed=4,
        mode="Demo",
        max_steps=200
    ):

        self.screen.fill(self.background)

        self.draw_text(
            "WAREHOUSE MARL SIMULATOR",
            self.margin,
            12,
            font=self.title_font
        )

        self.draw_grid()
        self.draw_walls()
        self.draw_goals()
        self.draw_pickups()
        self.draw_robots()
        self.draw_panel(paused, speed, mode)

        
        if self.env.all_delivered():

            status = "ALL DELIVERIES COMPLETED!"
            color = self.goal_color

        elif self.env.step_count >= max_steps:

            status = "EPISODE TIMEOUT - PRESS R TO RESET"
            color = (239, 68, 68)

        elif paused:

            status = "PAUSED"
            color = self.pickup_color

        else:

            status = "RUNNING"
            color = self.goal_color


        self.draw_text(
            status,
            self.margin,
            self.height - 45,
            color
        )

        self.draw_text(
            "SPACE: Pause | R: Reset | UP/DOWN: Speed | M: Mode | ESC: Exit",
            self.margin,
            self.height - 22,
            font=self.small_font
        )

        pygame.display.flip()

    def close(self):

        pygame.quit()
