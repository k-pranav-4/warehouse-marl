
import random
from collections import deque
from environment.coordination import CoordinationMonitor
import pygame

from environment.warehouse import Warehouse
from visualization.warehouse_view import WarehouseView


def find_next_action(env, robot_id):

    robot = env.robots[robot_id]

    start = robot.position
    target = robot.get_current_target()

    if start == target:
        return 0

    occupied = {
        other.position
        for other_id, other in env.robots.items()
        if other_id != robot_id
    }

    queue = deque([(start, None)])
    visited = {start}

    while queue:

        position, first_action = queue.popleft()

        if position == target:
            return first_action

        x, y = position

        for action, (dx, dy) in env.actions.items():

            if action == 0:
                continue

            nx = x + dx
            ny = y + dy

            next_position = (nx, ny)

            if not (
                0 <= nx < env.width
                and 0 <= ny < env.height
            ):
                continue

            if next_position in env.walls:
                continue

            if next_position in occupied:
                continue

            if next_position in visited:
                continue

            visited.add(next_position)

            next_action = (
                action
                if first_action is None
                else first_action
            )

            queue.append(
                (next_position, next_action)
            )

    return 0






def demo_actions(env, coordinator):

    planned_actions = {}

    # Every robot independently plans its movement
    for robot_id, robot in env.robots.items():

        if robot.delivered:

            planned_actions[robot_id] = 0

        else:

            planned_actions[robot_id] = (
                find_next_action(env, robot_id)
            )

    # Detect and resolve coordination problems
    actions = coordinator.coordinate(
        env,
        planned_actions
    )

    # Prevent conflicting destination reservations
    reserved_cells = set()

    robot_ids = list(env.robots)

    offset = env.step_count % len(robot_ids)

    priority_order = (
        robot_ids[offset:]
        + robot_ids[:offset]
    )

    # Give the recovery robot first priority
    priority_robot = coordinator.priority_robot

    if priority_robot in priority_order:

        priority_order.remove(priority_robot)
        priority_order.insert(0, priority_robot)

    safe_actions = {
        robot_id: 0
        for robot_id in env.robots
    }

    for robot_id in priority_order:

        action = actions[robot_id]

        if action == 0:
            continue

        x, y = env.robots[robot_id].position

        dx, dy = env.actions[action]

        next_position = (
            x + dx,
            y + dy
        )

        if next_position in reserved_cells:
            continue

        reserved_cells.add(next_position)

        safe_actions[robot_id] = action

    return safe_actions

    # Phase 2: Normal simultaneous movement
    reserved_cells = set()

    offset = env.step_count % len(active_robots)

    priority_order = (
        active_robots[offset:]
        + active_robots[:offset]
    )

    for robot_id in priority_order:

        robot = env.robots[robot_id]

        action = find_next_action(
            env, robot_id
        )

        x, y = robot.position
        dx, dy = env.actions[action]

        next_position = (x + dx, y + dy)

        if next_position in reserved_cells:
            continue

        actions[robot_id] = action

        reserved_cells.add(next_position)

    return actions


    # Normal simultaneous movement
    reserved_cells = set()

    # Rotate priority to improve fairness
    if active_robots:

        offset = (
            env.step_count % len(active_robots)
        )

        active_robots = (
            active_robots[offset:]
            + active_robots[:offset]
        )

    for robot_id in active_robots:

        robot = env.robots[robot_id]

        action = find_next_action(
            env, robot_id
        )

        x, y = robot.position
        dx, dy = env.actions[action]

        next_position = (x + dx, y + dy)

        # Prevent multiple robots from selecting
        # the same destination cell
        if next_position in reserved_cells:
            continue

        actions[robot_id] = action

        reserved_cells.add(next_position)

    return actions


    # Normal simultaneous movement
    reserved_cells = set()

    # Rotate priority to improve fairness
    if active_robots:

        offset = (
            env.step_count % len(active_robots)
        )

        active_robots = (
            active_robots[offset:]
            + active_robots[:offset]
        )

    for robot_id in active_robots:

        robot = env.robots[robot_id]

        action = find_next_action(
            env, robot_id
        )

        x, y = robot.position
        dx, dy = env.actions[action]

        next_position = (x + dx, y + dy)

        # Prevent multiple robots from selecting
        # the same destination cell
        if next_position in reserved_cells:
            continue

        actions[robot_id] = action

        reserved_cells.add(next_position)

    return actions





def random_actions(env):

    actions = {}

    for robot_id, robot in env.robots.items():

        if robot.delivered:

            actions[robot_id] = 0

        else:

            actions[robot_id] = random.randint(0, 4)

    return actions



def main():

    env = Warehouse()
    env.reset()
    coordinator = CoordinationMonitor(
        detection_steps=3,
        recovery_duration=2,
        conflict_radius=3
    )   
    view = WarehouseView(env)

    clock = pygame.time.Clock()

    running = True
    paused = False

    speed = 4
    mode = "Demo"
    MAX_STEPS = 200
    elapsed = 0

    while running:

        dt = clock.tick(60)

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    running = False

                elif event.key == pygame.K_SPACE:

                    paused = not paused

                elif event.key == pygame.K_r:

                    env.reset()
                    coordinator.reset()
                    paused = False
                    elapsed = 0

                elif event.key == pygame.K_UP:

                    speed = min(speed + 1, 20)

                elif event.key == pygame.K_DOWN:

                    speed = max(speed - 1, 1)

                elif event.key == pygame.K_m:

                    mode = (
                        "Random"
                        if mode == "Demo"
                        else "Demo"
                    )

                    env.reset()
                    coordinator.reset()
                    paused = False
                    elapsed = 0

        if not running:
            break

        if (
            not paused
            and not env.all_delivered()
            and env.step_count < MAX_STEPS
        ):

            elapsed += dt

            if elapsed >= 1000 / speed:

                if mode == "Demo":

                    actions = demo_actions(env, coordinator)
                else:

                    actions = random_actions(env)

                env.step(actions)

                elapsed = 0

        view.render(
            paused=paused,
            speed=speed,
            mode=mode,
            max_steps=MAX_STEPS
        )
    print("\nCoordination statistics:")

    for key, value in coordinator.get_metrics().items():

        print(f"{key}: {value}")

    print("\nTask statistics:")
    print(env.get_task_metrics())

    print("\nSafety statistics:")
    print(env.get_safety_metrics())

    print("\nReward statistics:")
    print(env.get_reward_metrics())
    view.close()


if __name__ == "__main__":

    main()
