
import math

from environment.warehouse import Warehouse

from environment.navigation import (
    shortest_path_distance,
    clear_navigation_cache,
    get_navigation_cache_info
)


# ==========================================
# Test 1: Empty warehouse distance
# ==========================================

distance = shortest_path_distance(
    start=(0, 0),
    target=(3, 4),
    width=12,
    height=12,
    obstacles=set()
)

assert distance == 7

print("Empty warehouse distance test passed")


# ==========================================
# Test 2: Target already reached
# ==========================================

distance = shortest_path_distance(
    start=(3, 3),
    target=(3, 3),
    width=12,
    height=12,
    obstacles=set()
)

assert distance == 0

print("Target reached distance test passed")


# ==========================================
# Test 3: Storage rack detour
# ==========================================

obstacles = {
    (2, 0),
    (2, 1),
    (2, 2),
    (2, 3)
}

distance = shortest_path_distance(
    start=(3, 2),
    target=(1, 2),
    width=5,
    height=5,
    obstacles=obstacles
)

assert distance == 6, distance

print("Storage rack detour test passed")


# ==========================================
# Test 4: Uncollected package detour
# ==========================================

distance = shortest_path_distance(
    start=(1, 2),
    target=(3, 2),
    width=5,
    height=5,
    obstacles={(2, 2)}
)

assert distance == 4

print("Package obstacle distance test passed")


# ==========================================
# Test 5: Package removal restores route
# ==========================================

distance = shortest_path_distance(
    start=(1, 2),
    target=(3, 2),
    width=5,
    height=5,
    obstacles=set()
)

assert distance == 2

print("Package removal distance test passed")


# ==========================================
# Test 6: Unreachable target
# ==========================================

distance = shortest_path_distance(
    start=(0, 0),
    target=(2, 2),
    width=3,
    height=3,
    obstacles={
        (1, 0),
        (1, 1),
        (1, 2)
    }
)

assert math.isfinite(distance)
assert distance == 9

print("Unreachable target test passed")


# ==========================================
# Test 7: Distance map caching
# ==========================================

clear_navigation_cache()

shortest_path_distance(
    start=(0, 0),
    target=(4, 4),
    width=5,
    height=5,
    obstacles=set()
)

before = get_navigation_cache_info()

shortest_path_distance(
    start=(1, 0),
    target=(4, 4),
    width=5,
    height=5,
    obstacles=set()
)

after = get_navigation_cache_info()

assert after.hits == before.hits + 1

print("Navigation cache test passed")


# ==========================================
# Test 8: Own package remains accessible
# ==========================================

env = Warehouse()

robot = env.robots["robot_0"]

obstacles = (
    env.walls
    | env.get_package_obstacles("robot_0")
)

distance = shortest_path_distance(
    start=robot.position,
    target=robot.pickup_position,
    width=env.width,
    height=env.height,
    obstacles=obstacles
)

assert distance == 4

print("Own package distance test passed")


# ==========================================
# Helper: Construct a necessary detour
# ==========================================

def prepare_detour(mode):

    env = Warehouse()

    env.navigation_reward_mode = mode

    robot = env.robots["robot_2"]

    robot.position = (8, 10)

    robot.task_state = "GO_TO_DELIVERY"
    robot.carrying = True
    robot.delivered = False

    env.total_pickups = 1

    return env, robot


# ==========================================
# Test 9: Manhattan discourages detour
# ==========================================

env, robot = prepare_detour("manhattan")

# Move down towards the passage at row 11.
# This temporarily increases Manhattan distance.
env.step({"robot_2": 3})

assert robot.position == (8, 11)

assert math.isclose(
    env.last_rewards["robot_2"],
    -0.3,
    abs_tol=1e-6
)

print("Manhattan detour penalty test passed")


# ==========================================
# Test 10: BFS rewards necessary detour
# ==========================================

env, robot = prepare_detour("bfs")

env.step({"robot_2": 3})

assert robot.position == (8, 11)

assert math.isclose(
    env.last_rewards["robot_2"],
    0.1,
    abs_tol=1e-6
), env.last_rewards["robot_2"]

print("BFS detour reward test passed")


# ==========================================
# Test 11: BFS pickup reward
# ==========================================

env = Warehouse()

env.navigation_reward_mode = "bfs"

robot = env.robots["robot_0"]

robot.position = (2, 3)

env.step({"robot_0": 2})

assert robot.carrying
assert robot.task_state == "GO_TO_DELIVERY"

assert math.isclose(
    env.last_rewards["robot_0"],
    5.1,
    abs_tol=1e-6
)

print("BFS pickup reward test passed")


# ==========================================
# Test 12: BFS delivery reward
# ==========================================

env = Warehouse()

env.navigation_reward_mode = "bfs"

robot = env.robots["robot_0"]

# Vacate robot_0's destination.
env.robots["robot_3"].position = (9, 10)

robot.position = (10, 9)
robot.task_state = "GO_TO_DELIVERY"
robot.carrying = True

env.total_pickups = 1

env.step({"robot_0": 3})

assert robot.delivered

assert robot.position == robot.goal

assert math.isclose(
    env.last_rewards["robot_0"],
    20.1,
    abs_tol=1e-6
)

print("BFS delivery reward test passed")


# ==========================================
# Test 13: Completed robot reward
# ==========================================

env.step({"robot_0": 2})

assert robot.position == robot.goal

assert env.last_rewards["robot_0"] == 0.0

print("Completed robot BFS reward test passed")


# ==========================================
# Test 14: Package obstacle penalty
# ==========================================

env = Warehouse()

env.navigation_reward_mode = "bfs"

robot = env.robots["robot_3"]

robot.position = (2, 8)

# Attempt to enter robot_1's package.
env.step({"robot_3": 2})

assert robot.position == (2, 8)

assert math.isclose(
    env.last_rewards["robot_3"],
    -1.1,
    abs_tol=1e-6
)

print("BFS package penalty test passed")


# ==========================================
# Test 15: Default reward mode preservation
# ==========================================

env = Warehouse()

assert env.navigation_reward_mode == "manhattan"

print("Default reward mode test passed")


print("\nAll 15 navigation tests passed!")
