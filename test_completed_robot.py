
from environment.warehouse import Warehouse


env = Warehouse()
env.reset()


# ==========================================
# Test 1: Delivery completion
# ==========================================

robot = env.robots["robot_0"]

# Move robot_3 away from robot_0's goal
# to prevent overlapping robot positions.
env.robots["robot_3"].position = (10, 9)

# Construct a valid delivery-ready state.
robot.position = robot.goal
robot.task_state = "GO_TO_DELIVERY"
robot.carrying = True
robot.delivered = False

# Verify that all robot positions are unique.
positions = [
    r.position
    for r in env.robots.values()
]

assert len(positions) == len(set(positions)), (
    "Robots occupy overlapping positions"
)

env.step({"robot_0": 0})

assert robot.delivered
assert robot.task_state == "DELIVERED"
assert robot.position == robot.goal

print("Delivery completion test passed")


# ==========================================
# Test 2: Completed robot movement restriction
# ==========================================

goal_position = robot.position

# Attempt all five possible actions.
for action in range(5):

    env.step({"robot_0": action})

    assert robot.position == goal_position, (
        f"Completed robot moved using action {action}"
    )

    assert robot.delivered

print("Completed robot movement restriction passed")


# ==========================================
# Test 3: Active robot movement
# ==========================================

other = env.robots["robot_1"]

previous_position = other.position

# Move robot_1 one cell to the left.
env.step({"robot_1": 4})

assert other.position != previous_position

# Completed robot must remain stationary.
assert robot.position == goal_position

print("Active robot movement test passed")


# ==========================================
# Test 4: Completed robot safety
# ==========================================

before = robot.get_safety_metrics().copy()

distance_before = robot.distance_travelled
reward_before = robot.total_reward

# Attempt all five actions again.
for action in range(5):

    env.step({"robot_0": action})

after = robot.get_safety_metrics()

safety_keys = [
    "collision_attempts",
    "vertex_conflicts",
    "edge_conflicts",
    "obstacle_violations",
    "boundary_violations",
    "occupancy_conflicts"
]

# Check that safety violation counters
# have not increased.
for key in safety_keys:

    assert before[key] == after[key], (
        f"{key} changed: "
        f"{before[key]} -> {after[key]}"
    )

# Verify position remains unchanged.
assert robot.position == goal_position

# Verify no additional distance travelled.
assert robot.distance_travelled == distance_before

# Verify no additional reward or penalty.
assert robot.total_reward == reward_before

print("Completed robot safety test passed")


# ==========================================
# Test 5: Movement restored after reset
# ==========================================

env.reset()

robot = env.robots["robot_0"]

assert not robot.delivered
assert not robot.carrying

assert robot.task_state == "GO_TO_PICKUP"

previous_position = robot.position

# Move robot_0 one cell to the right.
env.step({"robot_0": 2})

assert robot.position != previous_position

print("Movement reset test passed")


# ==========================================
# Final test summary
# ==========================================

print("\nAll 5 completed robot tests passed!")
