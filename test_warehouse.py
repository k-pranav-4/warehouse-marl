
from environment.warehouse import Warehouse

env = Warehouse()

# Test 1: Initial robot count
assert len(env.positions) == 4

# Test 2: Reset
env.reset()

assert env.positions["robot_0"] == (1, 1)

# Test 3: Valid movement
env.step({
    "robot_0": 2,
    "robot_1": 0,
    "robot_2": 0,
    "robot_3": 0
})

assert env.positions["robot_0"] == (2, 1)

# Test 4: Obstacle protection
env.reset()

env.step({
    "robot_0": 2,
    "robot_1": 0,
    "robot_2": 0,
    "robot_3": 0
})

env.step({
    "robot_0": 2,
    "robot_1": 0,
    "robot_2": 0,
    "robot_3": 0
})

# Robot 0 should be blocked by the wall at (4, 1)
env.step({
    "robot_0": 2,
    "robot_1": 0,
    "robot_2": 0,
    "robot_3": 0
})

assert env.positions["robot_0"] == (3, 1)

# Test 5: No overlapping robots
positions = list(env.positions.values())

assert len(positions) == len(set(positions))

print("All basic warehouse tests passed!")
