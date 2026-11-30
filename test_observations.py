
import numpy as np

from environment.warehouse import Warehouse

env = Warehouse()


# Test 1: Observation dimension
obs = env.get_observation("robot_0")

assert obs.shape == (63,)

print("Observation dimension test passed")


# Test 2: Data type
assert obs.dtype == np.float32

print("Observation data type test passed")


# Test 3: All robot observations
observations = env.get_observations()

assert len(observations) == 4

assert all(
    obs.shape == (63,)
    for obs in observations.values()
)

print("Multi-agent observation test passed")


# Test 4: Normalized values
for obs in observations.values():

    assert np.all(obs >= -1.0)
    assert np.all(obs <= 1.0)

print("Normalization test passed")


# Test 5: Initial position encoding
obs = env.get_observation("robot_0")

assert np.isclose(obs[0], 1 / 11)
assert np.isclose(obs[1], 1 / 11)

print("Position encoding test passed")


# Test 6: Pickup target encoding
assert np.isclose(obs[2], 3 / 11)
assert np.isclose(obs[3], 3 / 11)

print("Target encoding test passed")


# Test 7: Boundary detection
env.reset()

env.robots["robot_0"].position = (0, 0)

obstacles, robots = (
    env.observation_builder.get_local_maps(
        env, "robot_0"
    )
)

assert obstacles[0, 0] == 1
assert obstacles[2, 2] == 0

print("Boundary observation test passed")


# Test 8: Obstacle detection
env.reset()

env.robots["robot_0"].position = (3, 1)

obstacles, robots = (
    env.observation_builder.get_local_maps(
        env, "robot_0"
    )
)

assert obstacles[2, 3] == 1

print("Obstacle observation test passed")


# Test 9: Nearby robot detection
env.reset()

env.robots["robot_0"].position = (1, 1)
env.robots["robot_1"].position = (2, 1)

obstacles, robots = (
    env.observation_builder.get_local_maps(
        env, "robot_0"
    )
)

assert robots[2, 3] == 1
assert robots[2, 2] == 0

print("Robot occupancy observation test passed")


# Test 10: Task-state observation
env.reset()

obs = env.get_observation("robot_0")

assert obs[7] == 1
assert obs[8] == 0
assert obs[9] == 0

for action in [2, 2, 3, 3]:

    env.step({"robot_0": action})

obs = env.get_observation("robot_0")

assert obs[7] == 0
assert obs[8] == 1
assert obs[9] == 0
assert obs[10] == 1

print("Task-state observation test passed")


# Test 11: Global state dimension
state = env.get_global_state()

assert state.shape == (196,)
assert state.dtype == np.float32
assert np.all(np.isfinite(state))

print("Global state test passed")


# Test 12: Reset consistency
env.reset()

initial = env.get_observation("robot_0").copy()

env.step({"robot_0": 2})

env.reset()

restored = env.get_observation("robot_0")

assert np.array_equal(initial, restored)

print("Observation reset test passed")


print("\nAll 12 observation tests passed!")

print("\nMAPPO input/output dimensions:")

print("Number of agents:", env.num_robots)
print("Observation size:", env.observation_size)
print("Action size:", env.action_size)
print("Global state size:", env.global_state_size)

print("\nRobot 0 observation:")
print(env.get_observation("robot_0"))
