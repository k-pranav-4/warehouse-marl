
import numpy as np

from environment.rl_env import WarehouseRLEnv


env = WarehouseRLEnv(max_steps=200)


# Test 1: Reset interface
observations, info = env.reset()

assert len(observations) == 4

assert info["step"] == 0

assert info["status"] == "RUNNING"

assert env.episode_count == 1

print("Episode reset test passed")


# Test 2: Step interface
actions = {
    robot_id: 0
    for robot_id in env.agent_ids
}

obs, rewards, terminated, truncated, info = (
    env.step(actions)
)

assert len(obs) == 4
assert len(rewards) == 4

assert terminated is False
assert truncated is False

assert info["step"] == 1

print("RL step interface test passed")


# Test 3: Observation dimensions
for observation in obs.values():

    assert observation.shape == (63,)

    assert observation.dtype == np.float32

print("RL observation test passed")


# Test 4: Reward interface
for reward in rewards.values():

    assert np.isclose(reward, -0.1)

print("RL reward interface test passed")


# Test 5: Global state
assert info["global_state"].shape == (196,)

print("Global state interface test passed")


# Test 6: Timeout truncation
short_env = WarehouseRLEnv(max_steps=3)

short_env.reset()

for _ in range(3):

    obs, rewards, terminated, truncated, info = (
        short_env.step(actions)
    )

assert terminated is False
assert truncated is True

assert info["status"] == "TIMEOUT"

assert short_env.is_done()

print("Timeout truncation test passed")


# Test 7: Natural task termination
env.reset()

# Construct a state in which all robots
# are carrying packages at delivery locations
for robot in env.env.robots.values():

    robot.position = robot.goal

    robot.task_state = "GO_TO_DELIVERY"

    robot.carrying = True
    robot.delivered = False

env.env.total_pickups = 4

obs, rewards, terminated, truncated, info = (
    env.step(actions)
)

assert terminated is True
assert truncated is False

assert info["status"] == "SUCCESS"

assert info["task_metrics"]["total_deliveries"] == 4

assert env.is_done()

print("Successful termination test passed")


# Test 8: Prevent stepping after episode ending
try:

    env.step(actions)

except RuntimeError:

    pass

else:

    raise AssertionError(
        "Ended episode accepted another step"
    )

print("Post-termination protection test passed")


# Test 9: New episode resets correctly
obs, info = env.reset()

assert env.terminated is False
assert env.truncated is False

assert info["step"] == 0

assert info["task_metrics"]["total_deliveries"] == 0

assert info["reward_metrics"]["episode_reward"] == 0

print("New episode initialization test passed")


# Test 10: Success takes priority over timeout
limit_env = WarehouseRLEnv(max_steps=1)

limit_env.reset()

for robot in limit_env.env.robots.values():

    robot.position = robot.goal

    robot.task_state = "GO_TO_DELIVERY"

    robot.carrying = True

limit_env.env.total_pickups = 4

obs, rewards, terminated, truncated, info = (
    limit_env.step(actions)
)

assert terminated is True
assert truncated is False

print("Termination priority test passed")


print("\nAll 10 episode tests passed!")
