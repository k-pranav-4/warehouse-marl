
from math import isclose

from environment.warehouse import Warehouse

env = Warehouse()


# Test 1: Stay penalty
env.reset()
env.step({"robot_0": 0})

assert isclose(env.last_rewards["robot_0"], -0.1)

print("Idle reward test passed")


# Test 2: Moving closer
env.reset()
env.step({"robot_0": 2})

assert isclose(env.last_rewards["robot_0"], 0.1)

print("Positive progress test passed")


# Test 3: Moving away
env.reset()
env.step({"robot_0": 4})

assert isclose(env.last_rewards["robot_0"], -0.3)

print("Negative progress test passed")


# Test 4: Boundary penalty
env.reset()
env.robots["robot_0"].position = (0, 0)

env.step({"robot_0": 1})

assert isclose(env.last_rewards["robot_0"], -1.1)

print("Boundary penalty test passed")


# Test 5: Obstacle penalty
env.reset()
env.robots["robot_0"].position = (3, 1)

env.step({"robot_0": 2})

assert isclose(env.last_rewards["robot_0"], -1.1)

print("Obstacle penalty test passed")


# Test 6: Collision penalty
env.reset()

env.robots["robot_0"].position = (1, 1)
env.robots["robot_1"].position = (3, 1)

env.step({
    "robot_0": 2,
    "robot_1": 4
})

assert isclose(env.last_rewards["robot_0"], -5.1)
assert isclose(env.last_rewards["robot_1"], -5.1)

print("Collision penalty test passed")


# Test 7: No repeated collision penalty
env.step({"robot_0": 0})

assert isclose(env.last_rewards["robot_0"], -0.1)

print("Repeated penalty prevention test passed")


# Test 8: Pickup reward
env.reset()

for action in [2, 2, 3, 3]:
    env.step({"robot_0": action})

assert env.robots["robot_0"].carrying

assert isclose(env.last_rewards["robot_0"], 5.1)

print("Pickup reward test passed")


# Test 9: Delivery reward
robot = env.robots["robot_0"]
robot.position = (10, 9)

env.step({"robot_3": 4})
env.step({"robot_0": 3})

assert robot.delivered

assert isclose(env.last_rewards["robot_0"], 20.1)

print("Delivery reward test passed")


# Test 10: No duplicate delivery reward
env.step({"robot_0": 0})

assert isclose(env.last_rewards["robot_0"], 0.0)

print("Duplicate reward prevention test passed")


# Test 11: Cumulative reward consistency
total = sum(
    robot.total_reward
    for robot in env.robots.values()
)

assert isclose(env.episode_reward, total)

print("Cumulative reward test passed")


# Test 12: Reset
env.reset()

assert env.episode_reward == 0.0

assert all(
    reward == 0.0
    for reward in env.last_rewards.values()
)

assert all(
    robot.total_reward == 0.0
    for robot in env.robots.values()
)

print("Reward reset test passed")

print("\nAll 12 reward tests passed!")
