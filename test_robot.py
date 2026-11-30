
from environment.robot import Robot

robot = Robot("robot_0", (1, 1), (10, 10))

# Test 1: Initial position
assert robot.position == (1, 1)

# Test 2: Manhattan distance
assert robot.distance_to_goal() == 18

# Test 3: Movement
robot.move((2, 1))
assert robot.position == (2, 1)
assert robot.steps == 1
assert robot.distance_to_goal() == 17

# Test 4: Idle detection
robot.move((2, 1))
assert robot.idle_steps == 1

# Test 5: Idle reset after movement
robot.move((3, 1))
assert robot.idle_steps == 0

# Test 6: Reward tracking
robot.add_reward(5)
assert robot.total_reward == 5

# Test 7: Collision tracking
robot.register_collision()
assert robot.collision_count == 1

# Test 8: Goal detection
robot.move((10, 10))
assert robot.reached_goal()

# Test 9: Reset
robot.reset()

assert robot.position == (1, 1)
assert robot.total_reward == 0
assert robot.collision_count == 0
assert robot.steps == 0
assert robot.idle_steps == 0
assert robot.carrying is False
assert robot.delivered is False

print("All 9 robot tests passed!")
