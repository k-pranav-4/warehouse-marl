
from environment.warehouse import Warehouse
from environment.coordination import CoordinationMonitor

env = Warehouse()
monitor = CoordinationMonitor()

robot = env.robots["robot_0"]


# Test 1: Normal movement
for step, position in enumerate([
    (1, 1),
    (2, 1),
    (3, 1),
    (3, 2)
]):

    env.step_count = step
    robot.position = position
    monitor.observe(env)

assert "robot_0" not in monitor.detect_deadlocks(env)
assert "robot_0" not in monitor.detect_livelocks(env)

print("Normal movement test passed")


# Test 2: Deadlock detection
env.reset()
monitor.reset()

for step in range(4):

    env.step_count = step
    robot.position = (3, 3)
    monitor.observe(env)

assert "robot_0" in monitor.detect_deadlocks(env)

print("Deadlock detection test passed")


# Test 3: Livelock detection
env.reset()
monitor.reset()

positions = [
    (5, 3),
    (6, 3),
    (5, 3),
    (6, 3)
]

for step, position in enumerate(positions):

    env.step_count = step
    robot.position = position
    monitor.observe(env)

assert "robot_0" in monitor.detect_livelocks(env)

print("Livelock detection test passed")


# Test 4: Completed robot is ignored
robot.delivered = True

assert "robot_0" not in monitor.detect_deadlocks(env)
assert "robot_0" not in monitor.detect_livelocks(env)

print("Completed robot exclusion test passed")


# Test 5: Localized recovery
env.reset()
monitor.reset()

env.robots["robot_0"].position = (5, 3)
env.robots["robot_2"].position = (6, 3)

for step in range(4):

    env.step_count = step
    monitor.observe(env)

planned = {
    "robot_0": 3,
    "robot_1": 2,
    "robot_2": 1,
    "robot_3": 4
}

actions = monitor.coordinate(env, planned)

assert monitor.recovery_count == 1
assert actions["robot_0"] == 3
assert actions["robot_2"] == 0

# Unaffected robots continue moving
assert actions["robot_1"] == 2
assert actions["robot_3"] == 4

print("Localized recovery test passed")


# Test 6: Two-step recovery duration
env.step_count += 1

monitor.coordinate(env, planned)

assert monitor.recovery_remaining == 0

print("Recovery duration test passed")


# Test 7: Parallel movement resumes
env.step_count += 1

actions = monitor.coordinate(env, planned)

assert actions == planned

print("Parallel movement recovery test passed")


# Test 8: Reset statistics
monitor.reset()

assert monitor.deadlock_count == 0
assert monitor.livelock_count == 0
assert monitor.recovery_count == 0
assert monitor.recovery_remaining == 0
assert len(monitor.history) == 0

print("Coordination reset test passed")

print("\nAll 8 coordination tests passed!")
