
from environment.warehouse import Warehouse
from environment.robot import Robot

env = Warehouse()

# Test 1: Robot objects created
assert len(env.robots) == 4

assert isinstance(
    env.robots["robot_0"], Robot
)

# Test 2: Position synchronization
env.step({"robot_0": 2})

assert env.positions["robot_0"] == (2, 1)

assert env.robots["robot_0"].position == (2, 1)

# Test 3: Global step counter
assert env.step_count == 1

# Test 4: Individual step counter
assert env.robots["robot_0"].steps == 1

# Test 5: Idle tracking
assert env.robots["robot_1"].idle_steps == 1

# Test 6: Same-cell collision prevention
env.reset()

env.robots["robot_0"].position = (1, 1)
env.robots["robot_1"].position = (3, 1)

env.step({
    "robot_0": 2,
    "robot_1": 4
})

assert env.positions["robot_0"] == (1, 1)
assert env.positions["robot_1"] == (3, 1)

assert env.robots["robot_0"].collision_count == 1
assert env.robots["robot_1"].collision_count == 1

# Test 7: Position swap prevention
env.reset()

env.robots["robot_0"].position = (1, 1)
env.robots["robot_1"].position = (2, 1)

env.step({
    "robot_0": 2,
    "robot_1": 4
})

assert env.positions["robot_0"] == (1, 1)
assert env.positions["robot_1"] == (2, 1)

assert env.robots["robot_0"].collision_count == 1
assert env.robots["robot_1"].collision_count == 1

# Test 8: Environment reset
env.reset()

assert env.step_count == 0

for robot in env.robots.values():

    assert robot.steps == 0
    assert robot.collision_count == 0
    assert robot.idle_steps == 0
    assert robot.position == robot.start_position

print("All 8 integration tests passed!")

env.print_robot_status()
