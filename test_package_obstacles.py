import numpy as np
from environment.warehouse import Warehouse


env = Warehouse()


def check_positions():
    positions = list(env.positions.values())
    assert len(positions) == len(set(positions))
    for robot_id, position in env.positions.items():
        assert not env.is_obstacle(position, robot_id)


# 1. Initial obstacles
assert env.get_package_obstacles("robot_0") == {(3, 8), (8, 3), (8, 8)}
print("Initial package obstacles test passed")

# 2. Own package is accessible
assert not env.is_obstacle((3, 3), "robot_0")
print("Own package accessibility test passed")

# 3. Reject entry into another robot's package
robot = env.robots["robot_3"]
robot.position = (2, 8)
check_positions()
before = robot.get_safety_metrics()["obstacle_violations"]
env.step({"robot_3": 2})
assert robot.position == (2, 8)
assert robot.get_safety_metrics()["obstacle_violations"] == before + 1
print("Unassigned package movement rejection passed")

# 4. Reward penalty
assert np.isclose(env.last_rewards["robot_3"], -1.1)
print("Package obstacle reward test passed")

# 5. Unauthorized pickup
assert not robot.carrying
assert not env.robots["robot_1"].carrying
assert env.robots["robot_1"].task_state == "GO_TO_PICKUP"
assert env.total_pickups == 0
print("Unauthorized pickup prevention passed")

# 6. Assigned pickup
env.reset()
owner = env.robots["robot_1"]
owner.position = (2, 8)
check_positions()
env.step({"robot_1": 2})
assert owner.position == (3, 8)
assert owner.carrying
assert owner.task_state == "GO_TO_DELIVERY"
assert env.total_pickups == 1
print("Assigned package pickup test passed")

# 7. Package no longer blocks the cell
assert (3, 8) not in env.get_package_obstacles("robot_3")
assert not env.is_obstacle((3, 8), "robot_3")
print("Collected package removal test passed")

# 8. Owner still occupies the cell
robot = env.robots["robot_3"]
robot.position = (2, 8)
check_positions()
env.step({"robot_3": 2})
assert robot.position == (2, 8)
print("Occupied pickup cell protection passed")

# 9. Vacated pickup cell becomes accessible
env.step({"robot_1": 3})
assert owner.position == (3, 9)
env.step({"robot_3": 2})
assert robot.position == (3, 8)
print("Vacated pickup cell accessibility passed")

# 10. Other package observation
env.reset()
env.robots["robot_3"].position = (2, 8)
obstacles, robots = env.observation_builder.get_local_maps(env, "robot_3")
assert obstacles[2, 3] == 1.0
print("Package obstacle observation test passed")

# 11. Own package observation
env.reset()
env.robots["robot_1"].position = (2, 8)
obstacles, robots = env.observation_builder.get_local_maps(env, "robot_1")
assert obstacles[2, 3] == 0.0
print("Own package observation test passed")

# 12. Static racks
for robot_id in env.robots:
    assert env.is_obstacle((4, 1), robot_id)
print("Static obstacle preservation test passed")

# 13. Reset restores packages
env.step({"robot_1": 2})
assert not env.is_obstacle((3, 8), "robot_3")
env.reset()
assert env.is_obstacle((3, 8), "robot_3")
assert env.total_pickups == 0
print("Package obstacle reset test passed")

# 14. Dimensions and data types
for observation in env.get_observations().values():
    assert observation.shape == (63,)
    assert observation.dtype == np.float32
assert env.get_global_state().shape == (196,)
print("Observation dimension preservation passed")

# 15. Simultaneous pickup does not authorize another robot's entry
env.reset()
env.robots["robot_1"].position = (2, 8)
env.robots["robot_3"].position = (3, 7)
check_positions()
env.step({"robot_1": 2, "robot_3": 3})
assert env.robots["robot_1"].carrying
assert env.robots["robot_3"].position == (3, 7)
assert env.total_pickups == 1
print("Simultaneous pickup protection passed")

print("\nAll 15 package obstacle tests passed!")
