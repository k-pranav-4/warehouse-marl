
from environment.warehouse import Warehouse

env = Warehouse()

# Test 1: Boundary violation
env.reset()

env.robots["robot_0"].position = (0, 0)

env.step({"robot_0": 1})

assert env.positions["robot_0"] == (0, 0)
assert env.robots["robot_0"].boundary_violations == 1

print("Boundary violation test passed")


# Test 2: Obstacle violation
env.reset()

env.robots["robot_0"].position = (3, 1)

env.step({"robot_0": 2})

assert env.positions["robot_0"] == (3, 1)
assert env.robots["robot_0"].obstacle_violations == 1

print("Obstacle violation test passed")


# Test 3: Vertex conflict
env.reset()

env.robots["robot_0"].position = (1, 1)
env.robots["robot_1"].position = (3, 1)

env.step({
    "robot_0": 2,
    "robot_1": 4
})

assert env.robots["robot_0"].vertex_conflicts == 1
assert env.robots["robot_1"].vertex_conflicts == 1

assert env.positions["robot_0"] == (1, 1)
assert env.positions["robot_1"] == (3, 1)

print("Vertex conflict test passed")


# Test 4: Edge conflict
env.reset()

env.robots["robot_0"].position = (1, 1)
env.robots["robot_1"].position = (2, 1)

env.step({
    "robot_0": 2,
    "robot_1": 4
})

assert env.robots["robot_0"].edge_conflicts == 1
assert env.robots["robot_1"].edge_conflicts == 1

assert env.positions["robot_0"] == (1, 1)
assert env.positions["robot_1"] == (2, 1)

print("Edge conflict test passed")


# Test 5: Occupancy conflict
env.reset()

env.robots["robot_0"].position = (1, 1)
env.robots["robot_1"].position = (2, 1)

env.step({"robot_0": 2})

assert env.robots["robot_0"].occupancy_conflicts == 1

assert env.positions["robot_0"] == (1, 1)

print("Occupancy conflict test passed")


# Test 6: Distance tracking
env.reset()

env.step({"robot_0": 2})
env.step({"robot_0": 2})

assert env.robots["robot_0"].distance_travelled == 2

print("Distance tracking test passed")


# Test 7: Global metrics
metrics = env.get_safety_metrics()

assert metrics["distance_travelled"] == 2
assert metrics["simulation_steps"] == 2

print("Global safety metrics test passed")


# Test 8: Reset metrics
env.reset()

metrics = env.get_safety_metrics()

assert all(value == 0 for value in metrics.values())

print("Metrics reset test passed")

print("\nAll 8 safety tests passed!")
