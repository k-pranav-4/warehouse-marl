
from environment.warehouse import Warehouse

env = Warehouse()

# Test 1: Initial task state
robot = env.robots["robot_0"]

assert robot.task_state == "GO_TO_PICKUP"
assert robot.carrying is False
assert robot.delivered is False

print("Initial task state test passed")


# Test 2: Initial target
assert robot.get_current_target() == (3, 3)
assert robot.distance_to_target() == 4

print("Pickup target test passed")


# Test 3: Navigate to pickup location
env.step({"robot_0": 2})
env.step({"robot_0": 2})
env.step({"robot_0": 3})
env.step({"robot_0": 3})

assert robot.position == (3, 3)
assert robot.carrying is True
assert robot.task_state == "GO_TO_DELIVERY"
assert robot.pickup_step == 4
assert env.total_pickups == 1

print("Pickup execution test passed")


# Test 4: Target changes after pickup
assert robot.get_current_target() == (10, 10)
assert robot.distance_to_target() == 14

print("Delivery target test passed")


# Test 5: Prevent duplicate pickups
env.step({"robot_0": 0})

assert env.total_pickups == 1

print("Duplicate pickup prevention test passed")


# Test 6: Complete delivery using valid movements
# Move robot_3 away from robot_0's delivery cell.
env.step({"robot_3": 1})
assert env.robots["robot_3"].position == (10, 9)

# Avoid all pending packages and storage racks.
route = [(2, 3), (3, 8), (2, 4), (1, 1)]

for action, count in route:
    for _ in range(count):
        x, y = robot.position
        dx, dy = env.actions[action]
        expected = (x + dx, y + dy)
        assert not env.is_obstacle(expected, "robot_0")
        env.step({"robot_0": action})
        assert robot.position == expected, (
            f"Movement blocked: expected {expected}, "
            f"got {robot.position}"
        )

assert robot.position == robot.goal
assert robot.delivered is True
assert robot.carrying is False
assert robot.task_state == "DELIVERED"
assert robot.delivery_step == env.step_count
assert env.total_deliveries == 1

print("Delivery execution test passed")


# Test 7: Prevent duplicate deliveries
env.step({"robot_0": 0})

assert env.total_deliveries == 1

print("Duplicate delivery prevention test passed")


# Test 8: Task metrics
metrics = env.get_task_metrics()

assert metrics["total_pickups"] == 1
assert metrics["total_deliveries"] == 1
assert metrics["pending_deliveries"] == 3
assert metrics["completion_rate"] == 0.25
assert env.all_delivered() is False

print("Task metrics test passed")


# Test 9: Delivery without pickup is not allowed
env.reset()

robot.position = (10, 9)

# Move the robot occupying the delivery cell.
env.step({"robot_3": 4})

env.step({"robot_0": 3})

assert robot.position == robot.goal
assert robot.delivered is False
assert env.total_deliveries == 0

print("Pickup requirement test passed")


# Test 10: Reset task state
env.reset()

assert env.total_pickups == 0
assert env.total_deliveries == 0

for robot in env.robots.values():

    assert robot.carrying is False
    assert robot.delivered is False
    assert robot.pickup_step is None
    assert robot.delivery_step is None
    assert robot.task_state == "GO_TO_PICKUP"

print("Task reset test passed")

print("\nAll 10 task tests passed!")
