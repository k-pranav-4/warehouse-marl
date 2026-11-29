
import random

from environment.warehouse import Warehouse

# Create warehouse
env = Warehouse()

# Reset environment
env.reset()

# Display initial state
env.render()

# Run 20 simulation steps
for step in range(20):

    actions = {}

    # Generate random actions for each robot
    for robot in env.positions:

        actions[robot] = random.randint(0, 4)

    # Update warehouse
    env.step(actions)

    print("Simulation step:", step + 1)

    # Display warehouse
    env.render()

    if env.all_delivered():
        print("All robots reached their destinations!")
        break
