
class RewardFunction:

    def __init__(self):

        self.pickup_reward = 5.0
        self.delivery_reward = 20.0

        self.progress_weight = 0.2
        self.time_penalty = -0.1

        self.collision_penalty = -5.0
        self.obstacle_penalty = -1.0
        self.boundary_penalty = -1.0

    def calculate(
        self,
        old_distance,
        new_distance,
        event=None,
        collision=False,
        obstacle=False,
        boundary=False,
        already_delivered=False
    ):

        reward = 0.0

        # Navigation rewards
        if not already_delivered:

            reward += self.time_penalty

            reward += self.progress_weight * (
                old_distance - new_distance
            )

        # Task rewards
        if event == "pickup":

            reward += self.pickup_reward

        elif event == "delivery":

            reward += self.delivery_reward

        # Safety penalties
        if collision:
            reward += self.collision_penalty

        # Both racks and unassigned pending packages use this penalty.
        if obstacle:
            reward += self.obstacle_penalty

        if boundary:
            reward += self.boundary_penalty

        return reward
