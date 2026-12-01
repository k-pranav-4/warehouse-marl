
import numpy as np
import torch

from algorithms.actor import Actor
from algorithms.critic import Critic

from environment.rl_env import WarehouseRLEnv


torch.set_num_threads(1)

checkpoint = torch.load(
    "checkpoints/smoke_test/final.pt",
    map_location="cpu",
    weights_only=True
)

actor = Actor(
    observation_size=checkpoint[
        "observation_size"
    ],
    action_size=checkpoint[
        "action_size"
    ],
    hidden_size=checkpoint[
        "config"
    ]["hidden_size"]
)

critic = Critic(
    global_state_size=checkpoint[
        "global_state_size"
    ],
    hidden_size=checkpoint[
        "config"
    ]["hidden_size"]
)

actor.load_state_dict(
    checkpoint["actor_state_dict"]
)

critic.load_state_dict(
    checkpoint["critic_state_dict"]
)

actor.eval()
critic.eval()

env = WarehouseRLEnv()

observations, info = env.reset()

obs_tensor = torch.tensor(
    np.stack([
        observations[robot_id]
        for robot_id in env.agent_ids
    ]),
    dtype=torch.float32
)

state_tensor = torch.tensor(
    info["global_state"],
    dtype=torch.float32
)

with torch.no_grad():

    probabilities = (
        actor.get_action_probabilities(
            obs_tensor
        )
    )

    value = critic(state_tensor)

assert probabilities.shape == (4, 5)

assert torch.isfinite(
    probabilities
).all()

assert torch.isfinite(value)

assert torch.allclose(
    probabilities.sum(dim=-1),
    torch.ones(4)
)

assert checkpoint["episode"] == 10

assert checkpoint["update_count"] == 10

print("Checkpoint loading test passed")

print("Actor restoration test passed")

print("Critic restoration test passed")

print("Probability validation test passed")

print("Training progress test passed")

print("\nAll checkpoint checks passed!")

print(
    "\nSaved episode:",
    checkpoint["episode"]
)

print(
    "Saved environment steps:",
    checkpoint["total_steps"]
)

print(
    "Saved MAPPO updates:",
    checkpoint["update_count"]
)

print("\nTrained action probabilities:")

action_names = [
    "Stay",
    "Up",
    "Right",
    "Down",
    "Left"
]

for i, robot_id in enumerate(
    env.agent_ids
):

    print(f"\n{robot_id}")

    for name, probability in zip(
        action_names,
        probabilities[i]
    ):

        print(
            f"  {name}: "
            f"{probability.item():.4f}"
        )

print(
    "\nEstimated team state value:",
    round(value.item(), 4)
)
