
import numpy as np
import torch

from algorithms.actor import Actor
from algorithms.critic import Critic
from algorithms.buffer import RolloutBuffer

from environment.rl_env import WarehouseRLEnv


torch.manual_seed(42)

# Reduce CPU thread overhead for small networks
torch.set_num_threads(1)

env = WarehouseRLEnv(max_steps=200)

actor = Actor(
    observation_size=env.observation_size,
    action_size=env.action_size
)

critic = Critic(
    global_state_size=env.global_state_size
)

buffer = RolloutBuffer(
    num_agents=env.num_agents,
    observation_size=env.observation_size,
    global_state_size=env.global_state_size
)

observations, info = env.reset()

agent_ids = env.agent_ids

while not env.is_done():

    obs_tensor = torch.tensor(
        np.stack([
            observations[robot_id]
            for robot_id in agent_ids
        ]),
        dtype=torch.float32
    )

    state_tensor = torch.tensor(
        info["global_state"],
        dtype=torch.float32
    )

    # Collect experiences without storing
    # a computational graph.
    with torch.no_grad():

        actions, log_probs, entropy = (
            actor.select_action(obs_tensor)
        )

        value = critic(state_tensor)

    action_dict = {
        robot_id: int(actions[i].item())
        for i, robot_id in enumerate(agent_ids)
    }

    (
        next_observations,
        rewards,
        terminated,
        truncated,
        next_info
    ) = env.step(action_dict)

    next_state = torch.tensor(
        next_info["global_state"],
        dtype=torch.float32
    )

    with torch.no_grad():

        if terminated:

            next_value = 0.0

        else:

            next_value = critic(next_state).item()

    reward_array = np.array([
        rewards[robot_id]
        for robot_id in agent_ids
    ], dtype=np.float32)

    buffer.add(
        observations=obs_tensor,
        global_state=state_tensor,
        actions=actions,
        log_probs=log_probs,
        rewards=reward_array,
        value=value,
        next_value=next_value,
        terminated=terminated,
        truncated=truncated
    )

    observations = next_observations
    info = next_info


# Calculate training targets
advantages, returns = (
    buffer.compute_returns_and_advantages()
)

data = buffer.get_tensors()

# Verify collected experiences
assert len(buffer) == info["step"]

assert torch.isfinite(
    data["advantages"]
).all()

assert torch.isfinite(
    data["returns"]
).all()

assert np.isclose(
    sum(buffer.team_rewards) * env.num_agents,
    info["reward_metrics"]["episode_reward"],
    atol=1e-4
)

assert (
    buffer.terminated[-1]
    or buffer.truncated[-1]
)

print("\nRollout collection successful!")

print("\nEpisode statistics:")

print("Steps:", info["step"])

print("Status:", info["status"])

print(
    "Total reward:",
    round(
        info["reward_metrics"]["episode_reward"],
        2
    )
)

print(
    "Deliveries:",
    info["task_metrics"]["total_deliveries"]
)

print(
    "Collision attempts:",
    info["safety_metrics"]["collision_attempts"]
)

print("\nCollected tensor dimensions:")

for key, tensor in data.items():

    print(
        f"{key}: {tuple(tensor.shape)}"
    )

print("\nRaw advantage statistics:")

print("Mean:", advantages.mean())
print("Minimum:", advantages.min())
print("Maximum:", advantages.max())

print("\nAll rollout integration checks passed!")
