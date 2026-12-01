
import math

import torch
import numpy as np

from algorithms.mappo import MAPPO
from algorithms.buffer import RolloutBuffer

# Reuse our verified real warehouse rollout.
# Importing this file also runs its existing checks.
from test_rollout import (
    actor,
    critic,
    buffer
)


torch.set_num_threads(1)
torch.manual_seed(42)


mappo = MAPPO(
    actor=actor,
    critic=critic,
    actor_lr=3e-4,
    critic_lr=3e-4,
    clip_epsilon=0.2,
    entropy_coef=0.01,
    value_loss_coef=0.5,
    update_epochs=4,
    minibatch_size=64,
    max_grad_norm=0.5,
    device="cpu"
)


# Test 1: Positive advantage clipping
ratios = torch.tensor([1.5])
advantages = torch.tensor([2.0])

loss = mappo.clipped_policy_loss(
    ratios,
    advantages,
    0.2
)

assert torch.isclose(
    loss,
    torch.tensor(-2.4)
)

print("Positive advantage clipping test passed")


# Test 2: Negative advantage clipping
ratios = torch.tensor([0.5])
advantages = torch.tensor([-2.0])

loss = mappo.clipped_policy_loss(
    ratios,
    advantages,
    0.2
)

assert torch.isclose(
    loss,
    torch.tensor(1.6)
)

print("Negative advantage clipping test passed")


# Test 3: Ratio inside clipping interval
ratios = torch.tensor([1.1])
advantages = torch.tensor([2.0])

loss = mappo.clipped_policy_loss(
    ratios,
    advantages,
    0.2
)

assert torch.isclose(
    loss,
    torch.tensor(-2.2)
)

print("Unclipped ratio test passed")


# Test 4: Unfavorable policy changes
ratios = torch.tensor([0.5, 1.5])
advantages = torch.tensor([2.0, -2.0])

loss = mappo.clipped_policy_loss(
    ratios,
    advantages,
    0.2
)

assert torch.isclose(
    loss,
    torch.tensor(1.0)
)

print("Unfavorable policy change test passed")


# Test 5: Multi-agent advantage broadcasting
ratios = torch.ones(3, 4)

advantages = torch.tensor([
    [1.0],
    [2.0],
    [3.0]
])

loss = mappo.clipped_policy_loss(
    ratios,
    advantages,
    0.2
)

assert torch.isclose(
    loss,
    torch.tensor(-2.0)
)

print("Multi-agent broadcasting test passed")


# Test 6: On-policy log probability consistency
data = buffer.get_tensors()

with torch.no_grad():

    log_probs, entropy = actor.evaluate_actions(
        data["observations"],
        data["actions"]
    )

    initial_ratios = torch.exp(
        log_probs - data["old_log_probs"]
    )

assert torch.allclose(
    initial_ratios,
    torch.ones_like(initial_ratios),
    atol=1e-5
)

print("On-policy probability ratio test passed")


# Preserve parameters before optimization
actor_before = [
    parameter.detach().clone()
    for parameter in actor.parameters()
]

critic_before = [
    parameter.detach().clone()
    for parameter in critic.parameters()
]

old_log_probs = data["old_log_probs"].clone()

original_buffer_size = len(buffer)


# Measure critic error before optimization
with torch.no_grad():

    values_before = critic(
        data["global_states"]
    )

    value_error_before = torch.mean(
        (values_before - data["returns"]) ** 2
    ).item()


# Test 7: Execute actual MAPPO optimization
metrics = mappo.update(buffer)

assert metrics["update"] == 1

assert metrics["rollout_steps"] == len(buffer)

assert metrics["agent_transitions"] == (
    len(buffer) * buffer.num_agents
)

print("MAPPO optimization test passed")


# Test 8: Actor parameter updates
actor_changed = any(
    not torch.equal(old, new.detach())
    for old, new in zip(
        actor_before,
        actor.parameters()
    )
)

assert actor_changed

print("Actor parameter update test passed")


# Test 9: Critic parameter updates
critic_changed = any(
    not torch.equal(old, new.detach())
    for old, new in zip(
        critic_before,
        critic.parameters()
    )
)

assert critic_changed

print("Critic parameter update test passed")


# Test 10: Finite training statistics
for key, value in metrics.items():

    assert np.isfinite(value), key

for parameter in actor.parameters():

    assert torch.isfinite(parameter).all()

for parameter in critic.parameters():

    assert torch.isfinite(parameter).all()

print("Numerical stability test passed")


# Test 11: Entropy and KL validity
assert 0 <= metrics["entropy"]

assert metrics["entropy"] <= (
    math.log(5) + 1e-6
)

assert metrics["approx_kl"] >= -1e-6

assert 0 <= metrics["clip_fraction"] <= 1

print("Training diagnostics test passed")


# Test 12: Optimizer step count
expected_optimizer_steps = (
    math.ceil(
        len(buffer) / mappo.minibatch_size
    )
    * mappo.update_epochs
)

assert metrics["optimizer_steps"] == (
    expected_optimizer_steps
)

print("Minibatch optimization test passed")


# Test 13: Old policy data remains unchanged
updated_data = buffer.get_tensors()

assert torch.equal(
    old_log_probs,
    updated_data["old_log_probs"]
)

assert len(buffer) == original_buffer_size

print("Old policy preservation test passed")


# Test 14: Critic error remains finite
with torch.no_grad():

    values_after = critic(
        data["global_states"]
    )

    value_error_after = torch.mean(
        (values_after - data["returns"]) ** 2
    ).item()

assert np.isfinite(value_error_before)
assert np.isfinite(value_error_after)

print("Critic value error test passed")


# Test 15: Empty buffer protection
empty_buffer = RolloutBuffer()

try:

    mappo.update(empty_buffer)

except ValueError:

    pass

else:

    raise AssertionError(
        "Empty buffer was accepted"
    )

print("Empty buffer protection test passed")


assert metrics["active_agent_transitions"] == int(data["active_masks"].sum())
assert metrics["active_agent_transitions"] + metrics["inactive_agent_transitions"] == metrics["agent_transitions"]
print("Active transition accounting passed")
print("\nAll 16 MAPPO tests passed!")


print("\nMAPPO training statistics:")

for key, value in metrics.items():

    if isinstance(value, float):

        print(f"{key}: {value:.6f}")

    else:

        print(f"{key}: {value}")


print("\nCritic error on collected rollout:")

print(
    f"Before optimization: "
    f"{value_error_before:.6f}"
)

print(
    f"After optimization: "
    f"{value_error_after:.6f}"
)


print("\nActor probabilities after one update:")

with torch.no_grad():

    probabilities = (
        actor.get_action_probabilities(
            data["observations"][0, 0]
        )
    )

action_names = [
    "Stay",
    "Up",
    "Right",
    "Down",
    "Left"
]

for name, probability in zip(
    action_names,
    probabilities
):

    print(
        f"{name}: "
        f"{probability.item():.6f}"
    )
