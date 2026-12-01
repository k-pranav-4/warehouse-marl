
import numpy as np
import torch

from algorithms.buffer import RolloutBuffer


def add_transition(
    buffer,
    reward=1.0,
    value=0.0,
    next_value=0.0,
    terminated=False,
    truncated=False
):

    buffer.add(
        observations=np.zeros(
            (4, 63),
            dtype=np.float32
        ),

        global_state=np.zeros(
            196,
            dtype=np.float32
        ),

        actions=np.array([0, 1, 2, 3]),

        log_probs=np.full(4, -1.6),

        rewards=np.full(4, reward),

        value=value,
        next_value=next_value,

        terminated=terminated,
        truncated=truncated
    )


buffer = RolloutBuffer()


# Test 1: Empty buffer
assert len(buffer) == 0

print("Empty buffer test passed")


# Test 2: Transition storage
add_transition(buffer)

assert len(buffer) == 1

assert buffer.observations[0].shape == (4, 63)
assert buffer.global_states[0].shape == (196,)

print("Transition storage test passed")


# Test 3: Mean team reward
buffer.clear()

buffer.add(
    observations=np.zeros((4, 63)),
    global_state=np.zeros(196),
    actions=np.array([0, 1, 2, 3]),
    log_probs=np.full(4, -1.6),
    rewards=np.array([1, 2, 3, 4]),
    value=0.0,
    next_value=0.0,
    terminated=False,
    truncated=False
)

assert np.isclose(
    buffer.team_rewards[0], 2.5
)

print("Team reward test passed")


# Test 4: Terminal advantage
buffer.clear()

add_transition(
    buffer,
    reward=5.0,
    value=2.0,
    next_value=100.0,
    terminated=True
)

advantages, returns = (
    buffer.compute_returns_and_advantages()
)

assert np.isclose(advantages[0], 3.0)
assert np.isclose(returns[0], 5.0)

print("Terminal bootstrapping test passed")


# Test 5: Timeout bootstrapping
buffer.clear()

add_transition(
    buffer,
    reward=1.0,
    value=2.0,
    next_value=3.0,
    truncated=True
)

advantages, returns = (
    buffer.compute_returns_and_advantages()
)

assert np.isclose(advantages[0], 1.97)
assert np.isclose(returns[0], 3.97)

print("Timeout bootstrapping test passed")


# Test 6: Multi-step GAE
buffer.clear()

add_transition(buffer, reward=1.0)
add_transition(buffer, reward=1.0)

add_transition(
    buffer,
    reward=1.0,
    terminated=True
)

advantages, returns = (
    buffer.compute_returns_and_advantages()
)

expected = [
    1 + 0.9405 + 0.9405 ** 2,
    1 + 0.9405,
    1.0
]

assert np.allclose(
    advantages,
    expected
)

assert np.allclose(
    returns,
    expected
)

print("Multi-step GAE test passed")


# Test 7: Episode boundaries
buffer.clear()

add_transition(
    buffer,
    reward=2.0,
    terminated=True
)

add_transition(
    buffer,
    reward=100.0,
    terminated=True
)

advantages, returns = (
    buffer.compute_returns_and_advantages()
)

assert np.allclose(
    advantages,
    [2.0, 100.0]
)

print("Episode boundary test passed")


# Test 8: Truncation boundary
buffer.clear()

add_transition(
    buffer,
    reward=1.0,
    next_value=2.0,
    truncated=True
)

add_transition(
    buffer,
    reward=100.0,
    terminated=True
)

advantages, returns = (
    buffer.compute_returns_and_advantages()
)

assert np.allclose(
    advantages,
    [2.98, 100.0]
)

print("Truncation boundary test passed")


# Test 9: Tensor dimensions
buffer.clear()

for _ in range(10):

    add_transition(buffer)

data = buffer.get_tensors()

assert data["observations"].shape == (10, 4, 63)
assert data["global_states"].shape == (10, 196)
assert data["actions"].shape == (10, 4)
assert data["old_log_probs"].shape == (10, 4)
assert data["advantages"].shape == (10,)
assert data["returns"].shape == (10,)

assert data["actions"].dtype == torch.long

print("Tensor dimension test passed")


# Test 10: Advantage normalization
assert torch.isclose(
    data["advantages"].mean(),
    torch.tensor(0.0),
    atol=1e-6
)

assert torch.isclose(
    data["advantages"].std(unbiased=False),
    torch.tensor(1.0),
    atol=1e-6
)

print("Advantage normalization test passed")


# Test 11: Returns remain unchanged
assert np.allclose(
    data["returns"].numpy(),
    buffer.returns
)

print("Return consistency test passed")


# Test 12: Tensor detachment
buffer.clear()

observations = torch.zeros(
    (4, 63),
    requires_grad=True
)

buffer.add(
    observations=observations,
    global_state=torch.zeros(196),
    actions=torch.tensor([0, 1, 2, 3]),
    log_probs=torch.full(
        (4,), -1.6,
        requires_grad=True
    ),
    rewards=np.ones(4),
    value=torch.tensor(
        0.5,
        requires_grad=True
    ),
    next_value=0.6,
    terminated=False,
    truncated=False
)

data = buffer.get_tensors()

assert not data["observations"].requires_grad
assert not data["old_log_probs"].requires_grad
assert not data["old_values"].requires_grad

print("Tensor detachment test passed")


# Test 13: Buffer reset
buffer.clear()

assert len(buffer) == 0
assert buffer.advantages is None
assert buffer.returns is None

print("Buffer reset test passed")


print("\nAll 13 rollout buffer tests passed!")
