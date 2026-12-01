
import torch
import torch.nn.functional as F

from algorithms.critic import Critic
from environment.warehouse import Warehouse


torch.manual_seed(42)

env = Warehouse()
env.reset()

critic = Critic(
    global_state_size=env.global_state_size,
    hidden_size=128
)


# Test 1: Global state dimension
state = torch.tensor(
    env.get_global_state(),
    dtype=torch.float32
)

assert state.shape == (196,)

print("Critic input dimension test passed")


# Test 2: Scalar value output
value = critic(state)

assert value.ndim == 0

assert torch.isfinite(value)

print("Critic scalar output test passed")


# Test 3: Value method consistency
value_2 = critic.get_value(state)

assert torch.allclose(value, value_2)

print("Value method test passed")


# Test 4: Batch processing
batch = state.unsqueeze(0).repeat(8, 1)

values = critic(batch)

assert batch.shape == (8, 196)

assert values.shape == (8,)

assert torch.isfinite(values).all()

print("Batch value prediction test passed")


# Test 5: Identical states produce identical values
assert torch.allclose(
    values,
    values[0].expand_as(values)
)

print("Value consistency test passed")


# Test 6: Value loss calculation
targets = torch.full_like(
    values,
    10.0
)

loss = F.mse_loss(
    values,
    targets
)

assert loss.ndim == 0
assert torch.isfinite(loss)
assert loss.item() >= 0

print("Critic loss test passed")


# Test 7: Gradient propagation
critic.zero_grad()

loss.backward()

for parameter in critic.parameters():

    assert parameter.grad is not None

    assert torch.isfinite(
        parameter.grad
    ).all()

print("Critic gradient test passed")


# Test 8: Optimizer updates parameters
optimizer = torch.optim.Adam(
    critic.parameters(),
    lr=3e-4
)

before = [
    parameter.detach().clone()
    for parameter in critic.parameters()
]

optimizer.step()

changed = any(
    not torch.equal(old, new.detach())
    for old, new in zip(
        before,
        critic.parameters()
    )
)

assert changed

print("Critic optimizer test passed")


# Test 9: Learn a simple value target
with torch.no_grad():

    initial_loss = F.mse_loss(
        critic(batch),
        targets
    ).item()

for _ in range(50):

    predicted = critic(batch)

    loss = F.mse_loss(
        predicted,
        targets
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

with torch.no_grad():

    final_loss = F.mse_loss(
        critic(batch),
        targets
    ).item()

assert final_loss < initial_loss

print("Critic learning test passed")


# Test 10: Parameter count
parameter_count = sum(
    parameter.numel()
    for parameter in critic.parameters()
    if parameter.requires_grad
)

assert parameter_count == 41857

print("Critic parameter count test passed")


print("\nAll 10 critic tests passed!")

print("\nCritic architecture:")
print(critic)

print("\nTrainable parameters:",
      parameter_count)

print("\nLearning verification:")

print(
    f"Initial loss: {initial_loss:.6f}"
)

print(
    f"Final loss: {final_loss:.6f}"
)

print(
    f"Predicted value: "
    f"{critic(state).item():.4f}"
)

print("Target value: 10.0000")
