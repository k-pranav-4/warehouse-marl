
import torch

from algorithms.actor import Actor
from environment.warehouse import Warehouse


torch.manual_seed(42)

env = Warehouse()
env.reset()

actor = Actor(
    observation_size=env.observation_size,
    action_size=env.action_size,
    hidden_size=128
)


# Test 1: Single observation
observation = torch.tensor(
    env.get_observation("robot_0"),
    dtype=torch.float32
)

assert observation.shape == (63,)

print("Actor input dimension test passed")


# Test 2: Output dimension
logits = actor(observation)

assert logits.shape == (5,)
assert torch.isfinite(logits).all()

print("Actor output dimension test passed")


# Test 3: Probability distribution
probabilities = actor.get_action_probabilities(
    observation
)

assert probabilities.shape == (5,)

assert torch.all(probabilities >= 0)

assert torch.isclose(
    probabilities.sum(),
    torch.tensor(1.0)
)

print("Action probability test passed")


# Test 4: Stochastic action selection
action, log_prob, entropy = actor.select_action(
    observation
)

assert 0 <= action.item() < 5
assert torch.isfinite(log_prob)
assert entropy.item() >= 0

print("Stochastic action test passed")


# Test 5: Deterministic action
action, log_prob, entropy = actor.select_action(
    observation,
    deterministic=True
)

assert action.item() == probabilities.argmax().item()

print("Deterministic action test passed")


# Test 6: Multi-agent observations
observations = env.get_observations()

batch = torch.stack([
    torch.tensor(
        observations[robot_id],
        dtype=torch.float32
    )
    for robot_id in env.robots
])

assert batch.shape == (4, 63)

batch_logits = actor(batch)

assert batch_logits.shape == (4, 5)

print("Multi-agent forward pass test passed")


# Test 7: Batch action selection
actions, log_probs, entropies = (
    actor.select_action(batch)
)

assert actions.shape == (4,)
assert log_probs.shape == (4,)
assert entropies.shape == (4,)

assert torch.all(actions >= 0)
assert torch.all(actions < 5)

print("Batch action selection test passed")


# Test 8: Reevaluate selected actions
new_log_probs, new_entropies = (
    actor.evaluate_actions(batch, actions)
)

assert torch.allclose(
    log_probs,
    new_log_probs
)

assert torch.allclose(
    entropies,
    new_entropies
)

print("Action evaluation test passed")


# Test 9: Gradient propagation
actor.zero_grad()

loss = -new_log_probs.mean()

loss.backward()

for parameter in actor.parameters():

    assert parameter.grad is not None
    assert torch.isfinite(parameter.grad).all()

print("Gradient propagation test passed")


# Test 10: Parameter count
parameter_count = sum(
    parameter.numel()
    for parameter in actor.parameters()
    if parameter.requires_grad
)

assert parameter_count == 25349

print("Parameter count test passed")


print("\nAll 10 actor tests passed!")

print("\nActor architecture:")
print(actor)

print("\nTrainable parameters:", parameter_count)

print("\nRobot 0 action probabilities:")

action_names = [
    "Stay",
    "Up",
    "Right",
    "Down",
    "Left"
]

with torch.no_grad():

    probabilities = (
        actor.get_action_probabilities(
            observation
        )
    )

    for name, probability in zip(
        action_names,
        probabilities
    ):

        print(
            f"{name}: "
            f"{probability.item():.4f}"
        )


print("\nJoint robot actions:")

for robot_id, action in zip(
    env.robots,
    actions
):

    print(
        f"{robot_id}: "
        f"{action_names[action.item()]}"
    )
