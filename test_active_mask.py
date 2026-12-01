import copy
import numpy as np
import torch
from algorithms.actor import Actor
from algorithms.critic import Critic
from algorithms.buffer import RolloutBuffer
from algorithms.mappo import MAPPO

torch.set_num_threads(1)
torch.manual_seed(42)
base_actor = Actor()
base_critic = Critic()

def make_buffer(mask, alter=False):
    b = RolloutBuffer()
    for t in range(3):
        obs = torch.full((4, 63), t / 10.0)
        actions = torch.tensor([1, 2, 0, 0])
        with torch.no_grad():
            log_probs, _ = base_actor.evaluate_actions(obs, actions)
        if alter:
            obs[~mask] = 999.0
            actions[~mask] = 4
            log_probs[~mask] = -1000.0
        b.add(obs, np.zeros(196), actions, log_probs,
              [1.0 + t, 0, 0, 0], 0.0, 0.0,
              t == 2, False, active_mask=mask)
    return b

mask = torch.tensor([True, True, False, False])
a = make_buffer(mask)
b = make_buffer(mask, alter=True)
assert a.get_tensors()['active_masks'].shape == (3, 4)
assert a.get_tensors()['active_masks'].dtype == torch.bool
print('Mask storage test passed')

m1 = MAPPO(copy.deepcopy(base_actor), copy.deepcopy(base_critic), update_epochs=1, minibatch_size=3)
m2 = MAPPO(copy.deepcopy(base_actor), copy.deepcopy(base_critic), update_epochs=1, minibatch_size=3)
torch.manual_seed(7)
r1 = m1.update(a)
torch.manual_seed(7)
r2 = m2.update(b)
for p, q in zip(m1.actor.parameters(), m2.actor.parameters()):
    assert torch.equal(p, q)
for k in ('actor_loss', 'entropy', 'approx_kl', 'clip_fraction', 'actor_grad_norm'):
    assert r1[k] == r2[k], k
assert r1['active_agent_transitions'] == 6
assert r1['inactive_agent_transitions'] == 6
print('Inactive data exclusion and diagnostic test passed')

before = [p.detach().clone() for p in m1.actor.parameters()]
critic_before = [p.detach().clone() for p in m1.critic.parameters()]
r = m1.update(make_buffer(torch.zeros(4, dtype=torch.bool)))
assert r['actor_optimizer_steps'] == 0
assert r['optimizer_steps'] == 1
assert all(torch.equal(p, q) for p, q in zip(before, m1.actor.parameters()))
assert any(not torch.equal(p, q) for p, q in zip(critic_before, m1.critic.parameters()))
print('All-inactive minibatch and critic continuation test passed')

# Verify that stored masks are copied and clear removes them.
mask[:] = False
assert a.get_tensors()['active_masks'].sum().item() == 6
a.clear()
assert len(a.active_masks) == 0
print('Mask copy and clear test passed')
print('All 4 active-agent masking tests passed!')
