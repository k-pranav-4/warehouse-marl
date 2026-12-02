import numpy as np
import torch
from environment.warehouse import Warehouse
from environment.rl_env import WarehouseRLEnv
from algorithms.actor import Actor
from algorithms.critic import Critic
from algorithms.buffer import RolloutBuffer
from algorithms.mappo import MAPPO
from experiments.train import collect_episode


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = Warehouse()
    env = Warehouse(observation_mode="navigation")
    for rid in env.robots:
        obs = env.get_observation(rid)
        assert obs.shape == (68,) and obs.dtype == np.float32
        assert np.array_equal(obs[:63], base.get_observation(rid))
        assert np.isfinite(obs).all()
        assert 0 <= obs[63] <= 1
        assert np.isin(obs[64:], [-1, 0, 1]).all()
    assert np.array_equal(env.get_global_state(), base.get_global_state())
    print("Dimension, range and legacy compatibility passed")

    r = env.robots['robot_2']
    r.position = (8, 10)
    r.task_state = 'GO_TO_DELIVERY'
    r.carrying = True
    f = env.get_observation('robot_2')[-5:]
    assert np.isclose(f[0], 9/144), f
    assert f[3] == 1 and f[4] == 0, f
    print("Necessary detour and blocked action passed")

    env.reset()
    r = env.robots['robot_3']
    r.position = (2, 8)
    assert env.get_observation('robot_3')[-5:][2] == 0
    owner = env.robots['robot_1']
    owner.position = (3, 8)
    owner.task_state = 'GO_TO_DELIVERY'
    owner.carrying = True
    assert env.get_observation('robot_3')[-5:][2] != 0
    print("Dynamic package update passed")

    env.reset()
    r = env.robots['robot_0']
    r.position = (2, 3)
    env.step({'robot_0': 2})
    assert r.carrying and env.get_observation('robot_0')[63] > 0
    r.delivered = True
    r.task_state = 'DELIVERED'
    assert np.array_equal(env.get_observation('robot_0')[-5:], np.zeros(5))
    env.reset()
    assert np.isclose(env.get_observation('robot_0')[63], 4/144)
    print("Pickup target switch, delivered mask and reset passed")

    rl = WarehouseRLEnv(max_steps=10, observation_mode='navigation')
    rl.env.navigation_reward_mode = 'bfs'
    actor = Actor(observation_size=rl.observation_size, action_size=rl.action_size)
    critic = Critic(global_state_size=rl.global_state_size)
    buffer = RolloutBuffer(num_agents=rl.num_agents, observation_size=rl.observation_size, global_state_size=rl.global_state_size)
    model = MAPPO(actor, critic)
    collect_episode(rl, model, buffer)
    assert buffer.get_tensors()['observations'].shape == (10, 4, 68)
    metrics = model.update(buffer)
    assert all(np.isfinite(v) for v in metrics.values())
    print("68-dimensional rollout and optimization passed")
    print("All 5 navigation observation test groups passed!")

if __name__ == '__main__':
    main()
