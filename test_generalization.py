import unittest
import random
import torch
from algorithms.actor import Actor
from environment.scenarios import SCENARIOS, build_scenario
from environment.rl_env import WarehouseRLEnv
from environment.safety_shield import SafetyShield
from experiments.evaluate_mappo import layout
from experiments.evaluate_generalization import run_episode
from experiments.evaluate_shield import run_episode as old_episode

class GeneralizationTests(unittest.TestCase):
    def test_original(self):
        self.assertEqual(layout(build_scenario('original').env),layout(WarehouseRLEnv().env))
    def test_scenarios_reset_dimensions(self):
        original=layout(WarehouseRLEnv().env)
        for name in SCENARIOS:
            for mode,size in [('local',63),('navigation',68)]:
                rl=build_scenario(name, observation_mode=mode)
                first=layout(rl.env)
                self.assertEqual(first==original,name=='original')
                obs,info=rl.reset()
                self.assertEqual(rl.observation_size,size)
                self.assertEqual(len(info['global_state']),196)
                self.assertTrue(all(len(v)==size for v in obs.values()))
                rl.step(dict.fromkeys(rl.agent_ids,0)); rl.reset()
                self.assertEqual(layout(rl.env),first)
                self.assertEqual(rl.env.positions,rl.env.start_positions)
        self.assertEqual(layout(WarehouseRLEnv().env),original)
    def test_random_shield_safety(self):
        rng=random.Random(42)
        for name in SCENARIOS:
            rl=build_scenario(name,max_steps=100); rl.reset(); shield=SafetyShield()
            while not rl.is_done():
                raw={r:rng.randrange(5) for r in rl.agent_ids}
                acts=shield.apply(rl.env,raw,{r:[.2]*5 for r in rl.agent_ids})
                _,_,_,_,info=rl.step(acts)
                for k in ('collision_attempts','obstacle_violations','boundary_violations'):
                    self.assertEqual(info['safety_metrics'][k],0,(name,k))
    def test_original_evaluator_parity(self):
        torch.set_num_threads(1); torch.manual_seed(123)
        actor=Actor(68,5,128).eval().requires_grad_(False)
        for enabled in (False,True):
            for greedy in (False,True):
                a=old_episode(actor,'navigation',1019,1,30,enabled,greedy)
                b=run_episode(actor,'navigation',1019,1,30,enabled,greedy)
                b.pop('scenario'); self.assertEqual(a,b)
    def test_invalid_name(self):
        with self.assertRaises(ValueError): build_scenario('missing')

if __name__=='__main__': unittest.main(verbosity=2)
