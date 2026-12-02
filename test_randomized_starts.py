import unittest
from environment.randomized_starts import generate_starts, build_random_starts
from environment.scenarios import build_scenario
from experiments.evaluate_adaptive import run_episode
from algorithms.actor import Actor
import torch

class RandomizedStartsTests(unittest.TestCase):
    def test_reproducible_unique(self):
        a=generate_starts(12000,100)
        self.assertEqual(a,generate_starts(12000,100))
        self.assertEqual(len({tuple(s.values()) for s in a}),100)
        self.assertNotEqual(a,generate_starts(12001,100))
    def test_fixed_tasks_and_reset(self):
        base=build_scenario('original').env
        for s in generate_starts(12000,100):
            rl=build_random_starts(s); obs,info=rl.reset()
            self.assertEqual(rl.env.positions,s)
            self.assertEqual(rl.env.pickup_positions,base.pickup_positions)
            self.assertEqual(rl.env.goals,base.goals)
            self.assertEqual(rl.env.walls,base.walls)
            self.assertEqual(rl.observation_size,68)
            self.assertEqual(rl.global_state_size,196)
            rl.step(dict.fromkeys(rl.agent_ids,0)); rl.reset()
            self.assertEqual(rl.env.positions,s)
    def test_invalid(self):
        s=generate_starts(1,1)[0]; r=next(iter(s)); s[r]=(4,1)
        with self.assertRaises(ValueError): build_random_starts(s)
    def test_paired_safety(self):
        torch.set_num_threads(1); torch.manual_seed(12)
        actor=Actor(68,5,128).eval()
        for starts in generate_starts(12000,2):
            def factory(name,max_steps,observation_mode): return build_random_starts(starts,max_steps,observation_mode)
            for v in ('E5','E6','E7'):
                row=run_episode(actor,'navigation',22000,1,12,True,False,variant=v,env_factory=factory)
                self.assertEqual(row['unsafe_attempt_events'],0)
    def test_original_factory_parity(self):
        torch.set_num_threads(1); torch.manual_seed(12)
        actor=Actor(68,5,128).eval()
        for v in ('E5','E6','E7'):
            a=run_episode(actor,'navigation',4000,1,12,True,False,variant=v)
            b=run_episode(actor,'navigation',4000,1,12,True,False,variant=v,env_factory=build_scenario)
            self.assertEqual(a,b)
if __name__=='__main__': unittest.main(verbosity=2)
