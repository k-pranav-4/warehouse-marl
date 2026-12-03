import unittest
import torch
from algorithms.actor import Actor
from environment.scenarios import build_scenario
from environment.randomized_racks import generate_racks, build_random_racks
from experiments.evaluate_adaptive import run_episode

class RackTests(unittest.TestCase):
    def test_reproducibility(self):
        a=generate_racks(15000,100)
        self.assertEqual(a,generate_racks(15000,100))
        self.assertEqual(a[:5],generate_racks(15000,5))
        self.assertNotEqual(a,generate_racks(15001,100))
        self.assertEqual(len(set(a)),100)
        for n in ('original','racks','bottleneck'):
            self.assertNotIn(frozenset(build_scenario(n).env.walls),a)
    def test_reset_and_dimensions(self):
        base=build_scenario('original').env
        for walls in generate_racks(15000,100):
            rl=build_random_racks(walls); rl.reset()
            self.assertEqual(rl.env.positions,base.start_positions)
            self.assertEqual(rl.env.pickup_positions,base.pickup_positions)
            self.assertEqual(rl.env.goals,base.goals)
            self.assertEqual(rl.env.walls,walls)
            self.assertEqual(len(walls),16)
            self.assertEqual(rl.observation_size,68)
            self.assertEqual(rl.global_state_size,196)
            rl.step(dict.fromkeys(rl.agent_ids,0)); rl.reset()
            self.assertEqual(rl.env.walls,walls)
    def test_invalid(self):
        walls=set(generate_racks(1,1)[0]); walls.pop()
        for p in [(1,1),(-1,0),(3,3)]:
            with self.assertRaises(ValueError): build_random_racks(walls|{p})
    def test_paired_safety(self):
        torch.set_num_threads(1); torch.manual_seed(12)
        actor=Actor(68,5,128).eval()
        for walls in generate_racks(15000,2):
            def factory(name,max_steps,observation_mode): return build_random_racks(walls,max_steps,observation_mode)
            for greedy in (False,True):
                for v in ('E5','E6','E7','E8'):
                    row=run_episode(actor,'navigation',25000,1,12,True,greedy,variant=v,env_factory=factory)
                    self.assertEqual(row['unsafe_attempt_events'],0)
if __name__=='__main__': unittest.main(verbosity=2)
