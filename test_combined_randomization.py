import unittest
import torch
from algorithms.actor import Actor
from environment.combined_randomization import generate_combined, build_combined
from experiments.evaluate_adaptive import run_episode

class CombinedTests(unittest.TestCase):
    def test_reproducibility(self):
        stats={}
        a=generate_combined(16000,100,stats=stats)
        self.assertEqual(a,generate_combined(16000,100))
        self.assertEqual(a[:5],generate_combined(16000,5))
        self.assertNotEqual(a,generate_combined(16001,100))
        self.assertEqual(len({(w,tuple(s.values()),tuple(p.values()),tuple(g.values())) for w,s,p,g in a}),100)
        self.assertEqual(stats['attempts'],100+sum(stats['rejected'].values()))
    def test_reset_and_dimensions(self):
        for w,s,p,g in generate_combined(16000,100):
            rl=build_combined((w,s,p,g)); rl.reset()
            self.assertEqual(len(set(s.values())|set(p.values())|set(g.values())),12)
            self.assertEqual(rl.env.positions,s)
            self.assertEqual(rl.env.pickup_positions,p)
            self.assertEqual(rl.env.goals,g)
            self.assertEqual(rl.env.walls,w)
            self.assertEqual(rl.observation_size,68)
            self.assertEqual(rl.global_state_size,196)
            rl.step(dict.fromkeys(rl.agent_ids,0)); rl.reset()
            self.assertEqual(rl.env.positions,s)
            self.assertEqual(rl.env.walls,w)
    def test_invalid(self):
        w,s,p,g=generate_combined(16000,1)[0]
        r=next(iter(s))
        for cell in (next(iter(w)),p[r],(-1,0)):
            with self.assertRaises(ValueError): build_combined((w,{**s,r:cell},p,g))
        with self.assertRaises(ValueError): build_combined((frozenset(),s,p,g))
    def test_paired_safety(self):
        torch.set_num_threads(1); torch.manual_seed(12)
        actor=Actor(68,5,128).eval()
        for config in generate_combined(16000,2):
            def factory(name,max_steps,observation_mode): return build_combined(config,max_steps,observation_mode)
            for greedy in (False,True):
                for v in ('E5','E6','E7','E8'):
                    row=run_episode(actor,'navigation',26000,1,12,True,greedy,variant=v,env_factory=factory)
                    self.assertEqual(row['unsafe_attempt_events'],0)
if __name__=='__main__': unittest.main(verbosity=2)
