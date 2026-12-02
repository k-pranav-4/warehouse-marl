import unittest
import random
import torch
from algorithms.actor import Actor
from environment.adaptive_coordination import AdaptiveCoordinator
from environment.safety_shield import SafetyShield, violations
from environment.scenarios import build_scenario, SCENARIOS
from experiments.evaluate_adaptive import run_episode
from experiments.evaluate_generalization import run_episode as original

class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.rl=build_scenario('original'); self.rl.reset(); self.env=self.rl.env
        self.ids=list(self.env.robots); self.probs={r:[.2]*5 for r in self.ids}
    def step(self, c, raw):
        a=c.apply(self.env,raw,self.probs)
        a=SafetyShield().apply(self.env,a,self.probs)
        self.assertFalse(any(violations(self.env,a)[0].values()))
        _,_,_,_,info=self.rl.step(a)
        self.assertEqual(sum(info['safety_metrics'][k] for k in ('collision_attempts','obstacle_violations','boundary_violations')),0)
        return a
    def test_safe_passthrough(self):
        c=AdaptiveCoordinator(); raw=dict(zip(self.ids,[2,2,4,4]))
        self.assertEqual(c.apply(self.env,raw,self.probs),raw)
        self.assertEqual(c.metrics()['messages'],0)
    def test_local_conflict(self):
        c=AdaptiveCoordinator(); self.env.robots['robot_2'].position=(8,5); self.env.robots['robot_3'].position=(8,6)
        raw=dict(zip(self.ids,[2,0,3,1])); a=self.step(c,raw)
        self.assertEqual(a['robot_0'],2); self.assertEqual(c.metrics()['messages'],2)
        self.assertEqual(c.last['negotiations'][0]['group'],('robot_2','robot_3'))
    def test_priority_lease(self):
        c=AdaptiveCoordinator(); self.env.robots['robot_2'].position=(8,5); self.env.robots['robot_3'].position=(8,6)
        raw=dict(zip(self.ids,[0,0,3,1])); c.apply(self.env,raw,self.probs); leader=c.last['negotiations'][0]['leader']
        self.env.step_count=1; c.apply(self.env,raw,self.probs)
        self.assertEqual(c.last['negotiations'][0]['leader'],leader)
    def test_solo_stall(self):
        c=AdaptiveCoordinator(recovery=True); raw=dict.fromkeys(self.ids,0)
        for _ in range(5): self.step(c,raw)
        self.assertGreater(c.metrics()['recovery_events'],0)
        self.assertNotEqual(self.env.positions,self.env.start_positions)
        c.reset(); self.assertEqual(sum(c.metrics().values()),0)
    def test_intersection_starvation(self):
        self.rl=build_scenario('intersection'); self.rl.reset(); self.env=self.rl.env
        c=AdaptiveCoordinator(recovery=True)
        # Deliberately repeatedly ask R0 and R1 to enter the same cell / exchange positions.
        self.env.robots['robot_0'].position=(5,3); self.env.robots['robot_2'].position=(10,5); self.env.robots['robot_3'].position=(10,8)
        for r in ('robot_2','robot_3'):
            self.env.robots[r].delivered=True; self.env.robots[r].task_state='DELIVERED'
        for _ in range(12):
            raw=dict(zip(self.ids,[4,2,0,0])); self.step(c,raw)
        self.assertNotEqual(self.env.robots['robot_1'].position,(4,3))
    def test_random_safety(self):
        rng=random.Random(42)
        for name in SCENARIOS:
            self.rl=build_scenario(name,max_steps=15); self.rl.reset(); self.env=self.rl.env
            c=AdaptiveCoordinator(recovery=True,beam=8)
            while not self.rl.is_done(): self.step(c,{r:rng.randrange(5) for r in self.ids})
    def test_e5_parity_and_frozen(self):
        torch.set_num_threads(1); torch.manual_seed(9); actor=Actor(68,5,128).eval().requires_grad_(False)
        weights={k:v.clone() for k,v in actor.state_dict().items()}
        a=original(actor,'navigation',1019,1,12,True,False,scenario='original')
        b=run_episode(actor,'navigation',1019,1,12,True,False,scenario='original',variant='E5')
        self.assertEqual(a,{k:b[k] for k in a})
        for variant in ('E6','E7'):
            row=run_episode(actor,'navigation',1019,1,12,True,False,scenario='intersection',variant=variant)
            self.assertEqual(row['unsafe_attempt_events'],0)
        self.assertTrue(all(torch.equal(v,actor.state_dict()[k]) for k,v in weights.items()))

if __name__=='__main__': unittest.main(verbosity=2)
