import unittest
import torch
from algorithms.actor import Actor
from environment.dynamic_obstacles import DynamicWarehouse, Pedestrian, PedestrianShield, separation
from environment.safety_shield import violations
from experiments.evaluate_dynamic_obstacles import run_episode

class DynamicTests(unittest.TestCase):
    def test_patrol_and_observations(self):
        rl=DynamicWarehouse(4); obs,_=rl.reset()
        self.assertTrue(all(x.shape==(68,) for x in obs.values()))
        self.assertEqual(rl.global_state_size,196)
        self.assertEqual(rl.pedestrian.position(0),(5,4))
        self.assertTrue(all(separation(Pedestrian().position(t),Pedestrian().position(t),Pedestrian().position(t+1),Pedestrian().position(t+1))==1 for t in range(44)))
        rl.env.robots['robot_0'].position=(5,3)
        x=rl.env.get_observations()['robot_0']
        self.assertEqual(x[38+3*5+2],1.)
        rl.reset(); self.assertEqual(rl.pedestrian.position(rl.env.step_count),(5,4))
    def test_crossing_geometry(self):
        self.assertEqual(separation((0,0),(1,0),(1,0),(0,0)),0.)
        self.assertEqual(separation((0,0),(0,0),(1,0),(0,0)),0.)
        self.assertAlmostEqual(separation((0,0),(1,0),(1,0),(2,0)),1.)
    def test_contact_termination(self):
        rl=DynamicWarehouse(4); rl.reset(); env=rl.env
        env.robots['robot_0'].position=(5,5)
        _,_,terminated,truncated,info=rl.step(dict.fromkeys(env.robots,0))
        self.assertFalse(terminated or truncated); self.assertTrue(rl.is_done()); self.assertTrue(rl.contact)
        self.assertEqual(info['status'],'CONTACT'); self.assertEqual(rl.last_dynamic['contacts'],['robot_0'])
        with self.assertRaises(RuntimeError): rl.step(dict.fromkeys(env.robots,0))
    def test_shield_avoid_and_preserve(self):
        rl=DynamicWarehouse(4); rl.reset(); env=rl.env
        env.robots['robot_0'].position=(5,5)
        raw=dict.fromkeys(env.robots,0); probs={r:[.2]*5 for r in raw}
        a,m=PedestrianShield().apply(env,raw,probs,(5,4),(5,5))
        self.assertNotEqual(a['robot_0'],0); self.assertEqual(m['pedestrian_infeasible'],0)
        self.assertEqual(m['pedestrian_interventions'],1); self.assertFalse(any(violations(env,a)[0].values()))
        rl.step(a); self.assertFalse(rl.contact)
    def test_infeasible_is_reported(self):
        rl=DynamicWarehouse(4); rl.reset(); env=rl.env
        env.robots['robot_0'].position=(5,5); env.robots['robot_0'].delivered=True
        raw=dict.fromkeys(env.robots,0); probs={r:[.2]*5 for r in raw}
        a,m=PedestrianShield().apply(env,raw,probs,(5,4),(5,5))
        self.assertEqual(a['robot_0'],0); self.assertEqual(m['pedestrian_infeasible'],1)
    def test_reproducibility(self):
        torch.set_num_threads(1); torch.manual_seed(3); actor=Actor(68,5,128).eval()
        a=run_episode(actor,'navigation',27000,4,12,'E8-P',False)
        b=run_episode(actor,'navigation',27000,4,12,'E8-P',False)
        self.assertEqual(a,b); self.assertEqual(a['collision_attempts'],0)

if __name__=='__main__': unittest.main()
