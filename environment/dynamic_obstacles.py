"""Phase 14A: independent unit-speed patrol and one-step pedestrian shield.
Only the dynamic evaluator uses this extension; static modules are untouched.
"""
from dataclasses import dataclass
from itertools import product
import math
from environment.rl_env import WarehouseRLEnv
from environment.observations import ObservationBuilder
from environment.safety_shield import predict, violations


@dataclass(frozen=True)
class Pedestrian:
    phase: int = 0
    # Bounce along the unobstructed middle aisle, never through task cells.
    route = tuple((5,y) for y in range(12)) + tuple((5,y) for y in range(10,0,-1))

    def position(self, step):
        return self.route[(self.phase + step) % len(self.route)]


def separation(a, b, h, k):
    """Minimum Euclidean separation of two synchronous linear unit moves."""
    r = (a[0]-h[0], a[1]-h[1])
    v = (b[0]-a[0]-k[0]+h[0], b[1]-a[1]-k[1]+h[1])
    vv = sum(x*x for x in v)
    t = max(0., min(1., -sum(x*y for x,y in zip(r,v))/vv)) if vv else 0.
    return math.hypot(*(x+t*y for x,y in zip(r,v)))


class PedestrianObservation(ObservationBuilder):
    def __init__(self, pedestrian, mode):
        super().__init__(radius=2, observation_mode=mode)
        self.pedestrian = pedestrian

    def get_local_maps(self, env, robot_id):
        obstacles, occupied = super().get_local_maps(env, robot_id)
        x,y = env.robots[robot_id].position
        hx,hy = self.pedestrian.position(env.step_count)
        if abs(hx-x)<=self.radius and abs(hy-y)<=self.radius:
            occupied[hy-y+self.radius,hx-x+self.radius] = 1.
        return obstacles, occupied


class DynamicWarehouse(WarehouseRLEnv):
    def __init__(self, phase=0, max_steps=200, observation_mode='navigation'):
        super().__init__(max_steps, observation_mode)
        self.pedestrian = Pedestrian(phase)
        self.env.observation_builder = PedestrianObservation(self.pedestrian, observation_mode)
        self.contact = False
        self.last_dynamic = None
        assert not set(self.pedestrian.route) & (self.env.walls | set(self.env.start_positions.values()) | set(self.env.pickup_positions.values()) | set(self.env.goals.values()))

    def reset(self):
        self.contact = False
        self.last_dynamic = None
        return super().reset()

    def is_done(self):
        return self.contact or super().is_done()

    def step(self, actions):
        if self.contact:
            raise RuntimeError('Contact ended episode')
        old = self.env.positions
        h = self.pedestrian.position(self.env.step_count)
        k = self.pedestrian.position(self.env.step_count+1)
        proposed = predict(self.env, actions)
        obs, rewards, terminated, truncated, info = super().step(actions)
        nxt = self.env.positions
        distances = {r:separation(old[r],nxt[r],h,k) for r in old}
        contacts = [r for r,d in distances.items() if d < 1e-9]
        self.contact = bool(contacts)
        self.last_dynamic = dict(pedestrian_old=h,pedestrian_next=k, contacts=contacts,
            minimum_separation=min(distances.values()), near_miss_pairs=sum(1e-9<=d<=1. for d in distances.values()),
            robot_entry_attempts=sum(proposed[r]==h and proposed[r]!=old[r] for r in old),
            submitted_contact_predictions=sum(separation(old[r],proposed[r],h,k)<1e-9 for r in old))
        if self.contact:
            self.terminated = False
            self.truncated = False
            info.update(success=False,status='CONTACT')
        return obs,rewards,self.terminated,self.truncated,info


class PedestrianShield:
    """Final joint filter after E8. Exact next patrol cell from known deterministic model.
    On infeasibility execute least-risk robot-safe action and record failure, not a safety guarantee.
    """
    def apply(self, env, proposals, probabilities, human_old, human_next):
        old = env.positions
        ids = list(old)
        def safe_distance(r,a):
            dx,dy = env.actions[a]
            p = old[r]
            return separation(p,(p[0]+dx,p[1]+dy),human_old,human_next)
        def risks(r,a):
            dx,dy=env.actions[a]; p=old[r]; nxt=(p[0]+dx,p[1]+dy)
            return safe_distance(r,a)<1e-9 or (nxt==human_old and nxt!=p)
        threatened = [r for r in ids if risks(r,proposals[r])]
        if not threatened:
            return proposals.copy(), dict(pedestrian_interventions=0,pedestrian_waits=0,pedestrian_infeasible=0,pedestrian_risky_proposals=0)
        options=[]
        for r in ids:
            if env.robots[r].delivered:
                options.append([0]); continue
            p=old[r]
            opts=[]
            for a,(dx,dy) in env.actions.items():
                n=(p[0]+dx,p[1]+dy)
                if 0<=n[0]<env.width and 0<=n[1]<env.height and not env.is_obstacle(n,r) and not any(n==q for s,q in old.items() if s!=r):
                    opts.append(a)
            options.append(opts)
        best=None
        for vals in product(*options):
            cand=dict(zip(ids,vals))
            if any(violations(env,cand)[0].values()): continue
            risk=sum(risks(r,cand[r]) for r in ids)
            contact=sum(safe_distance(r,cand[r])<1e-9 for r in ids)
            score=(-contact,-risk,sum(cand[r]==proposals[r] for r in ids),
                   sum(cand[r]!=0 for r in ids),sum(math.log(max(float(probabilities[r][cand[r]]),1e-30)) for r in ids if r in probabilities))
            if best is None or score>best[0]: best=(score,cand)
        if best is None: raise RuntimeError('No robot-safe joint action')
        chosen=best[1]
        return chosen,dict(pedestrian_interventions=sum(chosen[r]!=proposals[r] for r in ids),
                           pedestrian_waits=sum(chosen[r]!=proposals[r] and chosen[r]==0 for r in ids),
                           pedestrian_infeasible=int(best[0][1]<0),pedestrian_risky_proposals=len(threatened))
