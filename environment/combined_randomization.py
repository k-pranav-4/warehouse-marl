"""Stage D: jointly randomize rack geometry and all robot task cells."""
import random
from environment.scenarios import build_scenario
from environment.robot import Robot
from environment.randomized_tasks import validate_tasks


def validate_combined(env, config):
    walls, starts, pickups, goals = config
    ids = set(env.robots)
    if len(walls) != 16 or any(not (0 <= x < env.width and 0 <= y < env.height) for x,y in walls):
        raise ValueError('Invalid rack cells')
    columns = sorted({x for x,y in walls})
    if len(columns) != 2 or columns[0] < 2 or columns[1] > 9 or columns[1]-columns[0] < 2:
        raise ValueError('Invalid rack columns')
    if any(sum(x == c for x,y in walls) != 8 for c in columns) or any(not 1 <= y <= 10 for x,y in walls):
        raise ValueError('Invalid rack openings')
    if any(set(d) != ids for d in (starts,pickups,goals)):
        raise ValueError('Missing or extra robot IDs')
    cells = [p for d in (starts,pickups,goals) for p in d.values()]
    if any(not isinstance(p,tuple) or len(p)!=2 or any(type(v) is not int for v in p) for p in cells):
        raise ValueError('Invalid coordinate type')
    if len(set(cells)) != len(cells) or any(p in walls or not (0<=p[0]<env.width and 0<=p[1]<env.height) for p in cells):
        raise ValueError('Overlapping or invalid task/start cells')
    # Use a fresh environment owned by the caller, never the training environment.
    env.walls = set(walls)
    env.start_positions = dict(starts)
    validate_tasks(env,pickups,goals)


def generate_combined(layout_seed, count, *, stats=None):
    if count < 1 or layout_seed < 0:
        raise ValueError('Invalid count or seed')
    env = build_scenario('original').env
    ids = list(env.robots)
    rng = random.Random(layout_seed)
    pairs = [(x,y) for x in range(2,10) for y in range(x+2,10)]
    seen = set()
    configs = []
    rejected = dict(duplicate=0,invalid=0)
    attempts = 0
    while len(configs) < count:
        attempts += 1
        if attempts > max(1000,count*1000):
            raise RuntimeError('Could not generate enough distinct configurations')
        cols = rng.choice(pairs)
        gaps = {x:set(rng.sample(range(1,11),2)) for x in cols}
        walls = frozenset((x,y) for x in cols for y in range(1,11) if y not in gaps[x])
        cells = [(x,y) for x in range(env.width) for y in range(env.height) if (x,y) not in walls]
        pos = tuple(rng.sample(cells,3*len(ids)))
        key = (walls,pos)
        if key in seen:
            rejected['duplicate'] += 1
            continue
        n=len(ids)
        config=(walls,dict(zip(ids,pos[:n])),dict(zip(ids,pos[n:2*n])),dict(zip(ids,pos[2*n:])))
        try:
            validate_combined(env,config)
        except ValueError:
            rejected['invalid'] += 1
            continue
        seen.add(key)
        configs.append(config)
    if stats is not None:
        stats.update(attempts=attempts,accepted=count,rejected=rejected)
    return configs


def build_combined(config,max_steps=200,observation_mode='navigation'):
    rl=build_scenario('original',max_steps,observation_mode)
    env=rl.env
    validate_combined(env,config)
    walls,starts,pickups,goals=config
    env.pickup_positions=dict(pickups)
    env.goals=dict(goals)
    env.robots={r:Robot(r,starts[r],goals[r],pickups[r]) for r in env.robots}
    return rl
