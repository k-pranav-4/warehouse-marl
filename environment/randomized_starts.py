"""Stage A: reproducible starting positions, unchanged tasks and racks."""
import random
from environment.scenarios import build_scenario
from environment.robot import Robot
from environment.navigation import shortest_path_distance


def generate_starts(layout_seed, count):
    env = build_scenario('original').env
    ids = list(env.robots)
    rng = random.Random(layout_seed)
    # Allow starts on delivery goals, as in the original; exclude packages and racks.
    cells = [(x,y) for x in range(env.width) for y in range(env.height)
             if (x,y) not in env.walls and (x,y) not in env.pickup_positions.values()]
    seen = {tuple(env.start_positions[r] for r in ids), ((2,6),(5,10),(9,5),(6,1)), ((5,2),(4,3),(6,3),(5,4))}
    configs = []
    attempts = 0
    while len(configs) < count:
        attempts += 1
        if attempts > max(1000, count*100):
            raise RuntimeError('Could not generate enough distinct layouts')
        positions = tuple(rng.sample(cells, len(ids)))
        if positions in seen:
            continue
        if any(shortest_path_distance(p, env.pickup_positions[r], env.width, env.height,
               set(env.walls) | {v for k,v in env.pickup_positions.items() if k != r}) >= env.width*env.height
               for r,p in zip(ids,positions)):
            continue
        seen.add(positions)
        configs.append(dict(zip(ids,positions)))
    return configs


def build_random_starts(starts, max_steps=200, observation_mode='navigation'):
    rl = build_scenario('original', max_steps, observation_mode)
    env = rl.env
    ids = list(env.robots)
    if set(starts) != set(ids) or len(set(starts.values())) != len(ids):
        raise ValueError('Missing or duplicate starts')
    for r,(x,y) in starts.items():
        if not (0 <= x < env.width and 0 <= y < env.height) or (x,y) in env.walls or (x,y) in env.pickup_positions.values():
            raise ValueError('Invalid start')
        obstacles = set(env.walls) | {v for k,v in env.pickup_positions.items() if k != r}
        if shortest_path_distance((x,y),env.pickup_positions[r],env.width,env.height,obstacles) >= env.width*env.height:
            raise ValueError('Unreachable pickup')
    env.start_positions = dict(starts)
    env.robots = {r: Robot(r, starts[r], env.goals[r], env.pickup_positions[r]) for r in ids}
    return rl
