"""Stage C: two vertical racks, fixed obstacle count, original tasks and starts."""
import random
from environment.scenarios import build_scenario
from environment.navigation import shortest_path_distance


def validate_racks(env, walls):
    if len(walls) != 16:
        raise ValueError('Expected 16 rack cells')
    if any(not (0 <= x < env.width and 0 <= y < env.height) for x,y in walls):
        raise ValueError('Rack outside warehouse')
    if walls & (set(env.start_positions.values()) | set(env.pickup_positions.values()) | set(env.goals.values())):
        raise ValueError('Rack overlaps task or start')
    for r in env.robots:
        obstacles = walls | {p for k,p in env.pickup_positions.items() if k != r}
        for a,b in ((env.start_positions[r],env.pickup_positions[r]),(env.pickup_positions[r],env.goals[r])):
            if shortest_path_distance(a,b,env.width,env.height,obstacles) >= env.width*env.height:
                raise ValueError('Unreachable task')


def generate_racks(layout_seed, count):
    if count < 1 or layout_seed < 0:
        raise ValueError('Invalid count or seed')
    env = build_scenario('original').env
    rng = random.Random(layout_seed)
    seen = {frozenset(build_scenario(n).env.walls) for n in ('original','racks','bottleneck')}
    configs = []
    pairs = [(x,y) for x in range(2,10) for y in range(x+2,10)]
    for _ in range(max(1000,count*1000)):
        columns = rng.choice(pairs)
        # Independently choose two openings per column; keep outer perimeter free.
        openings = {x:set(rng.sample(range(1,11),2)) for x in columns}
        walls = frozenset((x,y) for x in columns for y in range(1,11) if y not in openings[x])
        if walls in seen:
            continue
        try:
            validate_racks(env,walls)
        except ValueError:
            continue
        seen.add(walls); configs.append(walls)
        if len(configs) == count:
            return configs
    raise RuntimeError('Could not generate enough distinct rack layouts')


def build_random_racks(walls, max_steps=200, observation_mode='navigation'):
    rl = build_scenario('original',max_steps,observation_mode)
    validate_racks(rl.env,set(walls))
    rl.env.walls = set(walls)
    return rl
