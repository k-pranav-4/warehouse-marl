"""Evaluation-only fixed layouts; preserve the original environment and dimensions."""
from environment.rl_env import WarehouseRLEnv
from environment.robot import Robot
from environment.navigation import shortest_path_distance

SCENARIOS = ('original', 'starts', 'assignments', 'racks', 'bottleneck', 'intersection')


def build_scenario(name, max_steps=200, observation_mode='navigation'):
    if name not in SCENARIOS:
        raise ValueError(f'Unknown scenario: {name}')
    rl = WarehouseRLEnv(max_steps=max_steps, observation_mode=observation_mode)
    env = rl.env
    ids = list(env.robots)
    starts = dict(env.start_positions)
    pickups = dict(env.pickup_positions)
    goals = dict(env.goals)
    walls = set(env.walls)
    if name == 'starts':
        starts = dict(zip(ids, [(2, 6), (5, 10), (9, 5), (6, 1)]))
    elif name == 'assignments':
        pickups = dict(zip(ids, [(8, 8), (8, 3), (3, 8), (3, 3)]))
    elif name == 'racks':
        walls = {(x, y) for x in (4, 7) for y in range(1, 11) if y not in (2, 9)}
    elif name == 'bottleneck':
        walls = {(x, y) for x in (4, 7) for y in range(12) if y != 5}
    elif name == 'intersection':
        starts = dict(zip(ids, [(5, 2), (4, 3), (6, 3), (5, 4)]))
    # Validate before constructing any custom robot. Keep all task locations unique
    # within each category; original starts may coincide with other robots' goals.
    for label, cells in [('starts', starts), ('pickups', pickups), ('goals', goals)]:
        if set(cells) != set(ids) or len(set(cells.values())) != len(ids):
            raise ValueError(f'{name}: duplicate or missing {label}')
        if any(not (0 <= x < env.width and 0 <= y < env.height) or (x,y) in walls for x,y in cells.values()):
            raise ValueError(f'{name}: invalid {label}')
    if set(pickups.values()) & (set(starts.values()) | set(goals.values())):
        raise ValueError(f'{name}: pickup overlaps start or goal')
    if any(not (0 <= x < env.width and 0 <= y < env.height) for x,y in walls):
        raise ValueError(f'{name}: invalid wall')
    for r in ids:
        obstacles = walls | {p for other,p in pickups.items() if other != r}
        for a,b in [(starts[r], pickups[r]), (pickups[r], goals[r])]:
            if shortest_path_distance(a,b,env.width,env.height,obstacles) >= env.width*env.height:
                raise ValueError(f'{name}: unreachable task for {r}')
    env.start_positions, env.pickup_positions, env.goals, env.walls = starts, pickups, goals, walls
    env.robots = {r: Robot(r, starts[r], goals[r], pickups[r]) for r in ids}
    return rl
