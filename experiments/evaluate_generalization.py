"""Paired E4/E5 zero-shot evaluation on fixed unseen scenarios."""
import argparse
import json
import random
import statistics
from pathlib import Path
import numpy as np
import torch
from environment.scenarios import SCENARIOS, build_scenario
from environment.safety_shield import SafetyShield, actor_probabilities, METRICS
from experiments.evaluate_mappo import layout, load_model, policy_actions, SAFETY, aggregate, save_csv


def run_episode(actor, mode, seed, episode, max_steps, enabled, greedy, trace=None, scenario="original"):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rl = build_scenario(scenario, max_steps=max_steps, observation_mode=mode)
    env = rl.env
    env.navigation_reward_mode = 'manhattan'
    obs, info = rl.reset()
    shield = SafetyShield()
    policy = ('E5' if enabled else 'E4') + ('-greedy' if greedy else '-sampled')
    while not rl.is_done():
        raw = policy_actions(actor, obs, rl.agent_ids, info['agent_delivered'], greedy)
        probs = actor_probabilities(actor, obs, rl.agent_ids, info['agent_delivered']) if enabled else {}
        actions = shield.apply(env, raw, probs, enabled=enabled)
        obs, _, _, _, info = rl.step(actions)
        if trace is not None:
            trace.write(json.dumps({'scenario':scenario,'policy':policy,'seed':seed,**shield.last,
                                    'actual_next':env.positions,'safety':info['safety_metrics']})+'\n')
    s,t = info['safety_metrics'],info['task_metrics']
    unsafe = sum(s[k] for k in ('collision_attempts','obstacle_violations','boundary_violations'))
    m = shield.metrics()
    if enabled and unsafe:
        raise RuntimeError(f'Shield safety regression at seed {seed}: {s}')
    n = max(1,m['active_decisions'])
    return dict(scenario=scenario,policy=policy,episode=episode,seed=seed,observation_mode=mode,
                steps=info['step'],success=int(rl.terminated),timeout=int(rl.truncated),
                pickups=t['total_pickups'],deliveries=t['total_deliveries'],completion_rate=t['completion_rate'],
                total_reward=env.episode_reward,**{k:s[k] for k in SAFETY},distance_travelled=s['distance_travelled'],
                active_agent_decisions=m['active_decisions'],unsafe_attempt_events=unsafe,
                unsafe_events_per_100_decisions=100*unsafe/n,violation_free=int(unsafe==0),
                safe_success=int(rl.terminated and unsafe==0),**m,
                intervention_rate=100*m['interventions']/n,raw_unsafe_rate=100*m['raw_unsafe_proposals']/n)


def main():
    from contextlib import nullcontext
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('checkpoints/mappo_500_navigation_seed42/final.pt'))
    p.add_argument('--episodes', type=int, default=100, help='Sampled episodes per policy and scenario')
    p.add_argument('--seed', type=int, default=4000)
    p.add_argument('--max-steps', type=int, default=200)
    p.add_argument('--run-name', required=True)
    p.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument('--trace', action='store_true')
    p.add_argument('--greedy', action='store_true', help='Also run one deterministic episode per policy and scenario')
    args = p.parse_args()
    if args.episodes < 1 or args.max_steps < 1 or not 0 <= args.seed <= 2**32-args.episodes:
        p.error('Invalid episode count, horizon or seed')
    if Path(args.run_name).name != args.run_name or args.run_name in ('', '.', '..'):
        p.error('Invalid run name')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    actor, mode, meta = load_model(args.checkpoint, args.max_steps)
    if mode != 'navigation':
        p.error('Expected navigation-aware checkpoint')
    names = list(dict.fromkeys(args.scenarios))
    layouts = {name: layout(build_scenario(name, args.max_steps, mode).env) for name in names}
    seeds = list(range(args.seed, args.seed+args.episodes))
    out = Path('results/generalization') / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    (out/'config.json').write_text(json.dumps(dict(layouts=layouts, seeds=seeds, max_steps=args.max_steps,
        checkpoint=meta, reward_mode='manhattan', greedy=args.greedy, greedy_seeds=[args.seed] if args.greedy else [],
        recovery=False, communication=False, torch_version=str(torch.__version__), numpy_version=np.__version__, threads=1), indent=2))
    rows, summary = [], []
    with ((out/'trajectory.jsonl').open('w') if args.trace else nullcontext(None)) as trace:
        for name in names:
            group = []
            for greedy in ([False, True] if args.greedy else [False]):
                for enabled in (False, True):
                    for i,seed in enumerate([args.seed] if greedy else seeds,1):
                        row = run_episode(actor,mode,seed,i,args.max_steps,enabled,greedy,trace,scenario=name)
                        group.append(row)
            rows.extend(group)
            for result in aggregate(group):
                selected = [r for r in group if r['policy']==result['policy']]
                result = dict(scenario=name, **result)
                for k in (*METRICS,'intervention_rate','raw_unsafe_rate'):
                    result[k+'_mean'] = statistics.mean(r[k] for r in selected)
                summary.append(result)
                print(f"{name} {result['policy']}: success={result['success_mean']:.1%} safe_success={result['safe_success_mean']:.1%} steps={result['steps_mean']:.2f} collisions={result['collision_attempts_mean']:.2f} interventions={result['interventions_mean']:.2f}",flush=True)
            save_csv(out/'episode_summary.csv',rows)
            save_csv(out/'policy_summary.csv',summary)
    (out/'COMPLETE').write_text(f'{len(rows)} episodes\n')
    print('Results:',out)

if __name__ == '__main__':
    main()
