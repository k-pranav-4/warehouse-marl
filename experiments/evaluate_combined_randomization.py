"""Paired E4–E8 evaluation on jointly randomized static warehouse configurations."""
import argparse
import json
from pathlib import Path
from contextlib import nullcontext
import statistics
import numpy as np
import torch
from environment.combined_randomization import generate_combined, build_combined
from experiments.evaluate_adaptive import run_episode, METRICS, COORD_METRICS, DETOUR_METRICS
from experiments.evaluate_mappo import layout, load_model, aggregate, save_csv, wilson


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path('checkpoints/mappo_500_navigation_seed42/final.pt'))
    p.add_argument('--layouts',type=int,default=100)
    p.add_argument('--layout-seed',type=int,default=16000)
    p.add_argument('--seed',type=int,default=26000,help='First action RNG seed')
    p.add_argument('--max-steps',type=int,default=200)
    p.add_argument('--variants',nargs='+',choices=['E4','E5','E6','E7','E8'],default=['E4','E5','E6','E7','E8'])
    p.add_argument('--greedy',action='store_true')
    p.add_argument('--trace',action='store_true')
    p.add_argument('--indices',nargs='+',type=int,help='Replay zero-based configuration indices from the generated batch')
    p.add_argument('--run-name',required=True)
    args=p.parse_args()
    if min(args.layouts,args.max_steps)<1 or not 0<=args.seed<=2**32-args.layouts or args.layout_seed<0:
        p.error('Invalid counts or seeds')
    if Path(args.run_name).name!=args.run_name or args.run_name in ('','.','..'):
        p.error('Invalid run name')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    actor,mode,meta=load_model(args.checkpoint,args.max_steps)
    if mode!='navigation': p.error('Expected navigation-aware checkpoint')
    generation_stats={}
    configs=generate_combined(args.layout_seed,args.layouts,stats=generation_stats)
    indices=list(dict.fromkeys(args.indices)) if args.indices is not None else list(range(len(configs)))
    if any(i<0 or i>=len(configs) for i in indices): p.error('Index outside generated batch')
    variants=list(dict.fromkeys(args.variants))
    out=Path('results/combined_randomization')/args.run_name
    out.mkdir(parents=True,exist_ok=False)
    manifest=[dict(layout_id=f'combined_{i:04d}',action_seed=args.seed+i,layout=layout(build_combined(s,args.max_steps,mode).env)) for i,s in enumerate(configs)]
    manifest=[manifest[i] for i in indices]
    (out/'config.json').write_text(json.dumps(dict(checkpoint=meta,layout_seed=args.layout_seed,action_seed=args.seed,layouts=manifest,generated_count=args.layouts,selected_indices=indices,generation_stats=generation_stats, sampling='two vertical columns 2..9 separated by at least two cells; two openings each; sample 12 distinct free cells for starts, pickups and goals; reject individually unreachable tasks; no filtering by policy outcomes',max_steps=args.max_steps,variants=variants,greedy=args.greedy,reward_mode='manhattan',e8_settings=dict(distance_obstacles="walls, pending other packages, completed robots", escalation_calls=4, detour_release="target change or completion", defer_active_radius=2), torch_version=str(torch.__version__),numpy_version=np.__version__,threads=1),indent=2))
    rows=[]
    with ((out/'trajectory.jsonl').open('w') if args.trace else nullcontext(None)) as trace:
        for j,i in enumerate(indices):
            config=configs[i]
            name=manifest[j]['layout_id']
            def factory(_name,max_steps,observation_mode):
                return build_combined(config,max_steps,observation_mode)
            for greedy in ([False,True] if args.greedy else [False]):
                for variant in variants:
                    row=run_episode(actor,mode,args.seed+i,i+1,args.max_steps,variant!='E4',greedy,trace,scenario=name,variant=variant,env_factory=factory)
                    rows.append(row)
            if (j+1)%10==0 or j+1==len(indices):
                save_csv(out/'episode_summary.csv',rows)
                print(f'Completed {j+1}/{len(indices)} layouts',flush=True)
    summary=aggregate(rows)
    for r in summary:
        group=[x for x in rows if x['policy']==r['policy']]
        # Greedy varies across layouts, not repeated deterministic trajectories.
        r['success_ci95_low'],r['success_ci95_high']=wilson(sum(x['success'] for x in group),len(group))
        for k in (*METRICS,*COORD_METRICS,*DETOUR_METRICS,'actor_unsafe_proposals','total_action_changes'):
            r[k+'_mean']=statistics.mean(x[k] for x in group)
        print(f"{r['policy']}: success={r['success_mean']:.1%} safe_success={r['safe_success_mean']:.1%} steps={r['steps_mean']:.2f}")
    save_csv(out/'policy_summary.csv',summary)
    (out/'COMPLETE').write_text(f'{len(rows)} episodes\n')
    print('Results:',out)

if __name__=='__main__': main()
