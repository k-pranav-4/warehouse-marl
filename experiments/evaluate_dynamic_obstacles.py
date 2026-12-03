"""Phase 14A: paired fixed-warehouse deterministic pedestrian patrol evaluation."""
import argparse, json, random, statistics
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from environment.dynamic_obstacles import DynamicWarehouse, PedestrianShield, Pedestrian
from environment.safety_shield import SafetyShield, actor_probabilities
from environment.occupancy_recovery import OccupancyCoordinator
from experiments.evaluate_mappo import load_model, policy_actions, layout, SAFETY, aggregate, save_csv, wilson

EXTRA=('pedestrian_contacts','near_miss_pairs','robot_entry_attempts','submitted_contact_predictions','pedestrian_interventions','pedestrian_waits','pedestrian_infeasible','pedestrian_risky_proposals')

def run_episode(actor,mode,seed,phase,max_steps,variant,greedy,trace=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rl=DynamicWarehouse(phase,max_steps,mode); env=rl.env
    obs,info=rl.reset(); shield=SafetyShield(); human_shield=PedestrianShield()
    coord=OccupancyCoordinator() if variant!='E4' else None
    metrics=dict.fromkeys(EXTRA,0); minimum=float('inf'); decisions=0; changes=0
    policy=variant+('-greedy' if greedy else '-sampled')
    while not rl.is_done():
        raw=policy_actions(actor,obs,rl.agent_ids,info['agent_delivered'],greedy)
        decisions+=sum(not v for v in info['agent_delivered'].values())
        probs=actor_probabilities(actor,obs,rl.agent_ids,info['agent_delivered'])
        negotiated=coord.apply(env,raw,probs) if coord else raw
        static=shield.apply(env,negotiated,probs,enabled=coord is not None)
        h,k=rl.pedestrian.position(env.step_count),rl.pedestrian.position(env.step_count+1)
        actions=static
        if variant=='E8-P':
            actions,delta=human_shield.apply(env,static,probs,h,k)
            for key,v in delta.items(): metrics[key]+=v
        changes+=sum(raw[r]!=actions[r] for r in raw)
        obs,_,_,_,info=rl.step(actions)
        d=rl.last_dynamic
        metrics['pedestrian_contacts']+=len(d['contacts'])
        for key in ('near_miss_pairs','robot_entry_attempts','submitted_contact_predictions'): metrics[key]+=d[key]
        minimum=min(minimum,d['minimum_separation'])
        if trace is not None:
            trace.write(json.dumps(dict(policy=policy,seed=seed,phase=phase,step=env.step_count,old=shield.last['positions'],actor=raw,static=static,submitted=actions,actual_next=env.positions,**d))+'\n')
    s,t=info['safety_metrics'],info['task_metrics']; unsafe=sum(s[k] for k in ('collision_attempts','obstacle_violations','boundary_violations'))
    if coord and unsafe: raise RuntimeError(f'Static shield regression: {s}')
    clean=unsafe==0 and metrics['pedestrian_contacts']==0 and metrics['robot_entry_attempts']==0 and metrics['submitted_contact_predictions']==0
    return dict(policy=policy,seed=seed,phase=phase,steps=env.step_count,success=int(rl.terminated),timeout=int(rl.truncated),contact_terminated=int(rl.contact),completion_rate=t['completion_rate'],pickups=t['total_pickups'],deliveries=t['total_deliveries'],total_reward=env.episode_reward,**{k:s[k] for k in SAFETY},distance_travelled=s['distance_travelled'],active_agent_decisions=decisions,unsafe_events_per_100_decisions=100*(unsafe+metrics['submitted_contact_predictions'])/max(1,decisions),violation_free=int(clean),safe_success=int(rl.terminated and clean),minimum_separation=minimum,total_action_changes=changes,**metrics)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/mappo_500_navigation_seed42/final.pt'))
    p.add_argument('--episodes',type=int,default=100); p.add_argument('--seed',type=int,default=27000)
    p.add_argument('--pedestrian-seed',type=int,default=17000); p.add_argument('--max-steps',type=int,default=200)
    p.add_argument('--variants',nargs='+',choices=['E4','E8','E8-P'],default=['E4','E8','E8-P'])
    p.add_argument('--greedy',action='store_true'); p.add_argument('--trace',action='store_true'); p.add_argument('--run-name',required=True)
    args=p.parse_args()
    if args.episodes<1 or args.max_steps<1 or not 0<=args.seed<=2**32-args.episodes or Path(args.run_name).name!=args.run_name or args.run_name in ('','.','..'): p.error('Invalid arguments')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    actor,mode,meta=load_model(args.checkpoint,args.max_steps)
    if mode!='navigation': p.error('Expected navigation-aware checkpoint')
    rng=random.Random(args.pedestrian_seed); phases=[rng.randrange(len(Pedestrian.route)) for _ in range(args.episodes)]
    out=Path('results/dynamic_obstacles')/args.run_name; out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(dict(checkpoint=meta,layout=layout(DynamicWarehouse().env),pedestrian_route=Pedestrian.route,phases=phases,action_seed=args.seed,pedestrian_seed=args.pedestrian_seed,max_steps=args.max_steps,variants=args.variants,greedy=args.greedy,prediction='exact deterministic patrol next cell; global current state',contact_model='synchronous linear point agents; stop on first contact',near_miss_threshold_cells=1,torch_version=str(torch.__version__),numpy_version=np.__version__),indent=2))
    rows=[]
    with ((out/'trajectory.jsonl').open('w') if args.trace else nullcontext(None)) as trace:
        for i,phase in enumerate(phases):
            for greedy in ([False,True] if args.greedy else [False]):
                for variant in dict.fromkeys(args.variants):
                    rows.append(run_episode(actor,mode,args.seed+i,phase,args.max_steps,variant,greedy,trace))
            if (i+1)%10==0 or i+1==len(phases):
                save_csv(out/'episode_summary.csv',rows); print(f'Completed {i+1}/{len(phases)} trials',flush=True)
    summary=aggregate(rows)
    for r in summary:
        group=[x for x in rows if x['policy']==r['policy']]
        # Repeated phases: do not claim independent-layout confidence intervals.
        r['success_ci95_low']=r['success_ci95_high']=None
        for k in (*EXTRA,'minimum_separation','contact_terminated','total_action_changes'): r[k+'_mean']=statistics.mean(x[k] for x in group)
        print(f"{r['policy']}: success={r['success_mean']:.1%} safe={r['safe_success_mean']:.1%} contact episodes={sum(x['contact_terminated'] for x in group)} steps={r['steps_mean']:.2f}")
    save_csv(out/'policy_summary.csv',summary); (out/'COMPLETE').write_text(f'{len(rows)} episodes\n'); print('Results:',out)
if __name__=='__main__': main()
