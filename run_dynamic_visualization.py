"""Replay the exact dynamic evaluator, with optional recorded JSONL input."""
import argparse, io, json, random
from pathlib import Path

VARIANTS=('E4','E8','E8-P')
NAMES=('Stay','Up','Right','Down','Left')

def replay(args):
    if args.trace:
        frames=[json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
        frames=[f for f in frames if f['seed']==args.seed and f['policy']==args.variant+('-greedy' if args.greedy else '-sampled')]
        if not frames: raise ValueError('No matching episode in trace')
        return frames,None
    import torch
    from experiments.evaluate_mappo import load_model
    from experiments.evaluate_dynamic_obstacles import run_episode
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    actor,mode,_=load_model(args.checkpoint,args.max_steps)
    if mode!='navigation': raise ValueError('Expected navigation checkpoint')
    buf=io.StringIO()
    result=run_episode(actor,mode,args.seed,args.phase,args.max_steps,args.variant,args.greedy,buf)
    return [json.loads(line) for line in buf.getvalue().splitlines()],result

def validate(frames):
    for i,f in enumerate(frames):
        if f['step']!=i+1: raise ValueError('Nonconsecutive trace')
        if i and (f['old']!=frames[i-1]['actual_next'] or f['pedestrian_old']!=frames[i-1]['pedestrian_next']): raise ValueError('Discontinuous trace')

def view(args):
    import pygame as pg
    from environment.dynamic_obstacles import DynamicWarehouse
    env=DynamicWarehouse().env
    pg.init(); screen=pg.display.set_mode((1070,735)); pg.display.set_caption('Warehouse MARL | Dynamic pedestrian replay')
    font=pg.font.SysFont('sans',20); small=pg.font.SysFont('sans',16); big=pg.font.SysFont('sans',28,bold=True)
    clock=pg.time.Clock(); speed=args.speed; paused=args.paused; index=0; elapsed=0
    frames,result=replay(args); validate(frames)
    colors=[(65,139,245),(37,195,167),(174,120,247),(245,145,65)]
    def text(s,x,y,c=(225,232,245),f=font): screen.blit(f.render(str(s),True,c),(x,y))
    def center(p): return (42+48*p[0]+24,84+48*p[1]+24)
    def arrow(a,b,c):
        import math
        if a==b: return
        pg.draw.line(screen,c,a,b,3); ang=math.atan2(b[1]-a[1],b[0]-a[0]); pg.draw.polygon(screen,c,[b,(b[0]-10*math.cos(ang-.5),b[1]-10*math.sin(ang-.5)),(b[0]-10*math.cos(ang+.5),b[1]-10*math.sin(ang+.5))])
    def reload():
        nonlocal frames,result,index,elapsed
        frames,result=replay(args); validate(frames); index=0; elapsed=0
    running=True
    while running:
        dt=clock.tick(60)
        for e in pg.event.get():
            if e.type==pg.QUIT: running=False
            elif e.type==pg.KEYDOWN:
                if e.key==pg.K_ESCAPE: running=False
                elif e.key==pg.K_SPACE: paused=not paused
                elif e.key==pg.K_n: index=min(len(frames),index+1); paused=True
                elif e.key==pg.K_b: index=max(0,index-1); paused=True
                elif e.key==pg.K_r: index=0; elapsed=0
                elif e.key==pg.K_UP: speed=min(20,speed+1)
                elif e.key==pg.K_DOWN: speed=max(1,speed-1)
                elif not args.trace and e.key in (pg.K_4,pg.K_8,pg.K_p,pg.K_m,pg.K_LEFT,pg.K_RIGHT):
                    if e.key==pg.K_4: args.variant='E4'
                    elif e.key==pg.K_8: args.variant='E8'
                    elif e.key==pg.K_p: args.variant='E8-P'
                    elif e.key==pg.K_m: args.greedy=not args.greedy
                    else: args.phase=(args.phase+(1 if e.key==pg.K_RIGHT else -1))%22
                    reload()
        if not paused and index<len(frames):
            elapsed+=dt
            if elapsed>=1000/speed: index+=1; elapsed=0
        f=frames[index-1] if index else frames[0]; pos=f['actual_next'] if index else f['old']; human=f['pedestrian_next'] if index else f['pedestrian_old']
        picked=set(); delivered=set()
        for r,b in env.robots.items():
            for a in frames[:index]:
                p=tuple(a['actual_next'][r]);
                if p==b.pickup_position: picked.add(r)
                if r in picked and p==b.goal: delivered.add(r)
        screen.fill((18,25,39)); text('Dynamic warehouse | '+args.variant,42,16,f=big); text(f"Seed {args.seed}  Phase {f['phase']}  {'greedy' if args.greedy else 'sampled'}  Step {index}/{len(frames)}",42,49)
        for y in range(12):
            for x in range(12):
                rect=pg.Rect(42+48*x,84+48*y,48,48); pg.draw.rect(screen,(35,47,66) if x==5 else (25,35,50),rect); pg.draw.rect(screen,(58,68,85),rect,1)
                if (x,y) in env.walls: pg.draw.rect(screen,(102,116,139),rect.inflate(-6,-6),border_radius=4)
        for i,(r,b) in enumerate(env.robots.items()):
            c=colors[i]; x,y=center(b.goal); pg.draw.rect(screen,c,(x-19,y-19,38,38),2,border_radius=5); text('G'+str(i),x-11,y-10,c,small)
            if r not in picked:
                x,y=center(b.pickup_position); pg.draw.rect(screen,(190,140,30),(x-14,y-14,28,28),border_radius=4); text('P'+str(i),x-10,y-10,f=small)
            x,y=center(pos[r]); pg.draw.rect(screen,c if r not in delivered else (85,100,120),(x-16,y-16,32,32),border_radius=6); text('R'+str(i),x-11,y-10,f=small)
            if index and f['static'][r]!=f['submitted'][r]: pg.draw.rect(screen,(255,210,70),(x-22,y-22,44,44),3,border_radius=5)
        hx,hy=center(human); pg.draw.circle(screen,(236,70,145),(hx,hy),15); text('H',hx-6,hy-11)
        if index: arrow(center(f['pedestrian_old']),center(human),(236,70,145))
        if index and f['contacts']: pg.draw.circle(screen,(255,70,70),(hx,hy),24,3)
        x=644; text('Transition diagnostics',x,85,f=big); text('Actor > E8/static > submitted',x,125,f=small)
        for i,r in enumerate(pos):
            text(f'R{i}: '+(' > '.join(NAMES[f[k][r]] for k in ('actor','static','submitted')) if index else 'ready'),x,160+i*35,colors[i],small)
        contacts=sum(len(a['contacts']) for a in frames[:index]); changes=sum(sum(a['static'][r]!=a['submitted'][r] for r in a['static']) for a in frames[:index]); near=sum(a['near_miss_pairs'] for a in frames[:index]); minimum=min((a['minimum_separation'] for a in frames[:index]),default=None)
        status='CONTACT' if contacts else ('SUCCESS' if len(delivered)==4 else ('ENDED' if index==len(frames) else 'RUNNING'))
        for j,s in enumerate([f'Status: {status}',f'Deliveries: {len(delivered)}/4',f'Human contacts: {contacts}',f'Pedestrian action changes: {changes}',f'Near-miss pair-steps: {near}',f'Minimum separation: {minimum:.3f} cells' if minimum is not None else 'Minimum separation: —',f'Playback: {speed} steps/s'+(' (paused)' if paused else '')]): text(s,x,320+j*32)
        text('Space pause | N next | B back | R reset',42,680,f=small); text('4 E4 | 8 E8 | P E8-P | M mode | Left/Right phase | Up/Down speed',42,705,f=small)
        pg.display.flip()
    pg.quit()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/mappo_500_navigation_seed42/final.pt')); p.add_argument('--trace',type=Path); p.add_argument('--variant',choices=VARIANTS,default='E8-P'); p.add_argument('--seed',type=int,default=27002); p.add_argument('--phase',type=int,default=18); p.add_argument('--max-steps',type=int,default=200); p.add_argument('--greedy',action='store_true'); p.add_argument('--paused',action='store_true'); p.add_argument('--speed',type=int,default=3); p.add_argument('--headless',action='store_true'); args=p.parse_args()
    if not 0<=args.phase<22 or not 0<=args.seed<2**32 or not 1<=args.speed<=20 or args.max_steps<1: p.error('Invalid phase, seed, speed or max steps')
    if args.headless:
        frames,result=replay(args); validate(frames); print(json.dumps(result or {'steps':len(frames),'contacts':sum(len(f['contacts']) for f in frames)},indent=2)); return
    view(args)
if __name__=='__main__': main()
