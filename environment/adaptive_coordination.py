"""Local intent negotiation (E6) and bounded progress recovery (E7).
Simulated synchronous messages; centralized arbitration and final shield.
"""
from collections import Counter, deque
from itertools import combinations, product
from environment.safety_shield import distance, predict, violations
from environment.navigation import shortest_path_distance

METRICS = ('messages', 'negotiation_steps', 'coordination_changes', 'recovery_steps',
           'recovery_events', 'stall_detections', 'oscillation_detections', 'recovery_changes')

class AdaptiveCoordinator:
    def __init__(self, recovery=False, radius=2, history=8, stall=6, horizon=4, beam=24):
        self.recovery = recovery
        self.radius, self.history, self.stall, self.horizon, self.beam = radius, history, stall, horizon, beam
        self.reset()

    def reset(self):
        self.totals = Counter(dict.fromkeys(METRICS, 0))
        self.records = {}
        self.leases = {}
        self.focus = None
        self.focus_task = None
        self.remaining = 0
        self.last = {}

    def _dist(self, env, r, p):
        return shortest_path_distance(p, env.robots[r].get_current_target(), env.width, env.height,
                                      env.walls | env.get_package_obstacles(r))

    def _observe(self, env, active):
        stalled, oscillating = [], []
        for r in active:
            bot = env.robots[r]; p = bot.position; d = self._dist(env,r,p)
            rec = self.records.get(r)
            if rec is None or rec['task'] != bot.task_state:
                rec = {'task':bot.task_state,'best':d,'age':0,'wait':0,'positions':deque(maxlen=self.history)}
                self.records[r] = rec
            elif d < rec['best']:
                rec['best'], rec['age'] = d, 0
            else:
                rec['age'] += 1
            rec['wait'] = rec['wait']+1 if rec['positions'] and rec['positions'][-1]==p else 0
            rec['positions'].append(p)
            h = list(rec['positions'])
            if rec['age'] >= self.stall or rec['wait'] >= 4: stalled.append(r)
            if len(h)>=6 and h[-6:-4]==h[-4:-2]==h[-2:] and h[-1]!=h[-2]: oscillating.append(r)
        return stalled, oscillating

    def _options(self, env, r, positions):
        if env.robots[r].delivered: return [0]
        p=positions[r]; occupied={v for k,v in positions.items() if k!=r}
        return [a for a,(dx,dy) in env.actions.items()
                if 0<=p[0]+dx<env.width and 0<=p[1]+dy<env.height
                and (p[0]+dx,p[1]+dy) not in occupied
                and not env.is_obstacle((p[0]+dx,p[1]+dy),r)]

    def _next(self, env, positions, actions):
        return {r:(p[0]+env.actions[actions[r]][0],p[1]+env.actions[actions[r]][1]) for r,p in positions.items()}

    def _priority(self, env, group):
        # Age first prevents permanent ID preference; restricted robots win ties.
        ids=list(env.robots); offset=env.step_count%len(ids)
        return max(group,key=lambda r:(self.records[r]['wait'],self.records[r]['age'],
                   -len(self._options(env,r,env.positions)), -((ids.index(r)-offset)%len(ids))))

    def _negotiate(self, env, raw, probs, group, leader):
        ids=list(env.robots); old=env.positions
        # Preserve nonparticipants' proposals, except if individually invalid: final shield handles those.
        best=None
        for choices in product(*(self._options(env,r,old) for r in group)):
            a=dict(zip(group,choices)); nxt={r:self._next(env,old,{k:a.get(k,0) for k in ids})[r] for r in group}
            if len(set(nxt.values()))!=len(group): continue
            # Protect the leader's next desired cell by moving a blocking neighbour aside.
            desired=predict(env,raw)[leader]
            leader_d=self._dist(env,leader,nxt[leader])
            clearance=int(all(nxt[r]!=desired for r in group if r!=leader))
            score=(-leader_d,clearance,sum(a[r]==raw[r] for r in group),
                   -sum(self._dist(env,r,nxt[r]) for r in group),
                   sum(float(probs[r][a[r]]) for r in group))
            if best is None or score>best[0]: best=(score,a)
        return best[1] if best else {}

    def _plan(self, env, raw, group, leader):
        # Bounded beam search; nonparticipants are stationary in the lookahead only.
        # Actual nonparticipant actions remain MAPPO proposals and are checked by the shield.
        ids=list(env.robots); start=env.positions; target=env.robots[leader].get_current_target()
        distances={}
        def dist(r,p):
            key=(r,p)
            if key not in distances: distances[key]=self._dist(env,r,p)
            return distances[key]
        initial=dist(leader,start[leader]); best=None
        frontier=[(start,None,0,0)]
        seen={tuple(start[r] for r in ids):0}
        for depth in range(1,self.horizon+1):
            layer=[]
            for pos,first,changes,moves in frontier:
                for values in product(*(self._options(env,r,pos) for r in group)):
                    a=dict(zip(group,values)); joint={r:a.get(r,0) for r in ids}; nxt=self._next(env,pos,joint)
                    if len(set(nxt.values()))!=len(ids): continue
                    key=tuple(nxt[r] for r in ids)
                    if seen.get(key,999)<depth: continue
                    c=changes+sum(a[r]!=raw[r] for r in group); m=moves+sum(a[r]!=0 for r in group)
                    d=dist(leader,nxt[leader]); total=sum(dist(r,nxt[r]) for r in group)
                    score=(d,total,depth,c,m,key)
                    entry=(score,nxt,first if first is not None else a,c,m)
                    layer.append(entry)
                    if d<initial and (best is None or score<best[0]): best=entry
            if not layer: break
            layer.sort(key=lambda v:v[0]); frontier=[]; used=set()
            for _,pos,first,c,m in layer:
                key=tuple(pos[r] for r in ids)
                if key in used: continue
                used.add(key); seen[key]=depth; frontier.append((pos,first,c,m))
                if len(frontier)>=self.beam: break
            if best is not None and best[0][0]==0: break
        return best[2] if best else self._negotiate(env,raw,{r:[.2]*5 for r in group},group,leader)

    def apply(self, env, raw, probs):
        active=[r for r,b in env.robots.items() if not b.delivered]
        raw={r:raw[r] if r in active else 0 for r in env.robots}
        stalled,oscillating=self._observe(env,active)
        bad,pairs=violations(env,raw)
        edges=[tuple(p['robots']) for p in pairs if p['distance']<=self.radius and all(r in active for r in p['robots'])]
        # Merge connected components of the local predicted-conflict graph.
        groups=[]
        for a,b in edges:
            g={a,b}
            for existing in groups[:]:
                if existing & g: g |= existing; groups.remove(existing)
            groups.append(g)
        chosen=raw.copy(); messages=[]; negotiations=[]
        self.leases={k:v for k,v in self.leases.items() if v[1]>env.step_count and all(r in active for r in k)}
        for g in groups:
            group=tuple(r for r in active if r in g)
            if group not in self.leases: self.leases[group]=(self._priority(env,group),env.step_count+4)
            leader=self.leases[group][0]
            for a,b in combinations(group,2):
                if distance(env.positions[a],env.positions[b])<=self.radius:
                    for sender,receiver in ((a,b),(b,a)):
                        messages.append(dict(sender=sender,receiver=receiver,position=env.positions[sender],
                                             intended=raw[sender],predicted=predict(env,raw)[sender],waiting=self.records[sender]['wait']))
            chosen.update(self._negotiate(env,raw,probs,group,leader)); negotiations.append(dict(group=group,leader=leader))
        before_recovery=chosen.copy(); recovery_group=[]
        if self.recovery:
            if self.focus not in active or self.remaining<=0 or (self.focus is not None and env.robots[self.focus].task_state!=self.focus_task):
                self.focus=None
                suspects=list(dict.fromkeys(stalled+oscillating))
                if suspects:
                    self.focus=self._priority(env,suspects); self.focus_task=env.robots[self.focus].task_state; self.remaining=4; self.totals['recovery_events']+=1
            if self.focus is not None:
                recovery_group=[r for r in active if r==self.focus or distance(env.positions[r],env.positions[self.focus])<=self.radius]
                for a,b in combinations(recovery_group,2):
                    if distance(env.positions[a],env.positions[b])<=self.radius:
                        for sender,receiver in ((a,b),(b,a)):
                            messages.append(dict(sender=sender,receiver=receiver,position=env.positions[sender],intended=chosen[sender],predicted=predict(env,chosen)[sender],waiting=self.records[sender]['wait'],phase='recovery'))
                chosen.update(self._plan(env,chosen,recovery_group,self.focus)); self.remaining-=1
                self.totals['recovery_steps']+=1
        delta=dict(messages=len(messages),negotiation_steps=int(bool(groups)),
                   coordination_changes=sum(chosen[r]!=raw[r] for r in active),
                   recovery_changes=sum(chosen[r]!=before_recovery[r] for r in active),
                   stall_detections=len(stalled),oscillation_detections=len(oscillating))
        self.totals.update(delta)
        self.last=dict(messages=messages,negotiations=negotiations,stalled=stalled,oscillating=oscillating,
                       recovery_group=recovery_group,focus=self.focus,coordinated=chosen.copy(),delta=delta)
        return chosen

    def metrics(self): return dict(self.totals)
