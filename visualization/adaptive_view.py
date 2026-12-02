"""Pygame rendering only; no policy calls or environment mutations."""
import math
import pygame

BG=(15,23,42); FLOOR=(30,41,59); GRID=(51,65,85); WHITE=(241,245,249)
MUTED=(148,163,184); GOLD=(250,204,21); CYAN=(56,189,248); GREEN=(74,222,128)
RED=(248,113,113); COLORS=((59,130,246),(20,184,166),(168,85,247),(249,115,22))
NAMES=("Stay","Up","Right","Down","Left")

class AdaptiveView:
    def __init__(self):
        pygame.init()
        self.screen=pygame.display.set_mode((1080,690))
        pygame.display.set_caption("Warehouse MARL | E4–E7 live comparison")
        self.font=pygame.font.SysFont("DejaVu Sans",15)
        self.small=pygame.font.SysFont("DejaVu Sans",13)
        self.title=pygame.font.SysFont("DejaVu Sans",23,bold=True)
        self.links=self.arrows=True
        self.cell=43; self.x=36; self.y=100

    def text(self,text,x,y,color=WHITE,font=None):
        self.screen.blit((font or self.font).render(str(text),True,color),(x,y))

    def rect(self,p):
        return pygame.Rect(self.x+p[0]*self.cell,self.y+p[1]*self.cell,self.cell,self.cell)

    def arrow(self,a,b,color,offset=0):
        if a==b: return
        x,y=a; u,v=b
        dx,dy=u-x,v-y; length=math.hypot(dx,dy)
        nx,ny=dx/length,dy/length
        start=(x-ny*offset,y+nx*offset)
        end=(u-nx*12-ny*offset,v-ny*12+nx*offset)
        pygame.draw.line(self.screen,color,start,end,2)
        pygame.draw.polygon(self.screen,color,[end,(end[0]-nx*8-ny*5,end[1]-ny*8+nx*5),
                                                 (end[0]-nx*8+ny*5,end[1]-ny*8-nx*5)])

    def render(self,s,paused,speed):
        e=s.env; ids=list(e.robots); colors=dict(zip(ids,COLORS))
        self.screen.fill(BG)
        self.text("WAREHOUSE MARL  /  LIVE COORDINATION",26,15,font=self.title)
        self.text(f"{s.variant}  |  {s.scenario}  |  {'Greedy' if s.greedy else 'Sampled'}  |  seed {s.seed}",28,48,CYAN)
        self.text(f"{'PAUSED' if paused else s.info['status']}   step {s.info['step']}/{s.max_steps}   {speed} steps/s",625,48)
        for y in range(e.height):
            self.text(y,10,self.y+y*self.cell+13,MUTED,self.small)
            for x in range(e.width):
                r=self.rect((x,y))
                pygame.draw.rect(self.screen,FLOOR,r)
                pygame.draw.rect(self.screen,GRID,r,1)
        for x in range(e.width):
            self.text(x,self.x+x*self.cell+15,self.y-20,MUTED,self.small)
        for p in e.walls:
            r=self.rect(p).inflate(-5,-5)
            pygame.draw.rect(self.screen,(100,116,139),r,border_radius=4)
            for k in (9,18,27):
                pygame.draw.line(self.screen,MUTED,(r.left+5,r.top+k),(r.right-5,r.top+k),1)
        for i,r in enumerate(ids):
            b=e.robots[r]
            g=self.rect(b.goal).inflate(-5,-5)
            pygame.draw.rect(self.screen,colors[r],g,2,border_radius=4)
            self.text(f"G{i}",g.x+3,g.y+2,colors[r],self.small)
            if b.task_state=="GO_TO_PICKUP":
                p=self.rect(b.pickup_position).inflate(-13,-13)
                pygame.draw.rect(self.screen,GOLD,p,border_radius=3)
                self.text(f"P{i}",p.x+3,p.y+5,BG,self.small)
        last=s.last or {}; c=last.get("coordination") or {}
        old=last.get("positions",{})
        group=set(c.get("recovery_group",[]))
        focus=c.get("focus") if group else None
        leaders={n["leader"] for n in c.get("negotiations",[])}
        if self.links:
            seen=set()
            for m in c.get("messages",[]):
                a,b=m["sender"],m["receiver"]; key=frozenset((a,b))
                if key in seen: continue
                seen.add(key)
                pygame.draw.line(self.screen,CYAN,self.rect(old[a]).center,self.rect(old[b]).center,3)
        if self.arrows:
            predicted=last.get("actor_diagnostics",{}).get("predicted",{})
            actual=last.get("actual_next",{})
            for r,p in old.items():
                a=self.rect(p).center
                if r in predicted: self.arrow(a,self.rect(predicted[r]).center,RED,4)
                if r in actual: self.arrow(a,self.rect(actual[r]).center,GREEN,-4)
        for i,r in enumerate(ids):
            b=e.robots[r]; rect=self.rect(b.position)
            if r in group: pygame.draw.rect(self.screen,GOLD,rect.inflate(-2,-2),2,border_radius=6)
            if r in leaders: pygame.draw.circle(self.screen,CYAN,rect.center,20,2)
            if r==focus: pygame.draw.rect(self.screen,GOLD,rect,3,border_radius=5)
            inner=rect.inflate(-15,-15)
            pygame.draw.rect(self.screen,colors[r] if not b.delivered else (71,85,105),inner,border_radius=5)
            self.text(f"R{i}",inner.x+3,inner.y+6)
            if b.carrying: pygame.draw.circle(self.screen,GOLD,(inner.right-3,inner.top+3),4)
        x=580
        pygame.draw.rect(self.screen,FLOOR,(x,88,480,526),border_radius=8)
        t=s.info["task_metrics"]; safety=s.info["safety_metrics"]; sm=s.shield.metrics()
        cm=s.coordinator.metrics() if s.coordinator else {}
        self.text("Episode metrics",x+16,103,font=self.title)
        self.text(f"Deliveries {t['total_deliveries']}/4    Pickups {t['total_pickups']}/4",x+16,138)
        self.text(f"Collision attempts {safety['collision_attempts']}    Obstacles {safety['obstacle_violations']}    Bounds {safety['boundary_violations']}",x+16,163,WHITE,self.small)
        self.text(f"Actor unsafe {s.monitor.metrics()['raw_unsafe_proposals']}    Total action changes {s.changes}",x+16,189)
        self.text(f"Final shield changes {sm['interventions']}    Forced waits {sm['forced_waits']}",x+16,214)
        self.text(f"Messages {cm.get('messages',0)}    Recovery events {cm.get('recovery_events',0)}",x+16,239)
        self.text("Last transition: Actor  >  Negotiated  >  Submitted",x+16,277,CYAN,self.small)
        raw=last.get("actor_proposed",{}); mid=last.get("proposed",{}); final=last.get("executed",{})
        for i,r in enumerate(ids):
            b=e.robots[r]
            line="  >  ".join(NAMES[a[r]] if r in a else "—" for a in (raw,mid,final))
            actual=last.get("actual_next",{}).get(r)
            rejected=bool(r in final and final[r]!=0 and actual==old.get(r))
            status="Delivered" if b.delivered else "Carrying" if b.carrying else "Pickup"
            flags=(" | blocked" if rejected else "")+(" | stall" if r in c.get("stalled",[]) else "")+(" | cycle" if r in c.get("oscillating",[]) else "")
            self.text(f"R{i}  {line}",x+16,303+i*49,colors[r])
            self.text(status+flags+f" | idle {b.idle_steps}",x+30,323+i*49,MUTED,self.small)
        short=lambda r: "R"+str(ids.index(r)) if r in ids else "—"
        self.text("Priority: "+(", ".join(short(r) for r in ids if r in leaders) or "—"),x+16,510,CYAN)
        self.text("Recovery focus: "+short(focus),x+16,535,GOLD)
        self.text("Group: "+(", ".join(short(r) for r in ids if r in group) or "—"),x+16,559,GOLD)
        self.text("Links/arrows show LAST transition from old positions.",x+16,587,MUTED,self.small)
        self.text("Cyan: communication / priority    Gold: recovery    Red: Actor intent    Green: actual movement",28,625,MUTED,self.small)
        self.text("4–7 architecture | S scenario | M sampled/greedy | R reset | SPACE pause | N step | Esc exit",28,648)
        self.text("Left/Right seed | Up/Down speed | L links | A arrows",28,669,MUTED,self.small)
        pygame.display.flip()
