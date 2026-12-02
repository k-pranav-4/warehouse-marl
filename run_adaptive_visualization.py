"""Live E4–E7 viewer. No changes to training or coordination algorithms."""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from environment.scenarios import SCENARIOS, build_scenario
from environment.safety_shield import SafetyShield, actor_probabilities
from environment.adaptive_coordination import AdaptiveCoordinator

VARIANTS = ("E4", "E5", "E6", "E7")
ACTION = ("Stay", "Up", "Right", "Down", "Left")
DEFAULT = Path("checkpoints/mappo_500_navigation_seed42/final.pt")


class Session:
    """One transition follows the same ordering as evaluate_adaptive.run_episode."""
    def __init__(self, actor, mode, policy_actions, scenario, variant, seed, greedy, max_steps):
        self.actor, self.mode, self.policy_actions = actor, mode, policy_actions
        self.scenario, self.variant, self.seed = scenario, variant, seed
        self.greedy, self.max_steps = greedy, max_steps
        self.reset()

    def reset(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.rl = build_scenario(self.scenario, self.max_steps, self.mode)
        self.env = self.rl.env
        self.env.navigation_reward_mode = "manhattan"
        self.obs, self.info = self.rl.reset()
        self.shield, self.monitor = SafetyShield(), SafetyShield()
        self.coordinator = AdaptiveCoordinator(recovery=self.variant == "E7") if self.variant in ("E6", "E7") else None
        self.last = None
        self.changes = 0

    def step(self):
        if self.rl.is_done():
            return False
        raw = self.policy_actions(self.actor, self.obs, self.rl.agent_ids,
                                  self.info["agent_delivered"], self.greedy)
        enabled = self.variant != "E4"
        probs = actor_probabilities(self.actor, self.obs, self.rl.agent_ids,
                                   self.info["agent_delivered"]) if enabled else {}
        self.monitor.apply(self.env, raw, {}, enabled=False)
        negotiated = self.coordinator.apply(self.env, raw, probs) if self.coordinator else raw
        actions = self.shield.apply(self.env, negotiated, probs, enabled=enabled)
        self.changes += sum(raw[r] != actions[r] for r in raw)
        self.obs, _, _, _, self.info = self.rl.step(actions)
        self.last = dict(**self.shield.last, actor_proposed=raw,
                         actor_diagnostics=self.monitor.last,
                         coordination=self.coordinator.last if self.coordinator else None,
                         actual_next=self.env.positions, safety=self.info["safety_metrics"])
        safety = self.info["safety_metrics"]
        if enabled and any(safety[k] for k in ("collision_attempts", "obstacle_violations", "boundary_violations")):
            raise RuntimeError(f"Shield safety regression: {safety}")
        return True

    def report(self):
        print(f"{self.scenario} {self.variant} {'greedy' if self.greedy else 'sampled'} seed={self.seed} "
              f"status={self.info['status']} steps={self.info['step']} "
              f"deliveries={self.info['task_metrics']['total_deliveries']} "
              f"collisions={self.info['safety_metrics']['collision_attempts']} "
              f"changes={self.changes}", flush=True)
        print("Shield:", self.shield.metrics())
        if self.coordinator:
            print("Coordination:", self.coordinator.metrics())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--scenario", choices=SCENARIOS, default="original")
    p.add_argument("--variant", choices=VARIANTS, default="E7")
    p.add_argument("--seed", type=int, default=4000)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--greedy", "--deterministic", action="store_true")
    p.add_argument("--speed", type=int, default=4)
    p.add_argument("--paused", action="store_true")
    p.add_argument("--headless", action="store_true", help="Run without a window and print final metrics")
    args = p.parse_args()
    if not 0 <= args.seed < 2**32 or args.max_steps < 1 or not 1 <= args.speed <= 20:
        p.error("Invalid seed, step limit or speed (1–20)")
    from experiments.evaluate_mappo import load_model, policy_actions
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor, mode, _ = load_model(args.checkpoint, args.max_steps)
    if mode != "navigation":
        p.error("Expected a navigation-aware checkpoint")
    session = Session(actor, mode, policy_actions, args.scenario, args.variant,
                      args.seed, args.greedy, args.max_steps)
    if args.headless:
        while session.step():
            pass
        session.report()
        return
    from visualization.adaptive_view import AdaptiveView
    import pygame
    view = AdaptiveView()
    clock = pygame.time.Clock()
    paused, speed, elapsed, reported = args.paused, args.speed, 0., False
    running = True
    try:
        while running:
            dt = clock.tick(60) / 1000
            single = False
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                if e.type != pygame.KEYDOWN:
                    continue
                k = e.key
                reset = False
                if k == pygame.K_ESCAPE: running = False
                elif k == pygame.K_SPACE: paused = not paused; elapsed = 0.
                elif k == pygame.K_n: paused = True; single = True
                elif k == pygame.K_r: reset = True
                elif k == pygame.K_m: session.greedy = not session.greedy; reset = True
                elif k == pygame.K_s:
                    session.scenario = SCENARIOS[(SCENARIOS.index(session.scenario)+1)%len(SCENARIOS)]
                    reset = True
                elif k in (pygame.K_4, pygame.K_5, pygame.K_6, pygame.K_7):
                    session.variant = VARIANTS[k-pygame.K_4]; reset = True
                elif k == pygame.K_LEFT: session.seed = (session.seed-1)%2**32; reset = True
                elif k == pygame.K_RIGHT: session.seed = (session.seed+1)%2**32; reset = True
                elif k == pygame.K_UP: speed = min(20, speed+1)
                elif k == pygame.K_DOWN: speed = max(1, speed-1)
                elif k == pygame.K_l: view.links = not view.links
                elif k == pygame.K_a: view.arrows = not view.arrows
                if reset:
                    session.reset(); elapsed = 0.; reported = False; single = False
            if not running: break
            if not paused:
                elapsed += dt
            if single or (not paused and elapsed >= 1/speed):
                session.step(); elapsed = 0.
            if session.rl.is_done() and not reported:
                session.report(); reported = True
            view.render(session, paused, speed)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
