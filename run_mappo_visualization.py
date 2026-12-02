
import argparse
import numpy as np
import torch
import pygame

from algorithms.actor import Actor

from environment.rl_env import WarehouseRLEnv

from visualization.warehouse_view import WarehouseView


def load_actor(checkpoint_path, env, checkpoint=None):

    if checkpoint is None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if checkpoint["observation_size"] != env.observation_size:

        raise ValueError(
            "Observation dimension mismatch"
        )

    if checkpoint["action_size"] != env.action_size:

        raise ValueError(
            "Action dimension mismatch"
        )

    actor = Actor(
        observation_size=checkpoint[
            "observation_size"
        ],

        action_size=checkpoint[
            "action_size"
        ],

        hidden_size=checkpoint[
            "config"
        ]["hidden_size"]
    )

    actor.load_state_dict(
        checkpoint["actor_state_dict"]
    )

    actor.eval()

    print("\nMAPPO checkpoint loaded")

    print(
        "Training episode:",
        checkpoint["episode"]
    )

    print(
        "Training environment steps:",
        checkpoint["total_steps"]
    )

    return actor


def mappo_actions(
    actor,
    observations,
    agent_ids,
    deterministic=False,
    agent_delivered=None
):

    obs_tensor = torch.tensor(
        np.stack([
            observations[robot_id]
            for robot_id in agent_ids
        ]),
        dtype=torch.float32
    )

    with torch.no_grad():

        if agent_delivered is None:
            active = torch.ones(len(agent_ids), dtype=torch.bool)
        else:
            active = torch.tensor([not agent_delivered[r] for r in agent_ids], dtype=torch.bool)
        actions = torch.zeros(len(agent_ids), dtype=torch.long)
        if active.any():
            actions[active] = actor.select_action(obs_tensor[active], deterministic=deterministic)[0]

    return {
        robot_id: int(actions[i].item())
        for i, robot_id in enumerate(agent_ids)
    }


def print_statistics(info):

    print("\nEpisode statistics")

    print("-" * 45)

    print("Status:", info["status"])

    print("Steps:", info["step"])

    print("\nTask statistics:")

    print(info["task_metrics"])

    print("\nSafety statistics:")

    print(info["safety_metrics"])

    print("\nReward statistics:")

    print(info["reward_metrics"])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default=(
            "checkpoints/"
            "mappo_500_seed42/final.pt"
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=100
    )

    parser.add_argument(
        "--deterministic",
        action="store_true"
    )

    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    MAX_STEPS = 200

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    observation_mode = checkpoint.get("config", {}).get("observation_mode")
    if observation_mode is None:
        observation_mode = {63: "local", 68: "navigation"}.get(checkpoint["observation_size"])
    if observation_mode not in ("local", "navigation"):
        raise ValueError("Unsupported checkpoint observation mode")
    rl_env = WarehouseRLEnv(max_steps=MAX_STEPS, observation_mode=observation_mode)
    print("Observation mode:", observation_mode, rl_env.observation_size)

    actor = load_actor(
    args.checkpoint,
    rl_env, checkpoint=checkpoint
    )

    # Match frozen-policy evaluation seed initialization
    torch.manual_seed(args.seed)

    observations, info = rl_env.reset()

    view = WarehouseView(
        rl_env.env
    )

    pygame.display.set_caption(
        "Warehouse Robotics - Trained MAPPO"
    )

    clock = pygame.time.Clock()

    running = True

    paused = False

    speed = 4

    deterministic = args.deterministic

    elapsed = 0.0

    statistics_printed = False

    print("\nControls:")

    print("SPACE: Pause / Resume")

    print("R: Reset episode")

    print("M: Toggle stochastic / greedy")

    print("UP / DOWN: Change speed")

    print("ESC: Exit")

    while running:

        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:

                    running = False

                elif event.key == pygame.K_SPACE:

                    paused = not paused

                elif event.key == pygame.K_r:

                    observations, info = (
                        rl_env.reset()
                    )

                    statistics_printed = False

                    elapsed = 0.0

                    paused = False

                elif event.key == pygame.K_m:

                    deterministic = (
                        not deterministic
                    )

                    observations, info = (
                        rl_env.reset()
                    )

                    statistics_printed = False

                    elapsed = 0.0

                    paused = False

                    print(
                        "Policy mode:",
                        "Greedy"
                        if deterministic
                        else "Stochastic"
                    )

                elif event.key == pygame.K_UP:

                    speed = min(20, speed + 1)

                elif event.key == pygame.K_DOWN:

                    speed = max(1, speed - 1)

        if not running:

            break

        if (
            not paused
            and not rl_env.is_done()
        ):

            elapsed += dt

            if elapsed >= 1.0 / speed:

                elapsed = 0.0

                actions = mappo_actions(
                    actor,
                    observations,
                    rl_env.agent_ids,
                    deterministic,
                    agent_delivered=info["agent_delivered"]
                )

                (
                    observations,
                    rewards,
                    terminated,
                    truncated,
                    info
                ) = rl_env.step(actions)

        if (
            rl_env.is_done()
            and not statistics_printed
        ):

            print_statistics(info)

            statistics_printed = True

        mode = (
            "MAPPO Greedy"
            if deterministic
            else "MAPPO Sampled"
        )

        view.render(
            paused=paused,
            speed=speed,
            mode=mode,
            max_steps=MAX_STEPS
        )

    if not statistics_printed:

        print_statistics(info)

    view.close()


if __name__ == "__main__":

    main()
