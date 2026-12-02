
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from algorithms.actor import Actor
from algorithms.critic import Critic
from algorithms.buffer import RolloutBuffer
from algorithms.mappo import MAPPO

from environment.rl_env import WarehouseRLEnv


def collect_episode(env, mappo, buffer):

    buffer.clear()

    observations, info = env.reset()

    agent_ids = env.agent_ids

    mappo.actor.eval()
    mappo.critic.eval()

    while not env.is_done():

        obs_tensor = torch.tensor(
            np.stack([
                observations[robot_id]
                for robot_id in agent_ids
            ]),
            dtype=torch.float32,
            device=mappo.device
        )

        state_tensor = torch.tensor(
            info["global_state"],
            dtype=torch.float32,
            device=mappo.device
        )

        # Capture activity BEFORE the transition, including delivery actions.
        active_mask = torch.tensor(
            [not info["agent_delivered"][rid] for rid in agent_ids],
            dtype=torch.bool, device=obs_tensor.device
        )
        with torch.no_grad():
            actions = torch.zeros(len(agent_ids), dtype=torch.long, device=obs_tensor.device)
            if active_mask.any():
                actions[active_mask] = mappo.actor.select_action(obs_tensor[active_mask])[0]
            # Store log probabilities for the actual actions; inactive entries
            # are retained for shape consistency but excluded from PPO.
            log_probs, _ = mappo.actor.evaluate_actions(obs_tensor, actions)
            value = mappo.critic(state_tensor)

        action_dict = {
            robot_id: int(actions[i].item())
            for i, robot_id
            in enumerate(agent_ids)
        }

        # Execute simultaneous robot actions
        (
            next_observations,
            rewards,
            terminated,
            truncated,
            next_info
        ) = env.step(action_dict)

        next_state = torch.tensor(
            next_info["global_state"],
            dtype=torch.float32,
            device=mappo.device
        )

        # Bootstrap only nonterminal states
        with torch.no_grad():

            if terminated:

                next_value = 0.0

            else:

                next_value = (
                    mappo.critic(next_state)
                    .item()
                )

        reward_array = np.array([
            rewards[robot_id]
            for robot_id in agent_ids
        ], dtype=np.float32)

        # Store the transition
        buffer.add(
            observations=obs_tensor,
            global_state=state_tensor,
            actions=actions,
            log_probs=log_probs,
            rewards=reward_array,
            value=value,
            next_value=next_value,
            terminated=terminated,
            truncated=truncated,
            active_mask=active_mask
        )

        observations = next_observations
        info = next_info

    buffer.compute_returns_and_advantages()

    return info


def save_checkpoint(
    mappo,
    env,
    episode,
    total_steps,
    config,
    filename
):

    checkpoint = {

        "episode": episode,

        "total_steps": total_steps,

        "update_count": mappo.update_count,

        "actor_state_dict":
            mappo.actor.state_dict(),

        "critic_state_dict":
            mappo.critic.state_dict(),

        "actor_optimizer_state_dict":
            mappo.actor_optimizer.state_dict(),

        "critic_optimizer_state_dict":
            mappo.critic_optimizer.state_dict(),

        "observation_size":
            env.observation_size,

        "action_size":
            env.action_size,

        "global_state_size":
            env.global_state_size,

        "num_agents":
            env.num_agents,

        "config": config
    }

    # Save through a temporary file
    # to reduce the risk of partial checkpoints
    filename = Path(filename)

    temporary_file = filename.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_file
    )

    temporary_file.replace(filename)


def train(args):

    # Reproducible initialization
    random.seed(args.seed)

    np.random.seed(args.seed)

    torch.manual_seed(args.seed)

    torch.set_num_threads(
        args.threads
    )

    config = {

        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "threads": args.threads,

        "hidden_size": 128,

        "actor_lr": 3e-4,
        "critic_lr": 3e-4,

        "gamma": 0.99,
        "gae_lambda": 0.95,

        "clip_epsilon": 0.2,
        "entropy_coef": 0.01,
        "value_loss_coef": 0.5,

        "update_epochs": 4,
        "minibatch_size": 64,
        "max_grad_norm": 0.5,

        "checkpoint_interval":
            args.checkpoint_interval,

        "device": "cpu",

        "reward_type": "mean_team_reward",

        "navigation_reward_mode": args.reward_shaping,
        "observation_mode": args.observation_mode,

        "safety_shield": False,
        "active_agent_masking": True,
        "dynamic_package_obstacles": True,
        "completed_robot_stationary": True

        
    }

    # Separate experiment outputs
    results_dir = (
        Path("results")
        / "mappo"
        / args.run_name
    )

    checkpoint_dir = (
        Path("checkpoints")
        / args.run_name
    )

    # Avoid overwriting previous experiments
    if (
        results_dir.exists()
        or checkpoint_dir.exists()
    ):

        raise FileExistsError(
            "Run name already exists. "
            "Choose a different --run-name."
        )

    results_dir.mkdir(
        parents=True
    )

    checkpoint_dir.mkdir(
        parents=True
    )

    with open(
        results_dir / "config.json",
        "w"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    env = WarehouseRLEnv(
        max_steps=args.max_steps,
        observation_mode=args.observation_mode
    )
    env.env.navigation_reward_mode = (
        config["navigation_reward_mode"]
    )

    actor = Actor(
        observation_size=env.observation_size,
        action_size=env.action_size,
        hidden_size=config["hidden_size"]
    )

    critic = Critic(
        global_state_size=env.global_state_size,
        hidden_size=config["hidden_size"]
    )

    buffer = RolloutBuffer(
        num_agents=env.num_agents,
        observation_size=env.observation_size,
        global_state_size=env.global_state_size,
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"]
    )

    mappo = MAPPO(
        actor=actor,
        critic=critic,
        actor_lr=config["actor_lr"],
        critic_lr=config["critic_lr"],
        clip_epsilon=config["clip_epsilon"],
        entropy_coef=config["entropy_coef"],
        value_loss_coef=config["value_loss_coef"],
        update_epochs=config["update_epochs"],
        minibatch_size=config["minibatch_size"],
        max_grad_norm=config["max_grad_norm"],
        device=config["device"]
    )

    reward_history = []
    completion_history = []
    success_history = []
    collision_history = []

    total_steps = 0
    total_active_decisions = 0

    start_time = time.perf_counter()

    print("\nStarting MAPPO training")
    print(
        "Navigation reward:",
        config["navigation_reward_mode"]
    )
    print("-" * 65)

    print("Observation mode:", config["observation_mode"], env.observation_size)
    print("Device:", mappo.device)
    print("Episodes:", args.episodes)
    print("Maximum steps:", args.max_steps)
    print("Agents:", env.num_agents)
    print("Seed:", args.seed)
    print("Run name:", args.run_name)

    print("-" * 65)

    csv_path = (
        results_dir / "training_history.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as csv_file:

        writer = None

        for episode in range(
            1,
            args.episodes + 1
        ):

            # 1. Collect fresh experiences
            info = collect_episode(
                env,
                mappo,
                buffer
            )

            # 2. Optimize Actor and Critic
            metrics = mappo.update(buffer)

            # 3. Collect performance statistics
            tasks = info["task_metrics"]
            safety = info["safety_metrics"]
            rewards = info["reward_metrics"]

            total_reward = float(
                rewards["episode_reward"]
            )

            completion = float(
                tasks["completion_rate"]
            )

            success = int(
                info["success"]
            )

            collisions = int(
                safety["collision_attempts"]
            )

            total_steps += info["step"]
            total_active_decisions += metrics["active_agent_transitions"]

            reward_history.append(
                total_reward
            )

            completion_history.append(
                completion
            )

            success_history.append(
                success
            )

            collision_history.append(
                collisions
            )

            # Rolling window of 20 episodes
            mean_reward = float(
                np.mean(reward_history[-20:])
            )

            mean_completion = float(
                np.mean(
                    completion_history[-20:]
                )
            )

            mean_success = float(
                np.mean(success_history[-20:])
            )

            mean_collisions = float(
                np.mean(collision_history[-20:])
            )

            elapsed = (
                time.perf_counter()
                - start_time
            )

            row = {

                "episode": episode,

                "episode_steps": info["step"],

                "total_environment_steps":
                    total_steps,

                "agent_decisions":
                    total_steps * env.num_agents,

                "active_agent_decisions": total_active_decisions,
                "total_reward": total_reward,

                "mean_team_reward":
                    total_reward / env.num_agents,

                "pickups":
                    tasks["total_pickups"],

                "deliveries":
                    tasks["total_deliveries"],

                "completion_rate": completion,

                "success": success,

                "timeout": int(
                    env.truncated
                ),

                "collision_attempts":
                    collisions,

                "vertex_conflicts":
                    safety["vertex_conflicts"],

                "edge_conflicts":
                    safety["edge_conflicts"],

                "occupancy_conflicts":
                    safety["occupancy_conflicts"],

                "obstacle_violations":
                    safety["obstacle_violations"],

                "boundary_violations":
                    safety["boundary_violations"],

                "distance_travelled":
                    safety["distance_travelled"],

                "mean_reward_20":
                    mean_reward,

                "mean_completion_20":
                    mean_completion,

                "mean_success_20":
                    mean_success,

                "mean_collisions_20":
                    mean_collisions,

                **metrics,

                "elapsed_seconds": elapsed
            }

            # 4. Save CSV data immediately
            if writer is None:

                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=row.keys()
                )

                writer.writeheader()

            writer.writerow(row)

            csv_file.flush()

            # 5. Print training progress
            print(
                f"Episode {episode:04d} | "
                f"Steps: {info['step']:3d} | "
                f"Reward: {total_reward:8.2f} | "
                f"Avg20: {mean_reward:8.2f} | "
                f"Deliveries: "
                f"{tasks['total_deliveries']}/"
                f"{env.num_agents} | "
                f"Collisions: {collisions:3d} | "
                f"Entropy: "
                f"{metrics['entropy']:.3f}",
                flush=True
            )

            # 6. Save periodic checkpoints
            if (
                episode
                % args.checkpoint_interval
                == 0
            ):

                save_checkpoint(
                    mappo,
                    env,
                    episode,
                    total_steps,
                    config,
                    checkpoint_dir
                    / f"episode_{episode:04d}.pt"
                )

            # 7. Discard old policy experiences
            buffer.clear()

    # Save the final trained policy
    save_checkpoint(
        mappo,
        env,
        args.episodes,
        total_steps,
        config,
        checkpoint_dir / "final.pt"
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print("\nTraining completed!")

    print("-" * 65)

    print("Episodes:", args.episodes)
    print("Total active agent decisions:", total_active_decisions)

    print(
        "Total environment steps:",
        total_steps
    )

    print(
        "Total agent decisions:",
        total_steps * env.num_agents
    )

    print(
        "Final 20-episode mean reward:",
        round(
            np.mean(reward_history[-20:]),
            2
        )
    )

    print(
        "Final 20-episode completion:",
        f"{np.mean(completion_history[-20:]):.2%}"
    )

    print(
        "Final 20-episode success rate:",
        f"{np.mean(success_history[-20:]):.2%}"
    )

    print(
        "Elapsed seconds:",
        round(elapsed, 2)
    )

    print("Training data:", csv_path)

    print(
        "Final checkpoint:",
        checkpoint_dir / "final.pt"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Train MAPPO warehouse robots"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=500
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=200
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=1
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=50
    )

    parser.add_argument(
        "--run-name",
        type=str,
        required=True
    )
    parser.add_argument(
        "--reward-shaping",
        type=str,
        choices=["manhattan", "bfs"],
        default="manhattan",
        help="Navigation distance used for progress rewards"
    )
    parser.add_argument("--observation-mode", choices=["local", "navigation"], default="local")
    args = parser.parse_args()

    if min(
        args.episodes,
        args.max_steps,
        args.threads,
        args.checkpoint_interval
    ) <= 0:

        parser.error(
            "Training parameters must be positive"
        )

    if (
        Path(args.run_name).name
        != args.run_name
        or args.run_name in ("", ".", "..")
    ):

        parser.error(
            "Use a simple run name"
        )

    train(args)


if __name__ == "__main__":

    main()
