
import csv
import random
from pathlib import Path

from environment.rl_env import WarehouseRLEnv
from environment.coordination import CoordinationMonitor

from run_visualization import demo_actions, random_actions


OUTPUT_DIR = Path("results")
NUM_EPISODES = 20
MAX_STEPS = 200
BASE_SEED = 42


def run_episode(policy, episode, seed):

    random.seed(seed)

    rl_env = WarehouseRLEnv(
        max_steps=MAX_STEPS
    )

    env = rl_env.env

    coordinator = CoordinationMonitor(
        detection_steps=3,
        recovery_duration=2,
        conflict_radius=3
    )

    observations, info = rl_env.reset()

    history = []

    def record_step():

        tasks = env.get_task_metrics()
        safety = env.get_safety_metrics()

        history.append({
            "policy": policy,
            "episode": episode,
            "seed": seed,
            "step": env.step_count,
            "reward": env.episode_reward,
            "pickups": tasks["total_pickups"],
            "deliveries": tasks["total_deliveries"],
            "completion_rate": tasks["completion_rate"],
            "collision_attempts":
                safety["collision_attempts"],
            "obstacle_violations":
                safety["obstacle_violations"],
            "boundary_violations":
                safety["boundary_violations"],
            "distance_travelled":
                safety["distance_travelled"]
        })

    record_step()

    while not rl_env.is_done():

        if policy == "Demo":

            actions = demo_actions(
                env, coordinator
            )

        elif policy == "Random":

            actions = random_actions(env)

        else:

            raise ValueError(
                f"Unknown policy: {policy}"
            )

        (
            observations,
            rewards,
            terminated,
            truncated,
            info
        ) = rl_env.step(actions)

        record_step()

    tasks = env.get_task_metrics()
    safety = env.get_safety_metrics()
    coordination = coordinator.get_metrics()

    summary = {
        "policy": policy,
        "episode": episode,
        "seed": seed,
        "steps": env.step_count,
        "success": int(rl_env.terminated),
        "timeout": int(rl_env.truncated),
        "pickups": tasks["total_pickups"],
        "deliveries": tasks["total_deliveries"],
        "completion_rate": tasks["completion_rate"],
        "total_reward": env.episode_reward,
        "collision_attempts":
            safety["collision_attempts"],
        "obstacle_violations":
            safety["obstacle_violations"],
        "boundary_violations":
            safety["boundary_violations"],
        "distance_travelled":
            safety["distance_travelled"],
        "recovery_attempts": (
            coordination["recovery_attempts"]
            if policy == "Demo"
            else None
        )
    }

    return summary, history


def save_csv(filename, rows):

    if not rows:
        return

    with open(filename, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    OUTPUT_DIR.mkdir(exist_ok=True)

    summaries = []
    histories = []

    for policy in ["Random", "Demo"]:

        print(f"\nEvaluating {policy} policy")

        for episode in range(1, NUM_EPISODES + 1):

            seed = BASE_SEED + episode - 1

            summary, history = run_episode(
                policy,
                episode,
                seed
            )

            summaries.append(summary)
            histories.extend(history)

            print(
                f"Episode {episode:02d} | "
                f"Steps: {summary['steps']} | "
                f"Completion: "
                f"{summary['completion_rate']:.0%} | "
                f"Reward: "
                f"{summary['total_reward']:.2f}"
            )

    save_csv(
        OUTPUT_DIR / "episode_summary.csv",
        summaries
    )

    save_csv(
        OUTPUT_DIR / "step_history.csv",
        histories
    )

    print("\nEvaluation completed.")

    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
