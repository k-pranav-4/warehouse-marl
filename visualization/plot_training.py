
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def load_history(filename):

    with open(filename, newline="") as file:

        return list(csv.DictReader(file))


def get_values(rows, key):

    return np.array([
        float(row[key])
        for row in rows
    ])


def moving_average(values, window=20):

    return np.array([
        np.mean(
            values[max(0, i - window + 1):i + 1]
        )
        for i in range(len(values))
    ])


def plot_metric(
    episodes,
    values,
    ylabel,
    title,
    filename,
    graph_dir,
    window=20,
    baselines=None,
    limits=None
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        episodes,
        values,
        color="#93c5fd",
        alpha=0.65,
        linewidth=1,
        label="Episode value"
    )

    ax.plot(
        episodes,
        moving_average(values, window),
        color="#1d4ed8",
        linewidth=2,
        label=f"{window}-episode moving average"
    )

    if baselines:

        for label, value, color in baselines:

            ax.axhline(
                value,
                color=color,
                linestyle="--",
                linewidth=1.5,
                label=label
            )

    ax.set_title(title)

    ax.set_xlabel("Training episode")

    ax.set_ylabel(ylabel)

    if limits is not None:

        ax.set_ylim(*limits)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        graph_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        required=True
    )

    parser.add_argument(
        "--window",
        type=int,
        default=20
    )

    args = parser.parse_args()

    if args.window < 1:

        parser.error(
            "Window must be positive"
        )

    run_dir = (
        Path("results")
        / "mappo"
        / args.run_name
    )

    graph_dir = run_dir / "graphs"

    graph_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = load_history(
        run_dir / "training_history.csv"
    )

    if not rows:

        raise ValueError(
            "Training history is empty"
        )

    episodes = get_values(
        rows, "episode"
    )

    specifications = [

        (
            "total_reward",
            "Cumulative reward",
            "MAPPO Reward Learning Curve",
            "reward_learning.png",
            1,
            [
                ("Random baseline", -234.86, "#dc2626"),
                ("Coordinated BFS", 102.60, "#16a34a")
            ],
            None
        ),

        (
            "completion_rate",
            "Task completion (%)",
            "MAPPO Task Completion",
            "completion_learning.png",
            100,
            [
                ("Random baseline", 2.5, "#dc2626"),
                ("Coordinated BFS", 100, "#16a34a")
            ],
            (0, 105)
        ),

        (
            "success",
            "Episode success (%)",
            "MAPPO Success Rate",
            "success_learning.png",
            100,
            None,
            (0, 105)
        ),

        (
            "collision_attempts",
            "Collision attempts",
            "MAPPO Robot Conflict Learning Curve",
            "collision_learning.png",
            1,
            [
                ("Random baseline", 12.65, "#dc2626"),
                ("Coordinated BFS", 0, "#16a34a")
            ],
            None
        ),

        (
            "episode_steps",
            "Simulation steps",
            "MAPPO Episode Duration",
            "episode_duration.png",
            1,
            [
                ("Coordinated BFS", 33, "#16a34a")
            ],
            None
        ),

        (
            "pickups",
            "Completed pickups",
            "MAPPO Pickup Performance",
            "pickup_learning.png",
            1,
            None,
            (0, 4.2)
        ),

        (
            "deliveries",
            "Completed deliveries",
            "MAPPO Delivery Performance",
            "delivery_learning.png",
            1,
            None,
            (0, 4.2)
        ),

        (
            "obstacle_violations",
            "Obstacle violations",
            "MAPPO Obstacle Safety",
            "obstacle_learning.png",
            1,
            None,
            None
        ),

        (
            "boundary_violations",
            "Boundary violations",
            "MAPPO Boundary Safety",
            "boundary_learning.png",
            1,
            None,
            None
        ),

        (
            "distance_travelled",
            "Distance travelled (cells)",
            "MAPPO Travel Distance",
            "distance_learning.png",
            1,
            None,
            None
        ),

        (
            "actor_loss",
            "Actor surrogate loss",
            "MAPPO Actor Loss",
            "actor_loss.png",
            1,
            None,
            None
        ),

        (
            "critic_loss",
            "Critic prediction loss",
            "MAPPO Critic Loss",
            "critic_loss.png",
            1,
            None,
            None
        ),

        (
            "entropy",
            "Policy entropy",
            "MAPPO Exploration",
            "entropy.png",
            1,
            [
                (
                    "Maximum entropy",
                    np.log(5),
                    "#64748b"
                )
            ],
            (0, 1.7)
        ),

        (
            "approx_kl",
            "Approximate KL divergence",
            "MAPPO Policy Update Magnitude",
            "kl_divergence.png",
            1,
            None,
            None
        ),

        (
            "clip_fraction",
            "Clip fraction (%)",
            "MAPPO PPO Clipping Fraction",
            "clip_fraction.png",
            100,
            None,
            (0, 105)
        )
    ]

    for (
        metric,
        ylabel,
        title,
        filename,
        scale,
        baselines,
        limits
    ) in specifications:

        values = (
            get_values(rows, metric)
            * scale
        )

        plot_metric(
            episodes=episodes,
            values=values,
            ylabel=ylabel,
            title=title,
            filename=filename,
            graph_dir=graph_dir,
            window=args.window,
            baselines=baselines,
            limits=limits
        )

    # Summary of early and late training
    window = min(50, len(rows))

    print("\nMAPPO Training Summary")

    print("-" * 65)

    print("Run:", args.run_name)

    print("Episodes:", len(rows))

    print("Comparison window:", window)

    metrics = [
        "total_reward",
        "completion_rate",
        "success",
        "collision_attempts",
        "obstacle_violations",
        "boundary_violations",
        "distance_travelled",
        "episode_steps",
        "entropy"
    ]

    for metric in metrics:

        values = get_values(
            rows, metric
        )

        early_mean = np.mean(
            values[:window]
        )

        late_mean = np.mean(
            values[-window:]
        )

        print(f"\n{metric}:")

        if metric in (
            "completion_rate",
            "success"
        ):

            print(
                f"  First {window}: "
                f"{early_mean:.2%}"
            )

            print(
                f"  Last  {window}: "
                f"{late_mean:.2%}"
            )

        else:

            print(
                f"  First {window}: "
                f"{early_mean:.4f}"
            )

            print(
                f"  Last  {window}: "
                f"{late_mean:.4f}"
            )

    rewards = get_values(
        rows, "total_reward"
    )

    best_index = int(
        np.argmax(rewards)
    )

    success = get_values(
        rows, "success"
    )

    print("\nBest observed training episode:")

    print(
        "  Episode:",
        int(episodes[best_index])
    )

    print(
        "  Reward:",
        round(rewards[best_index], 2)
    )

    print(
        "\nTotal successful episodes:",
        int(success.sum())
    )

    print(
        "\nGraphs saved to:",
        graph_dir
    )


if __name__ == "__main__":

    main()
