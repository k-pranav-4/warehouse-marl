
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
GRAPH_DIR = RESULTS_DIR / "graphs"

POLICIES = ["Random", "Demo"]

COLORS = {
    "Random": "#ef4444",
    "Demo": "#2563eb"
}

LABELS = {
    "Random": "Random",
    "Demo": "Coordinated BFS"
}


def load_csv(filename):

    with open(filename, newline="") as file:

        return list(csv.DictReader(file))


def plot_comparison(
    rows,
    metric,
    ylabel,
    title,
    filename,
    scale=1
):

    means = []
    deviations = []

    for policy in POLICIES:

        values = [
            float(row[metric]) * scale
            for row in rows
            if row["policy"] == policy
        ]

        means.append(np.mean(values))
        deviations.append(
            np.std(values, ddof=1)
            if len(values) > 1
            else 0.0
        )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        [LABELS[p] for p in POLICIES],
        means,
        yerr=deviations,
        capsize=6,
        color=[COLORS[p] for p in POLICIES]
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    ax.axhline(
        0, color="black", linewidth=0.8
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        GRAPH_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_trajectory(
    rows,
    metric,
    ylabel,
    title,
    filename,
    scale=1
):

    fig, ax = plt.subplots(figsize=(9, 5))

    for policy in POLICIES:

        selected = [
            row for row in rows
            if row["policy"] == policy
            and int(row["episode"]) == 1
        ]

        selected.sort(
            key=lambda row: int(row["step"])
        )

        steps = [
            int(row["step"])
            for row in selected
        ]

        values = [
            float(row[metric]) * scale
            for row in selected
        ]

        ax.plot(
            steps,
            values,
            label=LABELS[policy],
            color=COLORS[policy],
            linewidth=2
        )

    ax.set_title(title)
    ax.set_xlabel("Simulation step")
    ax.set_ylabel(ylabel)

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        GRAPH_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )


def main():

    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = load_csv(
        RESULTS_DIR / "episode_summary.csv"
    )

    histories = load_csv(
        RESULTS_DIR / "step_history.csv"
    )

    comparisons = [
        (
            "total_reward",
            "Mean cumulative reward",
            "Policy Reward Comparison",
            "reward_comparison.png",
            1
        ),
        (
            "completion_rate",
            "Mean completion (%)",
            "Task Completion Comparison",
            "completion_comparison.png",
            100
        ),
        (
            "steps",
            "Mean episode duration (steps)",
            "Episode Duration Comparison",
            "episode_duration.png",
            1
        ),
        (
            "collision_attempts",
            "Mean collision attempts",
            "Robot Conflict Comparison",
            "collision_comparison.png",
            1
        ),
        (
            "obstacle_violations",
            "Mean obstacle violations",
            "Obstacle Safety Comparison",
            "obstacle_comparison.png",
            1
        ),
        (
            "boundary_violations",
            "Mean boundary violations",
            "Boundary Safety Comparison",
            "boundary_comparison.png",
            1
        ),
        (
            "distance_travelled",
            "Mean distance (cells)",
            "Travel Distance Comparison",
            "distance_comparison.png",
            1
        ),
        (
            "success",
            "Successful episodes (%)",
            "Episode Success Rate",
            "success_rate.png",
            100
        )
    ]

    for metric, ylabel, title, filename, scale in comparisons:

        plot_comparison(
            summaries,
            metric,
            ylabel,
            title,
            filename,
            scale
        )

    trajectories = [
        (
            "reward",
            "Cumulative reward",
            "Reward Across Simulation Steps",
            "reward_trajectory.png",
            1
        ),
        (
            "completion_rate",
            "Completion (%)",
            "Task Completion Over Time",
            "completion_trajectory.png",
            100
        ),
        (
            "collision_attempts",
            "Cumulative collision attempts",
            "Collision Attempts Over Time",
            "collision_trajectory.png",
            1
        ),
        (
            "distance_travelled",
            "Cumulative distance (cells)",
            "Distance Travelled Over Time",
            "distance_trajectory.png",
            1
        )
    ]

    for metric, ylabel, title, filename, scale in trajectories:

        plot_trajectory(
            histories,
            metric,
            ylabel,
            title,
            filename,
            scale
        )

    print("\nPerformance summary:")

    for policy in POLICIES:

        rows = [
            row for row in summaries
            if row["policy"] == policy
        ]

        print(f"\n{LABELS[policy]}")

        for metric in [
            "total_reward",
            "steps",
            "completion_rate",
            "success",
            "collision_attempts",
            "distance_travelled"
        ]:

            values = [
                float(row[metric])
                for row in rows
            ]

            print(
                f"{metric}: "
                f"{np.mean(values):.2f}"
            )

    print("\nGraphs saved to:", GRAPH_DIR)

    plt.show()


if __name__ == "__main__":

    main()
