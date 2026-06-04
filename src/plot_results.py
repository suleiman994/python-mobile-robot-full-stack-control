from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def draw_circle(ax, center, radius, **kwargs):
    theta = np.linspace(0, 2.0 * np.pi, 250)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    ax.plot(x, y, **kwargs)


def add_obstacles(ax, cfg):
    for obs in cfg["obstacles"]:
        center = np.array(obs["center"], dtype=float)
        radius = obs["radius"]
        safe_radius = radius + cfg["safe_margin"]

        obstacle = plt.Circle(
            center,
            radius,
            color="gray",
            alpha=0.45
        )
        ax.add_patch(obstacle)

        draw_circle(
            ax,
            center,
            safe_radius,
            linestyle="--",
            linewidth=2.0,
            color="red"
        )


def save_plots(results, cfg, results_dir):
    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)

    start = np.array(cfg["start"], dtype=float)
    goal = np.array(cfg["goal"], dtype=float)

    # ============================================================
    # 1) Trajectory comparison
    # ============================================================
    fig, ax = plt.subplots(figsize=(9, 8))

    for mode, data in results.items():
        pos = data["x_true"][:, 0:2]
        ax.plot(pos[:, 0], pos[:, 1], linewidth=2.5, label=mode)

    add_obstacles(ax, cfg)

    ax.scatter(start[0], start[1], s=90, marker="o", label="Start")
    ax.scatter(goal[0], goal[1], s=130, marker="x", label="Goal")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Mobile Robot Full Stack: Trajectory Comparison")
    ax.grid(True)
    ax.axis("equal")
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "trajectory_comparison.png", dpi=300)

    # ============================================================
    # 2) EKF localization for full stack
    # ============================================================
    fs = results["full_stack"]

    plt.figure(figsize=(10, 6))
    plt.plot(fs["x_true"][:, 0], fs["x_true"][:, 1], linewidth=2.5, label="True trajectory")
    plt.scatter(fs["z"][:, 0], fs["z"][:, 1], s=8, alpha=0.25, label="Noisy measurements")
    plt.plot(fs["x_est"][:, 0], fs["x_est"][:, 1], linewidth=2.5, label="EKF estimate")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("EKF Localization inside Full Stack")
    plt.grid(True)
    plt.axis("equal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "ekf_localization.png", dpi=300)

    # ============================================================
    # 3) Distance to goal
    # ============================================================
    plt.figure(figsize=(10, 6))

    for mode, data in results.items():
        pos = data["x_true"][:, 0:2]
        dist = np.linalg.norm(pos - goal, axis=1)
        plt.plot(data["t"], dist, linewidth=2.3, label=mode)

    plt.xlabel("Time [s]")
    plt.ylabel("Distance to goal [m]")
    plt.title("Distance to Goal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "distance_to_goal.png", dpi=300)

    # ============================================================
    # 4) Minimum distance to obstacles
    # ============================================================
    plt.figure(figsize=(10, 6))

    safe_radii = [
        obs["radius"] + cfg["safe_margin"]
        for obs in cfg["obstacles"]
    ]

    min_required_safe_radius = min(safe_radii)

    for mode, data in results.items():
        pos = data["x_true"][:, 0:2]

        all_distances = []

        for obs in cfg["obstacles"]:
            center = np.array(obs["center"], dtype=float)
            d = np.linalg.norm(pos - center, axis=1)
            all_distances.append(d)

        min_dist = np.min(np.vstack(all_distances), axis=0)

        plt.plot(data["t"], min_dist, linewidth=2.3, label=mode)

    plt.axhline(
        min_required_safe_radius,
        linestyle="--",
        linewidth=2.0,
        label="Smallest required safe radius"
    )

    plt.xlabel("Time [s]")
    plt.ylabel("Minimum distance to obstacles [m]")
    plt.title("Minimum Distance to Obstacles")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "distance_to_obstacles.png", dpi=300)

    # ============================================================
    # 5) Barrier functions
    # ============================================================
    plt.figure(figsize=(10, 6))

    for mode, data in results.items():
        min_h = np.min(data["h_true"], axis=1)
        plt.plot(data["t"], min_h, linewidth=2.3, label=mode)

    plt.axhline(0.0, linestyle="--", linewidth=2.0, label="h = 0 safety boundary")

    plt.xlabel("Time [s]")
    plt.ylabel("Minimum h")
    plt.title("Barrier Function Safety Check")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "barrier_functions.png", dpi=300)

    # ============================================================
    # 6) Control inputs
    # ============================================================
    plt.figure(figsize=(10, 6))

    for mode, data in results.items():
        u = data["u_cmd"]
        plt.plot(data["t"], u[:, 0], linewidth=2.0, label=f"{mode} v")
        plt.plot(data["t"], u[:, 1], linewidth=2.0, label=f"{mode} omega")

    plt.xlabel("Time [s]")
    plt.ylabel("Control input")
    plt.title("Unicycle Control Inputs")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "control_inputs.png", dpi=300)

    # ============================================================
    # 7) CLF and CBF constraints for full stack
    # ============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(fs["t"], fs["clf_value"], linewidth=2.3, label="CLF value <= 0")
    plt.axhline(0.0, linestyle="--", linewidth=1.8)
    plt.xlabel("Time [s]")
    plt.ylabel("CLF value")
    plt.title("Full Stack CLF Constraint")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "clf_constraint.png", dpi=300)

    plt.figure(figsize=(10, 6))
    min_cbf = np.min(fs["cbf_values"], axis=1)
    plt.plot(fs["t"], min_cbf, linewidth=2.3, label="min CBF value >= 0")
    plt.axhline(0.0, linestyle="--", linewidth=1.8)
    plt.xlabel("Time [s]")
    plt.ylabel("CBF value")
    plt.title("Full Stack CBF Constraint")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "cbf_constraint.png", dpi=300)

    print("\nSaved plots:")
    print("results/trajectory_comparison.png")
    print("results/ekf_localization.png")
    print("results/distance_to_goal.png")
    print("results/distance_to_obstacles.png")
    print("results/barrier_functions.png")
    print("results/control_inputs.png")
    print("results/clf_constraint.png")
    print("results/cbf_constraint.png")


def save_animation(results, cfg, results_dir):
    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)

    start = np.array(cfg["start"], dtype=float)
    goal = np.array(cfg["goal"], dtype=float)

    fig, ax = plt.subplots(figsize=(9, 8))

    ax.set_title("Mobile Robot Full Stack Control")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(True)
    ax.axis("equal")

    add_obstacles(ax, cfg)

    ax.scatter(start[0], start[1], s=90, marker="o", label="Start")
    ax.scatter(goal[0], goal[1], s=130, marker="x", label="Goal")

    lines = {}
    points = {}

    for mode in results.keys():
        line, = ax.plot([], [], linewidth=2.5, label=mode)
        point, = ax.plot([], [], "o", markersize=8)
        lines[mode] = line
        points[mode] = point

    all_pos = np.vstack([
        data["x_true"][:, 0:2]
        for data in results.values()
    ])

    margin = 0.8
    ax.set_xlim(all_pos[:, 0].min() - margin, all_pos[:, 0].max() + margin)
    ax.set_ylim(all_pos[:, 1].min() - margin, all_pos[:, 1].max() + margin)

    ax.legend()

    n = min(len(data["t"]) for data in results.values())
    skip = max(1, n // 250)

    frames = list(range(0, n, skip))

    def update(frame):
        for mode, data in results.items():
            pos = data["x_true"][:frame + 1, 0:2]
            lines[mode].set_data(pos[:, 0], pos[:, 1])
            points[mode].set_data([pos[-1, 0]], [pos[-1, 1]])

        return list(lines.values()) + list(points.values())

    anim = FuncAnimation(fig, update, frames=frames, interval=40, blit=True)

    gif_path = results_dir / "mobile_robot_full_stack_animation.gif"
    anim.save(gif_path, writer=PillowWriter(fps=25))

    print(f"Saved animation: {gif_path}")
