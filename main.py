from pathlib import Path

import numpy as np

from src.simulate import simulate
from src.metrics import compute_metrics
from src.plot_results import save_plots, save_animation


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    cfg = {
        "seed": 4,
        "dt": 0.05,
        "sim_time": 30.0,

        "start": [0.0, 0.0],
        "start_theta": 0.0,
        "goal": [8.0, 6.0],

        "obstacles": [
            {"center": [3.0, 2.0], "radius": 0.55},
            {"center": [5.0, 4.0], "radius": 0.65},
            {"center": [6.2, 2.2], "radius": 0.55},
        ],

        "safe_margin": 0.35,

        # EKF noise
        "sigma_pos": 0.15,
        "sigma_theta": np.deg2rad(5.0),
        "sigma_v": 0.03,
        "sigma_omega": np.deg2rad(1.5),

        # Nominal virtual controller
        "k_goal": 0.65,
        "swirl_gain": 0.55,
        "swirl_sigma": 0.80,
        "max_virtual_speed": 1.20,

        # CLF-CBF-QP
        "clf_rate": 0.60,
        "alpha": 1.40,
        "w_delta": 20.0,

        # Unicycle tracking
        "k_theta": 3.0,
        "max_v": 1.25,
        "max_omega": 2.50,
    }

    print("\n========== Mobile Robot Full Stack Control ==========")
    print("Stack:")
    print("Noisy sensors -> EKF -> nominal controller -> CLF-CBF-QP -> unicycle robot")

    print("\nRobot model:")
    print("x_dot     = v*cos(theta)")
    print("y_dot     = v*sin(theta)")
    print("theta_dot = omega")

    print("\nState:")
    print("x = [px, py, theta]")

    print("\nControl:")
    print("u = [v, omega]")

    print("\nGoal:")
    print(cfg["goal"])

    print("\nObstacles:")
    for obs in cfg["obstacles"]:
        print(obs)

    modes = [
        "nominal_noisy",
        "ekf_nominal",
        "full_stack",
    ]

    results = {}

    for mode in modes:
        print(f"\nRunning mode: {mode}")
        results[mode] = simulate(mode, cfg)

    print("\n========== Metrics ==========")

    for mode in modes:
        m = compute_metrics(results[mode], cfg)

        print(f"\nMode: {m['mode']}")
        print(f"Final distance to goal: {m['final_distance_to_goal']:.4f} m")
        print(f"Path length: {m['path_length']:.4f} m")
        print(f"Control energy: {m['control_energy']:.4f}")
        print(f"Control smoothness: {m['control_smoothness']:.4f}")
        print(f"Position measurement RMSE: {m['position_measurement_rmse']:.4f} m")
        print(f"Position estimation RMSE: {m['position_estimation_rmse']:.4f} m")
        print(f"Heading estimation RMSE: {np.rad2deg(m['heading_estimation_rmse']):.4f} deg")
        print(f"Minimum true barrier h: {m['min_h_true']:.6f}")
        print(f"Entered unsafe zone: {m['entered_unsafe_zone']}")
        print(f"Minimum distances to obstacles: {m['min_distance_to_obstacles']}")
        print(f"CLF violation: {m['clf_violation']:.8f}")
        print(f"CBF violation: {m['cbf_violation']:.8f}")
        print(f"Max delta: {m['max_delta']:.8f}")

    save_plots(results, cfg, RESULTS_DIR)
    save_animation(results, cfg, RESULTS_DIR)

    print("\n========== Finished ==========")
    print("Results saved in results/ folder.")


if __name__ == "__main__":
    main()
