import numpy as np

from src.robot_model import wrap_angle


def compute_metrics(data, cfg):
    x_true = data["x_true"]
    x_est = data["x_est"]
    z = data["z"]
    u = data["u_cmd"]

    goal = np.array(cfg["goal"], dtype=float)

    pos_true = x_true[:, 0:2]
    pos_est = x_est[:, 0:2]
    pos_meas = z[:, 0:2]

    final_distance_to_goal = np.linalg.norm(pos_true[-1] - goal)

    path_length = np.sum(
        np.linalg.norm(np.diff(pos_true, axis=0), axis=1)
    )

    control_energy = np.sum(np.sum(u**2, axis=1)) * cfg["dt"]

    if len(u) > 1:
        control_smoothness = np.sum(
            np.linalg.norm(np.diff(u, axis=0), axis=1)**2
        )
    else:
        control_smoothness = 0.0

    pos_meas_rmse = np.sqrt(
        np.mean(np.sum((pos_meas - pos_true)**2, axis=1))
    )

    pos_est_rmse = np.sqrt(
        np.mean(np.sum((pos_est - pos_true)**2, axis=1))
    )

    theta_error = np.array([
        wrap_angle(x_est[i, 2] - x_true[i, 2])
        for i in range(len(x_true))
    ])

    theta_est_rmse = np.sqrt(np.mean(theta_error**2))

    min_h_true = np.min(data["h_true"])

    entered_unsafe_zone = min_h_true < 0.0

    min_distance_to_obstacles = []

    for obs in cfg["obstacles"]:
        obs_center = np.array(obs["center"], dtype=float)

        d = np.linalg.norm(pos_true - obs_center, axis=1)

        min_distance_to_obstacles.append(np.min(d))

    min_distance_to_obstacles = np.array(min_distance_to_obstacles)

    max_clf_value = np.max(data["clf_value"])
    clf_violation = max(0.0, max_clf_value)

    min_cbf_value = np.min(data["cbf_values"])
    cbf_violation = max(0.0, -min_cbf_value)

    return {
        "mode": data["mode"],
        "final_distance_to_goal": final_distance_to_goal,
        "path_length": path_length,
        "control_energy": control_energy,
        "control_smoothness": control_smoothness,
        "position_measurement_rmse": pos_meas_rmse,
        "position_estimation_rmse": pos_est_rmse,
        "heading_estimation_rmse": theta_est_rmse,
        "min_h_true": min_h_true,
        "entered_unsafe_zone": entered_unsafe_zone,
        "min_distance_to_obstacles": min_distance_to_obstacles,
        "max_clf_value": max_clf_value,
        "clf_violation": clf_violation,
        "min_cbf_value": min_cbf_value,
        "cbf_violation": cbf_violation,
        "max_delta": np.max(data["delta"]),
    }
