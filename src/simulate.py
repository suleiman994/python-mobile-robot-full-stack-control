import numpy as np

from src.robot_model import unicycle_motion, wrap_angle
from src.ekf import EKFLocalization
from src.clf_cbf_qp import (
    nominal_virtual_controller,
    clf_cbf_qp_controller,
    virtual_velocity_to_unicycle,
    barrier_function,
    lyapunov_function,
)


def make_noisy_measurement(x_true, cfg):
    z = np.array([
        x_true[0] + np.random.normal(0.0, cfg["sigma_pos"]),
        x_true[1] + np.random.normal(0.0, cfg["sigma_pos"]),
        wrap_angle(x_true[2] + np.random.normal(0.0, cfg["sigma_theta"]))
    ])

    return z


def simulate(mode, cfg):
    """
    Modes:
        nominal_noisy:
            Uses noisy measurement directly.
            No EKF.
            No CLF-CBF-QP.

        ekf_nominal:
            Uses EKF estimate.
            Nominal controller only.
            No safety guarantee.

        full_stack:
            Uses EKF estimate.
            Uses CLF-CBF-QP safety/stability layer.
    """

    np.random.seed(cfg["seed"])

    dt = cfg["dt"]
    n_steps = int(cfg["sim_time"] / dt)

    goal = np.array(cfg["goal"], dtype=float)

    x_true = np.array([
        cfg["start"][0],
        cfg["start"][1],
        cfg["start_theta"]
    ], dtype=float)

    # EKF initial estimate intentionally has error
    x0_hat = np.array([
        cfg["start"][0] + 0.30,
        cfg["start"][1] - 0.20,
        wrap_angle(cfg["start_theta"] + np.deg2rad(8.0))
    ])

    P0 = np.diag([
        1.0,
        1.0,
        np.deg2rad(20.0)**2
    ])

    R = np.diag([
        cfg["sigma_pos"]**2,
        cfg["sigma_pos"]**2,
        cfg["sigma_theta"]**2
    ])

    ekf = EKFLocalization(
        x0=x0_hat,
        P0=P0,
        R=R,
        sigma_v=cfg["sigma_v"],
        sigma_omega=cfg["sigma_omega"],
        dt=dt
    )

    prev_u_cmd = np.array([0.0, 0.0])

    t_log = []
    x_true_log = []
    x_est_log = []
    z_log = []
    u_cmd_log = []
    u_xy_log = []
    u_nom_log = []
    V_log = []
    h_true_log = []
    h_est_log = []
    clf_log = []
    cbf_log = []
    delta_log = []
    correction_log = []
    heading_error_log = []

    for k in range(n_steps):
        t = k * dt

        # Measurement
        z = make_noisy_measurement(x_true, cfg)

        # ------------------------------------------------------------
        # State used by controller
        # ------------------------------------------------------------
        if mode == "nominal_noisy":
            x_ctrl = z.copy()

        elif mode in ["ekf_nominal", "full_stack"]:
            ekf.predict(prev_u_cmd)
            x_hat, innovation, K = ekf.update(z)
            x_ctrl = x_hat.copy()

        else:
            raise ValueError("Unknown mode")

        p_ctrl = x_ctrl[0:2]
        theta_ctrl = x_ctrl[2]

        # ------------------------------------------------------------
        # Virtual x-y control layer
        # ------------------------------------------------------------
        if mode == "full_stack":
            result = clf_cbf_qp_controller(
                position=p_ctrl,
                goal=goal,
                obstacles=cfg["obstacles"],
                cfg=cfg
            )

            u_xy = result["u_xy"]
            u_nom = result["u_nom"]
            V = result["V"]
            h_est_values = result["h_values"]
            clf_value = result["clf_value"]
            cbf_values = result["cbf_values"]
            delta = result["delta"]
            correction_norm = result["correction_norm"]

        else:
            u_xy = nominal_virtual_controller(
                position=p_ctrl,
                goal=goal,
                obstacles=cfg["obstacles"],
                cfg=cfg
            )

            u_nom = u_xy.copy()

            V = lyapunov_function(p_ctrl, goal)

            h_est_values = []
            cbf_values = []

            for obs in cfg["obstacles"]:
                obs_center = np.array(obs["center"], dtype=float)
                safe_radius = obs["radius"] + cfg["safe_margin"]

                h_est = barrier_function(p_ctrl, obs_center, safe_radius)
                h_est_values.append(h_est)

                rel = p_ctrl - obs_center
                cbf_value = 2.0 * rel @ u_xy + cfg["alpha"] * h_est
                cbf_values.append(cbf_value)

            h_est_values = np.array(h_est_values)
            cbf_values = np.array(cbf_values)

            error = p_ctrl - goal
            clf_value = error @ u_xy + cfg["clf_rate"] * V

            delta = 0.0
            correction_norm = 0.0

        # ------------------------------------------------------------
        # Convert virtual velocity to unicycle command
        # ------------------------------------------------------------
        u_cmd, heading_error = virtual_velocity_to_unicycle(
            u_xy=u_xy,
            theta=theta_ctrl,
            cfg=cfg
        )

        # True robot control has small execution noise
        u_true = np.array([
            u_cmd[0] + np.random.normal(0.0, cfg["sigma_v"]),
            u_cmd[1] + np.random.normal(0.0, cfg["sigma_omega"])
        ])

        # Propagate true nonlinear robot
        x_true = unicycle_motion(x_true, u_true, dt)

        prev_u_cmd = u_cmd.copy()

        # True barrier values
        h_true_values = []

        for obs in cfg["obstacles"]:
            obs_center = np.array(obs["center"], dtype=float)
            safe_radius = obs["radius"] + cfg["safe_margin"]

            h_true = barrier_function(x_true[0:2], obs_center, safe_radius)
            h_true_values.append(h_true)

        # Logs
        t_log.append(t)
        x_true_log.append(x_true.copy())
        x_est_log.append(x_ctrl.copy())
        z_log.append(z.copy())
        u_cmd_log.append(u_cmd.copy())
        u_xy_log.append(u_xy.copy())
        u_nom_log.append(u_nom.copy())
        V_log.append(V)
        h_true_log.append(np.array(h_true_values))
        h_est_log.append(np.array(h_est_values))
        clf_log.append(clf_value)
        cbf_log.append(np.array(cbf_values))
        delta_log.append(delta)
        correction_log.append(correction_norm)
        heading_error_log.append(heading_error)

    data = {
        "mode": mode,
        "t": np.array(t_log),
        "x_true": np.array(x_true_log),
        "x_est": np.array(x_est_log),
        "z": np.array(z_log),
        "u_cmd": np.array(u_cmd_log),
        "u_xy": np.array(u_xy_log),
        "u_nom": np.array(u_nom_log),
        "V": np.array(V_log),
        "h_true": np.array(h_true_log),
        "h_est": np.array(h_est_log),
        "clf_value": np.array(clf_log),
        "cbf_values": np.array(cbf_log),
        "delta": np.array(delta_log),
        "correction_norm": np.array(correction_log),
        "heading_error": np.array(heading_error_log),
    }

    return data
