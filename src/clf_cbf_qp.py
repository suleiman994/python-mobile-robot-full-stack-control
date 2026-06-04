import numpy as np

from src.qp_solver import solve_weighted_qp_active_set
from src.robot_model import wrap_angle


def lyapunov_function(position, goal):
    """
    V = 1/2 * ||p - goal||^2
    """

    error = position - goal
    return 0.5 * error @ error


def barrier_function(position, obstacle_center, safe_radius):
    """
    h(p) = ||p - p_obs||^2 - r_safe^2
    """

    rel = position - obstacle_center
    return rel @ rel - safe_radius**2


def nominal_virtual_controller(position, goal, obstacles, cfg):
    """
    P-like go-to-goal virtual velocity controller.

    This gives:
        u_nom = [ux, uy]

    It is not safe by itself.
    """

    k_goal = cfg["k_goal"]
    swirl_gain = cfg["swirl_gain"]
    swirl_sigma = cfg["swirl_sigma"]

    u = k_goal * (goal - position)

    # Small tangential component near obstacles.
    # This helps the robot move around the obstacle instead of getting stuck.
    for obs in obstacles:
        obs_center = np.array(obs["center"], dtype=float)
        safe_radius = obs["radius"] + cfg["safe_margin"]

        rel = position - obs_center
        dist = np.linalg.norm(rel)

        if dist > 1e-9:
            tangent = np.array([-rel[1], rel[0]]) / dist
        else:
            tangent = np.array([0.0, 1.0])

        distance_from_boundary = max(dist - safe_radius, 0.0)

        weight = np.exp(
            -(distance_from_boundary**2) / (2.0 * swirl_sigma**2)
        )

        u = u + swirl_gain * weight * tangent

    norm_u = np.linalg.norm(u)

    if norm_u > cfg["max_virtual_speed"]:
        u = u / norm_u * cfg["max_virtual_speed"]

    return u


def clf_cbf_qp_controller(position, goal, obstacles, cfg):
    """
    CLF-CBF-QP in the virtual single-integrator layer.

    Virtual dynamics:
        p_dot = u_xy

    Decision variable:
        z = [ux, uy, delta]

    QP:
        minimize ||u - u_nom||^2 + w_delta*delta^2

        subject to:

        CLF:
            e^T u <= -cV + delta

        CBF for every obstacle:
            2*(p - p_obs)^T u + alpha*h >= 0

        delta >= 0
    """

    u_nom = nominal_virtual_controller(
        position=position,
        goal=goal,
        obstacles=obstacles,
        cfg=cfg
    )

    error = position - goal
    V = lyapunov_function(position, goal)

    z0 = np.array([u_nom[0], u_nom[1], 0.0])
    W = np.diag([1.0, 1.0, cfg["w_delta"]])

    A_list = []
    b_list = []

    # CLF:
    # error^T u <= -cV + delta
    # error^T u - delta <= -cV
    A_clf = np.array([error[0], error[1], -1.0])
    b_clf = -cfg["clf_rate"] * V

    A_list.append(A_clf)
    b_list.append(b_clf)

    # CBF constraints for all obstacles
    h_values = []
    cbf_values_nominal = []

    for obs in obstacles:
        obs_center = np.array(obs["center"], dtype=float)
        safe_radius = obs["radius"] + cfg["safe_margin"]

        rel = position - obs_center
        h = barrier_function(position, obs_center, safe_radius)

        h_values.append(h)

        # CBF:
        # 2*rel^T u + alpha*h >= 0
        # -2*rel^T u <= alpha*h
        A_cbf = np.array([-2.0 * rel[0], -2.0 * rel[1], 0.0])
        b_cbf = cfg["alpha"] * h

        A_list.append(A_cbf)
        b_list.append(b_cbf)

        cbf_nom = 2.0 * rel @ u_nom + cfg["alpha"] * h
        cbf_values_nominal.append(cbf_nom)

    # delta >= 0
    # -delta <= 0
    A_delta = np.array([0.0, 0.0, -1.0])
    b_delta = 0.0

    A_list.append(A_delta)
    b_list.append(b_delta)

    A = np.vstack(A_list)
    b = np.array(b_list)

    z = solve_weighted_qp_active_set(z0, W, A, b)

    u_safe = z[:2]
    delta = z[2]

    clf_value = error @ u_safe + cfg["clf_rate"] * V - delta

    cbf_values = []

    for obs in obstacles:
        obs_center = np.array(obs["center"], dtype=float)
        safe_radius = obs["radius"] + cfg["safe_margin"]

        rel = position - obs_center
        h = barrier_function(position, obs_center, safe_radius)

        cbf_value = 2.0 * rel @ u_safe + cfg["alpha"] * h

        cbf_values.append(cbf_value)

    return {
        "u_xy": u_safe,
        "u_nom": u_nom,
        "V": V,
        "h_values": np.array(h_values),
        "clf_value": clf_value,
        "cbf_values": np.array(cbf_values),
        "delta": delta,
        "correction_norm": np.linalg.norm(u_safe - u_nom),
    }


def virtual_velocity_to_unicycle(u_xy, theta, cfg):
    """
    Convert safe virtual velocity [ux, uy] into unicycle commands [v, omega].

    u_xy tells where the robot should move in x-y plane.

    The unicycle robot cannot instantly move sideways, so we compute:
        desired_heading = atan2(uy, ux)
        heading_error = desired_heading - theta

        v = ||u_xy|| * cos(heading_error)
        omega = k_theta * heading_error
    """

    speed = np.linalg.norm(u_xy)

    if speed < 1e-9:
        return np.array([0.0, 0.0]), 0.0

    desired_heading = np.arctan2(u_xy[1], u_xy[0])

    heading_error = wrap_angle(desired_heading - theta)

    v = speed * np.cos(heading_error)
    omega = cfg["k_theta"] * heading_error

    v = np.clip(v, -cfg["max_v"], cfg["max_v"])
    omega = np.clip(omega, -cfg["max_omega"], cfg["max_omega"])

    return np.array([v, omega]), heading_error
