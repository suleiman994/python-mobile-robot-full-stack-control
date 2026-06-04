import numpy as np


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def unicycle_motion(x, u, dt):
    """
    Nonlinear unicycle mobile robot.

    State:
        x = [px, py, theta]

    Control:
        u = [v, omega]
    """

    px, py, theta = x
    v, omega = u

    x_next = np.array([
        px + v * np.cos(theta) * dt,
        py + v * np.sin(theta) * dt,
        wrap_angle(theta + omega * dt)
    ])

    return x_next


def jacobian_F(x, u, dt):
    """
    Jacobian of unicycle motion model with respect to state.
    """

    _, _, theta = x
    v, _ = u

    F = np.array([
        [1.0, 0.0, -v * np.sin(theta) * dt],
        [0.0, 1.0,  v * np.cos(theta) * dt],
        [0.0, 0.0,  1.0]
    ])

    return F


def process_noise_Q(x, dt, sigma_v, sigma_omega):
    """
    Process noise caused by uncertainty in v and omega.
    """

    _, _, theta = x

    G = np.array([
        [np.cos(theta) * dt, 0.0],
        [np.sin(theta) * dt, 0.0],
        [0.0, dt]
    ])

    M = np.diag([
        sigma_v**2,
        sigma_omega**2
    ])

    Q = G @ M @ G.T

    return Q


def measurement_model(x):
    """
    Measurement:
        z = [px, py, theta]
    """

    return x.copy()
