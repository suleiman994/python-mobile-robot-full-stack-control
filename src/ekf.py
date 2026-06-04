import numpy as np

from src.robot_model import (
    unicycle_motion,
    jacobian_F,
    process_noise_Q,
    measurement_model,
    wrap_angle,
)


class EKFLocalization:
    """
    Extended Kalman Filter for nonlinear unicycle mobile robot localization.

    State:
        x = [px, py, theta]

    Control:
        u = [v, omega]

    Measurement:
        z = [px_noisy, py_noisy, theta_noisy]
    """

    def __init__(self, x0, P0, R, sigma_v, sigma_omega, dt):
        self.x = x0.copy()
        self.P = P0.copy()
        self.R = R.copy()

        self.sigma_v = sigma_v
        self.sigma_omega = sigma_omega
        self.dt = dt

        self.I = np.eye(3)

    def predict(self, u):
        F = jacobian_F(self.x, u, self.dt)

        Q = process_noise_Q(
            x=self.x,
            dt=self.dt,
            sigma_v=self.sigma_v,
            sigma_omega=self.sigma_omega
        )

        self.x = unicycle_motion(self.x, u, self.dt)

        self.P = F @ self.P @ F.T + Q

        return self.x.copy()

    def update(self, z):
        H = np.eye(3)

        z_pred = measurement_model(self.x)

        innovation = z - z_pred
        innovation[2] = wrap_angle(innovation[2])

        S = H @ self.P @ H.T + self.R

        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ innovation
        self.x[2] = wrap_angle(self.x[2])

        # Joseph form
        KH = K @ H
        self.P = (self.I - KH) @ self.P @ (self.I - KH).T + K @ self.R @ K.T

        return self.x.copy(), innovation.copy(), K.copy()
