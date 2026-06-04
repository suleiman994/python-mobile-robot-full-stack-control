# Python Mobile Robot Full Stack Control

<p align="center">
  <img src="results/mobile_robot_full_stack_animation.gif" width="700">
</p>

This project demonstrates a full autonomous mobile robot control stack using Python.

The stack combines:

```text
EKF Localization
CLF Goal Convergence
CBF Obstacle Safety
QP-Based Safe Control
Nonlinear Unicycle Mobile Robot Dynamics
```

The robot moves from a start position to a goal while using noisy sensor measurements and avoiding multiple circular obstacles.

---

## Project Idea

The full pipeline is:

```text
Noisy sensors
      ↓
Extended Kalman Filter
      ↓
Estimated robot state
      ↓
Nominal go-to-goal controller
      ↓
CLF-CBF-QP safety and stability filter
      ↓
Unicycle mobile robot
      ↓
Trajectory, metrics, plots, and animation
```

The goal is to show how estimation and safe control can be combined in one complete mobile robot navigation stack.

---

## Robot Model

The robot is modeled as a nonlinear unicycle mobile robot.

The state is:

```text
x = [px, py, theta]
```

where:

* `px` is the x-position
* `py` is the y-position
* `theta` is the robot heading angle

The control input is:

```text
u = [v, omega]
```

where:

* `v` is the linear velocity
* `omega` is the angular velocity

The nonlinear dynamics are:

```text
x_dot     = v*cos(theta)
y_dot     = v*sin(theta)
theta_dot = omega
```

---

## EKF Localization

The robot receives noisy measurements:

```text
z = [px_noisy, py_noisy, theta_noisy]
```

The Extended Kalman Filter estimates the robot state:

```text
x_hat = [px_hat, py_hat, theta_hat]
```

The EKF is needed because the unicycle robot model is nonlinear due to:

```text
cos(theta)
sin(theta)
```

---

## Nominal Controller

The nominal controller tries to move the robot toward the goal.

It produces a virtual planar velocity:

```text
u_nom = [ux, uy]
```

This controller helps the robot move toward the goal, but it does not guarantee obstacle safety.

---

## CLF: Goal Convergence

The Control Lyapunov Function is used to drive the robot toward the goal.

The position error is:

```text
e = p - goal
```

The Lyapunov function is:

```text
V = 1/2 * e^T e
```

The CLF constraint is:

```text
e^T u <= -cV + delta
```

This encourages the robot to move toward the goal.

The relaxation variable `delta` allows the goal convergence constraint to become soft when it conflicts with safety.

---

## CBF: Obstacle Safety

The Control Barrier Function is used to keep the robot away from obstacles.

For each circular obstacle:

```text
h(p) = ||p - p_obs||^2 - r_safe^2
```

Safety means:

```text
h(p) >= 0
```

The CBF condition is:

```text
h_dot + alpha*h >= 0
```

For the virtual single-integrator layer:

```text
p_dot = u
```

the CBF constraint becomes:

```text
2*(p - p_obs)^T u + alpha*h >= 0
```

This prevents the robot from entering unsafe obstacle regions.

---

## CLF-CBF-QP Controller

The CLF-CBF-QP solves:

```text
minimize ||u - u_nom||^2 + w_delta * delta^2

subject to:

CLF:
e^T u <= -cV + delta

CBF:
2*(p - p_obs)^T u + alpha*h >= 0

delta >= 0
```

The CBF constraints are hard safety constraints.

The CLF constraint is softened using `delta`, because safety has priority over reaching the goal quickly.

---

## Virtual Velocity to Unicycle Control

The CLF-CBF-QP produces a safe planar velocity:

```text
u_safe = [ux, uy]
```

This is converted to unicycle commands:

```text
desired_heading = atan2(uy, ux)
heading_error = desired_heading - theta_hat

v = ||u_safe|| * cos(heading_error)
omega = k_theta * heading_error
```

The unicycle robot then follows the safe velocity direction.

---

## Compared Modes

This project compares three modes.

### 1. nominal_noisy

Uses noisy measurements directly.

No EKF.

No safety filter.

### 2. ekf_nominal

Uses EKF localization.

Uses the nominal go-to-goal controller.

No CBF safety guarantee.

### 3. full_stack

Uses:

```text
EKF + CLF-CBF-QP + Unicycle Control
```

This is the complete safe navigation stack.

---

## Example Results

```text
Mode: nominal_noisy
Final distance to goal: 0.0326 m
Position estimation RMSE: 0.2063 m
Control smoothness: 3974.5193
Entered unsafe zone: True

Mode: ekf_nominal
Final distance to goal: 0.0342 m
Position estimation RMSE: 0.0323 m
Control smoothness: 120.9241
Entered unsafe zone: True

Mode: full_stack
Final distance to goal: 0.0333 m
Position estimation RMSE: 0.0342 m
Entered unsafe zone: False
CLF violation: 0.00000000
CBF violation: 0.00000000
```

The results show that EKF improves state estimation, while CLF-CBF-QP provides safe goal-directed navigation.

---

## Main Conclusion

The nominal noisy controller reaches the goal but is unstable and unsafe.

The EKF nominal controller improves estimation and smoothness but still has no safety guarantee.

The full stack reaches the goal while avoiding obstacles and satisfying both CLF and CBF constraints.

```text
EKF = localization
CLF = convergence
CBF = safety
QP  = constraint-based control selection
```

---

## Output Files

The simulation generates:

```text
results/trajectory_comparison.png
results/ekf_localization.png
results/distance_to_goal.png
results/distance_to_obstacles.png
results/barrier_functions.png
results/control_inputs.png
results/clf_constraint.png
results/cbf_constraint.png
results/mobile_robot_full_stack_animation.gif
```

---

## Project Structure

```text
python-mobile-robot-full-stack-control/
│
├── README.md
├── requirements.txt
├── main.py
│
├── src/
│   ├── robot_model.py
│   ├── ekf.py
│   ├── qp_solver.py
│   ├── clf_cbf_qp.py
│   ├── simulate.py
│   ├── metrics.py
│   └── plot_results.py
│
└── results/
    ├── trajectory_comparison.png
    ├── ekf_localization.png
    ├── distance_to_goal.png
    ├── distance_to_obstacles.png
    ├── barrier_functions.png
    ├── control_inputs.png
    ├── clf_constraint.png
    ├── cbf_constraint.png
    └── mobile_robot_full_stack_animation.gif
```

---

## How to Run

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the simulation:

```bash
python main.py
```

---

## Requirements

* Python 3
* NumPy
* Matplotlib
* Pillow

---

## Key Takeaway

This project demonstrates a complete mobile robot safe navigation stack.

```text
Noisy sensors are handled by EKF.
Goal convergence is handled by CLF.
Obstacle safety is handled by CBF.
QP combines the control constraints.
The unicycle model makes the robot nonlinear.
```

The full stack achieves goal reaching and obstacle avoidance under noisy sensing.

---

## Author

Suleiman Diabat
