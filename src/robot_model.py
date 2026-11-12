"""
robot_model.py
Kinodynamic and Dynamic Tire-Slip Models of an ISO 3691-4 Car-Like Autonomous Ground Vehicle (AGV)
with Ackermann Steering.
"""

import numpy as np


class AckermannRobot:
    """
    5-State Kinematic Bicycle Model for Car-like Mobile Robot (Ackermann Steering)
    State: [x, y, theta, v, delta]
    Control inputs: [a (acceleration), omega_steer (steering rate)]
    """
    def __init__(self,
                 wheelbase: float = 1.2,
                 width: float = 0.8,
                 length: float = 1.6,
                 front_overhang: float = 0.20,
                 rear_overhang: float = 0.20,
                 max_steer: float = np.deg2rad(35.0),
                 max_steer_rate: float = np.deg2rad(45.0),
                 max_speed: float = 1.25,
                 min_speed: float = 0.0,
                 max_accel: float = 1.0,
                 dt: float = 0.05):
        self.L = wheelbase
        self.width = width
        self.length = length
        self.Lf = front_overhang
        self.Lr = rear_overhang
        self.r_body = float(np.sqrt((self.L / 4.0) ** 2 + (self.width / 2.0) ** 2))  # 0.50 m exact 3-disc enclosure
        self.max_steer = max_steer
        self.max_steer_rate = max_steer_rate
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.max_accel = max_accel
        self.dt = dt

        # State: x (m), y (m), theta (rad), v (m/s), delta (rad)
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.v = 0.0
        self.delta = 0.0

        # Trajectory history
        self.history = []

    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0, v: float = 0.0, delta: float = 0.0):
        self.x = x
        self.y = y
        self.theta = theta
        self.v = v
        self.delta = delta
        self.history = [(self.x, self.y, self.theta, self.v, self.delta)]

    def state(self):
        return np.array([self.x, self.y, self.theta, self.v, self.delta])

    def position(self):
        return np.array([self.x, self.y])

    def curvature(self):
        return np.tan(self.delta) / self.L

    def step(self, target_v: float, target_steer: float):
        """
        Execute one control step under kinodynamic limits.
        """
        accel = np.clip((target_v - self.v) / self.dt, -self.max_accel, self.max_accel)
        self.v = np.clip(self.v + accel * self.dt, self.min_speed, self.max_speed)

        target_steer = np.clip(target_steer, -self.max_steer, self.max_steer)
        steer_rate = np.clip((target_steer - self.delta) / self.dt, -self.max_steer_rate, self.max_steer_rate)
        self.delta = np.clip(self.delta + steer_rate * self.dt, -self.max_steer, self.max_steer)

        theta_dot = (self.v / self.L) * np.tan(self.delta)

        self.x += self.v * np.cos(self.theta + 0.5 * theta_dot * self.dt) * self.dt
        self.y += self.v * np.sin(self.theta + 0.5 * theta_dot * self.dt) * self.dt
        self.theta += theta_dot * self.dt
        self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi

        self.history.append((self.x, self.y, self.theta, self.v, self.delta))
        return self.state()

    def get_footprint(self, x=None, y=None, theta=None):
        """
        Return the 4 corners of the robot's oriented bounding box.
        """
        if x is None:
            x, y, theta = self.x, self.y, self.theta

        dx_f = self.L + self.Lf
        dx_r = -self.Lr
        dy = self.width / 2.0

        corners_body = np.array([
            [dx_f, dy],
            [dx_f, -dy],
            [dx_r, -dy],
            [dx_r, dy]
        ])

        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        rotated = (R @ corners_body.T).T
        corners_world = rotated + np.array([x, y])
        return corners_world


class DynamicAckermannRobot(AckermannRobot):
    """
    7-State Dynamic Bicycle Plant with Saturated Tire Cornering Stiffness, Friction Circle,
    Yaw Inertia, and First-Order Drive/Steering Servo Lags.
    Used to validate closed-loop dynamic feasibility without modifying controller gains.
    Internal states: [x_cg, y_cg, theta, v_x, v_y, r_yaw, delta]
    Exposed interface matches AckermannRobot: (x, y) at rear axle, theta, v=v_x, delta.
    """
    def __init__(self,
                 mass: float = 380.0,
                 yaw_inertia: float = 100.0,
                 c_alpha_f: float = 18000.0,
                 c_alpha_r: float = 18000.0,
                 mu_friction: float = 0.55,
                 tau_v: float = 0.08,
                 tau_delta: float = 0.06,
                 substeps: int = 25,
                 **kwargs):
        super().__init__(**kwargs)
        self.mass = mass
        self.Iz = yaw_inertia
        self.lf = 0.5 * self.L
        self.lr = 0.5 * self.L
        self.caf = c_alpha_f
        self.car = c_alpha_r
        self.mu = mu_friction
        self.tau_v = tau_v
        self.tau_delta = tau_delta
        self.substeps = substeps

        self.vy = 0.0
        self.r_yaw = 0.0
        self.x_cg = 0.0
        self.y_cg = 0.0
        self.dyn_history = []  # records (beta_rad, a_lat_mps2, r_yaw)

    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0, v: float = 0.0, delta: float = 0.0):
        super().reset(x=x, y=y, theta=theta, v=v, delta=delta)
        self.vy = 0.0
        self.r_yaw = 0.0
        self.x_cg = x + self.lr * np.cos(theta)
        self.y_cg = y + self.lr * np.sin(theta)
        self.dyn_history = [(0.0, 0.0, 0.0)]

    def step(self, target_v: float, target_steer: float):
        h = self.dt / float(self.substeps)
        target_v = float(np.clip(target_v, self.min_speed, self.max_speed))
        target_steer = float(np.clip(target_steer, -self.max_steer, self.max_steer))
        fz_axle = 0.5 * self.mass * 9.81
        f_lat_max = self.mu * fz_axle

        a_lat_last = 0.0
        slip_max_step = 0.0
        for _ in range(self.substeps):
            # First-order drivetrain and steering servo lag with rate & position saturation
            a_cmd = np.clip((target_v - self.v) / max(self.tau_v, h), -self.max_accel, self.max_accel)
            self.v = float(np.clip(self.v + a_cmd * h, self.min_speed, self.max_speed))

            w_cmd = np.clip((target_steer - self.delta) / max(self.tau_delta, h),
                            -self.max_steer_rate, self.max_steer_rate)
            self.delta = float(np.clip(self.delta + w_cmd * h, -self.max_steer, self.max_steer))

            # Smooth low-speed kinematic-to-dynamic blending to avoid 1/v_x tire-slip singularity near standstill
            w_dyn = float(np.clip((self.v - 0.08) / 0.17, 0.0, 1.0))
            vx_eff = max(self.v, 0.20)

            alpha_f = self.delta - np.arctan2(self.vy + self.lf * self.r_yaw, vx_eff)
            alpha_r = -np.arctan2(self.vy - self.lr * self.r_yaw, vx_eff)
            slip_max_step = max(slip_max_step, float(w_dyn * max(abs(alpha_f), abs(alpha_r))))

            fyf = float(np.clip(self.caf * alpha_f, -f_lat_max, f_lat_max))
            fyr = float(np.clip(self.car * alpha_r, -f_lat_max, f_lat_max))

            vy_dot_dyn = (fyf * np.cos(self.delta) + fyr) / self.mass - self.v * self.r_yaw
            r_dot_dyn = (self.lf * fyf * np.cos(self.delta) - self.lr * fyr) / self.Iz

            r_kin = (self.v / self.L) * np.tan(self.delta)
            vy_kin = self.lr * r_kin

            self.vy = w_dyn * (self.vy + vy_dot_dyn * h) + (1.0 - w_dyn) * vy_kin
            self.r_yaw = w_dyn * (self.r_yaw + r_dot_dyn * h) + (1.0 - w_dyn) * r_kin

            a_lat_last = w_dyn * ((fyf * np.cos(self.delta) + fyr) / self.mass) + (1.0 - w_dyn) * (self.v * r_kin)

            ct, st = np.cos(self.theta), np.sin(self.theta)
            self.x_cg += (self.v * ct - self.vy * st) * h
            self.y_cg += (self.v * st + self.vy * ct) * h
            self.theta = (self.theta + self.r_yaw * h + np.pi) % (2.0 * np.pi) - np.pi

        # Project CG back to rear-axle reference point c_1 = (x, y)
        self.x = float(self.x_cg - self.lr * np.cos(self.theta))
        self.y = float(self.y_cg - self.lr * np.sin(self.theta))

        self.history.append((self.x, self.y, self.theta, self.v, self.delta))
        self.dyn_history.append((float(slip_max_step), float(a_lat_last), float(self.r_yaw)))
        return self.state()
