"""
sota_planners.py
State-of-the-Art Non-APF Local Planning Baselines for Ackermann AGVs:
1. Vectorized Ackermann Dynamic Window Approach (Ackermann DWA, Fox et al., 1997)
2. Affine Control Barrier Function Quadratic Program (Ackermann CBF-QP, Ames et al., 2019)
3. Constrained Nonlinear Model Predictive Control (Ackermann NMPC via SLSQP, Falcone et al., 2007)

All planners enforce the exact same 3-disc vehicle footprint enclosure (r_body = 0.50 m,
L = 1.20 m, W_v = 0.80 m, L_f = L_r = 0.20 m) and ISO 3691-4:2023 actuation bounds.
"""

import numpy as np
from scipy.optimize import minimize
from typing import Tuple


class VectorizedAckermannDWA:
    """
    NumPy-vectorized Dynamic Window Approach adapted to non-holonomic Ackermann kinematics.
    """
    def __init__(self,
                 wheelbase: float = 1.20,
                 width: float = 0.80,
                 r_body: float = 0.50,
                 v_max: float = 1.25,
                 v_min: float = 0.0,
                 a_max: float = 1.0,
                 delta_max: float = np.deg2rad(35.0),
                 delta_rate_max: float = np.deg2rad(45.0),
                 dt: float = 0.05,
                 predict_time: float = 2.0,
                 predict_dt: float = 0.10,
                 v_samples: int = 10,
                 delta_samples: int = 15,
                 w_heading: float = 0.28,
                 w_clearance: float = 0.42,
                 w_velocity: float = 0.30,
                 safety_margin: float = 0.05):
        self.L = wheelbase
        self.W_v = width
        self.r_body = r_body
        self.v_max = v_max
        self.v_min = v_min
        self.a_max = a_max
        self.delta_max = delta_max
        self.delta_rate_max = delta_rate_max
        self.dt = dt
        self.predict_time = predict_time
        self.predict_dt = predict_dt
        self.steps = int(round(predict_time / predict_dt))
        self.v_samples = v_samples
        self.delta_samples = delta_samples
        self.w_heading = w_heading
        self.w_clearance = w_clearance
        self.w_velocity = w_velocity
        self.safety_margin = safety_margin
        self.lambdas = np.array([0.0, 0.5, 1.0])

    def reset_memory(self):
        pass

    def plan(self, robot_state: np.ndarray, goal_pos: np.ndarray, obstacles: list) -> Tuple[float, float]:
        rx, ry, rtheta, rv, rdelta = robot_state
        p_f = np.array([rx + self.L * self.cos_s(rtheta), ry + self.L * self.sin_s(rtheta)])
        if np.hypot(goal_pos[0] - p_f[0], goal_pos[1] - p_f[1]) <= 0.35:
            return 0.0, 0.0

        v_low = max(self.v_min, rv - self.a_max * self.dt)
        v_high = min(self.v_max, rv + self.a_max * self.dt)
        d_low = max(-self.delta_max, rdelta - self.delta_rate_max * self.dt)
        d_high = min(self.delta_max, rdelta + self.delta_rate_max * self.dt)

        v_cands = np.linspace(max(0.08, v_low), max(0.08, v_high), self.v_samples)
        d_cands = np.linspace(d_low, d_high, self.delta_samples)
        VV, DD = np.meshgrid(v_cands, d_cands, indexing='ij')
        vc = VV.ravel()
        dc = DD.ravel()
        K = vc.size

        kappas = np.tan(dc) / self.L
        xs = np.full(K, rx, dtype=float)
        ys = np.full(K, ry, dtype=float)
        ths = np.full(K, rtheta, dtype=float)

        traj_x = np.empty((self.steps, K), dtype=float)
        traj_y = np.empty((self.steps, K), dtype=float)
        traj_th = np.empty((self.steps, K), dtype=float)

        for s in range(self.steps):
            dth = vc * kappas * self.predict_dt
            xs = xs + vc * np.cos(ths + 0.5 * dth) * self.predict_dt
            ys = ys + vc * np.sin(ths + 0.5 * dth) * self.predict_dt
            ths = ths + dth
            traj_x[s] = xs
            traj_y[s] = ys
            traj_th[s] = ths

        if len(obstacles) > 0:
            obs_xy = np.array([[o.x, o.y] for o in obstacles], dtype=float)
            obs_vxy = np.array([[o.vx, o.vy] for o in obstacles], dtype=float)
            obs_r = np.array([o.radius for o in obstacles], dtype=float)
            t_vec = (np.arange(1, self.steps + 1) * self.predict_dt)[:, None, None]
            obs_pred = obs_xy[None, :, :] + t_vec * obs_vxy[None, :, :]

            cos_th = np.cos(traj_th)
            sin_th = np.sin(traj_th)
            min_clear = np.full(K, np.inf, dtype=float)

            for lam in self.lambdas:
                cx = traj_x + lam * self.L * cos_th
                cy = traj_y + lam * self.L * sin_th
                dx = cx[:, :, None] - obs_pred[:, None, :, 0]
                dy = cy[:, :, None] - obs_pred[:, None, :, 1]
                dist = np.hypot(dx, dy) - (obs_r[None, None, :] + self.r_body + self.safety_margin)
                c_lam = np.min(dist, axis=(0, 2))
                min_clear = np.minimum(min_clear, c_lam)
        else:
            min_clear = np.full(K, 2.0, dtype=float)

        valid = min_clear > 0.0
        if not np.any(valid):
            return 0.0, float(rdelta)

        end_pf_x = traj_x[-1, valid] + self.L * np.cos(traj_th[-1, valid])
        end_pf_y = traj_y[-1, valid] + self.L * np.sin(traj_th[-1, valid])
        ang_g = np.arctan2(goal_pos[1] - end_pf_y, goal_pos[0] - end_pf_x)
        h_err = np.abs((ang_g - traj_th[-1, valid] + np.pi) % (2.0 * np.pi) - np.pi)

        h_score = 1.0 - (h_err / np.pi)
        c_score = np.minimum(min_clear[valid], 2.0) / 2.0
        v_score = vc[valid] / self.v_max

        total = self.w_heading * h_score + self.w_clearance * c_score + self.w_velocity * v_score
        best_idx = int(np.argmax(total))
        return float(vc[valid][best_idx]), float(dc[valid][best_idx])

    @staticmethod
    def cos_s(x: float) -> float:
        return float(np.cos(x))

    @staticmethod
    def sin_s(x: float) -> float:
        return float(np.sin(x))


class AckermannCBFQP:
    """
    Safety-Critical Control Barrier Function Quadratic Program (CBF-QP, Ames et al., 2019)
    for Non-Holonomic Ackermann AGVs using the exact affine input transformation
    (u_1, u_2) = (v, v * tan(delta)).
    """
    def __init__(self,
                 wheelbase: float = 1.20,
                 r_body: float = 0.50,
                 v_max: float = 1.25,
                 a_max: float = 1.0,
                 delta_max: float = np.deg2rad(35.0),
                 delta_rate_max: float = np.deg2rad(45.0),
                 dt: float = 0.05,
                 gamma_cbf: float = 1.65,
                 safety_margin: float = 0.14,
                 active_horizon: float = 2.60):
        self.L = wheelbase
        self.r_body = r_body
        self.v_max = v_max
        self.a_max = a_max
        self.delta_max = delta_max
        self.delta_rate_max = delta_rate_max
        self.dt = dt
        self.gamma_cbf = gamma_cbf
        self.safety_margin = safety_margin
        self.active_horizon = active_horizon
        self.lambdas = (0.0, 0.5, 1.0)

    def reset_memory(self):
        pass

    def plan(self, robot_state: np.ndarray, goal_pos: np.ndarray, obstacles: list) -> Tuple[float, float]:
        rx, ry, rth, rv, rdelta = robot_state
        ct, st = float(np.cos(rth)), float(np.sin(rth))
        u_th = np.array([ct, st])
        u_perp = np.array([-st, ct])
        c1 = np.array([rx, ry])
        p_f = c1 + self.L * u_th

        vec_g = goal_pos - p_f
        d_g = float(np.hypot(vec_g[0], vec_g[1]))
        if d_g <= 0.35:
            return 0.0, 0.0

        # Nominal goal-seeking pure-pursuit reference (v_nom, delta_nom)
        psi_g = float(np.arctan2(vec_g[1], vec_g[0]))
        e_psi = (psi_g - rth + np.pi) % (2.0 * np.pi) - np.pi
        s_err = float(np.sin(e_psi)) if abs(e_psi) <= 0.5 * np.pi else (1.0 if e_psi >= 0.0 else -1.0)
        l_look = max(self.L, min(1.80, self.L + 0.45 * rv))
        delta_nom = float(np.clip(np.arctan2(2.0 * self.L * s_err, l_look), -self.delta_max, self.delta_max))
        v_nom = self.v_max * min(1.0, d_g / 1.80) * max(0.35, float(np.cos(0.5 * e_psi))) / (1.0 + 1.0 * abs(np.tan(delta_nom)) / self.L)
        u2_nom = v_nom * float(np.tan(delta_nom))

        # Dynamic-window rate-admissible step bounds
        v_low = max(0.0, rv - self.a_max * self.dt)
        v_high = min(self.v_max, rv + self.a_max * self.dt)
        d_low = max(-self.delta_max, rdelta - self.delta_rate_max * self.dt)
        d_high = min(self.delta_max, rdelta + self.delta_rate_max * self.dt)
        tan_low, tan_high = float(np.tan(d_low)), float(np.tan(d_high))

        # Build affine 3-disc signed-distance CBF inequalities:
        # h_ij = ||c_i - p_obs|| - r_safe => h_dot_ij = n_ij . (u1*u_th + lam*u2*u_perp - v_obs)
        A_rows = []
        b_vals = []
        discs = [c1 + lam * self.L * u_th for lam in self.lambdas]
        for obs in obstacles:
            po = np.array([obs.x, obs.y], dtype=float)
            if np.hypot(discs[1][0] - po[0], discs[1][1] - po[1]) > obs.radius + self.r_body + self.active_horizon:
                continue
            vo = np.array([obs.vx, obs.vy], dtype=float)
            r_safe = obs.radius + self.r_body + self.safety_margin
            for lam, ci in zip(self.lambdas, discs):
                diff = ci - po
                dist = float(np.hypot(diff[0], diff[1])) + 1e-6
                n_ij = diff / dist
                h_ij = dist - r_safe
                lam_eff = max(lam, 0.30)
                a1 = float(np.dot(n_ij, u_th))
                a2 = lam_eff * float(np.dot(n_ij, u_perp))
                b0 = -float(np.dot(n_ij, vo)) + self.gamma_cbf * h_ij
                A_rows.append((a1, a2))
                b_vals.append(b0)

        if not A_rows:
            return float(np.clip(v_nom, v_low, v_high)), float(np.clip(delta_nom, d_low, d_high))

        A_mat = np.array(A_rows, dtype=float)
        b_vec = np.array(b_vals, dtype=float)

        # Decision vector z = [u1, u2, zeta], prioritizing forward cruise retention so steering deflects laterally
        w_u1 = 3.2
        w_u2 = 0.45
        p_slack = 800.0

        def obj(z):
            du1 = z[0] - v_nom
            du2 = z[1] - u2_nom
            return 0.5 * (w_u1 * du1 * du1 + w_u2 * du2 * du2 + p_slack * z[2] * z[2])

        def jac(z):
            return np.array([w_u1 * (z[0] - v_nom), w_u2 * (z[1] - u2_nom), p_slack * z[2]])

        # Linear inequality constraints g(z) >= 0:
        # 1) A_mat @ [u1, u2] + zeta + b_vec >= 0
        # 2) u2 - tan_low * u1 >= 0
        # 3) tan_high * u1 - u2 >= 0
        M_cbf = np.hstack([A_mat, np.ones((A_mat.shape[0], 1))])
        M_steer = np.array([
            [-tan_low, 1.0, 0.0],
            [tan_high, -1.0, 0.0],
        ])
        M_all = np.vstack([M_cbf, M_steer])
        c_all = np.concatenate([b_vec, np.array([0.0, 0.0])])

        cons = {'type': 'ineq', 'fun': lambda z: M_all @ z + c_all, 'jac': lambda z: M_all}
        u1_init = float(np.clip(v_nom, v_low, v_high))
        u2_init = float(np.clip(u2_nom, tan_low * u1_init, tan_high * u1_init))
        z0 = np.array([u1_init, u2_init, 0.0])
        bounds = [(v_low, v_high), (-self.v_max * np.tan(self.delta_max), self.v_max * np.tan(self.delta_max)), (0.0, None)]

        res = minimize(obj, z0, jac=jac, method='SLSQP', bounds=bounds, constraints=cons,
                       options={'maxiter': 25, 'ftol': 1e-5, 'disp': False})
        if res.success and res.x is not None:
            u1_opt, u2_opt = float(res.x[0]), float(res.x[1])
        else:
            u1_opt, u2_opt = v_low, v_low * float(np.tan(rdelta))

        if u1_opt < 0.03:
            return 0.0, float(rdelta)
        delta_opt = float(np.clip(np.arctan2(u2_opt, u1_opt), d_low, d_high))
        return u1_opt, delta_opt


class AckermannNMPC:
    """
    Finite-Horizon Constrained Nonlinear Model Predictive Controller (SLSQP)
    for an Ackermann AGV with 3-disc enclosure obstacle penalty.
    """
    def __init__(self,
                 wheelbase: float = 1.20,
                 width: float = 0.80,
                 r_body: float = 0.50,
                 v_max: float = 1.25,
                 v_min: float = 0.0,
                 a_max: float = 1.0,
                 delta_max: float = np.deg2rad(35.0),
                 delta_rate_max: float = np.deg2rad(45.0),
                 mpc_dt: float = 0.10,
                 horizon_steps: int = 12,
                 q_goal: float = 1.8,
                 q_terminal: float = 5.0,
                 r_accel: float = 0.10,
                 r_steer_rate: float = 0.20,
                 w_obs: float = 35.0,
                 safety_margin: float = 0.15):
        self.L = wheelbase
        self.W_v = width
        self.r_body = r_body
        self.v_max = v_max
        self.v_min = v_min
        self.a_max = a_max
        self.delta_max = delta_max
        self.delta_rate_max = delta_rate_max
        self.dt = mpc_dt
        self.N = horizon_steps
        self.q_goal = q_goal
        self.q_terminal = q_terminal
        self.r_accel = r_accel
        self.r_steer_rate = r_steer_rate
        self.w_obs = w_obs
        self.safety_margin = safety_margin
        self.lambdas = np.array([0.0, 0.5, 1.0])
        self.u_prev = np.zeros(2 * self.N)

    def reset_memory(self):
        self.u_prev = np.zeros(2 * self.N)

    def plan(self, robot_state: np.ndarray, goal_pos: np.ndarray, obstacles: list) -> Tuple[float, float]:
        rx, ry, rtheta, rv, rdelta = robot_state
        p_f = np.array([rx + self.L * np.cos(rtheta), ry + self.L * np.sin(rtheta)])
        if np.hypot(goal_pos[0] - p_f[0], goal_pos[1] - p_f[1]) <= 0.35:
            return 0.0, 0.0

        bounds = [(-self.a_max, self.a_max), (-self.delta_rate_max, self.delta_rate_max)] * self.N
        if len(obstacles) > 0:
            obs_xy = np.array([[o.x, o.y] for o in obstacles], dtype=float)
            obs_vxy = np.array([[o.vx, o.vy] for o in obstacles], dtype=float)
            obs_r = np.array([o.radius for o in obstacles], dtype=float)
        else:
            obs_xy = None

        def cost_fn(u_seq):
            x, y, th, v, d = rx, ry, rtheta, rv, rdelta
            cost = 0.0
            for k in range(self.N):
                ak = u_seq[2 * k]
                wk = u_seq[2 * k + 1]
                v = np.clip(v + ak * self.dt, self.v_min, self.v_max)
                d = np.clip(d + wk * self.dt, -self.delta_max, self.delta_max)
                dth = (v / self.L) * np.tan(d) * self.dt
                x = x + v * np.cos(th + 0.5 * dth) * self.dt
                y = y + v * np.sin(th + 0.5 * dth) * self.dt
                th = th + dth

                ct, st = np.cos(th), np.sin(th)
                pfx = x + self.L * ct
                pfy = y + self.L * st
                cost += self.q_goal * ((pfx - goal_pos[0]) ** 2 + (pfy - goal_pos[1]) ** 2)
                cost += self.r_accel * (ak ** 2) + self.r_steer_rate * (wk ** 2)

                if obs_xy is not None:
                    tk = (k + 1) * self.dt
                    ox = obs_xy[:, 0] + tk * obs_vxy[:, 0]
                    oy = obs_xy[:, 1] + tk * obs_vxy[:, 1]
                    for lam in self.lambdas:
                        cx = x + lam * self.L * ct
                        cy = y + lam * self.L * st
                        clr = np.hypot(cx - ox, cy - oy) - (obs_r + self.r_body + self.safety_margin)
                        viol = clr[clr < 0.0]
                        if viol.size > 0:
                            cost += self.w_obs * 10.0 * float(np.sum(viol ** 2))

            cost += self.q_terminal * ((pfx - goal_pos[0]) ** 2 + (pfy - goal_pos[1]) ** 2)
            return cost

        u0 = np.roll(self.u_prev, -2)
        u0[-2:] = 0.0
        res = minimize(cost_fn, u0, method='SLSQP', bounds=bounds,
                       options={'maxiter': 15, 'ftol': 1e-3, 'disp': False})
        if res.x is not None:
            self.u_prev = res.x
            best_a, best_w = float(res.x[0]), float(res.x[1])
        else:
            best_a, best_w = -self.a_max, 0.0

        v_cmd = float(np.clip(rv + best_a * 0.05, self.v_min, self.v_max))
        d_cmd = float(np.clip(rdelta + best_w * 0.05, -self.delta_max, self.delta_max))
        return v_cmd, d_cmd
