"""
apf_planners.py
Unified Implementation of Kinodynamically-Constrained APF Planners for Ackermann AGVs:
1. ClassicalAPF: Standard Khatib (1986) formulation
2. ImprovedAPF: GNRON-free repulsive potential (Ge & Cui, 2002; quadratic m=2 goal scaling)
3. FractionalAPF: GNRON-free APF with Zero-Bias Grunwald-Letnikov PD^alpha filter (no vortex)
4. VAPFNoLock: Vortex APF with instantaneous cross-product chirality (no hysteresis lock, no fractional filter)
5. FOA_VAPF (Proposed): Complete Fractional-Order Adaptive Vortex APF with full leave-one-out ablation flags:
   - Front-axle virtual guide point projection (use_front_guide)
   - C^1 extended pure-pursuit curvature mapping (use_c1_pursuit)
   - Dual-level hysteresis vortex circulation (kv > 0, use_hysteresis)
   - GNRON-free collision-cone relative-velocity evasion (use_dyn_cone)
   - Zero-bias vs. naive truncated Grunwald-Letnikov PD^alpha filter (alpha, use_zero_bias_gl)
"""

import numpy as np
from typing import List, Tuple, Optional


def gl_diff_coeffs(alpha: float, memory_len: int) -> np.ndarray:
    """
    Compute strictly positive finite-difference Grunwald-Letnikov weights c_m^(alpha) = -w_m^(alpha)
    for m = 1, ..., M, where w_0 = 1 and w_m = (1 - (alpha + 1)/m) * w_{m-1}.
    Using D_{GL,M}^alpha F[n] = dt^{-alpha} * sum_{m=1}^M c_m^(alpha) * (F[n] - F[n-m])
    guarantees exact zero steady-state DC bias (D_{GL,M}^alpha F* = 0) for any finite M.
    """
    coeffs = np.zeros(memory_len + 1, dtype=float)
    if alpha <= 1e-9:
        return coeffs
    w_prev = 1.0
    for m in range(1, memory_len + 1):
        w_curr = (1.0 - (alpha + 1.0) / float(m)) * w_prev
        coeffs[m] = -w_curr
        w_prev = w_curr
    return coeffs


class Obstacle:
    """
    Circular static or dynamic obstacle supporting constant-velocity, accelerating,
    curved-turning, sinusoidal-weaving, and stop-and-go trajectories.
    """
    def __init__(self,
                 x: float,
                 y: float,
                 radius: float,
                 vx: float = 0.0,
                 vy: float = 0.0,
                 motion_mode: str = 'const_vel',
                 turn_rate: float = 0.0,
                 accel_long: float = 0.0,
                 weave_amp: float = 0.0,
                 weave_freq: float = 0.0,
                 speed_bounds: Tuple[float, float] = (0.05, 0.85)):
        self.x = float(x)
        self.y = float(y)
        self.radius = float(radius)
        self.vx = float(vx)
        self.vy = float(vy)
        self.vx0 = float(vx)
        self.vy0 = float(vy)
        self.motion_mode = motion_mode
        self.turn_rate = float(turn_rate)
        self.accel_long = float(accel_long)
        self.weave_amp = float(weave_amp)
        self.weave_freq = float(weave_freq)
        self.speed_bounds = speed_bounds
        self.t_elapsed = 0.0

    def copy(self) -> 'Obstacle':
        obs = Obstacle(
            self.x, self.y, self.radius, self.vx, self.vy,
            motion_mode=self.motion_mode,
            turn_rate=self.turn_rate,
            accel_long=self.accel_long,
            weave_amp=self.weave_amp,
            weave_freq=self.weave_freq,
            speed_bounds=self.speed_bounds,
        )
        obs.vx0 = self.vx0
        obs.vy0 = self.vy0
        obs.t_elapsed = self.t_elapsed
        return obs

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    def velocity(self) -> np.ndarray:
        return np.array([self.vx, self.vy], dtype=float)

    def step(self, dt: float):
        if self.motion_mode == 'curved':
            # Coordinated turn + optional longitudinal speed modulation
            spd = float(np.hypot(self.vx, self.vy))
            if spd > 1e-5:
                hdg = float(np.arctan2(self.vy, self.vx)) + self.turn_rate * dt
                spd_new = float(np.clip(spd + self.accel_long * np.sin(0.5 * self.t_elapsed) * dt,
                                        self.speed_bounds[0], self.speed_bounds[1]))
                self.vx = spd_new * np.cos(hdg)
                self.vy = spd_new * np.sin(hdg)
        elif self.motion_mode == 'sinusoid':
            # Base drift + lateral sinusoidal weaving velocity
            spd0 = float(np.hypot(self.vx0, self.vy0))
            if spd0 > 1e-5:
                u_fwd = np.array([self.vx0, self.vy0]) / spd0
                u_lat = np.array([-u_fwd[1], u_fwd[0]])
                v_lat = self.weave_amp * self.weave_freq * np.cos(self.weave_freq * self.t_elapsed)
                v_vec = np.array([self.vx0, self.vy0]) + v_lat * u_lat
                self.vx, self.vy = float(v_vec[0]), float(v_vec[1])
        elif self.motion_mode == 'stop_and_go':
            # Periodic braking and re-acceleration (simulating warehouse human / forklift yielding)
            gate = 0.15 + 0.85 * (0.5 * (1.0 + np.cos(0.75 * self.t_elapsed)))
            self.vx = self.vx0 * gate
            self.vy = self.vy0 * gate

        self.x += self.vx * dt
        self.y += self.vy * dt
        self.t_elapsed += dt


class UnifiedFOAVAPF:
    """
    Unified Potential-Field Kinodynamic Motion Planner supporting baseline & leave-one-out ablation modes:
      - 'classical'   : Classical APF (no GNRON factor, no vortex, no dynamic vel, alpha=0)
      - 'improved'    : Improved GNRON-free APF (m=2 goal scaling, no vortex, no dynamic vel, alpha=0)
      - 'fo_apf'      : Fractional-Order APF (GNRON-free + GL PD^alpha filter, no vortex, no dynamic vel)
      - 'vapf_nolock' : Instantaneous Vortex APF (GNRON-free + memoryless vortex, no hysteresis lock, alpha=0)
      - 'foa_vapf'    : Proposed FOA-VAPF (full unified architecture, customizable with ablation flags)
    """
    def __init__(self,
                 mode: str = 'foa_vapf',
                 ka: float = 2.50,
                 d0: float = 3.00,
                 kr: float = 0.35,
                 kv: float = 2.65,
                 k_dyn: float = 4.20,
                 rho_static: float = 3.25,
                 tau_react: float = 2.20,
                 delta_safe: float = 0.18,
                 alpha: float = 0.65,
                 tau_d: float = 0.55,
                 tau_f: float = 0.06,
                 memory_len: int = 15,
                 delta_esc: float = 0.60,
                 dt: float = 0.05,
                 use_front_guide: bool = True,
                 use_c1_pursuit: bool = True,
                 use_hysteresis: Optional[bool] = None,
                 use_dyn_cone: Optional[bool] = None,
                 use_zero_bias_gl: bool = True):
        self.mode = mode
        self.ka = ka
        self.d0 = d0
        self.kr = kr
        self.kv = kv if mode in ('vapf_nolock', 'foa_vapf') else 0.0

        dyn_enabled = (mode == 'foa_vapf') if use_dyn_cone is None else bool(use_dyn_cone)
        self.k_dyn = k_dyn if dyn_enabled else 0.0
        self.rho_static = rho_static
        self.tau_react = tau_react if mode == 'foa_vapf' else 0.0
        self.delta_safe = delta_safe

        self.alpha = alpha if mode in ('fo_apf', 'foa_vapf') else 0.0
        self.tau_d = tau_d if mode in ('fo_apf', 'foa_vapf') else 0.0
        self.tau_f = tau_f if mode in ('fo_apf', 'foa_vapf') else 0.0
        self.M = int(memory_len)
        self.delta_esc = delta_esc
        self.dt = dt

        self.use_front_guide = bool(use_front_guide)
        self.use_c1_pursuit = bool(use_c1_pursuit)
        self.use_hysteresis = (mode != 'vapf_nolock') if use_hysteresis is None else bool(use_hysteresis)
        self.use_zero_bias_gl = bool(use_zero_bias_gl)

        self.c_gl = gl_diff_coeffs(self.alpha, self.M)
        self.reset_memory()

    def reset_memory(self):
        self.hist_raw: List[np.ndarray] = []
        self.f_fo_prev: Optional[np.ndarray] = None
        self.locked_sigma: Optional[float] = None
        self.d_g_lock: Optional[float] = None
        self.obs_sigma_mem: dict = {}
        self.moving_obs_set: set = set()

    def plan_step(self,
                  robot,
                  goal_pos: np.ndarray,
                  obstacles: List[Obstacle],
                  lidar_noise_std: float = 0.0,
                  rng: Optional[np.random.Generator] = None,
                  perceived_state: Optional[np.ndarray] = None) -> Tuple[float, float]:
        # Allow optional noisy state feedback [x_hat, y_hat, theta_hat, v_hat, delta_hat]
        if perceived_state is not None:
            rx, ry, rth, rv, rdelta = perceived_state
        else:
            rx, ry, rth, rv, rdelta = robot.x, robot.y, robot.theta, robot.v, robot.delta

        # 1. Guide point & 3-disc vehicle centers
        u_th = np.array([np.cos(rth), np.sin(rth)])
        c1 = np.array([rx, ry])
        c2 = c1 + 0.5 * robot.L * u_th
        p_f = c1 + robot.L * u_th

        if self.use_front_guide:
            p_guide = p_f
            v_guide_mag = rv / max(np.cos(rdelta), 0.2)
            v_guide = v_guide_mag * np.array([np.cos(rth + rdelta), np.sin(rth + rdelta)])
        else:
            # Rear-axle ablation: potentials evaluated at c_1 without front-axle projection
            p_guide = c1
            v_guide = rv * u_th

        # 2. Conical bounded attractive force at p_guide
        vec_g = goal_pos - p_guide
        d_g = float(np.hypot(vec_g[0], vec_g[1]))
        if d_g < 1e-6:
            return 0.0, 0.0
        u_g = vec_g / d_g
        d_g_tilde = min(d_g, self.d0)
        gnron_factor = (d_g_tilde / self.d0) ** 2

        f_att = self.ka * d_g_tilde * u_g

        # 3. Repulsive, relative-velocity collision-cone, and orthogonal vortex evaluation
        f_rep1_sum = np.zeros(2)
        f_rep2_sum = np.zeros(2)
        f_dyn_sum = np.zeros(2)
        f_vor_per_obs = np.zeros(2)
        f_vor_basis = np.zeros(2)
        min_clearance_3disc = 1e6
        max_v_close = 0.0
        head_on_count = 0

        for idx, obs in enumerate(obstacles):
            p_obs = obs.position()
            if lidar_noise_std > 0.0 and rng is not None:
                p_obs = p_obs + rng.normal(0.0, lidar_noise_std, size=2)
            v_obs = obs.velocity()
            speed_obs = float(np.hypot(v_obs[0], v_obs[1]))
            # Dynamic track classification latch: rejects stationary LiDAR jitter (<0.14 m/s) while keeping
            # 3-disc protection and collision-cone deflection active if a moving agent momentarily pauses.
            if self.k_dyn > 0.0 and speed_obs > 0.16:
                self.moving_obs_set.add(idx)
            g_dyn = 1.0 if (self.k_dyn > 0.0 and idx in self.moving_obs_set) else 0.0

            if self.use_front_guide:
                discs = (c1, c2, p_f)
                d_discs = [float(np.hypot(cd[0] - p_obs[0], cd[1] - p_obs[1])) for cd in discs]
                min_idx = int(np.argmin(d_discs))
                d_3disc = d_discs[min_idx] - (obs.radius + robot.r_body)
                ref_pt = discs[min_idx] if g_dyn > 0.0 else p_f
            else:
                # Rear-axle single-reference baseline
                d_rear = float(np.hypot(c1[0] - p_obs[0], c1[1] - p_obs[1]))
                d_3disc = d_rear - (obs.radius + robot.r_body)
                ref_pt = c1

            if d_3disc < min_clearance_3disc:
                min_clearance_3disc = d_3disc

            diff_f = ref_pt - p_obs
            norm_f = float(np.hypot(diff_f[0], diff_f[1])) + 1e-9
            n_obs = diff_f / norm_f
            d_obs = max(0.10, norm_f - (obs.radius + robot.r_body + self.delta_safe))

            v_rel = v_guide - (v_obs if g_dyn > 0.0 else np.zeros(2))
            v_close = max(0.0, -float(np.dot(v_rel, n_obs)))
            rho_0 = self.rho_static + self.tau_react * v_close
            if g_dyn > 0.0 and d_obs < rho_0:
                max_v_close = max(max_v_close, g_dyn * v_close)

            if d_obs < rho_0:
                phi = (1.0 / d_obs) - (1.0 / rho_0)
                if self.mode == 'classical':
                    f_r1 = self.kr * phi * (1.0 / (d_obs ** 2)) * n_obs
                else:
                    f_r1 = self.kr * phi * gnron_factor * (1.0 / (d_obs ** 2)) * n_obs
                    if d_g < self.d0:
                        f_rep2_sum += (self.kr / (self.d0 ** 2)) * (phi ** 2) * vec_g

                f_rep1_sum += f_r1

                # Collision-cone relative-velocity lateral + radial evasion for moving obstacles
                if g_dyn > 0.0 and v_close > 0.0:
                    v_rel_norm = float(np.hypot(v_rel[0], v_rel[1])) + 1e-6
                    u_rel = v_rel / v_rel_norm
                    n_perp = np.array([-u_rel[1], u_rel[0]])
                    if np.dot(n_perp, n_obs) < 0.0:
                        n_perp = -n_perp
                    f_dyn_sum += g_dyn * self.k_dyn * (phi + 0.35) * gnron_factor * v_close * (0.35 * n_obs + 0.85 * n_perp)

                opp_j = -float(np.dot(n_obs, u_g))
                if opp_j > 0.94:
                    head_on_count += 1

                vor_mag_j = self.kv * phi * (1.0 / d_obs) * gnron_factor
                if g_dyn > 0.0:
                    vor_mag_j *= (1.0 + 0.8 * g_dyn * v_close)
                f_vor_basis += vor_mag_j * n_obs

                cross_j = n_obs[0] * u_g[1] - n_obs[1] * u_g[0]
                if not self.use_hysteresis:
                    sig_j = 1.0 if cross_j >= 0.0 else -1.0
                else:
                    if idx not in self.obs_sigma_mem:
                        if abs(cross_j) > 0.02:
                            self.obs_sigma_mem[idx] = 1.0 if cross_j >= 0.0 else -1.0
                        else:
                            self.obs_sigma_mem[idx] = 1.0
                    sig_j = self.obs_sigma_mem[idx]

                f_vor_per_obs += vor_mag_j * sig_j * np.array([-n_obs[1], n_obs[0]])
            else:
                if idx in self.obs_sigma_mem:
                    del self.obs_sigma_mem[idx]

        # 4. Progress-Gated Concave Cluster Hysteresis Lock vs Per-Obstacle Hysteresis Vortex
        f_rad = f_att + f_rep1_sum + f_rep2_sum + f_dyn_sum
        f_vor = np.zeros(2)
        basis_norm = float(np.hypot(f_vor_basis[0], f_vor_basis[1]))

        if self.kv > 0.0 and basis_norm > 0.02:
            if not self.use_hysteresis:
                f_vor = f_vor_per_obs
            else:
                n_basis = f_vor_basis / basis_norm
                opp_cluster = -float(np.dot(n_basis, u_g))
                per_obs_lat = abs(f_vor_per_obs[0] * (-u_g[1]) + f_vor_per_obs[1] * u_g[0])
                concave_detected = (head_on_count >= 2 and opp_cluster > 0.75 and per_obs_lat < 0.35 * basis_norm)

                if self.locked_sigma is not None:
                    if (d_g < self.d_g_lock - self.delta_esc) and (opp_cluster < 0.20):
                        self.locked_sigma = None
                        self.d_g_lock = None

                if self.locked_sigma is None and concave_detected:
                    cross_c = n_basis[0] * u_g[1] - n_basis[1] * u_g[0]
                    self.locked_sigma = 1.0 if cross_c > 1e-3 else -1.0
                    self.d_g_lock = d_g

                if self.locked_sigma is not None:
                    f_vor = 1.65 * self.locked_sigma * np.array([-f_vor_basis[1], f_vor_basis[0]])
                else:
                    f_vor = f_vor_per_obs
        else:
            if basis_norm <= 0.02:
                self.locked_sigma = None
                self.d_g_lock = None

        f_raw = f_rad + f_vor
        f_mag = float(np.hypot(f_raw[0], f_raw[1]))
        if f_mag > 30.0:
            f_raw = f_raw * (30.0 / f_mag)

        # 5. Zero-Bias (or Naive Biased) Grunwald-Letnikov Fractional PD^alpha Lead-Lag Filter
        self.hist_raw.insert(0, f_raw.copy())
        if len(self.hist_raw) > self.M + 1:
            self.hist_raw.pop()

        if self.alpha > 1e-9 and self.tau_d > 0.0:
            curr = self.hist_raw[0]
            if self.use_zero_bias_gl:
                gl_diff = np.zeros(2)
                for m in range(1, len(self.hist_raw)):
                    gl_diff += self.c_gl[m] * (curr - self.hist_raw[m])
            else:
                # Naive direct truncation: w_0*F[n] + sum_{m=1}^M w_m*F[n-m] = F[n] - sum c_m*F[n-m]
                # Leaves non-zero steady-state DC residual (1 - sum_{m=1}^M c_m) * F* > 0!
                gl_diff = curr.copy()
                for m in range(1, len(self.hist_raw)):
                    gl_diff -= self.c_gl[m] * self.hist_raw[m]
            lead_term = ((self.tau_d / self.dt) ** self.alpha) * gl_diff
        else:
            lead_term = np.zeros(2)

        rhs = f_raw + lead_term
        if self.tau_f > 0.0 and self.f_fo_prev is not None:
            beta_f = self.tau_f / (self.tau_f + self.dt)
            f_fo = beta_f * self.f_fo_prev + (1.0 - beta_f) * rhs
        else:
            f_fo = rhs
        self.f_fo_prev = f_fo.copy()

        # 6. C^1 Extended (or Standard) Pure-Pursuit Steering & ISO 3691-4 Velocity Profiler
        f_fo_norm = float(np.hypot(f_fo[0], f_fo[1]))
        if f_fo_norm < 1e-4:
            return 0.0, 0.0

        psi_des = float(np.arctan2(f_fo[1], f_fo[0]))
        e_psi = (psi_des - rth + np.pi) % (2.0 * np.pi) - np.pi

        if self.use_c1_pursuit:
            if abs(e_psi) <= 0.5 * np.pi:
                s_err = float(np.sin(e_psi))
            else:
                s_err = 1.0 if e_psi >= 0.0 else -1.0
        else:
            # Standard pure-pursuit error: vanishes as |e_psi| -> pi
            s_err = float(np.sin(e_psi))

        l_look = max(robot.L, min(1.80, robot.L + 0.45 * rv))
        delta_cmd = float(np.clip(np.arctan2(2.0 * robot.L * s_err, l_look),
                                  -robot.max_steer, robot.max_steer))

        if self.kv == 0.0 and f_mag < 0.35 and abs(e_psi) > 0.90 * np.pi and abs(float(np.sin(e_psi))) < 0.12:
            return 0.0, 0.0

        curv = abs(np.tan(delta_cmd)) / robot.L
        curv_gate = 1.0 / (1.0 + 1.6 * curv)
        align_gate = max(0.25, float(np.cos(0.5 * e_psi)))
        clear_gate = float(np.clip((min_clearance_3disc + 0.05) / (1.0 + 1.2 * max_v_close), 0.22, 1.0))
        goal_gate = float(np.clip(d_g / 1.80, 0.35, 1.0))

        v_cmd = robot.max_speed * float(np.tanh(f_fo_norm / 0.8)) * curv_gate * align_gate * clear_gate * goal_gate
        return v_cmd, delta_cmd


class ClassicalAPF(UnifiedFOAVAPF):
    def __init__(self, **kwargs):
        super().__init__(mode='classical', **kwargs)


class ImprovedAPF(UnifiedFOAVAPF):
    def __init__(self, **kwargs):
        super().__init__(mode='improved', **kwargs)


class FractionalAPF(UnifiedFOAVAPF):
    def __init__(self, alpha: float = 0.65, **kwargs):
        super().__init__(mode='fo_apf', alpha=alpha, **kwargs)


class VAPFNoLock(UnifiedFOAVAPF):
    def __init__(self, **kwargs):
        super().__init__(mode='vapf_nolock', **kwargs)


class FOA_VAPF(UnifiedFOAVAPF):
    def __init__(self, alpha: float = 0.65, **kwargs):
        super().__init__(mode='foa_vapf', alpha=alpha, **kwargs)
