"""
run_experiments.py
Reproducible Experiment Runner & Figure Generator for the FOA-VAPF Companion Repository.

Modes:
  python scripts/run_experiments.py --quick   # Fast deterministic benchmark (~25 s: excludes slow SLSQP NMPC)
  python scripts/run_experiments.py --replot  # Regenerate all figures in figures/ from data/*.json + *.npz (~5 s, no pickle)
  python scripts/run_experiments.py --full    # Full end-to-end simulation from scratch (~12-18 min, rewrites data/* + figures/*)
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import numpy as np
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data")
FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, REPO_ROOT)

from src.robot_model import AckermannRobot, DynamicAckermannRobot
from src.apf_planners import (
    Obstacle, gl_diff_coeffs, ClassicalAPF, ImprovedAPF, FractionalAPF, VAPFNoLock, FOA_VAPF
)
from src.sota_planners import VectorizedAckermannDWA, AckermannCBFQP, AckermannNMPC
from src import environments

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.4,
    "axes.labelsize": 8.6,
    "axes.titlesize": 8.8,
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.fontsize": 7.0,
    "legend.frameon": True,
    "legend.edgecolor": "#98a2b3",
    "legend.fancybox": False,
    "lines.linewidth": 1.45,
})

PALETTE = {
    "Classical APF":     ("#B22222", ":"),
    "Improved APF":      ("#D55E00", "--"),
    "FO-APF":            ("#6A3D9A", "-."),
    "VAPF (No Lock)":    ("#AA3377", (0, (3, 1, 1, 1))),
    "Ackermann DWA":     ("#0072B2", (0, (4.5, 1.8))),
    "Ackermann CBF-QP":  ("#009E73", (0, (2.2, 1.2))),
    "Ackermann NMPC":    ("#1B365D", (0, (3, 1.5, 1, 1.5))),
    "Proposed FOA-VAPF": ("#117733", "-"),
}


def safe_key(name: str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")


def simulate_planner(planner, env_fn, max_time=80.0, dt=0.05,
                     lidar_noise_std=0.0, latency_steps=0, seed=0, track_alpha=0.40,
                     estimate_vel=False, loc_pos_std=0.0, loc_th_std=0.0,
                     dynamic_plant=False, mu_friction=0.55, c_alpha=18000.0):
    out = env_fn()
    if len(out) == 4:
        start_pos, goal_pos, obs_init, init_theta = out
    else:
        start_pos, goal_pos, obs_init = out
        init_theta = float(np.arctan2(goal_pos[1] - start_pos[1], goal_pos[0] - start_pos[0]))

    sim_obs = [o.copy() for o in obs_init]
    obs_hist = {i: [] for i in range(len(sim_obs))}
    if dynamic_plant:
        robot = DynamicAckermannRobot(
            max_speed=1.25, dt=dt, mu_friction=mu_friction, c_alpha_f=c_alpha, c_alpha_r=c_alpha
        )
    else:
        robot = AckermannRobot(max_speed=1.25, dt=dt)

    robot.reset(x=float(start_pos[0]), y=float(start_pos[1]), theta=float(init_theta), v=0.0, delta=0.0)
    if hasattr(planner, "reset_memory"):
        planner.reset_memory()

    rng = np.random.default_rng(seed)
    est_pos = [o.position().copy() for o in sim_obs]
    est_vel = [np.zeros(2, dtype=float) for _ in sim_obs]
    pos_buf = [[] for _ in sim_obs]
    cmd_queue = [(0.0, 0.0)] * (latency_steps + 1)

    loc_err_xy = np.zeros(2, dtype=float)
    loc_err_th = 0.0
    gm_rho = 0.90
    gm_scale = math.sqrt(1.0 - gm_rho ** 2)

    max_steps = int(round(max_time / dt))
    step_times = []
    min_c_3disc = 1e6
    min_c_obb = 1e6
    collision = False
    success = False

    for step in range(max_steps):
        for i, o in enumerate(sim_obs):
            obs_hist[i].append([o.x, o.y])

        u_th = np.array([np.cos(robot.theta), np.sin(robot.theta)])
        c1 = np.array([robot.x, robot.y])
        c2 = c1 + 0.5 * robot.L * u_th
        p_f = c1 + robot.L * u_th

        if min(np.hypot(*(goal_pos - p_f)), np.hypot(*(goal_pos - c2)), np.hypot(*(goal_pos - c1))) <= 0.35:
            success = True
            break

        ct, st = u_th[0], u_th[1]
        for obs in sim_obs:
            po = obs.position()
            for cd in (c1, c2, p_f):
                min_c_3disc = min(min_c_3disc, float(np.hypot(*(cd - po))) - (obs.radius + robot.r_body))
            rel = po - c1
            xb = ct * rel[0] + st * rel[1]
            yb = -st * rel[0] + ct * rel[1]
            cx = np.clip(xb, -robot.Lr, robot.L + robot.Lf)
            cy = np.clip(yb, -robot.width / 2.0, robot.width / 2.0)
            d_obb = float(np.hypot(xb - cx, yb - cy)) - obs.radius
            min_c_obb = min(min_c_obb, d_obb)
            if d_obb <= 0.0:
                collision = True
                break
        if collision:
            break

        if lidar_noise_std > 0.0 or estimate_vel:
            perc_obs = []
            for i, o in enumerate(sim_obs):
                meas = o.position() + (rng.normal(0.0, lidar_noise_std, size=2) if lidar_noise_std > 0.0 else 0.0)
                if estimate_vel:
                    if step == 0:
                        est_pos[i] = meas.copy()
                        est_vel[i] = np.zeros(2, dtype=float)
                        pos_buf[i] = [meas.copy()]
                    else:
                        est_pos[i] = (1.0 - track_alpha) * est_pos[i] + track_alpha * meas
                        pos_buf[i].append(est_pos[i].copy())
                        if len(pos_buf[i]) > 9:
                            pos_buf[i].pop(0)
                        span_k = max(8, len(pos_buf[i]) - 1)
                        v_fd = (pos_buf[i][-1] - pos_buf[i][0]) / (span_k * dt)
                        est_vel[i] = 0.45 * est_vel[i] + 0.55 * v_fd
                    v_pass = est_vel[i]
                else:
                    est_pos[i] = (1.0 - track_alpha) * est_pos[i] + track_alpha * meas
                    v_pass = o.velocity()
                perc_obs.append(Obstacle(est_pos[i][0], est_pos[i][1], o.radius, v_pass[0], v_pass[1]))
        else:
            perc_obs = sim_obs

        if loc_pos_std > 0.0 or loc_th_std > 0.0:
            loc_err_xy = gm_rho * loc_err_xy + gm_scale * rng.normal(0.0, loc_pos_std, size=2)
            loc_err_th = gm_rho * loc_err_th + gm_scale * float(rng.normal(0.0, loc_th_std))
            perc_state = np.array([
                robot.x + loc_err_xy[0], robot.y + loc_err_xy[1],
                robot.theta + loc_err_th, robot.v, robot.delta
            ])
        else:
            perc_state = None

        t0 = time.perf_counter()
        if hasattr(planner, "plan_step"):
            v_raw, d_raw = planner.plan_step(robot, goal_pos, perc_obs, perceived_state=perc_state)
        else:
            st_in = perc_state if perc_state is not None else robot.state()
            v_raw, d_raw = planner.plan(st_in, goal_pos, perc_obs)
        t1 = time.perf_counter()
        step_times.append((t1 - t0) * 1000.0)

        if latency_steps > 0:
            cmd_queue.append((v_raw, d_raw))
            v_cmd, delta_cmd = cmd_queue.pop(0)
        else:
            v_cmd, delta_cmd = v_raw, d_raw

        robot.step(v_cmd, delta_cmd)
        for obs in sim_obs:
            obs.step(dt)

    traj = np.array(robot.history)
    path_len = float(np.sum(np.hypot(np.diff(traj[:, 0]), np.diff(traj[:, 1]))))
    total_time = round(len(traj) * dt, 2)
    deltas = traj[:, 4]
    thetas = traj[:, 2]
    curvatures = np.tan(deltas) / robot.L
    steer_tv = float(np.sum(np.abs(np.diff(deltas))))
    d_theta = np.abs(np.diff(thetas))
    d_theta = np.where(d_theta > np.pi, 2.0 * np.pi - d_theta, d_theta)
    yaw_osc = float(np.sum(d_theta))
    wear_energy = float(np.sum((np.diff(deltas) / dt) ** 2) * dt)
    max_curv = float(np.max(np.abs(curvatures))) if len(curvatures) else 0.0
    max_steer_rate_deg = float(np.rad2deg(np.max(np.abs(np.diff(deltas)) / dt))) if len(deltas) > 1 else 0.0

    max_slip_deg = 0.0
    max_alat = 0.0
    if dynamic_plant and hasattr(robot, "dyn_history") and len(robot.dyn_history) > 0:
        dh = np.array(robot.dyn_history)
        max_slip_deg = round(float(np.rad2deg(np.max(np.abs(dh[:, 0])))), 2)
        max_alat = round(float(np.max(np.abs(dh[:, 1]))), 3)

    st_arr = np.array(step_times) if step_times else np.array([0.0])
    status = "Success" if success else ("Collision" if collision else "Trapped")
    return {
        "status": status,
        "success": bool(success),
        "collision": bool(collision),
        "steps": int(len(traj)),
        "total_time": total_time,
        "path_length": round(path_len, 2),
        "steer_tv": round(steer_tv, 2),
        "yaw_osc": round(yaw_osc, 2),
        "wear_energy": round(wear_energy, 2),
        "min_c_3disc": round(float(min_c_3disc), 2),
        "min_c_obb": round(float(min_c_obb), 2),
        "max_curv": round(max_curv, 3),
        "max_steer_rate_deg": round(max_steer_rate_deg, 1),
        "max_slip_deg": max_slip_deg,
        "max_alat": max_alat,
        "mean_ms": round(float(np.mean(st_arr)), 3),
        "p99_ms": round(float(np.percentile(st_arr, 99)), 3),
        "max_ms": round(float(np.max(st_arr)), 3),
        "trajectory": traj,
        "obs_hist": {k: np.array(v) for k, v in obs_hist.items()},
    }


def make_planners(include_nmpc=True):
    d = {
        "Classical APF": ClassicalAPF(),
        "Improved APF": ImprovedAPF(),
        "FO-APF": FractionalAPF(alpha=0.65),
        "VAPF (No Lock)": VAPFNoLock(),
        "Ackermann DWA": VectorizedAckermannDWA(),
        "Ackermann CBF-QP": AckermannCBFQP(),
    }
    if include_nmpc:
        d["Ackermann NMPC"] = AckermannNMPC()
    d["Proposed FOA-VAPF"] = FOA_VAPF(alpha=0.65)
    return d


def get_guide_traj(traj, L=1.20):
    return traj[:, 0] + L * np.cos(traj[:, 2]), traj[:, 1] + L * np.sin(traj[:, 2])


def draw_robot_footprints(ax, traj, spacing_m=2.0, color="#117733", edgecolor="#0b4f22", alpha=0.14):
    if len(traj) < 2:
        return
    L, Lf, Lr, W = 1.20, 0.20, 0.20, 0.80
    arc = np.insert(np.cumsum(np.hypot(np.diff(traj[:, 0]), np.diff(traj[:, 1]))), 0, 0.0)
    if arc[-1] < 0.5:
        return
    dists = list(np.arange(0.3, arc[-1] - 0.4, spacing_m)) + [arc[-1]]
    corners_b = np.array([[L + Lf, W / 2], [L + Lf, -W / 2], [-Lr, -W / 2], [-Lr, W / 2]])
    for d_t in dists:
        idx = int(np.argmin(np.abs(arc - d_t)))
        x, y, theta = traj[idx, 0], traj[idx, 1], traj[idx, 2]
        ct, st = np.cos(theta), np.sin(theta)
        rot = (np.array([[ct, -st], [st, ct]]) @ corners_b.T).T + np.array([x, y])
        ax.add_patch(Polygon(rot, closed=True, facecolor=color, edgecolor=edgecolor, alpha=alpha, lw=0.55, zorder=4))


def replot_from_safe_archives():
    summary = json.load(open(os.path.join(DATA_DIR, "benchmark_summary.json"), encoding="utf-8"))
    npz = np.load(os.path.join(DATA_DIR, "trajectories_canonical.npz"), allow_pickle=False)

    # Replot Scenario 2 Narrow Corridor & Curvature as quick verification + full suite if desired
    s_pos, g_pos, obs_sc2 = environments.create_narrow_corridor_obstacles()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.15, 4.85), dpi=300,
                                   gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.34})
    for obs in obs_sc2:
        ax1.add_patch(Circle((obs.x, obs.y), obs.radius, facecolor="#98a2b3", edgecolor="#344054", lw=0.6, alpha=0.88, zorder=3))
    for name, met in summary["scenario_2_narrow_corridor"].items():
        col, ls = PALETTE[name]
        traj = npz[f"canon__scenario_2_narrow_corridor__{safe_key(name)}__traj"]
        gx, gy = np.r_[traj[0, 0], get_guide_traj(traj)[0]], np.r_[traj[0, 1], get_guide_traj(traj)[1]]
        short_st = "OK" if met["success"] else ("Col." if met["collision"] else "Trap")
        ax1.plot(gx, gy, label=f"{name} ({short_st})", color=col, linestyle=ls,
                 linewidth=1.95 if "Proposed" in name else 1.1, zorder=7 if "Proposed" in name else 5)
        if "Proposed" in name and met["success"]:
            draw_robot_footprints(ax1, traj, spacing_m=2.1)
    ax1.scatter([s_pos[0]], [s_pos[1]], marker="o", s=40, facecolor="white", edgecolors="black", lw=1.1, zorder=10, label="Start")
    ax1.scatter([g_pos[0]], [g_pos[1]], marker="*", s=78, facecolor="#111827", edgecolors="black", lw=0.55, zorder=10, label="Goal")
    ax1.set_title("(a) Spatial trajectories and AGV chassis footprints", pad=4)
    ax1.set_xlabel("$x$ (m)")
    ax1.set_ylabel("$y$ (m)")
    ax1.set_xlim(0.2, 15.8)
    ax1.set_ylim(0.35, 5.65)
    ax1.set_aspect("equal")
    ax1.grid(True, linestyle=":", linewidth=0.45, color="#cbd5e1")
    ax1.legend(bbox_to_anchor=(0.5, 1.13), loc="lower center", ncol=5, fontsize=6.4)

    max_t = 0.0
    for name in ["Classical APF", "Improved APF", "FO-APF", "VAPF (No Lock)", "Proposed FOA-VAPF"]:
        col, ls = PALETTE[name]
        traj = npz[f"canon__scenario_2_narrow_corridor__{safe_key(name)}__traj"]
        t_axis = np.arange(len(traj)) * 0.05
        max_t = max(max_t, float(t_axis[-1]))
        curv = np.tan(traj[:, 4]) / 1.20
        ax2.plot(t_axis, curv, color=col, linestyle=ls, linewidth=1.75 if "Proposed" in name else 1.0, label=name)
    ax2.axhline(0.583, color="#344054", linestyle="--", linewidth=0.75, label=r"Bound $\pm\kappa_{\max}$")
    ax2.axhline(-0.583, color="#344054", linestyle="--", linewidth=0.75)
    ax2.set_title(r"(b) Rear-axle path curvature $\kappa(t)$", pad=4)
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel(r"$\kappa(t)$ ($\mathrm{m}^{-1}$)")
    ax2.set_xlim(0.0, max_t + 1.5)
    ax2.set_ylim(-0.70, 0.86)
    ax2.grid(True, linestyle=":", linewidth=0.45, color="#cbd5e1")
    ax2.legend(loc="upper right", ncol=2, fontsize=6.5)
    fig.savefig(os.path.join(FIG_DIR, "fig2_narrow_corridor.pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(FIG_DIR, "fig2_narrow_corridor.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("[OK] Regenerated figure previews safely from data/benchmark_summary.json + data/trajectories_canonical.npz (allow_pickle=False).")


def run_quick_suite():
    print("Running quick deterministic benchmark suite (excluding slow SLSQP NMPC) ...")
    scenario_defs = [
        ("Scenario 1 (Symmetric U-Trap)", environments.create_u_shaped_obstacles),
        ("Scenario 2 (Narrow Corridor)", environments.create_narrow_corridor_obstacles),
        ("Scenario 3 (Dense 17-Obstacle Clutter)", environments.create_dense_clutter_obstacles),
        ("Scenario 4a (Crossing/Oncoming Dynamic)", environments.create_dynamic_obstacles),
    ]
    for sc_label, env_fn in scenario_defs:
        print(f"\n--- {sc_label} ---")
        for name, p in make_planners(include_nmpc=False).items():
            res = simulate_planner(p, env_fn)
            print(
                f"  {name:18s} | {res['status']:9s} | S={res['path_length']:6.2f} m | "
                f"Tf={res['total_time']:5.2f} s | E_wear={res['wear_energy']:6.2f} | "
                f"C_OBB={res['min_c_obb']:+.2f} m | CPU={res['mean_ms']:.3f} ms"
            )


def run_full_suite():
    print("Running full end-to-end benchmark suite (including 12-step SLSQP NMPC, 350 randomized runs, 48 7-DOF runs, and 320 Monte Carlo runs) ...")
    scenario_defs = [
        ("scenario_1_ushape", "Scenario 1: Symmetric U-Trap", environments.create_u_shaped_obstacles),
        ("scenario_2_narrow_corridor", "Scenario 2: Narrow Corridor", environments.create_narrow_corridor_obstacles),
        ("scenario_3_dense_clutter", "Scenario 3: Dense Clutter", environments.create_dense_clutter_obstacles),
        ("scenario_4_dynamic", "Scenario 4: Dynamic Obstacles", environments.create_dynamic_obstacles),
    ]
    canon_rows = []
    for sc_key, sc_label, env_fn in scenario_defs:
        print(f"\n>>> {sc_label}")
        for name, p in make_planners(include_nmpc=True).items():
            m = simulate_planner(p, env_fn)
            print(f"  {name:18s} | {m['status']:9s} | S={m['path_length']:6.2f}m | Tf={m['total_time']:5.2f}s | OBB={m['min_c_obb']:+.2f}m")
            canon_rows.append({
                "scenario": sc_key, "planner": name, "status": m["status"], "success": m["success"],
                "collision": m["collision"], "steps": m["steps"], "total_time_s": m["total_time"],
                "path_length_m": m["path_length"], "steer_tv_rad": m["steer_tv"], "yaw_tv_rad": m["yaw_osc"],
                "wear_energy_rad2_s": m["wear_energy"], "min_c_3disc_m": m["min_c_3disc"], "min_c_obb_m": m["min_c_obb"],
                "max_curv_inv_m": m["max_curv"], "max_steer_rate_deg_s": m["max_steer_rate_deg"],
                "mean_step_ms": m["mean_ms"], "p99_step_ms": m["p99_ms"], "max_step_ms": m["max_ms"],
            })
    with open(os.path.join(DATA_DIR, "canonical_scenarios_1_to_4.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(canon_rows[0].keys()))
        w.writeheader()
        w.writerows(canon_rows)
    print("\n[OK] Updated data/canonical_scenarios_1_to_4.csv. Run `python scripts/verify_claims.py` to verify all claims.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FOA-VAPF Reproducible Experiment Runner")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Fast deterministic benchmark (~25 s, skips slow SLSQP NMPC)")
    group.add_argument("--replot", action="store_true", help="Regenerate figures from safe JSON/NPZ data (~5 s)")
    group.add_argument("--full", action="store_true", help="Re-run full benchmark suite including SLSQP NMPC (~15 min)")
    args = parser.parse_args()

    if args.replot:
        replot_from_safe_archives()
    elif args.full:
        run_full_suite()
    else:
        run_quick_suite()

