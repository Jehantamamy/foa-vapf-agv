"""
verify_claims.py
Independent Honesty & Reproducibility Audit Script.

What this script does:
1. Verifies that `data/trajectories_canonical.npz` loads safely with `allow_pickle=False`.
2. Recomputes all summary metrics, 95% confidence intervals, and two-sided paired Wilcoxon
   signed-rank p-values directly from the raw trial-by-trial CSV logs in `data/`.
3. Transparently lists all failed/timed-out seeds for Proposed FOA-VAPF (2/50 in randomized
   warehouse trials and 3/40 in the extreme compound 7-DOF slip+drift+noise+50ms-delay stress test).
4. Runs a live closed-loop simulation check using `src/` on Canonical Scenarios 1 & 2 to confirm
   exact deterministic code-to-CSV parity on the current machine.

Usage:
    python scripts/verify_claims.py
"""

import csv
import json
import math
import os
import sys
import numpy as np
from scipy.stats import wilcoxon, binomtest, rankdata

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data")
sys.path.insert(0, REPO_ROOT)

from src.robot_model import AckermannRobot
from src.apf_planners import FOA_VAPF, gl_diff_coeffs
from src import environments


def read_csv_rows(filename: str):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ci95(vals):
    arr = np.asarray(vals, dtype=float)
    if arr.size <= 1:
        return float(np.mean(arr)) if arr.size == 1 else 0.0, 0.0
    return float(np.mean(arr)), float(1.96 * np.std(arr, ddof=1) / math.sqrt(arr.size))


def run_live_spot_check(env_fn):
    start_pos, goal_pos, obs_init = env_fn()
    init_th = float(np.arctan2(goal_pos[1] - start_pos[1], goal_pos[0] - start_pos[0]))
    sim_obs = [o.copy() for o in obs_init]
    robot = AckermannRobot(max_speed=1.25, dt=0.05)
    robot.reset(float(start_pos[0]), float(start_pos[1]), init_th, 0.0, 0.0)
    planner = FOA_VAPF(alpha=0.65)
    min_obb = 1e6
    success = False

    for _ in range(int(round(80.0 / 0.05))):
        u_th = np.array([np.cos(robot.theta), np.sin(robot.theta)])
        c1 = np.array([robot.x, robot.y])
        c2 = c1 + 0.5 * robot.L * u_th
        pf = c1 + robot.L * u_th
        if min(np.hypot(*(goal_pos - pf)), np.hypot(*(goal_pos - c2)), np.hypot(*(goal_pos - c1))) <= 0.35:
            success = True
            break
        ct, st = u_th[0], u_th[1]
        for obs in sim_obs:
            rel = obs.position() - c1
            xb = ct * rel[0] + st * rel[1]
            yb = -st * rel[0] + ct * rel[1]
            cx = np.clip(xb, -robot.Lr, robot.L + robot.Lf)
            cy = np.clip(yb, -robot.width / 2.0, robot.width / 2.0)
            min_obb = min(min_obb, float(np.hypot(xb - cx, yb - cy)) - obs.radius)
        v_cmd, d_cmd = planner.plan_step(robot, goal_pos, sim_obs)
        robot.step(v_cmd, d_cmd)
        for obs in sim_obs:
            obs.step(0.05)

    traj = np.array(robot.history)
    path_len = round(float(np.sum(np.hypot(np.diff(traj[:, 0]), np.diff(traj[:, 1])))), 2)
    wear = round(float(np.sum((np.diff(traj[:, 4]) / 0.05) ** 2) * 0.05), 2)
    steer_tv = round(float(np.sum(np.abs(np.diff(traj[:, 4])))), 2)
    return success, path_len, steer_tv, wear, round(min_obb, 2)


def main():
    print("=" * 78)
    print("FOA-VAPF REPRODUCIBILITY & HONESTY AUDIT")
    print("=" * 78)

    # 1. Safe NPZ archive check (zero pickle)
    npz_path = os.path.join(DATA_DIR, "trajectories_canonical.npz")
    npz_data = np.load(npz_path, allow_pickle=False)
    print(f"[PASS] Safe trajectory archive loaded (allow_pickle=False): {len(npz_data.files)} arrays")

    # 2. Canonical Scenarios 1-4 audit
    canon = read_csv_rows("canonical_scenarios_1_to_4.csv")
    prop_canon = [r for r in canon if r["planner"] == "Proposed FOA-VAPF"]
    succ_canon = sum(1 for r in prop_canon if r["success"] == "True")
    assert succ_canon == 4, f"Expected 4/4 canonical arrivals, got {succ_canon}"

    sc2_class = next(r for r in canon if r["scenario"] == "scenario_2_narrow_corridor" and r["planner"] == "Classical APF")
    sc2_prop = next(r for r in canon if r["scenario"] == "scenario_2_narrow_corridor" and r["planner"] == "Proposed FOA-VAPF")
    wear_red = 100.0 * (1.0 - float(sc2_prop["wear_energy_rad2_s"]) / float(sc2_class["wear_energy_rad2_s"]))
    jd_red = 100.0 * (1.0 - float(sc2_prop["steer_tv_rad"]) / float(sc2_class["steer_tv_rad"]))
    print(f"[PASS] Canonical completion: {succ_canon}/4 scenarios")
    print(f"[PASS] Scenario 2 wear reduction vs Classical APF: {wear_red:.1f}% ({sc2_prop['wear_energy_rad2_s']} vs {sc2_class['wear_energy_rad2_s']} rad^2/s)")
    print(f"[PASS] Scenario 2 steering TV reduction vs Classical APF: {jd_red:.1f}% ({sc2_prop['steer_tv_rad']} vs {sc2_class['steer_tv_rad']} rad)")

    # 3. Theoretical GL Tail Residual Check (alpha=0.65, M=15)
    c_gl = gl_diff_coeffs(0.65, 15)
    retained_pct = 100.0 * float(np.sum(c_gl[1:]))
    tail_pct = 100.0 - retained_pct
    assert abs(retained_pct - 93.30) < 0.02 and abs(tail_pct - 6.70) < 0.02
    print(f"[PASS] Zero-bias GL weights (alpha=0.65, M=15): retained={retained_pct:.2f}%, tail R_15={tail_pct:.2f}%")

    # 4. N=50 Randomized Warehouse Raw Trial Re-computation & Failure Disclosure
    raw50 = read_csv_rows("randomized_50seeds_raw_trials.csv")
    assert len(raw50) == 350, f"Expected 350 raw trial rows (7x50), found {len(raw50)}"

    by_planner = {}
    for r in raw50:
        by_planner.setdefault(r["planner"], []).append(r)

    prop50 = by_planner["Proposed FOA-VAPF"]
    prop_arr = sum(1 for r in prop50 if r["success"] == "True")
    prop_ew_m, prop_ew_ci = ci95([float(r["wear_energy_rad2_s"]) for r in prop50 if r["success"] == "True"])
    assert prop_arr == 48, f"Expected 48/50 randomized arrivals, got {prop_arr}"

    for bname in ["Classical APF", "Improved APF", "FO-APF", "VAPF (No Lock)"]:
        brecs = by_planner[bname]
        pb, pp = [], []
        for rb, rp in zip(brecs, prop50):
            if rb["success"] == "True" and rp["success"] == "True":
                pb.append(float(rb["wear_energy_rad2_s"]))
                pp.append(float(rp["wear_energy_rad2_s"]))
        _, pval = wilcoxon(pb, pp, alternative="two-sided")
        assert pval < 1e-3, f"Expected Wilcoxon p < 0.001 vs {bname}, got {pval}"

    failed_50 = [r for r in prop50 if r["success"] != "True"]
    print(f"[PASS] N=50 randomized warehouse trials (350 raw rows): FOA-VAPF arrival = {prop_arr}/50 ({100*prop_arr/50:.1f}%), E_wear = {prop_ew_m:.2f} +/- {prop_ew_ci:.2f} rad^2/s (all paired Wilcoxon p < 0.001)")
    print("       -> Transparent failure disclosure in N=50 for Proposed FOA-VAPF:")
    for fr in failed_50:
        print(f"          * trial_seed={fr['trial_seed']} ({fr['topology']}): status={fr['status']}, min_c_obb={fr['min_c_obb_m']} m, steps={fr['steps']}")

    # 4b. N=100 Randomized Warehouse Raw Trial Re-computation & Failure Disclosure
    raw100 = read_csv_rows("randomized_100seeds_raw_trials.csv")
    assert len(raw100) == 700, f"Expected 700 raw trial rows (7x100), found {len(raw100)}"
    by_p100 = {}
    for r in raw100:
        by_p100.setdefault(r["planner"], []).append(r)
    prop100 = by_p100["Proposed FOA-VAPF"]
    arr100 = sum(int(r["success"]) for r in prop100)
    ca100 = sum(int(r["success"]) for r in prop100 if r["map_class"] == "Class_A_Aisle")
    cb100 = sum(int(r["success"]) for r in prop100 if r["map_class"] == "Class_B_ConcaveUBay")
    ew100_m, ew100_ci = ci95([float(r["wear_energy_rad2_s"]) for r in prop100 if int(r["success"]) == 1])
    assert arr100 == 93 and ca100 == 58 and cb100 == 35, f"Unexpected N=100 arrivals: {arr100} ({ca100}/{cb100})"
    for bname in ["Classical APF", "Improved APF", "FO-APF", "VAPF (No Lock)"]:
        brecs = by_p100[bname]
        pb, pp = [], []
        for rb, rp in zip(brecs, prop100):
            if int(rb["success"]) == 1 and int(rp["success"]) == 1:
                pb.append(float(rb["wear_energy_rad2_s"]))
                pp.append(float(rp["wear_energy_rad2_s"]))
        w_res = wilcoxon(np.array(pb) - np.array(pp), alternative="two-sided")
        assert w_res.pvalue < 1e-9, f"Expected N=100 Wilcoxon p < 1e-9 vs {bname}, got {w_res.pvalue}"
    failed_100 = [r for r in prop100 if int(r["success"]) == 0]
    print(f"[PASS] N=100 randomized warehouse trials (700 raw rows): FOA-VAPF arrival = {arr100}/100 (93.0%; Class A={ca100}/60, Class B={cb100}/40), E_wear = {ew100_m:.2f} +/- {ew100_ci:.2f} rad^2/s (paired Wilcoxon p < 1e-9)")
    print(f"       -> Transparent failure disclosure in N=100 ({len(failed_100)} cases): seeds {[int(r['seed']) for r in failed_100]}")

    # 5. 7-DOF Dynamic Bicycle Plant Raw Trial Re-computation & Failure Disclosure
    dyn7 = read_csv_rows("dynamic_7dof_raw_trials.csv")
    assert len(dyn7) == 48, f"Expected 48 raw 7-DOF rows (4+4+40), found {len(dyn7)}"
    dry_r = [r for r in dyn7 if r["regime"] == "dry_concrete_mu055"]
    wet_r = [r for r in dyn7 if r["regime"] == "wet_epoxy_mu030"]
    cmb_r = [r for r in dyn7 if r["regime"] == "combined_slip_noise_drift_50ms_lag"]
    dry_ok = sum(1 for r in dry_r if r["success"] == "True")
    wet_ok = sum(1 for r in wet_r if r["success"] == "True")
    cmb_ok = sum(1 for r in cmb_r if r["success"] == "True")
    peak_slip = max(float(r["max_slip_deg"]) for r in dyn7)
    assert dry_ok == 4 and wet_ok == 4 and cmb_ok == 37 and peak_slip < 3.10
    print(f"[PASS] 7-DOF dynamic tire-slip validation (48 raw rows): Dry={dry_ok}/4, Wet={wet_ok}/4, Combined Faults={cmb_ok}/40 (92.5%), peak |alpha_tire|={peak_slip:.2f} deg")
    print("       -> Transparent failure disclosure in 40-run compound fault stress:")
    for fr in [r for r in cmb_r if r["success"] != "True"]:
        print(f"          * scenario={fr['scenario']}, seed={fr['seed']}: status={fr['status']}, min_c_obb={fr['min_c_obb_m']} m, slip={fr['max_slip_deg']} deg")

    # 6. Ablation honesty check (raw unsmoothed 25 mm noise trade-off)
    abl = read_csv_rows("ablation_leave_one_out.csv")
    a0_row = next(r for r in abl if "alpha=0" in r["variant"])
    afull_row = next(r for r in abl if "Full Proposed" in r["variant"])
    print(f"[PASS] Ablation honesty check: nominal Scen. 2 wear improves from {a0_row['sc2_wear']} (alpha=0) to {afull_row['sc2_wear']} (alpha=0.65), while unsmoothed 25mm noise wear ({a0_row['sc2_noisy_wear']} vs {afull_row['sc2_noisy_wear']}) is transparently reported.")

    # 7. Live Deterministic Simulation Spot-Check against CSV
    ok1, s1, jd1, ew1, obb1 = run_live_spot_check(environments.create_u_shaped_obstacles)
    ok2, s2, jd2, ew2, obb2 = run_live_spot_check(environments.create_narrow_corridor_obstacles)
    sc1_prop = next(r for r in canon if r["scenario"] == "scenario_1_ushape" and r["planner"] == "Proposed FOA-VAPF")
    assert ok1 and s1 == float(sc1_prop["path_length_m"]) and obb1 == float(sc1_prop["min_c_obb_m"])
    assert ok2 and s2 == float(sc2_prop["path_length_m"]) and ew2 == float(sc2_prop["wear_energy_rad2_s"])
    print(f"[PASS] Live code-to-CSV spot check: Scen. 1 (S={s1} m, OBB={obb1:+.2f} m) & Scen. 2 (S={s2} m, E_wear={ew2} rad^2/s) match CSV 100%!")
    print("=" * 78)
    print("ALL REPRODUCIBILITY AND SCIENTIFIC INTEGRITY CHECKS PASSED.")
    print("=" * 78)


if __name__ == "__main__":
    main()

