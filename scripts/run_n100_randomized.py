"""
run_n100_benchmark.py
Executes 100 independent randomized warehouse trials (seeds 0..99; env RNG 1000..1099,
sensor RNG 500..599, lidar_noise_std=0.010 m, estimate_vel=True) across 7 mapless
Ackermann planners in parallel, verifies exact parity on seeds 0..49, and computes:
  - Arrival rate + Wilson 95% CI
  - Mean +/- 95% CI on path length, time, steering TV, actuator wear, min OBB clearance
  - Class A (aisle, 60 maps) vs Class B (concave U-bay + 2 curving agents, 40 maps) breakdown
  - Paired McNemar exact tests + Holm-Bonferroni p-values
  - Complete paired Wilcoxon signed-rank tests (W, Z, n_pair, p_raw, p_holm, rank-biserial r)
  - Paired-subset comparison on mutually successful trials (exposing survivorship bias!)
"""

import concurrent.futures
import csv
import json
import math
import os
import sys
import time
import numpy as np
from scipy.stats import wilcoxon, binomtest, rankdata

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.run_experiments import simulate_planner, make_planners
from src import environments

DATA_DIR = os.path.join(REPO_ROOT, "data")
N_SEEDS = 100


def run_single_seed(seed: int):
    map_class = "Class_A_Aisle" if (seed % 5) not in (0, 2) else "Class_B_ConcaveUBay"
    env_fn = lambda s=seed: environments.create_randomized_warehouse_trial(s)
    planners = make_planners(include_nmpc=False)
    rows = []
    for name, planner in planners.items():
        res = simulate_planner(
            planner, env_fn, max_time=80.0, dt=0.05,
            lidar_noise_std=0.010, estimate_vel=True, seed=500 + seed
        )
        rows.append({
            "seed": seed,
            "env_rng_seed": 1000 + seed,
            "sensor_rng_seed": 500 + seed,
            "map_class": map_class,
            "planner": name,
            "status": res["status"],
            "success": int(res["success"]),
            "collision": int(res["collision"]),
            "trapped": int((not res["success"]) and (not res["collision"])),
            "steps": res["steps"],
            "total_time_s": res["total_time"],
            "path_length_m": res["path_length"],
            "steer_tv_rad": res["steer_tv"],
            "yaw_tv_rad": res["yaw_osc"],
            "wear_energy_rad2_s": res["wear_energy"],
            "min_c_3disc_m": res["min_c_3disc"],
            "min_c_obb_m": res["min_c_obb"],
            "max_curv_inv_m": res["max_curv"],
            "max_steer_rate_deg_s": res["max_steer_rate_deg"],
            "mean_step_ms": res["mean_ms"],
            "p99_step_ms": res["p99_ms"],
        })
    return seed, rows


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


def mean_ci95(vals):
    if not vals:
        return None, None
    arr = np.array(vals, dtype=float)
    m = float(np.mean(arr))
    if len(arr) < 2:
        return round(m, 2), 0.0
    hw = 1.96 * float(np.std(arr, ddof=1)) / math.sqrt(len(arr))
    return round(m, 2), round(hw, 2)


def mcnemar_exact(b_ok: np.ndarray, p_ok: np.ndarray):
    n10 = int(np.sum((p_ok == 1) & (b_ok == 0)))
    n01 = int(np.sum((p_ok == 0) & (b_ok == 1)))
    n_disc = n10 + n01
    if n_disc == 0:
        return n10, n01, 1.0
    pval = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return n10, n01, pval


def wilcoxon_full(x_prop: np.ndarray, x_base: np.ndarray):
    """
    Paired two-sided Wilcoxon signed-rank test on diff = x_base - x_prop.
    Positive r_rb / Z indicates baseline > proposed (proposed has lower wear/steering).
    """
    d = x_base - x_prop
    nz = d[np.abs(d) > 1e-12]
    n_eff = int(nz.size)
    pm, pci = mean_ci95(list(x_prop))
    bm, bci = mean_ci95(list(x_base))
    if n_eff < 2:
        return {
            "n_pair": int(len(d)), "n_nonzero": n_eff,
            "W": None, "Z": None, "p_raw": None, "r_rb": None,
            "prop_mean": pm, "prop_ci95": pci, "base_mean": bm, "base_ci95": bci,
            "pct_reduction_vs_base": None,
        }
    res = wilcoxon(nz, alternative="two-sided", method="auto")
    w_stat = float(res.statistic)
    p_raw = float(res.pvalue)
    ranks = rankdata(np.abs(nz))
    t_pos = float(np.sum(ranks[nz > 0]))
    t_neg = float(np.sum(ranks[nz < 0]))
    total_rank_sum = n_eff * (n_eff + 1.0) / 2.0
    r_rb = (t_pos - t_neg) / total_rank_sum
    mean_w = total_rank_sum / 2.0
    std_w = math.sqrt(n_eff * (n_eff + 1.0) * (2.0 * n_eff + 1.0) / 24.0)
    z_val = (t_pos - mean_w) / std_w if std_w > 0 else 0.0
    pct_red = 100.0 * (float(np.mean(x_base)) - float(np.mean(x_prop))) / max(float(np.mean(x_base)), 1e-9)
    return {
        "n_pair": int(len(d)),
        "n_nonzero": n_eff,
        "W": round(w_stat, 1),
        "T_pos": round(t_pos, 1),
        "T_neg": round(t_neg, 1),
        "Z": round(z_val, 2),
        "p_raw": p_raw,
        "r_rb": round(r_rb, 3),
        "prop_mean": pm, "prop_ci95": pci,
        "base_mean": bm, "base_ci95": bci,
        "pct_reduction_vs_base": round(pct_red, 1),
    }


def holm_bonferroni(pvals_dict):
    items = [(k, v) for k, v in pvals_dict.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def main():
    t0 = time.perf_counter()
    print(f"Running N={N_SEEDS} randomized trials in parallel (lidar_noise=0.010 m, estimate_vel=True)...", flush=True)
    seed_results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for done_cnt, (sd, rows) in enumerate(ex.map(run_single_seed, range(N_SEEDS)), start=1):
            seed_results[sd] = rows
            if done_cnt % 25 == 0:
                print(f"  Completed {done_cnt}/{N_SEEDS} seeds ({time.perf_counter()-t0:.1f} s)", flush=True)

    planner_names = list(make_planners(include_nmpc=False).keys())
    raw_rows = []
    by_planner = {name: [] for name in planner_names}
    for sd in range(N_SEEDS):
        for r in seed_results[sd]:
            raw_rows.append(r)
            by_planner[r["planner"]].append(r)

    # Sanity check seeds 0..49 against original 50-seed benchmark!
    first50_prop = sum(r["success"] for r in by_planner["Proposed FOA-VAPF"][:50])
    first50_vapf = sum(r["success"] for r in by_planner["VAPF (No Lock)"][:50])
    first50_clas = sum(r["success"] for r in by_planner["Classical APF"][:50])
    print(f"[PARITY CHECK seeds 0..49] FOA-VAPF={first50_prop}/50 (expect 48), VAPF={first50_vapf}/50 (expect 30), Classical={first50_clas}/50 (expect 29)", flush=True)

    raw_csv = os.path.join(DATA_DIR, "randomized_100seeds_raw_trials.csv")
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    prop_rows = by_planner["Proposed FOA-VAPF"]
    prop_ok_arr = np.array([r["success"] for r in prop_rows], dtype=int)
    prop_fail_seeds = [r["seed"] for r in prop_rows if r["success"] == 0]

    summary = {
        "n_seeds": N_SEEDS,
        "env_rng_scheme": "numpy.random.default_rng(1000 + seed), seed in 0..99",
        "sensor_rng_scheme": "numpy.random.default_rng(500 + seed), lidar_noise_std=0.010 m, estimate_vel=True",
        "proposed_failure_seeds": prop_fail_seeds,
        "planners": {},
    }

    mcnemar_pvals = {}
    wilc_wear_pvals = {}
    wilc_stv_pvals = {}

    for name in planner_names:
        rows = by_planner[name]
        ok_rows = [r for r in rows if r["success"] == 1]
        n_ok = len(ok_rows)
        n_col = sum(r["collision"] for r in rows)
        n_trap = sum(r["trapped"] for r in rows)
        ci_lo, ci_hi = wilson_ci(n_ok, N_SEEDS)

        ca = [r for r in rows if r["map_class"] == "Class_A_Aisle"]
        cb = [r for r in rows if r["map_class"] == "Class_B_ConcaveUBay"]
        ca_ok = sum(r["success"] for r in ca)
        cb_ok = sum(r["success"] for r in cb)

        S_m, S_ci = mean_ci95([r["path_length_m"] for r in ok_rows])
        T_m, T_ci = mean_ci95([r["total_time_s"] for r in ok_rows])
        Jd_m, Jd_ci = mean_ci95([r["steer_tv_rad"] for r in ok_rows])
        Ew_m, Ew_ci = mean_ci95([r["wear_energy_rad2_s"] for r in ok_rows])
        C_m, C_ci = mean_ci95([r["min_c_obb_m"] for r in ok_rows])

        entry = {
            "n_success": n_ok,
            "arrival_rate_pct": round(100.0 * n_ok / N_SEEDS, 1),
            "wilson_95ci_pct": [round(ci_lo, 1), round(ci_hi, 1)],
            "n_collision": n_col,
            "n_trapped": n_trap,
            "class_A_aisle_ok": f"{ca_ok}/{len(ca)}",
            "class_B_concave_ok": f"{cb_ok}/{len(cb)}",
            "S_mean": S_m, "S_ci95": S_ci,
            "Tf_mean": T_m, "Tf_ci95": T_ci,
            "Jd_mean": Jd_m, "Jd_ci95": Jd_ci,
            "Ewear_mean": Ew_m, "Ewear_ci95": Ew_ci,
            "Cobb_mean": C_m, "Cobb_ci95": C_ci,
        }

        if name != "Proposed FOA-VAPF":
            base_ok_arr = np.array([r["success"] for r in rows], dtype=int)
            n10, n01, p_mc = mcnemar_exact(base_ok_arr, prop_ok_arr)
            entry["mcnemar_vs_proposed"] = {"n10_prop_only": n10, "n01_base_only": n01, "p_raw": p_mc}
            mcnemar_pvals[name] = p_mc

            both_idx = [i for i in range(N_SEEDS) if prop_rows[i]["success"] == 1 and rows[i]["success"] == 1]
            xp_wear = np.array([prop_rows[i]["wear_energy_rad2_s"] for i in both_idx], dtype=float)
            xb_wear = np.array([rows[i]["wear_energy_rad2_s"] for i in both_idx], dtype=float)
            xp_stv = np.array([prop_rows[i]["steer_tv_rad"] for i in both_idx], dtype=float)
            xb_stv = np.array([rows[i]["steer_tv_rad"] for i in both_idx], dtype=float)
            xp_time = np.array([prop_rows[i]["total_time_s"] for i in both_idx], dtype=float)
            xb_time = np.array([rows[i]["total_time_s"] for i in both_idx], dtype=float)

            w_wear = wilcoxon_full(xp_wear, xb_wear)
            w_stv = wilcoxon_full(xp_stv, xb_stv)
            w_time = wilcoxon_full(xp_time, xb_time)
            entry["wilcoxon_wear_paired"] = w_wear
            entry["wilcoxon_steer_tv_paired"] = w_stv
            entry["wilcoxon_time_paired"] = w_time
            if w_wear["p_raw"] is not None:
                wilc_wear_pvals[name] = w_wear["p_raw"]
            if w_stv["p_raw"] is not None:
                wilc_stv_pvals[name] = w_stv["p_raw"]

        summary["planners"][name] = entry

    mc_adj = holm_bonferroni(mcnemar_pvals)
    ww_adj = holm_bonferroni(wilc_wear_pvals)
    ws_adj = holm_bonferroni(wilc_stv_pvals)

    for name in planner_names:
        if name == "Proposed FOA-VAPF":
            continue
        summary["planners"][name]["mcnemar_vs_proposed"]["p_holm"] = mc_adj.get(name)
        summary["planners"][name]["wilcoxon_wear_paired"]["p_holm"] = ww_adj.get(name)
        summary["planners"][name]["wilcoxon_steer_tv_paired"]["p_holm"] = ws_adj.get(name)

    sum_json = os.path.join(DATA_DIR, "randomized_100seeds_summary.json")
    with open(sum_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    sum_csv = os.path.join(DATA_DIR, "randomized_100seeds_summary.csv")
    csv_fields = [
        "planner", "n_success", "arrival_rate_pct", "wilson_ci95_lo", "wilson_ci95_hi",
        "n_collision", "n_trapped", "class_A_aisle_ok", "class_B_concave_ok",
        "S_mean", "S_ci95", "Tf_mean", "Tf_ci95", "Jd_mean", "Jd_ci95",
        "Ewear_mean", "Ewear_ci95", "Cobb_mean", "Cobb_ci95",
        "mcnemar_p_holm", "wilc_wear_n", "wilc_wear_W", "wilc_wear_Z",
        "wilc_wear_p_raw", "wilc_wear_p_holm", "wilc_wear_r_rb",
        "paired_prop_wear", "paired_base_wear", "paired_wear_red_pct"
    ]
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for name, e in summary["planners"].items():
            ww = e.get("wilcoxon_wear_paired", {})
            mc = e.get("mcnemar_vs_proposed", {})
            w.writerow({
                "planner": name,
                "n_success": e["n_success"],
                "arrival_rate_pct": e["arrival_rate_pct"],
                "wilson_ci95_lo": e["wilson_95ci_pct"][0],
                "wilson_ci95_hi": e["wilson_95ci_pct"][1],
                "n_collision": e["n_collision"],
                "n_trapped": e["n_trapped"],
                "class_A_aisle_ok": e["class_A_aisle_ok"],
                "class_B_concave_ok": e["class_B_concave_ok"],
                "S_mean": e["S_mean"], "S_ci95": e["S_ci95"],
                "Tf_mean": e["Tf_mean"], "Tf_ci95": e["Tf_ci95"],
                "Jd_mean": e["Jd_mean"], "Jd_ci95": e["Jd_ci95"],
                "Ewear_mean": e["Ewear_mean"], "Ewear_ci95": e["Ewear_ci95"],
                "Cobb_mean": e["Cobb_mean"], "Cobb_ci95": e["Cobb_ci95"],
                "mcnemar_p_holm": mc.get("p_holm"),
                "wilc_wear_n": ww.get("n_pair"),
                "wilc_wear_W": ww.get("W"),
                "wilc_wear_Z": ww.get("Z"),
                "wilc_wear_p_raw": ww.get("p_raw"),
                "wilc_wear_p_holm": ww.get("p_holm"),
                "wilc_wear_r_rb": ww.get("r_rb"),
                "paired_prop_wear": ww.get("prop_mean"),
                "paired_base_wear": ww.get("base_mean"),
                "paired_wear_red_pct": ww.get("pct_reduction_vs_base"),
            })

    print(f"\n=== N={N_SEEDS} RANDOMIZED BENCHMARK COMPLETE ({time.perf_counter()-t0:.1f} s) ===", flush=True)
    print("Proposed failure seeds:", prop_fail_seeds, flush=True)
    for name, e in summary["planners"].items():
        print(
            f"{name:18s} | Arr={e['arrival_rate_pct']:5.1f}% [{e['wilson_95ci_pct'][0]:.1f},{e['wilson_95ci_pct'][1]:.1f}] "
            f"| Col={e['n_collision']:2d} Trap={e['n_trapped']:2d} | A={e['class_A_aisle_ok']} B={e['class_B_concave_ok']} "
            f"| S={e['S_mean']}+/-{e['S_ci95']} T={e['Tf_mean']}+/-{e['Tf_ci95']} Jd={e['Jd_mean']}+/-{e['Jd_ci95']} Ew={e['Ewear_mean']}+/-{e['Ewear_ci95']} C={e['Cobb_mean']}",
            flush=True
        )
        if "wilcoxon_wear_paired" in e:
            ww = e["wilcoxon_wear_paired"]
            ws = e["wilcoxon_steer_tv_paired"]
            mc = e["mcnemar_vs_proposed"]
            print(
                f"   McNemar(n10={mc['n10_prop_only']}, n01={mc['n01_base_only']}, p_holm={mc['p_holm']:.2e}) | "
                f"WilcWear(n={ww['n_pair']}, W={ww['W']}, Z={ww['Z']}, p_raw={ww['p_raw']}, p_holm={ww['p_holm']}, r_rb={ww['r_rb']}) "
                f"| Paired Ew: Prop={ww['prop_mean']}+/-{ww['prop_ci95']} vs Base={ww['base_mean']}+/-{ww['base_ci95']} ({ww['pct_reduction_vs_base']}%)",
                flush=True
            )
            print(
                f"   WilcStv (n={ws['n_pair']}, W={ws['W']}, Z={ws['Z']}, p_raw={ws['p_raw']}, p_holm={ws['p_holm']}, r_rb={ws['r_rb']}) "
                f"| Paired Jd: Prop={ws['prop_mean']}+/-{ws['prop_ci95']} vs Base={ws['base_mean']}+/-{ws['base_ci95']} ({ws['pct_reduction_vs_base']}%)",
                flush=True
            )


if __name__ == "__main__":
    main()

