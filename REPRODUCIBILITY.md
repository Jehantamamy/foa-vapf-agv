# Reproducibility & Verification Guide

This document explains how to reproduce every numerical result, statistical test, and figure in this repository from scratch, what is bit-for-bit deterministic across platforms, and how to export an anonymized bundle if needed for double-blind review.

---

## 1. Environment Setup

Tested with **Python 3.10–3.12** on Windows, Linux, and macOS (reference runs recorded on Python `3.11.9`, single-threaded on an AMD Ryzen 7 5800H CPU @ `3.20 GHz`).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Step-by-Step Verification Commands

| Command | Typical Runtime | Purpose |
| :--- | :---: | :--- |
| `python scripts/verify_claims.py` | **~5 s** | Audits `data/*.csv` and `*.npz`, recomputes 95% CIs and Wilcoxon $p$-values from raw trial rows, prints all failure seeds, and runs live simulation spot-checks on Scenarios 1 & 2. |
| `python scripts/run_experiments.py --replot` | **~5 s** | Regenerates vector `.pdf` and `.png` plots in `figures/` from `data/benchmark_summary.json` and `data/trajectories_canonical.npz` (`allow_pickle=False`). |
| `python scripts/run_experiments.py --quick` | **~25–35 s** | Runs closed-loop simulations of Proposed FOA-VAPF and fast baselines across Canonical Scenarios 1–4 (skipping slow Python SLSQP NMPC). |
| `python scripts/run_experiments.py --full` | **~12–18 min** | Re-runs the canonical suite *including* 12-step SLSQP NMPC (`AckermannNMPC`), updating `data/canonical_scenarios_1_to_4.csv`. |
| `python scripts/export_anonymous_bundle.py` | **~2 s** | Builds `foa-vapf-anonymous-supplement.zip` with author/institution identifiers scrubbed for double-blind review portals. |

---

## 3. Deterministic vs. Hardware-Dependent Quantities

1. **Deterministic Trajectory & Statistical Metrics (`100%` Replicable):**
   - All scenarios without sensor noise (`Canonical Scenarios 1–4`, `Extended Traps 1b–1d`, `Nominal Ablation`, `Nominal Sensitivity`) are deterministic ODE/difference-equation rollouts and reproduce exact `path_length_m`, `total_time_s`, `steer_tv_rad`, `wear_energy_rad2_s`, and `min_c_obb_m` across OSes.
   - All stochastic experiments (`Scenario 4b`, `50-Seed Randomized Warehouse`, `40-Run 7-DOF Fault Stress`, `320-Run Monte Carlo Noise + Delay`) use explicit `numpy.random.default_rng(seed)` instances documented in `data/parameters_and_environment.json`. On identical NumPy major versions (`NumPy 1.26+` / `2.x` PCG64), every individual seed reproduces identically.
2. **Host-Dependent Timing Metrics (`mean_step_ms`, `p99_step_ms`, `max_step_ms`):**
   - Wall-clock execution times in `cpu_wcet_memory_profile.csv` reflect single-thread Python `time.perf_counter()` measurements on the reference CPU (`AMD Ryzen 7 5800H`, `3.20 GHz`). Relative speedups between planners remain consistent across x86-64/ARM hosts, while absolute millisecond numbers scale with CPU clock speed and OS scheduling.

---

## 4. Pre-Publication Repository Hygiene

Because the companion manuscript is **currently under peer review (unpublished)**:
- Private manuscript source files (`manuscript.tex`, `manuscript.pdf`, `title_page.*`, `COVER_LETTER.txt`) are **intentionally excluded** from this repository and blocked in `.gitignore` to comply with journal pre-publication policies and prevent automated similarity-check false positives.
- Once peer review concludes and a final DOI is assigned, `CITATION.cff` and `README.md` will be updated with the published bibliographic record.

