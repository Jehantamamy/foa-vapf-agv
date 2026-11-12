# FOA-VAPF: Fractional-Order Adaptive Vortex Potential Field for Ackermann AGVs

> **Pre-Publication Notice (Manuscript Under Peer Review — Unpublished)**
>
> This open repository provides the complete simulation source code, benchmark environments, seed-locked raw experimental logs (`CSV`/`JSON`/`NPZ`), and automated verification scripts accompanying our working manuscript:
>
> **"Fractional-Order Adaptive Vortex Potential Field for Ackermann Autonomous Ground Vehicles"**
>
> *Note:* Because the manuscript is currently undergoing peer review and has **not yet been published**, the full manuscript PDF is intentionally omitted from this repository to respect journal review policies. All underlying algorithms, fixed hyperparameters, benchmark scenarios, and raw trial-by-trial datasets—**including all failure and timeout cases**—are openly available here for independent inspection and replication.

---

## Overview

Closed-form Artificial Potential Field (APF) controllers run in sub-millisecond time on low-power industrial microcontrollers, but standard APF formulations struggle on car-like Ackermann Autonomous Ground Vehicles (AGVs) due to concave-pocket deadlocks, Goal Non-Reachability with Obstacles Nearby (GNRON), narrow-aisle steering chattering, swept overhang corner clipping, and DC force bias under naively truncated fractional derivatives.

This repository implements **FOA-VAPF** alongside **seven baseline local planners** under a **single scenario-invariant parameter set** dimensioned for an ISO 3691-4:2023 pallet AGV ($L = 1.20\text{ m}$, $W_v = 0.80\text{ m}$, $L_f = L_r = 0.20\text{ m}$, $v_{\max} = 1.25\text{ m/s}$, $\delta_{\max} = 35^\circ$, $\dot{\delta}_{\max} = 45^\circ/\text{s}$):

1. **Front-Axle Projection, 3-Disc Full-Footprint Enclosure, & $\mathcal{C}^1$ Pure Pursuit:** Evaluates potential forces at the steered front axle $\mathbf{p}_f$, encloses the $1.60\text{ m} \times 0.80\text{ m}$ overhanging chassis with three equal discs ($r_{body} = 0.50\text{ m}$), and eliminates the $\pm\pi$ turnaround singularity of standard $\sin e_\psi$ pure pursuit.
2. **Dual-Level Hysteresis Vortex Field:** Combines per-obstacle and progress-gated ($\Delta d_{esc} = 0.60\text{ m}$) concave-cluster chirality latches to escape symmetric U-traps, tilted asymmetric U-bays, and acute V-funnels without introducing spurious interior lock equilibria.
3. **GNRON-Free & Latched 3-Disc Collision-Cone Dynamic Field:** Pairs quadratic goal-distance scaling with a track-latched relative-velocity lateral deflection force for curving, sinusoidal-weaving, and stop-and-go warehouse traffic under causal noisy velocity tracking.
4. **Zero-Bias Truncated Grünwald–Letnikov $PD^\alpha$ Filter ($\alpha = 0.65, M = 15$):** Pairwise-difference fractional lead-lag operator guaranteeing exact zero steady-state DC force bias for any finite memory $M \ge 1$, unconditional BIBO stability, white-noise attenuation relative to integer PD ($\alpha = 1$), and sampling-rate invariance across $10\text{--}50\text{ Hz}$ ($T_{mem} = 0.75\text{ s}$).

---

## Repository Structure

```text
foa-vapf-agv/
├── src/                                  # Core Python simulation & controller modules
│   ├── robot_model.py                    # 5-state kinematic & 7-state tire-slip/servo dynamic AGV models
│   ├── apf_planners.py                   # Classical, Improved, FO-APF, VAPF (No Lock), & Proposed FOA-VAPF
│   ├── sota_planners.py                  # Vectorized Ackermann DWA, Affine CBF-QP, & 12-step SLSQP NMPC
│   └── environments.py                   # Canonical Scenarios 1-4, multi-traps 1b-1d, 5-agent 4b, & 50-seed generator
├── data/                                 # Replicable open experimental datasets (CSV, JSON, safe NPZ; zero .pkl)
│   ├── parameters_and_environment.json   # Exact fixed plant/controller parameters & RNG seed registry
│   ├── canonical_scenarios_1_to_4.csv    # 32 runs (8 planners x 4 canonical scenarios)
│   ├── extended_traps_and_4b.csv         # Tilted U-trap, V-funnel, severe GNRON, & 5-agent maneuvering 4b
│   ├── ablation_leave_one_out.csv        # 8 controller variants across 7 diagnostic scenarios + 25mm noisy wear
│   ├── sensitivity_fractional_filter.csv # Sweeps over order alpha, memory M, and sampling rate f_s (10-50 Hz)
│   ├── randomized_50seeds_raw_trials.csv # All 350 individual trials (7 planners x 50 seeds, unfiltered)
│   ├── randomized_50seeds_summary.csv    # Mean +/- 95% CI & paired two-sided Wilcoxon p-values
│   ├── dynamic_7dof_raw_trials.csv       # All 48 runs on 7-state tire-slip plant (dry, wet, & 40-run fault stress)
│   ├── monte_carlo_noise_delay_raw.csv   # All 320 runs (4 planners x 4 LiDAR noise levels x 20 seeds + 50ms lag)
│   ├── cpu_wcet_memory_profile.csv       # 1,000-cycle warm-cache Python latency, SRAM bytes, & Cortex-M7 budget
│   ├── benchmark_summary.json            # Structured summary across all 9 benchmark suites
│   └── trajectories_canonical.npz        # Safe compressed trajectory arrays (loadable with allow_pickle=False)
├── scripts/
│   ├── verify_claims.py                  # 5-second audit of raw CSVs, statistical tests, failure seeds, & live parity
│   ├── run_experiments.py                # CLI runner (--quick, --replot, --full)
│   └── export_anonymous_bundle.py        # Exports scrubbed zip archive for double-blind review portals
├── figures/                              # Pre-rendered publication vector PDFs and 300-DPI PNG previews
├── DATA_DICTIONARY.md                    # Column definitions, units, and mathematical formulas for all CSVs
├── REPRODUCIBILITY.md                    # Step-by-step reproduction guide & determinism notes
├── CITATION.cff                          # Citation metadata (explicitly marked as unpublished / under review)
├── requirements.txt                      # Minimal scientific Python dependencies (numpy, scipy, matplotlib)
├── pyproject.toml                        # Standard Python package configuration
└── LICENSE                               # MIT License
```

---

## Quick Start & 5-Second Audit

```bash
git clone https://github.com/Jehantamamy/foa-vapf-agv.git
cd foa-vapf-agv
pip install -r requirements.txt

# 1. Verify all statistical claims, exact Wilcoxon p-values, failure seeds, and live simulation parity (~5 s):
python scripts/verify_claims.py

# 2. Run fast closed-loop benchmarks across Canonical Scenarios 1-4 (~25 s):
python scripts/run_experiments.py --quick

# 3. Regenerate figures safely from open JSON/NPZ data (~5 s, allow_pickle=False):
python scripts/run_experiments.py --replot
```

To re-run the entire benchmark suite including the computationally intensive 12-step Python SLSQP NMPC baseline (~12–18 minutes):
```bash
python scripts/run_experiments.py --full
```

---

## Key Experimental Summary & Transparent Limitations

### Summary of Benchmark Outcomes (Fixed Hyperparameters Across All Runs)
- **Canonical Scenarios 1–4:** FOA-VAPF completes **4/4 (100%)** scenarios collision-free ($C_{OBB} \ge +0.18\text{ m}$), cutting Scenario 2 narrow-aisle steering variation by **75.8%** ($4.19$ vs. $17.28\text{ rad}$) and actuator wear by **93.4%** ($0.83$ vs. $12.53\text{ rad}^2/\text{s}$) compared with Classical APF.
- **$N = 50$ Randomized Warehouse Trials (`data/randomized_50seeds_raw_trials.csv`):** Mapless local navigation without global waypoints yields **96.0% (48/50)** arrival for FOA-VAPF ($E_{wear} = 7.79 \pm 0.64\text{ rad}^2/\text{s}$, Wilcoxon $p < 0.001$ vs. Classical/Improved/FO-APF).
- **7-State Tire-Slip Dynamic Plant (`data/dynamic_7dof_raw_trials.csv`):** Achieves **4/4** arrival on dry concrete ($\mu = 0.55$, $|\alpha_{tire}|_{\max} = 2.80^\circ$) and wet epoxy ($\mu = 0.30$, $|\alpha_{tire}|_{\max} = 2.94^\circ$), and **92.5% (37/40)** arrival under simultaneous slippery floor ($\mu = 0.35$), servo lags, $25\text{ mm}$ LiDAR noise, Gauss–Markov pose drift ($30\text{ mm}$, $1.5^\circ$), online velocity tracking, and $50\text{ ms}$ actuation delay ($|\alpha_{tire}|_{\max} = 3.07^\circ$).
- **Embedded Footprint (`data/cpu_wcet_memory_profile.csv`):** Executes in **$0.365\text{ ms}$ mean ($0.402\text{ ms}$ P99)** in single-thread Python using **$< 600\text{ bytes}$** of static `float32` controller RAM.

### Honest Disclosure of Failure Cases & Scope Boundaries
To support fair comparison and future research, all non-ideal behaviors and failure cases are retained unfiltered in `data/`:
1. **Simulation-Only Validation Scope:** All experiments in this release are numerical simulations (5-state kinematic and 7-state tire-slip dynamic plants). Physical trials on an instrumented warehouse pallet AGV are planned as future work.
2. **Multi-Agent Bay-Exit Pinch Cases (`2/50` in `randomized_50seeds_raw_trials.csv`):** Because all planners run strictly as mapless local controllers without a global planner (e.g., Hybrid A*), FOA-VAPF incurs 2 grazing collisions (`trial_seed=5` and `trial_seed=17`, `min_c_obb = -0.00 m`, i.e., $< 5\text{ mm}$ bumper contact) out of 50 seeds when two curving obstacles pinch the AGV near a tilted concave bay exit.
3. **Soft Potential Barrier Under Compound Faults (`3/40` in `dynamic_7dof_raw_trials.csv`):** Potential fields do not guarantee hard set invariance when slippery tires, localization drift, noisy velocity estimation, and $50\text{ ms}$ transport delay coincide ($7.5\%$ collision rate in the worst-case 40-run stress regime). Real AGV deployments require an independent ISO 3691-4 safety-laser emergency stop zone.
4. **Raw Unsmoothed Derivative Noise (`ablation_leave_one_out.csv`):** When raw $25\text{ mm}$ white range jitter is injected directly without front-end scan filtering, $\alpha = 0$ exhibits lower actuator wear ($6.06\text{ rad}^2/\text{s}$) than derivative-enabled filters ($\alpha = 0.65$: $15.10\text{ rad}^2/\text{s}$; integer PD $\alpha = 1.0$: $20.78\text{ rad}^2/\text{s}$), illustrating the classic phase-lead vs. sensor-noise trade-off.

---

## Citation & License

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation details (currently marked as an **unpublished working paper under peer review**).

