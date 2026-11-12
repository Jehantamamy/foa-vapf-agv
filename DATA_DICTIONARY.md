# Data Dictionary & Metric Schema (`data/`)

All experimental outputs in this repository are stored in open, human-readable **CSV** and **JSON** files (plus one safe `allow_pickle=False` NumPy `.npz` archive for continuous trajectories). Unsafe Python `.pkl` files are deliberately excluded.

---

## 1. Metric Definitions and Physical Units

Every trajectory $\{(x[n], y[n], \theta[n], v[n], \delta[n])\}_{n=0}^{N_s}$ is evaluated at control step $\Delta t = 0.05\text{ s}$ ($20\text{ Hz}$, unless varied in the $f_s$ sweep) on an ISO 3691-4 Ackermann AGV ($L = 1.20\text{ m}$, $W_v = 0.80\text{ m}$, $L_f = L_r = 0.20\text{ m}$, $r_{body} = 0.50\text{ m}$):

| Column / Metric | Symbol | Unit | Mathematical Definition & Physical Meaning |
| :--- | :---: | :---: | :--- |
| `status` | -- | categorical | `Success` (any 3-disc center reaches $\le 0.35\text{ m}$ of $\mathbf{p}_g$ with $C_{OBB} > 0$), `Collision` ($C_{OBB} \le 0$), or `Trapped` ($T_f \ge 80.0\text{ s}$ without collision). |
| `path_length_m` | $S$ | $\text{m}$ | $\sum_{n=1}^{N_s} \sqrt{(x[n]-x[n-1])^2 + (y[n]-y[n-1])^2}$ (rear-axle path length; partial distance if `Collision`/`Trapped`). |
| `total_time_s` | $T_f$ | $\text{s}$ | $N_s \Delta t$ (mission elapsed time; `80.00` indicates timeout). |
| `steer_tv_rad` | $J_\delta$ | $\text{rad}$ | $\sum_{n=1}^{N_s} |\delta[n] - \delta[n-1]|$ (total steering variation). |
| `yaw_tv_rad` | $J_\theta$ | $\text{rad}$ | $\sum_{n=1}^{N_s} |\operatorname{wrap}_{(-\pi,\pi]}(\theta[n] - \theta[n-1])|$ (total heading variation). |
| `wear_energy_rad2_s` | $E_{wear}$ | $\text{rad}^2/\text{s}$ | $\sum_{n=1}^{N_s} \left(\frac{\delta[n] - \delta[n-1]}{\Delta t}\right)^2 \Delta t$ (quadratic steering-rate actuator wear proxy). |
| `min_c_3disc_m` | $C_{3\text{disc}}$ | $\text{m}$ | $\min_{n, j, i \in \{1,2,3\}} \|\mathbf{c}_i[n] - \mathbf{p}_{obs,j}[n]\| - (r_{obs,j} + r_{body})$ (conservative 3-disc clearance lower bound). |
| `min_c_obb_m` | $C_{OBB}$ | $\text{m}$ | Exact minimum signed Euclidean distance between the oriented $1.60\text{ m} \times 0.80\text{ m}$ rectangular chassis and any obstacle boundary (`<= 0.00` denotes physical collision). |
| `max_slip_deg` | $\|\alpha_{tire}\|_{\max}$ | $\text{deg}$ | Peak front/rear tire slip angle $\max_n \max(|\alpha_f[n]|, |\alpha_r[n]|)$ on the 7-state dynamic bicycle plant. |
| `max_alat_mps2` | $\|a_{lat}\|_{\max}$ | $\text{m/s}^2$ | Peak lateral acceleration on the 7-state dynamic bicycle plant. |
| `mean_step_ms`, `p99_step_ms` | -- | $\text{ms}$ | Single-thread Python 3.11 wall-clock planner execution time per control step (host-CPU dependent). |

---

## 2. File-by-File Inventory in `data/`

1. **`parameters_and_environment.json`**
   - Complete manifest of ISO 3691-4 plant constants, 7-DOF tire-slip/servo parameters, scenario-invariant FOA-VAPF hyperparameters, random seed registries, and reference software/CPU environment.

2. **`canonical_scenarios_1_to_4.csv`** (`32 rows` = `8 planners × 4 canonical scenarios`)
   - Scenarios: `scenario_1_ushape` (1a symmetric U-trap), `scenario_2_narrow_corridor` (47-obstacle staggered aisle), `scenario_3_dense_clutter` (17-obstacle field), and `scenario_4_dynamic` (crossing + oncoming dynamic agents).

3. **`extended_traps_and_4b.csv`** (`26 rows`)
   - Multi-topology local-minima & GNRON suite (`sc1b_oblique` $16^\circ$ asymmetric U-trap, `sc1c_vfunnel` acute V-pocket, `sc1d_gnron` 4-obstacle goal cluster) plus `sc4b_5agent_maneuvering` (5 curving/weaving/stop-and-go agents under $\sigma_{LiDAR} = 20\text{ mm}$ and causal 8-step velocity estimation, `seed=7`).

4. **`ablation_leave_one_out.csv`** (`8 rows`)
   - Leave-one-out diagnostic matrix across 8 controller variants (`w/o Front-Axle Guide`, `w/o C1 Pure-Pursuit`, `w/o Vortex`, `w/o Hysteresis Lock`, `w/o Dynamic Cone`, `alpha=0`, `alpha=1.0`, and `Full Proposed FOA-VAPF`) tested on 7 scenarios plus `25 mm` raw unsmoothed LiDAR noise in Scenario 2.

5. **`sensitivity_fractional_filter.csv`** (`18 rows`)
   - Sweep results in Scenario 2 across `order_alpha` ($\alpha \in \{0.0, 0.2, 0.4, 0.55, 0.65, 0.75, 0.85, 1.0\}$), `memory_M` ($M \in \{3, 5, 10, 15, 25, 40\}$ with theoretical tail residual $R_M(0.65)$), and `sampling_rate_fs` ($f_s \in \{10, 20, 40, 50\}\text{ Hz}$ with $M = \operatorname{round}(0.75 f_s)$).

6. **`randomized_50seeds_raw_trials.csv`** (`350 rows` = `7 planners × 50 seeds`)
   - Unfiltered trial-by-trial log for `trial_seed = 0..49` (`env_rng_seed = 1000..1049`, `sensor_rng_seed = 500..549`, $\sigma_{LiDAR} = 10\text{ mm}$, online velocity tracking). Includes all arrivals, stalls/timeouts, and collisions, including the two grazing-collision seeds (`trial_seed = 5` and `trial_seed = 17` in `concave_ubay_2dyn`) for Proposed FOA-VAPF.

7. **`randomized_50seeds_summary.csv`** (`7 rows`)
   - Aggregated arrival rates, collision counts, Mean $\pm$ 95% CI over successful arrivals, number of mutually successful paired seeds, and exact two-sided Wilcoxon signed-rank $p$-values on $E_{wear}$.

8. **`dynamic_7dof_raw_trials.csv`** (`48 rows` = `4 dry + 4 wet + 40 compound fault runs`)
   - Trial-by-trial closed-loop validation on `DynamicAckermannRobot` ($m = 380\text{ kg}$, $I_z = 100\text{ kg}\cdot\text{m}^2$, $\tau_v = 0.08\text{ s}$, $\tau_\delta = 0.06\text{ s}$):
     - `dry_concrete_mu055` ($\mu = 0.55$, $C_\alpha = 18\text{ kN/rad}$, `4/4` arrival);
     - `wet_epoxy_mu030` ($\mu = 0.30$, $C_\alpha = 9\text{ kN/rad}$, `4/4` arrival);
     - `combined_slip_noise_drift_50ms_lag` ($\mu = 0.35$, $C_\alpha = 10\text{ kN/rad}$, $\sigma_{LiDAR} = 25\text{ mm}$, Gauss–Markov pose drift $\sigma_{pos} = 30\text{ mm}$, $\sigma_\theta = 1.5^\circ$, online $\hat{\mathbf{v}}_{obs}$, $50\text{ ms}$ transport delay, `seeds = 800..809` $\times 4$ scenarios = `40 runs`, recording `37/40` arrivals and `3/40` collisions).

9. **`monte_carlo_noise_delay_raw.csv`** (`320 rows` = `4 planners × 4 noise levels × 20 seeds`)
   - Individual runs in Scenario 3 under $\sigma_{LiDAR} \in \{0, 20, 40, 60\}\text{ mm}$ combined with a 1-step ($50\text{ ms}$) actuation delay (`seed = 0..19`).

10. **`cpu_wcet_memory_profile.csv`** (`5 rows`)
    - 1,000-cycle warm-cache Python latency statistics (`mean`, `std`, `p95`, `p99`, `max`), static `float32` SRAM footprint, and $480\text{ MHz}$ ARM Cortex-M7 cycle estimates at $N_{obs} = 20, M = 15$.

11. **`benchmark_summary.json` & `trajectories_canonical.npz`**
    - Structured summary JSON and compressed NumPy trajectory arrays (`np.load(..., allow_pickle=False)`) used by `scripts/run_experiments.py --replot`.

