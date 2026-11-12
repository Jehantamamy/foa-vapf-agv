"""
environments.py
Benchmark Test Scenarios for Autonomous Ground Vehicle Path Planning:
Designed for an ISO 3691-4 Ackermann AGV (Width=0.80 m, Length=1.60 m, R_min=1.714 m).
Includes:
  - Canonical Scenarios 1-4 (U-Trap, Narrow Staggered Corridor, 17-Obstacle Clutter, Crossing/Oncoming Dynamic)
  - Extended Trap & GNRON Topologies (Oblique Asymmetric U-Trap, Acute V-Funnel Trap, Goal-Near-Obstacles GNRON)
  - Maneuvering 5-Agent Dynamic Stress Benchmark (curved, sinusoidal weaving, and stop-and-go agents)
  - 50-Seed Randomized Warehouse Configuration & Initial-Pose Generator for Statistical Testing
"""

import numpy as np
from typing import List, Tuple
try:
    from .apf_planners import Obstacle
except ImportError:
    from apf_planners import Obstacle


def create_u_shaped_obstacles() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 1 (1a): Symmetric Deep U-shaped concave trap (Local Minima Benchmark).
    """
    start_pos = np.array([1.0, 5.0])
    goal_pos = np.array([12.0, 5.0])

    obstacles = []
    for y in np.linspace(2.8, 7.2, 10):
        obstacles.append(Obstacle(7.0, y, 0.40))
    for x in np.linspace(4.5, 6.6, 6):
        obstacles.append(Obstacle(x, 7.2, 0.40))
    for x in np.linspace(4.5, 6.6, 6):
        obstacles.append(Obstacle(x, 2.8, 0.40))

    return start_pos, goal_pos, obstacles


def create_oblique_asymmetric_utrap() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 1b: Tilted (20 deg) Asymmetric U-Trap with unequal wing lengths across oblique path.
    """
    start_pos = np.array([1.0, 4.5])
    goal_pos = np.array([12.5, 6.5])

    ang = np.deg2rad(16.0)
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s], [s, c]])
    center = np.array([6.8, 5.5])

    local_pts = []
    for yl in np.linspace(-2.1, 2.1, 10):
        local_pts.append((0.4, yl))
    # Longer lower wing (-2.6 to 0.0), shorter upper wing (-1.8 to 0.0)
    for xl in np.linspace(-2.5, 0.0, 6):
        local_pts.append((xl, -2.1))
    for xl in np.linspace(-1.7, 0.0, 5):
        local_pts.append((xl, 2.1))

    obstacles = []
    for lx, ly in local_pts:
        pw = center + R @ np.array([lx, ly])
        obstacles.append(Obstacle(float(pw[0]), float(pw[1]), 0.38))
    return start_pos, goal_pos, obstacles


def create_v_funnel_trap() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 1c: Acute V-Shaped Converging Funnel Dead-End Pocket.
    """
    start_pos = np.array([1.0, 5.0])
    goal_pos = np.array([12.5, 5.0])

    obstacles = []
    # Converging upper and lower V-walls meeting at apex (7.4, 5.0)
    for alpha in np.linspace(0.0, 1.0, 8):
        x_u = 4.4 + alpha * 3.0
        y_u = 7.4 - alpha * 2.4
        obstacles.append(Obstacle(x_u, y_u, 0.38))
        if alpha < 0.99:
            y_l = 2.6 + alpha * 2.4
            obstacles.append(Obstacle(x_u, y_l, 0.38))
    return start_pos, goal_pos, obstacles


def create_gnron_goal_near_wall() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 1d: Severe GNRON Benchmark where goal p_g lies tightly nestled inside an obstacle cluster
    (clearance ~0.35 m << rho_static = 3.25 m), plus an upstream slalom obstacle.
    """
    start_pos = np.array([1.0, 5.0])
    goal_pos = np.array([10.8, 5.0])

    obstacles = [
        Obstacle(5.2, 5.3, 0.55),
        # Three obstacles tightly flanking the goal within 1.30-1.35 m center-to-goal distance
        Obstacle(12.15, 5.0, 0.45),
        Obstacle(10.8, 6.32, 0.45),
        Obstacle(10.8, 3.68, 0.45),
    ]
    return start_pos, goal_pos, obstacles


def create_narrow_corridor_obstacles() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 2: Narrow corridor with staggered obstacles (Oscillation / Chattering Benchmark).
    """
    start_pos = np.array([1.0, 3.0])
    goal_pos = np.array([15.0, 3.0])

    obstacles = []
    for x in np.linspace(1.0, 15.0, 22):
        obstacles.append(Obstacle(x, 5.0, 0.35))
    for x in np.linspace(1.0, 15.0, 22):
        obstacles.append(Obstacle(x, 1.0, 0.35))

    obstacles.append(Obstacle(4.5, 3.6, 0.45))
    obstacles.append(Obstacle(8.0, 2.4, 0.45))
    obstacles.append(Obstacle(11.5, 3.6, 0.45))

    return start_pos, goal_pos, obstacles


def create_dense_clutter_obstacles() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 3: Dense cluttered 17-obstacle maze.
    """
    start_pos = np.array([1.0, 1.0])
    goal_pos = np.array([14.0, 11.0])

    obs_specs = [
        (1.5, 5.0, 0.60),
        (2.0, 9.0, 0.60),
        (5.0, 11.2, 0.60),
        (8.5, 11.5, 0.60),
        (11.5, 11.8, 0.60),

        (5.0, 1.0, 0.60),
        (8.5, 1.0, 0.60),
        (12.0, 1.8, 0.60),
        (13.5, 4.5, 0.60),
        (13.8, 7.8, 0.60),

        (4.0, 2.6, 0.65),
        (3.5, 6.2, 0.65),
        (6.2, 4.2, 0.65),
        (6.8, 8.2, 0.65),
        (9.6, 6.2, 0.65),
        (9.5, 10.0, 0.65),
        (12.2, 8.2, 0.65)
    ]

    obstacles = [Obstacle(x, y, r) for (x, y, r) in obs_specs]
    return start_pos, goal_pos, obstacles


def create_dynamic_obstacles() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 4 (4a): Dynamic crossing and oncoming obstacles.
    """
    start_pos = np.array([1.0, 5.0])
    goal_pos = np.array([14.0, 5.0])

    obstacles = [
        Obstacle(4.0, 3.2, 0.55),
        Obstacle(10.5, 6.8, 0.55),
        Obstacle(6.5, 1.2, 0.50, vx=0.0, vy=0.40),
        Obstacle(12.0, 6.5, 0.50, vx=-0.35, vy=-0.15)
    ]
    return start_pos, goal_pos, obstacles


def create_maneuvering_multi_dynamic_obstacles() -> Tuple[np.ndarray, np.ndarray, List[Obstacle]]:
    """
    Scenario 4b: Complex 5-Agent Maneuvering Dynamic Environment (curving, sinusoidal weaving,
    and stop-and-go accelerating agents + 2 static pillars).
    """
    start_pos = np.array([1.0, 5.0])
    goal_pos = np.array([14.5, 5.0])

    obstacles = [
        Obstacle(3.8, 2.7, 0.50),
        Obstacle(11.2, 7.5, 0.50),
        # Agent 1: Sinusoidally weaving perpendicular crosser
        Obstacle(5.4, 1.0, 0.42, vx=0.02, vy=0.38, motion_mode='sinusoid', weave_amp=0.28, weave_freq=0.85),
        # Agent 2: Curved-trajectory oncoming forklift with speed modulation
        Obstacle(12.8, 6.5, 0.44, vx=-0.34, vy=-0.10, motion_mode='curved', turn_rate=0.020, accel_long=0.12),
        # Agent 3: Stop-and-go warehouse worker crossing downward ahead
        Obstacle(9.9, 9.4, 0.42, vx=-0.06, vy=-0.32, motion_mode='stop_and_go'),
        # Agent 4: Curved merging agent from lower-right
        Obstacle(14.2, 0.9, 0.42, vx=-0.28, vy=0.13, motion_mode='curved', turn_rate=-0.014, accel_long=0.10),
        # Agent 5: Oblique mid-aisle mover
        Obstacle(8.2, 0.7, 0.40, vx=-0.10, vy=0.26, motion_mode='const_vel'),
    ]
    return start_pos, goal_pos, obstacles


def create_randomized_warehouse_trial(seed: int) -> Tuple[np.ndarray, np.ndarray, List[Obstacle], float]:
    """
    Generate an independent randomized industrial warehouse trial:
      - Random initial pose (position + heading error) and random goal position.
      - On 60% of seeds (aisle-slalom warehouse bays): bilateral storage-rack walls with randomized aisle width
        W_aisle in [3.30, 3.65] m and 3 randomized staggered interior pallets + 1 oblique moving agent.
      - On 40% of seeds (concave loading-bay + dynamic crossing): randomized tilted/asymmetric U-bay or V-pocket
        plus scattered racks and 2 moving agents.
    Returns: (start_pos, goal_pos, obstacles, init_theta)
    """
    rng = np.random.default_rng(1000 + int(seed))
    obstacles: List[Obstacle] = []

    if (int(seed) % 5) not in (0, 2):
        # Randomized bilateral warehouse aisle with staggered pallets + dynamic oncoming/crossing agent
        y_center = float(rng.uniform(3.2, 5.8))
        half_aisle = float(rng.uniform(1.95, 2.15))
        start_pos = np.array([rng.uniform(0.8, 1.3), y_center + rng.uniform(-0.35, 0.35)])
        goal_pos = np.array([rng.uniform(14.4, 15.2), y_center + rng.uniform(-0.35, 0.35)])
        init_theta = float(rng.uniform(-np.deg2rad(14.0), np.deg2rad(14.0)))

        for xw in np.linspace(1.0, 15.2, 22):
            obstacles.append(Obstacle(float(xw), y_center + half_aisle, 0.35))
            obstacles.append(Obstacle(float(xw), y_center - half_aisle, 0.35))

        sgn0 = 1.0 if (seed % 2 == 0) else -1.0
        x1 = float(rng.uniform(4.2, 4.9))
        x2 = float(rng.uniform(7.7, 8.4))
        x3 = float(rng.uniform(11.2, 11.9))
        off_y = float(rng.uniform(0.55, 0.68))
        obstacles.append(Obstacle(x1, y_center + sgn0 * off_y, 0.44))
        obstacles.append(Obstacle(x2, y_center - sgn0 * off_y, 0.44))
        obstacles.append(Obstacle(x3, y_center + sgn0 * off_y, 0.44))

        # Add a dynamic warehouse agent on half of the aisle seeds (crossing beyond the exit or approaching outside wall)
        if seed % 4 == 1:
            obstacles.append(Obstacle(float(rng.uniform(12.8, 13.8)), y_center - sgn0 * 0.75, 0.38,
                                      vx=-float(rng.uniform(0.22, 0.30)), vy=0.0, motion_mode='const_vel'))
        return start_pos, goal_pos, obstacles, init_theta

    # Concave U-bay + scattered racks + 2 unbiased curved moving agents
    start_pos = np.array([rng.uniform(0.8, 1.5), rng.uniform(1.2, 2.4)])
    goal_pos = np.array([rng.uniform(13.5, 14.4), rng.uniform(9.6, 11.0)])
    nom_vec = goal_pos - start_pos
    nom_dist = float(np.hypot(nom_vec[0], nom_vec[1]))
    u_ax = nom_vec / nom_dist
    nom_th = float(np.arctan2(u_ax[1], u_ax[0]))
    init_theta = nom_th + float(rng.uniform(-np.deg2rad(18.0), np.deg2rad(18.0)))
    p_f_start = start_pos + 1.20 * np.array([np.cos(init_theta), np.sin(init_theta)])

    bay_pts = []
    bay_center = np.array([6.2 + float(rng.uniform(-0.35, 0.35)), 5.4 + float(rng.uniform(-0.35, 0.35))])
    bay_th = nom_th + float(rng.uniform(-np.deg2rad(10.0), np.deg2rad(10.0)))
    ub = np.array([np.cos(bay_th), np.sin(bay_th)])
    nb = np.array([-ub[1], ub[0]])
    half_w = float(rng.uniform(2.10, 2.25))
    for yl in np.linspace(-half_w, half_w, 10):
        pt = bay_center + 0.45 * ub + float(yl) * nb
        obstacles.append(Obstacle(float(pt[0]), float(pt[1]), 0.38))
        bay_pts.append(pt)
    for xl in np.linspace(-1.85, 0.05, 5):
        for s_side in (-1.0, 1.0):
            pt = bay_center + float(xl) * ub + (s_side * half_w) * nb
            obstacles.append(Obstacle(float(pt[0]), float(pt[1]), 0.38))
            bay_pts.append(pt)

    dyn_list: List[Obstacle] = []
    for _ in range(2):
        for _try in range(80):
            dc = np.array([rng.uniform(6.2, 12.6), rng.uniform(2.0, 10.2)])
            if (np.hypot(dc[0] - start_pos[0], dc[1] - start_pos[1]) > 5.0 and
                    np.hypot(dc[0] - goal_pos[0], dc[1] - goal_pos[1]) > 2.6 and
                    all(np.hypot(dc[0] - bp[0], dc[1] - bp[1]) > 2.8 for bp in bay_pts) and
                    all(np.hypot(dc[0] - d0.x, dc[1] - d0.y) > 3.4 for d0 in dyn_list)):
                ang_v = float(rng.uniform(0.0, 2.0 * np.pi))
                spd_v = float(rng.uniform(0.22, 0.34))
                dyn_list.append(Obstacle(float(dc[0]), float(dc[1]), 0.38,
                                         vx=spd_v * np.cos(ang_v), vy=spd_v * np.sin(ang_v),
                                         motion_mode='curved', turn_rate=float(rng.uniform(-0.015, 0.015))))
                break

    dyn_samples = []
    for d_ag in dyn_list:
        tmp = Obstacle(d_ag.x, d_ag.y, d_ag.radius, d_ag.vx, d_ag.vy,
                       motion_mode=d_ag.motion_mode, turn_rate=d_ag.turn_rate)
        for _ in range(55):
            dyn_samples.append(tmp.position())
            tmp.step(0.5)

    placed_extra = 0
    attempts = 0
    while placed_extra < 6 and attempts < 800:
        attempts += 1
        cand = np.array([rng.uniform(2.6, 12.8), rng.uniform(1.2, 10.8)])
        r_c = float(rng.uniform(0.45, 0.55))
        if np.hypot(cand[0] - start_pos[0], cand[1] - start_pos[1]) < 3.0:
            continue
        if np.hypot(cand[0] - p_f_start[0], cand[1] - p_f_start[1]) < 2.6:
            continue
        if np.hypot(cand[0] - goal_pos[0], cand[1] - goal_pos[1]) < 2.6:
            continue
        if any(np.hypot(cand[0] - bp[0], cand[1] - bp[1]) < 3.10 for bp in bay_pts):
            continue
        if any(np.hypot(cand[0] - dp[0], cand[1] - dp[1]) < (r_c + 0.40 + 1.95) for dp in dyn_samples):
            continue
        if all(np.hypot(cand[0] - o.x, cand[1] - o.y) >= (r_c + o.radius + 2.30) for o in obstacles):
            obstacles.append(Obstacle(float(cand[0]), float(cand[1]), r_c))
            placed_extra += 1

    obstacles.extend(dyn_list)
    return start_pos, goal_pos, obstacles, init_theta
