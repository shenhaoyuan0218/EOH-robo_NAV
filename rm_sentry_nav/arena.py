# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# RM-SentryNavBench: 2.5D ROG-Map mathematical twin with exact Signed ESDF,
# terrain slope projection, tactical line-of-sight exposure, and dynamic
# adversarial obstacle prediction (inspired by BIT navi_minco_bit & ZJU HWSentryNav26).

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class BoxObstacle:
    """Axis-aligned static wall, pillar, or high-ground cliff."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass
class TerrainPatch:
    """2.5D ramp or uneven terrain patch projected into ROG-Map layer."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    slope_severity: float  # [0.0, 1.0], causes slip & speed penalty


@dataclass
class DynamicObstacle:
    """Adversarial moving robot with patrol/interception motion & decaying prediction."""

    x0: float
    y0: float
    vx: float
    vy: float
    radius: float = 0.30
    patrol_period: float = 5.0
    mode: str = "harmonic"  # "harmonic" or "linear_bounce"
    bounds: tuple[float, float, float, float] = (0.5, 0.5, 11.5, 7.5)

    def state_at(self, t: float) -> tuple[float, float, float, float]:
        if self.mode == "harmonic":
            omega = 2.0 * math.pi / max(1.0, self.patrol_period)
            amp_x = self.vx / omega
            amp_y = self.vy / omega
            px = self.x0 + amp_x * math.sin(omega * t)
            py = self.y0 + amp_y * math.sin(omega * t)
            cvx = self.vx * math.cos(omega * t)
            cvy = self.vy * math.cos(omega * t)
            return px, py, cvx, cvy

        # Bouncing linear patrol inside bounds
        xmin, ymin, xmax, ymax = self.bounds
        px = self._triangle_wave(self.x0, self.vx, t, xmin, xmax)
        py = self._triangle_wave(self.y0, self.vy, t, ymin, ymax)
        eps = 0.02
        px2 = self._triangle_wave(self.x0, self.vx, t + eps, xmin, xmax)
        py2 = self._triangle_wave(self.y0, self.vy, t + eps, ymin, ymax)
        return px, py, (px2 - px) / eps, (py2 - py) / eps

    @staticmethod
    def _triangle_wave(
        p0: float, vel: float, t: float, lo: float, hi: float
    ) -> float:
        span = max(0.2, hi - lo)
        if abs(vel) < 1e-6:
            return min(max(p0, lo), hi)
        raw = (p0 - lo + vel * t) % (2.0 * span)
        if raw > span:
            raw = 2.0 * span - raw
        return lo + raw

    def predict_decaying(
        self, t: float, horizon_dt: float, decay_gamma: float = 0.65
    ) -> tuple[float, float, float, float]:
        """ZJU HWSentryNav26-inspired decaying-velocity Kalman trajectory extrapolation."""
        px, py, cvx, cvy = self.state_at(t)
        if horizon_dt <= 1e-5:
            return px, py, cvx, cvy
        factor = (1.0 - math.exp(-decay_gamma * horizon_dt)) / decay_gamma
        return (
            px + cvx * factor,
            py + cvy * factor,
            cvx * math.exp(-decay_gamma * horizon_dt),
            cvy * math.exp(-decay_gamma * horizon_dt),
        )


class ROGMap25D:
    """Sliding/global 2.5D occupancy + exact Signed ESDF + terrain semantic map."""

    def __init__(
        self,
        width: float,
        height: float,
        resolution: float = 0.12,
        obstacles: list[BoxObstacle] | None = None,
        terrains: list[TerrainPatch] | None = None,
        turret_anchors: list[tuple[float, float]] | None = None,
    ):
        self.width = float(width)
        self.height = float(height)
        self.res = float(resolution)
        self.nx = int(round(width / resolution)) + 1
        self.ny = int(round(height / resolution)) + 1
        self.obstacles = list(obstacles or [])
        self.terrains = list(terrains or [])
        self.turret_anchors = list(turret_anchors or [])

        # Include arena outer boundary walls automatically
        wall_t = 0.10
        self._all_boxes = self.obstacles + [
            BoxObstacle(-wall_t, -wall_t, width + wall_t, 0.05),
            BoxObstacle(-wall_t, height - 0.05, width + wall_t, height + wall_t),
            BoxObstacle(-wall_t, -wall_t, 0.05, height + wall_t),
            BoxObstacle(width - 0.05, -wall_t, width + wall_t, height + wall_t),
        ]

        xs = np.linspace(0.0, self.width, self.nx)
        ys = np.linspace(0.0, self.height, self.ny)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        # Analytical exact Signed ESDF over union of boxes (vectorized, fast!)
        esdf = np.full((self.nx, self.ny), 1e6, dtype=np.float64)
        for box in self._all_boxes:
            cx = 0.5 * (box.xmin + box.xmax)
            cy = 0.5 * (box.ymin + box.ymax)
            hx = 0.5 * (box.xmax - box.xmin)
            hy = 0.5 * (box.ymax - box.ymin)
            qx = np.abs(gx - cx) - hx
            qy = np.abs(gy - cy) - hy
            out_dist = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
            in_dist = np.minimum(np.maximum(qx, qy), 0.0)
            box_sdf = out_dist + in_dist
            esdf = np.minimum(esdf, box_sdf)
        self.esdf_grid = esdf
        self.occupancy_grid = esdf <= 0.0

        # Precompute spatial ESDF gradient via central finite differences
        self.grad_x, self.grad_y = np.gradient(self.esdf_grid, self.res, self.res)
        norms = np.hypot(self.grad_x, self.grad_y)
        mask = norms > 1e-8
        self.grad_x[mask] /= norms[mask]
        self.grad_y[mask] /= norms[mask]

        # Terrain slope semantic grid [0, 1]
        self.slope_grid = np.zeros((self.nx, self.ny), dtype=np.float64)
        for patch in self.terrains:
            in_patch = (
                (gx >= patch.xmin)
                & (gx <= patch.xmax)
                & (gy >= patch.ymin)
                & (gy <= patch.ymax)
            )
            self.slope_grid[in_patch] = np.maximum(
                self.slope_grid[in_patch], patch.slope_severity
            )

        # Tactical enemy line-of-sight exposure grid [0, 1]
        self.exposure_grid = np.zeros((self.nx, self.ny), dtype=np.float64)
        for tx, ty in self.turret_anchors:
            dist = np.hypot(gx - tx, gy - ty)
            # Attenuate exposure behind nearby obstacles (cover bonus)
            cover_shield = np.clip(self.esdf_grid / 1.2, 0.15, 1.0)
            exp_val = np.exp(-0.14 * dist) * cover_shield
            self.exposure_grid = np.maximum(self.exposure_grid, exp_val)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        ix = int(round(x / self.res))
        iy = int(round(y / self.res))
        return (
            max(0, min(self.nx - 1, ix)),
            max(0, min(self.ny - 1, iy)),
        )

    def grid_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        return ix * self.res, iy * self.res

    def query_esdf_and_grad(
        self, x: float, y: float
    ) -> tuple[float, float, float]:
        """Bilinearly interpolated Signed ESDF distance and unit gradient."""
        fx = np.clip(x / self.res, 0.0, self.nx - 1.001)
        fy = np.clip(y / self.res, 0.0, self.ny - 1.001)
        i0 = int(fx)
        j0 = int(fy)
        tx = fx - i0
        ty = fy - j0

        d00 = self.esdf_grid[i0, j0]
        d10 = self.esdf_grid[i0 + 1, j0]
        d01 = self.esdf_grid[i0, j0 + 1]
        d11 = self.esdf_grid[i0 + 1, j0 + 1]
        dist = (
            (1.0 - tx) * (1.0 - ty) * d00
            + tx * (1.0 - ty) * d10
            + (1.0 - tx) * ty * d01
            + tx * ty * d11
        )

        gx = (
            (1.0 - tx) * (1.0 - ty) * self.grad_x[i0, j0]
            + tx * (1.0 - ty) * self.grad_x[i0 + 1, j0]
            + (1.0 - tx) * ty * self.grad_x[i0, j0 + 1]
            + tx * ty * self.grad_x[i0 + 1, j0 + 1]
        )
        gy = (
            (1.0 - tx) * (1.0 - ty) * self.grad_y[i0, j0]
            + tx * (1.0 - ty) * self.grad_y[i0 + 1, j0]
            + (1.0 - tx) * ty * self.grad_y[i0, j0 + 1]
            + tx * ty * self.grad_y[i0 + 1, j0 + 1]
        )
        gn = math.hypot(gx, gy)
        if gn > 1e-8:
            gx /= gn
            gy /= gn
        return float(dist), float(gx), float(gy)

    def query_slope(self, x: float, y: float) -> float:
        ix, iy = self.world_to_grid(x, y)
        return float(self.slope_grid[ix, iy])

    def query_exposure(self, x: float, y: float) -> float:
        ix, iy = self.world_to_grid(x, y)
        return float(self.exposure_grid[ix, iy])


@dataclass
class ArenaScenario:
    """Complete RoboMaster combat navigation scenario specification."""

    scenario_id: str
    family: str  # "RMUL_3v3", "RMUC_7v7", "DYNAMIC_GAUNTLET", "OOD_TRAP"
    is_ood: bool
    rog_map: ROGMap25D
    start_pose: tuple[float, float, float]
    goal_pose: tuple[float, float, float]
    dynamic_obstacles: list[DynamicObstacle] = field(default_factory=list)
    max_episode_time: float = 14.0
    reference_speed: float = 2.5

    @property
    def optimal_reference_time(self) -> float:
        dist = math.hypot(
            self.goal_pose[0] - self.start_pose[0],
            self.goal_pose[1] - self.start_pose[1],
        )
        return max(1.0, dist / self.reference_speed)

    def min_dynamic_clearance(
        self,
        x: float,
        y: float,
        t: float,
        predict_horizon: float = 0.0,
    ) -> tuple[float, float, float, float, float]:
        """Return (min_surface_dist, rel_dx_unit, rel_dy_unit, rel_vx, rel_vy)."""
        if not self.dynamic_obstacles:
            return 10.0, 1.0, 0.0, 0.0, 0.0
        best_d = 10.0
        ux, uy, bvx, bvy = 1.0, 0.0, 0.0, 0.0
        for obs in self.dynamic_obstacles:
            ox, oy, ovx, ovy = (
                obs.predict_decaying(t, predict_horizon)
                if predict_horizon > 0.0
                else obs.state_at(t)
            )
            dx = x - ox
            dy = y - oy
            center_d = math.hypot(dx, dy)
            surf_d = center_d - obs.radius
            if surf_d < best_d:
                best_d = surf_d
                if center_d > 1e-6:
                    ux, uy = dx / center_d, dy / center_d
                bvx, bvy = ovx, ovy
        return best_d, ux, uy, bvx, bvy


def build_benchmark_suite(split: str = "all") -> list[ArenaScenario]:
    """Construct the 16-scenario RM-SentryNavBench suite.

    Splits:
      - 'train'  : 8 representative scenarios used during Nav-EoH evolution
      - 'id_test': 12 in-distribution scenarios (RMUL, RMUC, Dynamic Gauntlet)
      - 'ood'    : 4 out-of-distribution stress & deadlock trap scenarios
      - 'all'    : all 16 scenarios
    """
    scenarios: list[ArenaScenario] = []

    # ── Family 1: RMUL 3v3 Compact Combat Arena (12m x 8m) ───────────────────
    rmul_boxes_base = [
        BoxObstacle(2.4, 1.8, 3.6, 3.2),
        BoxObstacle(2.4, 4.8, 3.6, 6.2),
        BoxObstacle(5.3, 3.3, 6.7, 4.7),  # Center buff island
        BoxObstacle(8.4, 1.8, 9.6, 3.2),
        BoxObstacle(8.4, 4.8, 9.6, 6.2),
    ]
    rmul_map_a = ROGMap25D(
        12.0,
        8.0,
        resolution=0.12,
        obstacles=rmul_boxes_base,
        terrains=[TerrainPatch(4.8, 1.0, 7.2, 2.4, slope_severity=0.45)],
        turret_anchors=[(9.0, 4.0)],
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmul_s1_diagonal_rush",
            family="RMUL_3v3",
            is_ood=False,
            rog_map=rmul_map_a,
            start_pose=(1.1, 1.1, 0.4),
            goal_pose=(10.8, 6.9, 0.4),
            dynamic_obstacles=[
                DynamicObstacle(6.0, 2.0, 0.0, 1.4, patrol_period=4.8),
                DynamicObstacle(7.4, 5.6, 1.2, -0.8, patrol_period=5.2),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmul_s2_flank_corridor",
            family="RMUL_3v3",
            is_ood=False,
            rog_map=ROGMap25D(
                12.0,
                8.0,
                resolution=0.12,
                obstacles=rmul_boxes_base
                + [
                    BoxObstacle(5.6, 0.96, 6.4, 3.3),  # Leaves 0.91m narrow bottom flank!
                    BoxObstacle(5.6, 4.7, 6.4, 7.04),
                ],
                turret_anchors=[(10.2, 4.0)],
            ),
            start_pose=(1.2, 4.0, 0.0),
            goal_pose=(10.8, 4.0, 0.0),
            dynamic_obstacles=[
                DynamicObstacle(8.0, 4.0, 0.0, 1.5, patrol_period=4.2),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmul_s3_crossfire_weave",
            family="RMUL_3v3",
            is_ood=False,
            rog_map=rmul_map_a,
            start_pose=(1.2, 6.8, -0.3),
            goal_pose=(10.8, 1.2, -0.3),
            dynamic_obstacles=[
                DynamicObstacle(4.5, 4.0, 0.6, 1.7, patrol_period=4.5),
                DynamicObstacle(7.6, 4.0, -0.6, -1.7, patrol_period=4.5),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmul_s4_center_island_raid",
            family="RMUL_3v3",
            is_ood=False,
            rog_map=ROGMap25D(
                12.0,
                8.0,
                resolution=0.12,
                obstacles=rmul_boxes_base
                + [BoxObstacle(3.6, 3.6, 4.4, 4.4)],
                terrains=[TerrainPatch(6.8, 4.8, 8.3, 6.8, slope_severity=0.65)],
                turret_anchors=[(9.5, 6.5)],
            ),
            start_pose=(1.0, 3.9, 0.0),
            goal_pose=(10.6, 6.6, 0.5),
            dynamic_obstacles=[
                DynamicObstacle(6.0, 6.0, 1.5, 0.4, patrol_period=4.6),
            ],
        )
    )

    # ── Family 2: RMUC 7v7 High-Ground & Bridge Bottlenecks (18m x 11m) ──────
    rmuc_boxes = [
        BoxObstacle(3.8, 0.0, 4.7, 3.9),   # Bridge wall segment 1
        BoxObstacle(3.8, 4.85, 4.7, 9.95), # Bridge portal (0.95m tunnel) + upper lane
        BoxObstacle(8.2, 2.2, 9.8, 5.4),   # Central highland cliff
        BoxObstacle(8.2, 6.4, 9.8, 8.8),   # Twin highland cliff (1.0m central pass)
        BoxObstacle(13.2, 1.05, 14.1, 6.1),
        BoxObstacle(13.2, 7.05, 14.1, 11.0),
    ]
    rmuc_terrains = [
        TerrainPatch(6.2, 5.3, 11.5, 6.5, slope_severity=0.55),  # Steep central ramp
        TerrainPatch(3.5, 9.9, 5.2, 10.9, slope_severity=0.75),  # Slippery flank slope
    ]
    rmuc_map = ROGMap25D(
        18.0,
        11.0,
        resolution=0.14,
        obstacles=rmuc_boxes,
        terrains=rmuc_terrains,
        turret_anchors=[(12.2, 5.8), (15.5, 8.5)],
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmuc_s1_bridge_to_outpost",
            family="RMUC_7v7",
            is_ood=False,
            rog_map=rmuc_map,
            start_pose=(1.4, 4.35, 0.0),
            goal_pose=(16.5, 6.55, 0.0),
            max_episode_time=16.5,
            dynamic_obstacles=[
                DynamicObstacle(6.6, 4.6, 0.4, 1.8, patrol_period=5.0),
                DynamicObstacle(11.4, 6.0, 0.5, -1.7, patrol_period=4.8),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmuc_s2_highland_bypass",
            family="RMUC_7v7",
            is_ood=False,
            rog_map=rmuc_map,
            start_pose=(1.5, 9.2, -0.2),
            goal_pose=(16.4, 2.0, -0.3),
            max_episode_time=17.5,
            dynamic_obstacles=[
                DynamicObstacle(6.8, 7.5, 1.6, -0.9, patrol_period=5.4),
                DynamicObstacle(11.6, 3.2, -1.3, 1.3, patrol_period=4.6),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmuc_s3_base_defense_sprint",
            family="RMUC_7v7",
            is_ood=False,
            rog_map=rmuc_map,
            start_pose=(16.4, 6.55, math.pi),
            goal_pose=(1.5, 2.2, math.pi),
            max_episode_time=16.5,
            dynamic_obstacles=[
                DynamicObstacle(11.5, 5.8, 0.0, 1.9, patrol_period=4.4),
                DynamicObstacle(6.2, 4.3, 1.2, 1.2, patrol_period=5.0),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="rmuc_s4_ramp_vs_tunnel",
            family="RMUC_7v7",
            is_ood=False,
            rog_map=ROGMap25D(
                18.0,
                11.0,
                resolution=0.14,
                obstacles=[
                    BoxObstacle(5.5, 0.0, 6.4, 4.4),
                    BoxObstacle(5.5, 5.4, 6.4, 9.2),
                    BoxObstacle(11.2, 1.8, 12.2, 9.2),
                ],
                terrains=[
                    TerrainPatch(5.0, 9.2, 7.0, 10.9, slope_severity=0.85),
                    TerrainPatch(10.8, 0.1, 12.6, 1.8, slope_severity=0.30),
                ],
                turret_anchors=[(9.0, 9.8)],
            ),
            start_pose=(1.6, 5.0, 0.0),
            goal_pose=(16.2, 5.2, 0.0),
            max_episode_time=16.5,
            dynamic_obstacles=[
                DynamicObstacle(8.8, 5.0, 0.4, 2.0, patrol_period=4.6),
            ],
        )
    )

    # ── Family 3: Dynamic Adversarial Interception Gauntlet (14m x 8m) ───────
    dyn_map = ROGMap25D(
        14.0,
        8.0,
        resolution=0.12,
        obstacles=[
            BoxObstacle(4.2, 2.8, 5.0, 5.2),
            BoxObstacle(8.8, 1.2, 9.6, 3.2),
            BoxObstacle(8.8, 4.8, 9.6, 6.8),
        ],
        turret_anchors=[(11.5, 4.0)],
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="dyn_s1_triple_interceptor",
            family="DYNAMIC_GAUNTLET",
            is_ood=False,
            rog_map=dyn_map,
            start_pose=(1.2, 4.0, 0.0),
            goal_pose=(12.8, 4.0, 0.0),
            dynamic_obstacles=[
                DynamicObstacle(
                    3.2, 1.2, 0.2, 2.2, mode="linear_bounce", bounds=(2.6, 0.9, 3.9, 7.1)
                ),
                DynamicObstacle(
                    6.9, 6.8, -0.3, -2.3, mode="linear_bounce", bounds=(5.8, 0.9, 8.0, 7.1)
                ),
                DynamicObstacle(
                    11.0, 2.0, 0.2, 2.1, mode="linear_bounce", bounds=(10.2, 0.9, 11.8, 7.1)
                ),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="dyn_s2_head_on_joust",
            family="DYNAMIC_GAUNTLET",
            is_ood=False,
            rog_map=ROGMap25D(
                14.0,
                8.0,
                resolution=0.12,
                obstacles=[
                    BoxObstacle(3.5, 0.0, 10.5, 2.3),
                    BoxObstacle(3.5, 5.7, 10.5, 8.0),
                ],
            ),
            start_pose=(1.2, 4.0, 0.0),
            goal_pose=(12.8, 4.0, 0.0),
            dynamic_obstacles=[
                DynamicObstacle(
                    10.2, 3.95, -2.0, 0.15, mode="linear_bounce", bounds=(2.8, 2.9, 11.2, 5.1)
                ),
                DynamicObstacle(
                    7.0, 4.5, 1.4, -1.2, mode="linear_bounce", bounds=(4.0, 2.9, 10.0, 5.1)
                ),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="dyn_s3_crossing_swarm",
            family="DYNAMIC_GAUNTLET",
            is_ood=False,
            rog_map=dyn_map,
            start_pose=(1.2, 1.4, 0.35),
            goal_pose=(12.8, 6.6, 0.35),
            dynamic_obstacles=[
                DynamicObstacle(4.0, 6.2, 1.6, -1.8, patrol_period=4.2),
                DynamicObstacle(7.0, 4.0, -1.8, 1.6, patrol_period=4.0),
                DynamicObstacle(10.5, 4.0, 0.5, 2.1, patrol_period=3.8),
            ],
        )
    )
    scenarios.append(
        ArenaScenario(
            scenario_id="dyn_s4_portal_ambush",
            family="DYNAMIC_GAUNTLET",
            is_ood=False,
            rog_map=ROGMap25D(
                14.0,
                8.0,
                resolution=0.12,
                obstacles=[
                    BoxObstacle(6.4, 0.0, 7.4, 3.45),
                    BoxObstacle(6.4, 4.55, 7.4, 8.0),
                ],
                terrains=[TerrainPatch(7.5, 3.0, 9.8, 5.0, slope_severity=0.50)],
            ),
            start_pose=(1.3, 4.0, 0.0),
            goal_pose=(12.7, 4.0, 0.0),
            dynamic_obstacles=[
                DynamicObstacle(5.1, 4.0, 0.3, 2.0, patrol_period=4.0),
                DynamicObstacle(9.0, 4.0, -0.4, -2.1, patrol_period=4.1),
            ],
        )
    )

    # ── Family 4: Out-of-Distribution Deadlock & Chicane Stress Suite ────────
    # OOD 1: Deep Symmetric U-Shaped Cul-de-Sac Trap (classic gradient/MPC deadlock)
    scenarios.append(
        ArenaScenario(
            scenario_id="ood_s1_symmetric_u_pocket",
            family="OOD_TRAP",
            is_ood=True,
            rog_map=ROGMap25D(
                13.0,
                8.0,
                resolution=0.12,
                obstacles=[
                    BoxObstacle(6.8, 2.1, 7.6, 5.9),  # Back wall of U-trap
                    BoxObstacle(4.0, 2.1, 6.8, 2.75), # Lower arm of U-trap
                    BoxObstacle(4.0, 5.25, 6.8, 5.9), # Upper arm of U-trap
                    BoxObstacle(9.4, 0.9, 10.1, 3.5),
                ],
            ),
            start_pose=(4.7, 4.0, 0.0),  # Starts deep inside the U-pocket!
            goal_pose=(11.6, 4.0, 0.0),
            max_episode_time=16.0,
            dynamic_obstacles=[
                DynamicObstacle(8.5, 4.0, 0.0, 1.8, patrol_period=4.4),
            ],
        )
    )
    # OOD 2: Tight S-Bend Chicane (0.86m width -> only 0.15m clearance per side!)
    scenarios.append(
        ArenaScenario(
            scenario_id="ood_s2_tight_s_chicane",
            family="OOD_TRAP",
            is_ood=True,
            rog_map=ROGMap25D(
                13.0,
                8.0,
                resolution=0.10,
                obstacles=[
                    BoxObstacle(3.2, 0.0, 4.1, 5.15),  # Upper gap y in [5.15, 7.95]
                    BoxObstacle(5.8, 2.85, 6.7, 8.0),  # Lower gap y in [0.05, 2.85]
                    BoxObstacle(8.4, 0.0, 9.3, 4.95),  # Upper gap
                    BoxObstacle(3.2, 6.08, 4.1, 8.0),  # Constrains gap to 0.93m!
                    BoxObstacle(5.8, 0.0, 6.7, 1.92),  # Constrains gap to 0.93m!
                    BoxObstacle(8.4, 5.88, 9.3, 8.0),  # Constrains gap to 0.93m!
                ],
            ),
            start_pose=(1.2, 5.6, 0.0),
            goal_pose=(11.6, 5.4, 0.0),
            max_episode_time=16.5,
        )
    )
    # OOD 3: Multi-Robot Pinch & Corner Recovery (starts compressed near wall)
    scenarios.append(
        ArenaScenario(
            scenario_id="ood_s3_pinch_escape",
            family="OOD_TRAP",
            is_ood=True,
            rog_map=ROGMap25D(
                13.0,
                8.0,
                resolution=0.12,
                obstacles=[
                    BoxObstacle(2.5, 2.6, 5.5, 3.3),
                    BoxObstacle(2.5, 4.7, 5.5, 5.4),
                    BoxObstacle(7.8, 2.2, 8.7, 5.8),
                ],
                terrains=[TerrainPatch(5.8, 1.0, 7.6, 7.0, slope_severity=0.70)],
            ),
            start_pose=(2.9, 3.68, 0.0),  # Starts dangerously close (0.38m) to wall!
            goal_pose=(11.5, 4.0, 0.0),
            max_episode_time=16.0,
            dynamic_obstacles=[
                DynamicObstacle(
                    5.9, 4.0, -0.5, 1.6, mode="linear_bounce", bounds=(5.2, 1.4, 7.3, 6.6)
                ),
                DynamicObstacle(
                    9.8, 4.0, 0.4, -1.9, mode="linear_bounce", bounds=(9.1, 1.2, 10.8, 6.8)
                ),
            ],
        )
    )
    # OOD 4: Dense Pillar Forest + High-Speed Crossfire (RMUC Minefield style)
    pillar_boxes = [
        BoxObstacle(cx - 0.35, cy - 0.35, cx + 0.35, cy + 0.35)
        for cx in (3.4, 5.6, 7.8, 10.0)
        for cy in (1.8, 4.0, 6.2)
        if not (cx == 5.6 and cy == 4.0)
    ] + [BoxObstacle(5.1, 3.3, 6.1, 4.7)]
    scenarios.append(
        ArenaScenario(
            scenario_id="ood_s4_dense_pillar_forest",
            family="OOD_TRAP",
            is_ood=True,
            rog_map=ROGMap25D(
                13.5,
                8.0,
                resolution=0.11,
                obstacles=pillar_boxes,
                turret_anchors=[(6.8, 7.2), (11.2, 1.2)],
            ),
            start_pose=(1.1, 4.0, 0.0),
            goal_pose=(12.4, 4.0, 0.0),
            max_episode_time=16.0,
            dynamic_obstacles=[
                DynamicObstacle(4.5, 4.0, 0.0, 2.2, patrol_period=3.9),
                DynamicObstacle(8.9, 4.0, 0.0, -2.2, patrol_period=3.9),
            ],
        )
    )

    if split == "train":
        train_ids = {
            "rmul_s1_diagonal_rush",
            "rmul_s2_flank_corridor",
            "rmuc_s1_bridge_to_outpost",
            "rmuc_s4_ramp_vs_tunnel",
            "dyn_s1_triple_interceptor",
            "dyn_s2_head_on_joust",
            "dyn_s4_portal_ambush",
            "rmul_s4_center_island_raid",
        }
        return [s for s in scenarios if s.scenario_id in train_ids]
    if split == "id_test":
        return [s for s in scenarios if not s.is_ood]
    if split == "ood":
        return [s for s in scenarios if s.is_ood]
    return scenarios
