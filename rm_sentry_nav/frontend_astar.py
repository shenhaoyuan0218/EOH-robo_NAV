# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Tactical Kinodynamic 8-Connected A* Frontend over ROG-Map ProjectionLayer + Signed ESDF.
# Supports pluggable EoH Level-2 Multi-Function heuristics (Task H1).

import heapq
import math
import time
import numpy as np

from .arena import ArenaScenario

_NEIGHBORS_8 = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, 1.41421356),
    (1, -1, 1.41421356),
    (-1, 1, 1.41421356),
    (-1, -1, 1.41421356),
)


def default_bit_astar_heuristic(
    step_dist: float,
    goal_dist: float,
    esdf_clearance: float,
    terrain_slope: float,
    tactical_exposure: float,
    dyn_clearance: float,
    dyn_closing_speed: float,
    heading_align: float,
) -> float:
    """Default BIT-style manual A* incremental edge+heuristic score (lower is better)."""
    obs_pen = 1.6 / max(0.06, esdf_clearance - 0.24) if esdf_clearance < 0.65 else 0.0
    slope_pen = 0.4 * terrain_slope
    return step_dist * (1.0 + obs_pen + slope_pen) + 1.05 * goal_dist


class TacticalFrontendPlanner:
    """ROG-Map frontend corridor search producing collision-free waypoints for MINCO."""

    def __init__(self, robot_radius: float = 0.28, search_stride: int = 2):
        self.robot_radius = robot_radius
        self.stride = max(1, int(search_stride))

    def plan_waypoints(
        self,
        scenario: ArenaScenario,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        current_vel: tuple[float, float],
        sim_time: float,
        scoring_fn=None,
    ) -> tuple[np.ndarray, float]:
        """Return (waypoints_Nx2, mean_call_latency_us)."""
        rmap = scenario.rog_map
        scorer = scoring_fn or default_bit_astar_heuristic
        s = self.stride

        sx, sy = rmap.world_to_grid(start_xy[0], start_xy[1])
        gx, gy = rmap.world_to_grid(goal_xy[0], goal_xy[1])
        # Snap to coarse search lattice while preserving safety check
        sx = (sx // s) * s
        sy = (sy // s) * s
        gx = (gx // s) * s
        gy = (gy // s) * s

        v_norm = math.hypot(current_vel[0], current_vel[1])
        v_ux = current_vel[0] / v_norm if v_norm > 0.15 else 0.0
        v_uy = current_vel[1] / v_norm if v_norm > 0.15 else 0.0

        # Precompute dynamic obstacle predicted states at horizon 0.55s
        dyn_preds = [
            obs.predict_decaying(sim_time, 0.55)
            for obs in scenario.dynamic_obstacles
        ]
        dyn_radii = [obs.radius for obs in scenario.dynamic_obstacles]

        open_heap: list[tuple[float, float, int, int]] = []
        g_cost: dict[tuple[int, int], float] = {(sx, sy): 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        closed: set[tuple[int, int]] = set()

        init_goal_d = math.hypot(
            goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1]
        )
        heapq.heappush(open_heap, (init_goal_d, 0.0, sx, sy))

        best_node = (sx, sy)
        best_dist_to_goal = init_goal_d
        hard_min_esdf = self.robot_radius - 0.01

        call_count = 0
        total_ns = 0
        max_expansions = 2200
        expansions = 0

        while open_heap and expansions < max_expansions:
            _, cur_g, cx, cy = heapq.heappop(open_heap)
            node = (cx, cy)
            if node in closed:
                continue
            closed.add(node)
            expansions += 1

            wx, wy = rmap.grid_to_world(cx, cy)
            rem_d = math.hypot(goal_xy[0] - wx, goal_xy[1] - wy)
            if rem_d < best_dist_to_goal:
                best_dist_to_goal = rem_d
                best_node = node
            if rem_d <= rmap.res * s * 1.5:
                best_node = node
                break

            for dx_i, dy_i, mult in _NEIGHBORS_8:
                nx = cx + dx_i * s
                ny = cy + dy_i * s
                if nx < 0 or nx >= rmap.nx or ny < 0 or ny >= rmap.ny:
                    continue
                if (nx, ny) in closed:
                    continue

                esdf_val = float(rmap.esdf_grid[nx, ny])
                # Also verify midpoint to avoid diagonal wall tunneling
                mid_esdf = float(rmap.esdf_grid[cx + dx_i, cy + dy_i])
                eff_esdf = min(esdf_val, mid_esdf)
                if eff_esdf < hard_min_esdf and (nx, ny) != (gx, gy):
                    continue

                nwx, nwy = rmap.grid_to_world(nx, ny)
                step_d = mult * rmap.res * s
                goal_d = math.hypot(goal_xy[0] - nwx, goal_xy[1] - nwy)
                slope_val = float(rmap.slope_grid[nx, ny])
                exp_val = float(rmap.exposure_grid[nx, ny])

                dir_x = (dx_i) / mult
                dir_y = (dy_i) / mult
                heading_align = (
                    dir_x * v_ux + dir_y * v_uy if v_norm > 0.15 else 1.0
                )

                dyn_clear = 8.0
                closing_spd = 0.0
                for (ox, oy, ovx, ovy), orad in zip(dyn_preds, dyn_radii):
                    ddx = nwx - ox
                    ddy = nwy - oy
                    cd = math.hypot(ddx, ddy)
                    sd = cd - orad - self.robot_radius
                    if sd < dyn_clear:
                        dyn_clear = sd
                        if cd > 1e-5:
                            # Positive closing_spd means obstacle approaches node
                            closing_spd = max(
                                0.0, (ovx * ddx + ovy * ddy) / cd
                            )

                t_start = time.perf_counter_ns()
                raw_score = float(
                    scorer(
                        step_d,
                        goal_d,
                        eff_esdf,
                        slope_val,
                        exp_val,
                        dyn_clear,
                        closing_spd,
                        heading_align,
                    )
                )
                total_ns += time.perf_counter_ns() - t_start
                call_count += 1

                # Decompose score: heuristic function returns priority f_delta = edge_cost + h_est
                # Ensure strictly positive incremental edge cost for graph consistency
                h_est = max(0.0, min(raw_score, goal_d * 4.0 + 20.0))
                inc_edge = max(0.25 * step_d, h_est - goal_d)
                tentative_g = cur_g + inc_edge

                if tentative_g < g_cost.get((nx, ny), 1e12):
                    g_cost[(nx, ny)] = tentative_g
                    came_from[(nx, ny)] = node
                    f_prio = tentative_g + goal_d
                    heapq.heappush(open_heap, (f_prio, tentative_g, nx, ny))

        # Reconstruct path
        chain = [best_node]
        cur = best_node
        while cur in came_from:
            cur = came_from[cur]
            chain.append(cur)
        chain.reverse()

        pts = [start_xy]
        for ix, iy in chain[1:]:
            pts.append(rmap.grid_to_world(ix, iy))
        if math.hypot(pts[-1][0] - goal_xy[0], pts[-1][1] - goal_xy[1]) <= 0.65:
            pts.append(goal_xy)

        waypoints = self._prune_corridor_waypoints(
            np.asarray(pts, dtype=np.float64), rmap
        )
        mean_us = (total_ns / max(1, call_count)) / 1000.0
        return waypoints, mean_us

    def _prune_corridor_waypoints(
        self, pts: np.ndarray, rmap
    ) -> np.ndarray:
        """Shortcut redundant collinear points while keeping chord spacing <= 1.25m."""
        if len(pts) <= 2:
            return pts
        kept = [pts[0]]
        idx = 0
        safe_d = self.robot_radius + 0.08
        while idx < len(pts) - 1:
            best_next = idx + 1
            for cand in range(idx + 2, min(len(pts), idx + 7)):
                chord = float(np.linalg.norm(pts[cand] - pts[idx]))
                if chord > 1.35:
                    break
                if self._segment_safe(pts[idx], pts[cand], rmap, safe_d):
                    best_next = cand
            kept.append(pts[best_next])
            idx = best_next
        return np.asarray(kept, dtype=np.float64)

    @staticmethod
    def _segment_safe(p0: np.ndarray, p1: np.ndarray, rmap, safe_d: float) -> bool:
        for alpha in (0.25, 0.5, 0.75):
            px = float((1.0 - alpha) * p0[0] + alpha * p1[0])
            py = float((1.0 - alpha) * p0[1] + alpha * p1[1])
            d, _, _ = rmap.query_esdf_and_grad(px, py)
            if d < safe_d:
                return False
        return True
