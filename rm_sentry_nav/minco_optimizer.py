# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Analytical Piecewise Quintic Minimum-Jerk Trajectory Optimizer (MINCO s=3 class)
# matching BIT navi_minco_bit's 20Hz spatial-temporal trajectory generation.
# Supports pluggable EoH Level-1 Single-Function heuristics (Task H2).

from dataclasses import dataclass
import math
import time
import numpy as np

from .arena import ArenaScenario


def default_bit_minco_time_heuristic(
    seg_length: float,
    turn_angle: float,
    min_esdf: float,
    terrain_slope: float,
    dyn_risk: float,
    entry_speed: float,
    v_max: float,
) -> tuple[float, float]:
    """Default trapezoidal time allocation & fixed corridor repulsion gain."""
    v_nom = max(0.6, 0.78 * v_max * (1.0 - 0.25 * (turn_angle / math.pi)))
    seg_time = max(0.18, seg_length / v_nom + 0.12 * turn_angle)
    corridor_gain = 0.22
    return seg_time, corridor_gain


@dataclass
class PiecewiseMincoTrajectory:
    """Analytical piecewise cubic/quintic C2-continuous 2D trajectory."""

    times: np.ndarray        # segment durations (M,)
    cum_times: np.ndarray    # cumulative timestamps (M+1,), starts at 0
    coeffs_x: np.ndarray     # shape (M, 6) for c0 + c1*t + ... + c5*t^5
    coeffs_y: np.ndarray     # shape (M, 6)
    total_duration: float

    def evaluate(
        self, t: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (pos, vel, acc, jerk) at timestamp t in [0, total_duration]."""
        tc = float(np.clip(t, 0.0, self.total_duration))
        idx = int(np.searchsorted(self.cum_times[1:], tc, side="right"))
        idx = min(idx, len(self.times) - 1)
        tau = tc - float(self.cum_times[idx])

        cx = self.coeffs_x[idx]
        cy = self.coeffs_y[idx]

        t2 = tau * tau
        t3 = t2 * tau
        t4 = t3 * tau
        t5 = t4 * tau

        px = cx[0] + cx[1] * tau + cx[2] * t2 + cx[3] * t3 + cx[4] * t4 + cx[5] * t5
        py = cy[0] + cy[1] * tau + cy[2] * t2 + cy[3] * t3 + cy[4] * t4 + cy[5] * t5

        vx = cx[1] + 2.0 * cx[2] * tau + 3.0 * cx[3] * t2 + 4.0 * cx[4] * t3 + 5.0 * cx[5] * t4
        vy = cy[1] + 2.0 * cy[2] * tau + 3.0 * cy[3] * t2 + 4.0 * cy[4] * t3 + 5.0 * cy[5] * t4

        ax = 2.0 * cx[2] + 6.0 * cx[3] * tau + 12.0 * cx[4] * t2 + 20.0 * cx[5] * t3
        ay = 2.0 * cy[2] + 6.0 * cy[3] * tau + 12.0 * cy[4] * t2 + 20.0 * cy[5] * t3

        jx = 6.0 * cx[3] + 24.0 * cx[4] * tau + 60.0 * cx[5] * t2
        jy = 6.0 * cy[3] + 24.0 * cy[4] * tau + 60.0 * cy[5] * t2

        return (
            np.array([px, py]),
            np.array([vx, vy]),
            np.array([ax, ay]),
            np.array([jx, jy]),
        )


class MincoTrajectoryOptimizer:
    """20Hz MINCO spatial-temporal optimizer with ESDF corridor push."""

    def __init__(
        self,
        v_max: float = 2.7,
        a_max: float = 4.8,
        robot_radius: float = 0.28,
    ):
        self.v_max = v_max
        self.a_max = a_max
        self.robot_radius = robot_radius

    def optimize(
        self,
        scenario: ArenaScenario,
        waypoints: np.ndarray,
        start_vel: np.ndarray,
        start_acc: np.ndarray,
        sim_time: float,
        time_alloc_fn=None,
    ) -> tuple[PiecewiseMincoTrajectory, float]:
        """Generate smooth minimum-jerk trajectory from q_0..q_M and T_1..T_M."""
        allocator = time_alloc_fn or default_bit_minco_time_heuristic
        rmap = scenario.rog_map

        if len(waypoints) < 2:
            p0 = waypoints[0]
            waypoints = np.vstack([p0, p0 + np.array([1e-3, 0.0])])

        q_pts = waypoints.copy()
        m_segs = len(q_pts) - 1

        seg_times = np.zeros(m_segs, dtype=np.float64)
        repulse_gains = np.zeros(m_segs, dtype=np.float64)

        entry_spd = float(np.linalg.norm(start_vel))
        total_ns = 0
        call_count = 0

        for i in range(m_segs):
            seg_vec = q_pts[i + 1] - q_pts[i]
            seg_len = max(0.05, float(np.linalg.norm(seg_vec)))

            if i < m_segs - 1:
                next_vec = q_pts[i + 2] - q_pts[i + 1]
                n1 = float(np.linalg.norm(seg_vec))
                n2 = float(np.linalg.norm(next_vec))
                if n1 > 1e-4 and n2 > 1e-4:
                    cos_a = float(
                        np.clip(np.dot(seg_vec, next_vec) / (n1 * n2), -1.0, 1.0)
                    )
                    turn_ang = math.acos(cos_a)
                else:
                    turn_ang = 0.0
            else:
                turn_ang = 0.4  # terminal deceleration margin

            mid = 0.5 * (q_pts[i] + q_pts[i + 1])
            d_mid, _, _ = rmap.query_esdf_and_grad(float(mid[0]), float(mid[1]))
            d_end, _, _ = rmap.query_esdf_and_grad(
                float(q_pts[i + 1, 0]), float(q_pts[i + 1, 1])
            )
            min_esdf = min(d_mid, d_end)
            slope_val = rmap.query_slope(float(mid[0]), float(mid[1]))

            dyn_d, _, _, _, _ = scenario.min_dynamic_clearance(
                float(mid[0]), float(mid[1]), sim_time, predict_horizon=0.45
            )
            dyn_risk = float(np.clip(1.2 - dyn_d, 0.0, 1.2))

            t_start = time.perf_counter_ns()
            res = allocator(
                seg_len,
                turn_ang,
                min_esdf,
                slope_val,
                dyn_risk,
                entry_spd,
                self.v_max,
            )
            total_ns += time.perf_counter_ns() - t_start
            call_count += 1

            if isinstance(res, (tuple, list, np.ndarray)) and len(res) >= 2:
                raw_t, raw_gain = float(res[0]), float(res[1])
            else:
                raw_t, raw_gain = float(res), 0.22

            min_phys_t = seg_len / (1.15 * self.v_max)
            seg_times[i] = float(np.clip(raw_t, max(0.12, min_phys_t), 6.0))
            repulse_gains[i] = float(np.clip(raw_gain, 0.0, 0.85))
            entry_spd = min(self.v_max, seg_len / seg_times[i])

        # Spatial corridor refinement on intermediate MINCO waypoints q_1..q_{M-1}
        # Pushes intermediate waypoints away from static ESDF walls & predicted dynamic threats
        safe_thresh = self.robot_radius + 0.24
        for _ in range(3):
            for i in range(1, m_segs):
                px, py = float(q_pts[i, 0]), float(q_pts[i, 1])
                d_val, gx, gy = rmap.query_esdf_and_grad(px, py)
                gain = 0.5 * (repulse_gains[i - 1] + repulse_gains[i])
                shift = np.zeros(2, dtype=np.float64)
                if d_val < safe_thresh:
                    push = gain * (safe_thresh - d_val)
                    shift += np.array([gx * push, gy * push])

                dyn_d, dux, duy, _, _ = scenario.min_dynamic_clearance(
                    px, py, sim_time, predict_horizon=0.45
                )
                if dyn_d < safe_thresh + 0.20:
                    d_push = 0.65 * gain * (safe_thresh + 0.20 - dyn_d)
                    shift += np.array([dux * d_push, duy * d_push])

                # Smoothness Laplacian pull toward neighbor midpoint
                lap = 0.5 * (q_pts[i - 1] + q_pts[i + 1]) - q_pts[i]
                cand = q_pts[i] + shift + 0.18 * lap
                cd, _, _ = rmap.query_esdf_and_grad(float(cand[0]), float(cand[1]))
                if cd >= d_val - 0.01 and cd > self.robot_radius + 0.03:
                    q_pts[i] = cand

        # Solve analytical C2-continuous quintic spline parameterized by (q_pts, seg_times)
        coeffs_x = self._solve_1d_quintic(
            q_pts[:, 0], seg_times, float(start_vel[0]), float(start_acc[0])
        )
        coeffs_y = self._solve_1d_quintic(
            q_pts[:, 1], seg_times, float(start_vel[1]), float(start_acc[1])
        )
        cum_t = np.concatenate([[0.0], np.cumsum(seg_times)])
        traj = PiecewiseMincoTrajectory(
            times=seg_times,
            cum_times=cum_t,
            coeffs_x=coeffs_x,
            coeffs_y=coeffs_y,
            total_duration=float(cum_t[-1]),
        )
        mean_us = (total_ns / max(1, call_count)) / 1000.0
        return traj, mean_us

    @staticmethod
    def _solve_1d_quintic(
        q: np.ndarray, times: np.ndarray, v0: float, a0: float
    ) -> np.ndarray:
        """Construct C2-continuous piecewise quintic polynomials through waypoints q."""
        m = len(times)
        # Estimate smooth interior velocities (Catmull-Rom time-weighted tangents)
        vels = np.zeros(m + 1, dtype=np.float64)
        accs = np.zeros(m + 1, dtype=np.float64)
        vels[0] = v0
        accs[0] = a0
        vels[-1] = 0.0
        accs[-1] = 0.0

        for i in range(1, m):
            t_prev = times[i - 1]
            t_next = times[i]
            v_prev = (q[i] - q[i - 1]) / t_prev
            v_next = (q[i + 1] - q[i]) / t_next
            vels[i] = (t_next * v_prev + t_prev * v_next) / (t_prev + t_next)
            accs[i] = 0.35 * (v_next - v_prev) / (0.5 * (t_prev + t_next))

        coeffs = np.zeros((m, 6), dtype=np.float64)
        for i in range(m):
            T = times[i]
            T2 = T * T
            T3 = T2 * T
            T4 = T3 * T
            T5 = T4 * T

            p_s, v_s, a_s = q[i], vels[i], accs[i]
            p_e, v_e, a_e = q[i + 1], vels[i + 1], accs[i + 1]

            c0 = p_s
            c1 = v_s
            c2 = 0.5 * a_s
            dp = p_e - (c0 + c1 * T + c2 * T2)
            dv = v_e - (c1 + 2.0 * c2 * T)
            da = a_e - 2.0 * c2

            c3 = (10.0 * dp - 4.0 * dv * T + 0.5 * da * T2) / T3
            c4 = (-15.0 * dp + 7.0 * dv * T - da * T2) / T4
            c5 = (6.0 * dp - 3.0 * dv * T + 0.5 * da * T2) / T5
            coeffs[i] = [c0, c1, c2, c3, c4, c5]
        return coeffs
