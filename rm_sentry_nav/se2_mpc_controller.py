# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# 100Hz SE(2) Condensed MPC Velocity Controller + Standalone Planning FSM +
# Signed-ESDF Gradient Safety Recovery Loop (matching BIT navi_minco_bit without
# requiring external team BehaviorTree.CPP).
# Supports pluggable EoH Level-3 Stateful Class heuristics (Task H3).

import math
import time
import numpy as np

from .arena import ArenaScenario
from .minco_optimizer import PiecewiseMincoTrajectory


class DefaultBITMPCRecoveryHeuristic:
    """Default stateless BIT-style fixed MPC weights & pure normal ESDF gradient recovery."""

    def reset(self) -> None:
        pass

    def modulate_and_recover(
        self,
        pos_err_lon: float,
        pos_err_lat: float,
        speed_norm: float,
        esdf_dist: float,
        esdf_gx: float,
        esdf_gy: float,
        dyn_dist: float,
        dyn_ux: float,
        dyn_uy: float,
        goal_ux: float,
        goal_uy: float,
        terrain_slope: float,
    ) -> tuple[float, float, float, float, float]:
        """Return (q_lon, q_lat, r_damp, rec_vx, rec_vy)."""
        q_lon = 4.2
        q_lat = 4.2
        r_damp = 0.28
        rec_vx = 0.0
        rec_vy = 0.0
        if esdf_dist < 0.34:
            push = 1.4 * (0.35 - esdf_dist)
            rec_vx = push * esdf_gx
            rec_vy = push * esdf_gy
        return q_lon, q_lat, r_damp, rec_vx, rec_vy


class SE2CondensedMPCController:
    """100Hz SE(2) omni-directional velocity MPC + standalone safety FSM."""

    def __init__(
        self,
        v_max: float = 2.7,
        omega_max: float = 4.5,
        robot_radius: float = 0.28,
        horizon_steps: int = 8,
        horizon_dt: float = 0.05,
    ):
        self.v_max = v_max
        self.omega_max = omega_max
        self.robot_radius = robot_radius
        self.horizon_steps = horizon_steps
        self.horizon_dt = horizon_dt
        self.fsm_state = "WAIT_TARGET"

    def compute_control(
        self,
        scenario: ArenaScenario,
        traj: PiecewiseMincoTrajectory,
        traj_elapsed: float,
        robot_pose: np.ndarray,
        robot_vel: np.ndarray,
        sim_time: float,
        heuristic_obj=None,
    ) -> tuple[np.ndarray, str, float]:
        """Compute global-frame velocity command [vx, vy, omega], FSM state, latency_us."""
        modulator = heuristic_obj or DefaultBITMPCRecoveryHeuristic()
        rmap = scenario.rog_map

        rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
        vx_cur, vy_cur = float(robot_vel[0]), float(robot_vel[1])
        spd = math.hypot(vx_cur, vy_cur)

        esdf_d, egx, egy = rmap.query_esdf_and_grad(rx, ry)
        dyn_d, dux, duy, _, _ = scenario.min_dynamic_clearance(
            rx, ry, sim_time, predict_horizon=0.25
        )
        slope_val = rmap.query_slope(rx, ry)

        ref_p, ref_v, ref_a, _ = traj.evaluate(traj_elapsed)
        rv_norm = float(np.linalg.norm(ref_v))
        if rv_norm > 1e-3:
            t_ux, t_uy = float(ref_v[0] / rv_norm), float(ref_v[1] / rv_norm)
        else:
            gdx = scenario.goal_pose[0] - rx
            gdy = scenario.goal_pose[1] - ry
            gn = max(1e-5, math.hypot(gdx, gdy))
            t_ux, t_uy = gdx / gn, gdy / gn

        n_ux, n_uy = -t_uy, t_ux
        err_x = float(ref_p[0]) - rx
        err_y = float(ref_p[1]) - ry
        err_lon = err_x * t_ux + err_y * t_uy
        err_lat = err_x * n_ux + err_y * n_uy

        gdx = scenario.goal_pose[0] - rx
        gdy = scenario.goal_pose[1] - ry
        g_norm = max(1e-5, math.hypot(gdx, gdy))
        g_ux, g_uy = gdx / g_norm, gdy / g_norm

        t_start = time.perf_counter_ns()
        q_lon, q_lat, r_damp, rec_vx, rec_vy = modulator.modulate_and_recover(
            err_lon,
            err_lat,
            spd,
            esdf_d,
            egx,
            egy,
            dyn_d,
            dux,
            duy,
            g_ux,
            g_uy,
            slope_val,
        )
        lat_us = (time.perf_counter_ns() - t_start) / 1000.0

        q_lon = float(np.clip(q_lon, 0.5, 16.0))
        q_lat = float(np.clip(q_lat, 0.5, 18.0))
        r_damp = float(np.clip(r_damp, 0.05, 3.0))
        rec_vx = float(np.clip(rec_vx, -self.v_max, self.v_max))
        rec_vy = float(np.clip(rec_vy, -self.v_max, self.v_max))

        # Condensed horizon lookahead MPC analytical QP solution (single-shooting preview)
        acc_wx = 0.0
        acc_wy = 0.0
        w_sum = 0.0
        for k in range(self.horizon_steps):
            tk = traj_elapsed + k * self.horizon_dt
            pk, vk, ak, _ = traj.evaluate(tk)
            gamma_k = 0.86**k
            # Preview position error projected onto tangent/normal frame
            ex_k = float(pk[0]) - (rx + vx_cur * k * self.horizon_dt * 0.35)
            ey_k = float(pk[1]) - (ry + vy_cur * k * self.horizon_dt * 0.35)
            elon_k = ex_k * t_ux + ey_k * t_uy
            elat_k = ex_k * n_ux + ey_k * n_uy

            fb_x = (q_lon * elon_k) * t_ux + (q_lat * elat_k) * n_ux
            fb_y = (q_lon * elon_k) * t_uy + (q_lat * elat_k) * n_uy
            des_vx_k = float(vk[0]) + 0.04 * float(ak[0]) + fb_x / (1.0 + r_damp)
            des_vy_k = float(vk[1]) + 0.04 * float(ak[1]) + fb_y / (1.0 + r_damp)

            acc_wx += gamma_k * des_vx_k
            acc_wy += gamma_k * des_vy_k
            w_sum += gamma_k

        mpc_vx = acc_wx / max(1e-6, w_sum)
        mpc_vy = acc_wy / max(1e-6, w_sum)

        # Standalone FSM arbitration between EXEC_TRAJ and ESDF_RECOVERY
        crit_clear = self.robot_radius + 0.06
        if esdf_d < crit_clear or dyn_d < 0.06:
            self.fsm_state = "ESDF_RECOVERY"
            alpha = float(np.clip((crit_clear + 0.08 - min(esdf_d, dyn_d + self.robot_radius)) / 0.14, 0.35, 0.85))
            cmd_vx = (1.0 - alpha) * mpc_vx + alpha * rec_vx + 0.35 * rec_vx
            cmd_vy = (1.0 - alpha) * mpc_vy + alpha * rec_vy + 0.35 * rec_vy
        else:
            self.fsm_state = "EXEC_TRAJ"
            cmd_vx = mpc_vx + rec_vx
            cmd_vy = mpc_vy + rec_vy

        # Nav2 speed-limit / omni-chassis saturation
        cmd_spd = math.hypot(cmd_vx, cmd_vy)
        eff_vmax = self.v_max * (1.0 - 0.18 * slope_val)
        if cmd_spd > eff_vmax:
            scale = eff_vmax / cmd_spd
            cmd_vx *= scale
            cmd_vy *= scale

        # Align chassis yaw smoothly toward motion/tactical target (SE(2) yaw control)
        des_yaw = math.atan2(gdy, gdx)
        yaw_err = math.atan2(math.sin(des_yaw - ryaw), math.cos(des_yaw - ryaw))
        cmd_omega = float(np.clip(2.6 * yaw_err / (1.0 + 0.5 * r_damp), -self.omega_max, self.omega_max))

        return np.array([cmd_vx, cmd_vy, cmd_omega], dtype=np.float64), self.fsm_state, lat_us
