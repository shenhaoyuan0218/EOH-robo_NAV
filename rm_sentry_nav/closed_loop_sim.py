# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Full 20Hz Planning / 100Hz Control Closed-Loop Omni-Directional Sentry Simulator
# with chassis actuator lag, acceleration limits, and slope slip disturbance.

from dataclasses import dataclass
import math
import numpy as np

from eoh.nav_problem import ScenarioOutcome

from .arena import ArenaScenario
from .frontend_astar import TacticalFrontendPlanner
from .minco_optimizer import MincoTrajectoryOptimizer
from .se2_mpc_controller import (
    DefaultBITMPCRecoveryHeuristic,
    SE2CondensedMPCController,
)


@dataclass
class ClosedLoopTrace:
    """Optional trajectory trace recorded for paper figure visualization."""

    scenario_id: str
    timestamps: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    esdf_clearances: np.ndarray
    fsm_states: list[str]
    outcome: ScenarioOutcome


class ClosedLoopNavigationSimulator:
    """Simulates the complete Point-LIO/ROG-Map -> MINCO (20Hz) -> SE(2) MPC (100Hz) loop."""

    def __init__(
        self,
        robot_radius: float = 0.28,
        v_max: float = 2.7,
        a_max: float = 5.2,
        ctrl_dt: float = 0.02,     # 50Hz fast physics step (sub-stepped cleanly)
        replan_period: float = 0.20,
        goal_tolerance: float = 0.32,
    ):
        self.robot_radius = robot_radius
        self.v_max = v_max
        self.a_max = a_max
        self.ctrl_dt = ctrl_dt
        self.replan_period = replan_period
        self.goal_tolerance = goal_tolerance

        self.frontend = TacticalFrontendPlanner(robot_radius=robot_radius)
        self.minco = MincoTrajectoryOptimizer(
            v_max=v_max, a_max=a_max, robot_radius=robot_radius
        )
        self.mpc = SE2CondensedMPCController(
            v_max=v_max, robot_radius=robot_radius
        )

    def run_episode(
        self,
        scenario: ArenaScenario,
        h1_astar_fn=None,
        h2_minco_fn=None,
        h3_mpc_cls_or_obj=None,
        seed: int = 0,
        record_trace: bool = False,
    ) -> ScenarioOutcome | tuple[ScenarioOutcome, ClosedLoopTrace]:
        rng = np.random.default_rng(seed)

        if h3_mpc_cls_or_obj is None:
            h3_inst = DefaultBITMPCRecoveryHeuristic()
        elif isinstance(h3_mpc_cls_or_obj, type):
            h3_inst = h3_mpc_cls_or_obj()
        else:
            h3_inst = h3_mpc_cls_or_obj
            if hasattr(h3_inst, "reset"):
                h3_inst.reset()

        pose = np.array(scenario.start_pose, dtype=np.float64)
        vel = np.zeros(2, dtype=np.float64)
        acc = np.zeros(2, dtype=np.float64)
        prev_acc = np.zeros(2, dtype=np.float64)

        goal_xy = (scenario.goal_pose[0], scenario.goal_pose[1])
        rmap = scenario.rog_map

        t_sim = 0.0
        last_replan_t = -999.0
        current_traj = None
        traj_t0 = 0.0

        path_len = 0.0
        min_clear = 1e6
        jerk_sq_accum = 0.0
        n_steps = 0
        collided = False
        reached = False
        failure_loc = (float(pose[0]), float(pose[1]))

        lat_records: list[float] = []
        ts_hist, pos_hist, vel_hist, clear_hist, fsm_hist = [], [], [], [], []

        max_steps = int(round(scenario.max_episode_time / self.ctrl_dt))

        for step in range(max_steps):
            t_sim = step * self.ctrl_dt
            rx, ry = float(pose[0]), float(pose[1])

            dist_goal = math.hypot(goal_xy[0] - rx, goal_xy[1] - ry)
            static_d, egx, egy = rmap.query_esdf_and_grad(rx, ry)
            dyn_surf_d, _, _, _, _ = scenario.min_dynamic_clearance(rx, ry, t_sim)
            # Effective center-to-surface clearance (collision when < robot_radius)
            eff_clear = min(static_d, dyn_surf_d + self.robot_radius)
            min_clear = min(min_clear, eff_clear)

            if record_trace:
                ts_hist.append(t_sim)
                pos_hist.append(pose.copy())
                vel_hist.append(vel.copy())
                clear_hist.append(eff_clear)

            if eff_clear < self.robot_radius - 0.015:
                collided = True
                failure_loc = (rx, ry)
                if record_trace:
                    fsm_hist.append("COLLISION")
                break

            if dist_goal <= self.goal_tolerance:
                reached = True
                if record_trace:
                    fsm_hist.append("GOAL_REACHED")
                break

            # Trigger 20Hz-class replanning on timer or dynamic corridor intrusion
            need_replan = (current_traj is None) or (
                (t_sim - last_replan_t) >= self.replan_period
            )
            if not need_replan and current_traj is not None:
                look_p, _, _, _ = current_traj.evaluate(
                    min(current_traj.total_duration, (t_sim - traj_t0) + 0.35)
                )
                ld_dyn, _, _, _, _ = scenario.min_dynamic_clearance(
                    float(look_p[0]), float(look_p[1]), t_sim
                )
                if ld_dyn < self.robot_radius + 0.12:
                    need_replan = True

            if need_replan:
                wpts, h1_us = self.frontend.plan_waypoints(
                    scenario,
                    (rx, ry),
                    goal_xy,
                    (float(vel[0]), float(vel[1])),
                    t_sim,
                    scoring_fn=h1_astar_fn,
                )
                current_traj, h2_us = self.minco.optimize(
                    scenario,
                    wpts,
                    vel,
                    acc,
                    t_sim,
                    time_alloc_fn=h2_minco_fn,
                )
                traj_t0 = t_sim
                last_replan_t = t_sim
                lat_records.append(h1_us + h2_us)

            cmd_u, fsm_state, h3_us = self.mpc.compute_control(
                scenario,
                current_traj,
                t_sim - traj_t0,
                pose,
                vel,
                t_sim,
                heuristic_obj=h3_inst,
            )
            lat_records.append(h3_us)
            if record_trace:
                fsm_hist.append(fsm_state)

            # First-order chassis actuator dynamics + acceleration saturation + slope slip
            slope_here = rmap.query_slope(rx, ry)
            tau_act = 0.055 + 0.035 * slope_here
            des_vel = cmd_u[:2]
            raw_acc = (des_vel - vel) / tau_act

            # Mild physical terrain slip & wheel vibration noise on slopes
            if slope_here > 0.01:
                slip_noise = rng.normal(0.0, 0.28 * slope_here, size=2)
                # Down-slope lateral drift component
                raw_acc = raw_acc + slip_noise - 0.35 * slope_here * np.array([egx, -egy])

            acc_norm = float(np.linalg.norm(raw_acc))
            if acc_norm > self.a_max:
                raw_acc *= self.a_max / acc_norm

            jerk_vec = (raw_acc - prev_acc) / self.ctrl_dt
            jerk_sq_accum += float(np.dot(jerk_vec, jerk_vec)) * self.ctrl_dt
            prev_acc = raw_acc.copy()
            acc = raw_acc

            new_vel = vel + acc * self.ctrl_dt
            v_norm = float(np.linalg.norm(new_vel))
            if v_norm > self.v_max:
                new_vel *= self.v_max / v_norm

            dp = 0.5 * (vel + new_vel) * self.ctrl_dt
            path_len += float(np.linalg.norm(dp))
            pose[0] += dp[0]
            pose[1] += dp[1]
            pose[2] = math.atan2(
                math.sin(pose[2] + cmd_u[2] * self.ctrl_dt),
                math.cos(pose[2] + cmd_u[2] * self.ctrl_dt),
            )
            vel = new_vel
            n_steps += 1

        deadlocked = (not reached) and (not collided)
        if deadlocked:
            failure_loc = (float(pose[0]), float(pose[1]))
        travel_time = (
            t_sim if reached else float(scenario.max_episode_time)
        )
        # Normalize jerk energy into clean O(1) dimensionless scale
        norm_jerk = (jerk_sq_accum / max(0.5, travel_time)) / (self.a_max**2 * 25.0)
        fail_mode = (
            "collision"
            if collided
            else ("deadlock" if deadlocked else "none")
        )

        outcome = ScenarioOutcome(
            scenario_id=scenario.scenario_id,
            reached_goal=reached,
            collided=collided,
            deadlocked=deadlocked,
            travel_time=float(travel_time),
            path_length=float(path_len),
            optimal_reference_time=scenario.optimal_reference_time,
            mean_jerk_energy=float(norm_jerk),
            min_esdf_clearance=float(min_clear),
            mean_call_latency_us=float(np.mean(lat_records)) if lat_records else 0.0,
            failure_mode=fail_mode,
            failure_location=failure_loc,
        )

        if not record_trace:
            return outcome

        trace = ClosedLoopTrace(
            scenario_id=scenario.scenario_id,
            timestamps=np.asarray(ts_hist, dtype=np.float64),
            positions=np.asarray(pos_hist, dtype=np.float64),
            velocities=np.asarray(vel_hist, dtype=np.float64),
            esdf_clearances=np.asarray(clear_hist, dtype=np.float64),
            fsm_states=fsm_hist,
            outcome=outcome,
        )
        return outcome, trace
