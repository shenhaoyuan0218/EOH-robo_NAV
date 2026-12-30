# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Reference baseline heuristic bundles representing:
#   1. SMBU_Nav2_2D        : 2D inflation cost + trapezoidal profile + stop/back recovery (pb2025_sentry_nav style)
#   2. BIT_ROG_MINCO_MPC   : Default manual heuristics of BIT Dream Team (navi_minco_bit)
#   3. ZJU_PredField_MINCO : Omni-adapted ZJU Hello World decaying-prediction cost + arc-speed scaling (HWSentryNav26 style)
#   4. Vanilla_EoH_NoGate  : Single-objective travel-time LLM evolution without safety gate or CVaR (exhibits corner-cutting)

import math

from .frontend_astar import default_bit_astar_heuristic
from .minco_optimizer import default_bit_minco_time_heuristic
from .se2_mpc_controller import DefaultBITMPCRecoveryHeuristic


# ── 1. SMBU Nav2-2D Style Baseline ───────────────────────────────────────────

def smbu_nav2_astar_heuristic(
    step_dist: float,
    goal_dist: float,
    esdf_clearance: float,
    terrain_slope: float,
    tactical_exposure: float,
    dyn_clearance: float,
    dyn_closing_speed: float,
    heading_align: float,
) -> float:
    """2D static inflation cost ignoring 2.5D terrain slope and dynamic closing velocity."""
    infl = 0.0
    if esdf_clearance < 0.52:
        infl = 2.2 * (0.52 - esdf_clearance) / 0.25
    return step_dist * (1.0 + infl) + 1.02 * goal_dist


def smbu_nav2_time_heuristic(
    seg_length: float,
    turn_angle: float,
    min_esdf: float,
    terrain_slope: float,
    dyn_risk: float,
    entry_speed: float,
    v_max: float,
) -> tuple[float, float]:
    """Uniform cruise speed allocation without ESDF corridor spatial refinement."""
    seg_t = max(0.20, seg_length / (0.72 * v_max) + 0.18 * turn_angle)
    return seg_t, 0.05


class SMBUNav2RecoveryHeuristic:
    """Simple reactive deceleration and weak normal backup."""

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
        q_lon, q_lat, r_damp = 3.4, 3.4, 0.42
        rx, ry = 0.0, 0.0
        if esdf_dist < 0.33:
            rx = 0.9 * (0.34 - esdf_dist) * esdf_gx
            ry = 0.9 * (0.34 - esdf_dist) * esdf_gy
        return q_lon, q_lat, r_damp, rx, ry


# ── 3. ZJU Hello World PredField-MINCO Style Baseline (Omni-Adapted) ─────────

def zju_predfield_astar_heuristic(
    step_dist: float,
    goal_dist: float,
    esdf_clearance: float,
    terrain_slope: float,
    tactical_exposure: float,
    dyn_clearance: float,
    dyn_closing_speed: float,
    heading_align: float,
) -> float:
    """Incorporates decaying-velocity dynamic obstacle cost and terrain channel penalty."""
    static_pen = 1.4 / max(0.06, esdf_clearance - 0.25) if esdf_clearance < 0.62 else 0.0
    dyn_pen = 0.0
    if dyn_clearance < 1.1:
        dyn_pen = (1.1 - dyn_clearance) * (1.4 + 0.7 * dyn_closing_speed)
    terrain_pen = 0.75 * terrain_slope
    return step_dist * (1.0 + static_pen + dyn_pen + terrain_pen) + 1.04 * goal_dist


def zju_predfield_time_heuristic(
    seg_length: float,
    turn_angle: float,
    min_esdf: float,
    terrain_slope: float,
    dyn_risk: float,
    entry_speed: float,
    v_max: float,
) -> tuple[float, float]:
    """Arc-length curvature & dynamic-risk modulated velocity profile."""
    curv_factor = 1.0 - 0.32 * min(1.0, turn_angle / 1.8)
    slope_factor = 1.0 - 0.22 * terrain_slope
    v_eff = max(0.55, 0.80 * v_max * curv_factor * slope_factor)
    seg_t = seg_length / v_eff + 0.14 * turn_angle + 0.12 * dyn_risk
    return max(0.16, seg_t), 0.30


class ZJUPredFieldMPCHeuristic:
    """Tube-inspired tracking stiffness with dynamic obstacle repulsion (stateless)."""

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
        q_lon = 4.6
        q_lat = 5.4
        r_damp = 0.26 + 0.25 * terrain_slope
        rx, ry = 0.0, 0.0
        if esdf_dist < 0.36:
            push = 1.8 * (0.37 - esdf_dist)
            rx += push * esdf_gx
            ry += push * esdf_gy
        if dyn_dist < 0.28:
            dpush = 1.5 * (0.30 - dyn_dist)
            rx += dpush * dyn_ux
            ry += dpush * dyn_uy
        return q_lon, q_lat, r_damp, rx, ry


# ── 4. Vanilla EoH / FunSearch Single-Objective (No Safety Gate / No CVaR) ───

def vanilla_eoh_ungated_astar(
    step_dist: float,
    goal_dist: float,
    esdf_clearance: float,
    terrain_slope: float,
    tactical_exposure: float,
    dyn_clearance: float,
    dyn_closing_speed: float,
    heading_align: float,
) -> float:
    """Over-aggressive shortest-time heuristic evolved without safety gate (cuts inner corners)."""
    momentum_bonus = -0.14 * heading_align
    mild_obs = 0.25 if esdf_clearance < 0.32 else 0.0
    return step_dist * (0.85 + momentum_bonus + mild_obs) + 1.12 * goal_dist


def vanilla_eoh_ungated_time(
    seg_length: float,
    turn_angle: float,
    min_esdf: float,
    terrain_slope: float,
    dyn_risk: float,
    entry_speed: float,
    v_max: float,
) -> tuple[float, float]:
    """Over-aggressive minimum-time allocation causing polynomial overshoot in tight bends."""
    seg_t = seg_length / (0.98 * v_max) + 0.04 * turn_angle
    return max(0.12, seg_t), 0.12


class VanillaEoHUngatedMPC:
    """High-gain aggressive tracking with insufficient barrier damping."""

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
        rx, ry = 0.0, 0.0
        if esdf_dist < 0.30:
            rx = 1.0 * (0.31 - esdf_dist) * esdf_gx
            ry = 1.0 * (0.31 - esdf_dist) * esdf_gy
        return 7.5, 5.0, 0.10, rx, ry


def get_baseline_bundle(name: str) -> dict:
    """Return {'h1': fn, 'h2': fn, 'h3': cls} for a named baseline."""
    registry = {
        "SMBU_Nav2_2D": {
            "label": "SMBU-Nav2-2D (pb2025 style)",
            "h1": smbu_nav2_astar_heuristic,
            "h2": smbu_nav2_time_heuristic,
            "h3": SMBUNav2RecoveryHeuristic,
        },
        "BIT_ROG_MINCO_MPC": {
            "label": "BIT-ROG-MINCO-MPC (navi_minco_bit)",
            "h1": default_bit_astar_heuristic,
            "h2": default_bit_minco_time_heuristic,
            "h3": DefaultBITMPCRecoveryHeuristic,
        },
        "ZJU_PredField_MINCO": {
            "label": "ZJU-PredField-MINCO (HWSentryNav26 omni)",
            "h1": zju_predfield_astar_heuristic,
            "h2": zju_predfield_time_heuristic,
            "h3": ZJUPredFieldMPCHeuristic,
        },
        "Vanilla_EoH_NoGate": {
            "label": "Vanilla-EoH (Single-Obj, Ungated)",
            "h1": vanilla_eoh_ungated_astar,
            "h2": vanilla_eoh_ungated_time,
            "h3": VanillaEoHUngatedMPC,
        },
    }
    if name not in registry:
        raise KeyError(f"Unknown baseline '{name}'. Available: {list(registry)}")
    return registry[name]
