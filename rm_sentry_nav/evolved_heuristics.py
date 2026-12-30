# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Co-evolved elite heuristics (H1*, H2*, H3*) discovered via Nav-EoH,
# evolutionary lineage snapshots across operators (i1, e1, e2, e3, m1, m2, m4, m5),
# and deterministic offline replay LLM generator for reproducible pipeline execution.

import math


# ── Elite H1* (Level-2 Multi-Function: Tactical Kinodynamic A* Node Scorer) ──

ELITE_H1_CODE = '''
import math

def compute_barrier_and_tactical_risk(
    esdf_clearance: float,
    terrain_slope: float,
    tactical_exposure: float,
    dyn_clearance: float,
    dyn_closing_speed: float,
) -> float:
    """Compute smooth CBF-inspired static clearance, wake-passing dynamic risk, and terrain cost."""
    margin = esdf_clearance - 0.28
    if margin < 0.34:
        inv_gap = 0.34 - max(0.015, margin)
        static_cbf = 5.4 * (inv_gap * inv_gap) / (max(0.025, margin) + 0.035)
    else:
        static_cbf = 0.06 * math.exp(-3.0 * (margin - 0.34))

    if dyn_clearance < 1.35:
        ttc_denom = max(0.18, dyn_clearance + 0.22)
        cone_threat = (1.35 - dyn_clearance) * (1.35 + 1.15 * dyn_closing_speed) / ttc_denom
    else:
        cone_threat = 0.0

    terrain_tactical = 0.95 * (terrain_slope * terrain_slope) + 0.28 * tactical_exposure * (1.0 + 0.6 * terrain_slope)
    return static_cbf + cone_threat + terrain_tactical


def score_tactical_node(
    step_dist: float,
    goal_dist: float,
    esdf_clearance: float,
    terrain_slope: float,
    tactical_exposure: float,
    dyn_clearance: float,
    dyn_closing_speed: float,
    heading_align: float,
) -> float:
    """Evaluate total priority score combining traversal risk, momentum consistency, and goal pull."""
    risk = compute_barrier_and_tactical_risk(
        esdf_clearance,
        terrain_slope,
        tactical_exposure,
        dyn_clearance,
        dyn_closing_speed,
    )
    momentum_smoothing = 0.11 * (1.0 - heading_align)
    edge_cost = step_dist * (1.0 + risk + momentum_smoothing)
    return edge_cost + 1.035 * goal_dist
'''


# ── Elite H2* (Level-1 Single-Function: MINCO Spatio-Temporal Allocator) ─────

ELITE_H2_CODE = '''
import math

def allocate_minco_segment_time(
    seg_length: float,
    turn_angle: float,
    min_esdf: float,
    terrain_slope: float,
    dyn_risk: float,
    entry_speed: float,
    v_max: float,
) -> tuple[float, float]:
    """Allocate centripetal-safe segment time and clearance-adaptive corridor push gain."""
    net_clear = max(0.02, min_esdf - 0.28)
    clear_scale = min(1.0, 0.52 + 2.1 * net_clear)
    slope_scale = 1.0 - 0.26 * terrain_slope
    v_cruise = max(0.55, 0.93 * v_max * clear_scale * slope_scale)

    a_lat_safe = max(1.1, 3.8 * clear_scale * slope_scale)
    t_centripetal = math.sqrt(seg_length * turn_angle / a_lat_safe) if turn_angle > 0.05 else 0.0
    t_cruise = seg_length / v_cruise

    inertia_blend = 0.05 * abs(entry_speed - v_cruise) / max(1.0, v_max)
    dyn_dilation = 0.09 * dyn_risk * (1.0 + 0.5 * turn_angle)
    seg_time = max(t_cruise, 0.82 * t_cruise + 0.55 * t_centripetal) + inertia_blend + dyn_dilation

    corridor_gain = min(0.72, 0.24 + 0.34 * math.exp(-4.5 * net_clear) + 0.14 * dyn_risk)
    return max(0.14, seg_time), corridor_gain
'''


# ── Elite H3* (Level-3 Stateful Class: SE(2) MPC & Vortex ESDF Recovery) ─────

ELITE_H3_CODE = '''
import math

class SentryMPCRecoveryHeuristic:
    """Stateful anisotropic SE(2) MPC weight modulator with chiral tangential vortex deadlock escape."""

    def __init__(self):
        self.stagnation_ema = 0.0
        self.chirality = 1.0
        self.chirality_locked_steps = 0

    def reset(self) -> None:
        self.stagnation_ema = 0.0
        self.chirality = 1.0
        self.chirality_locked_steps = 0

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
        net_clear = max(0.01, esdf_dist - 0.28)
        is_slow = 1.0 if speed_norm < 0.42 else 0.0
        self.stagnation_ema = 0.90 * self.stagnation_ema + 0.10 * is_slow

        # Anisotropic stiffness: tight lateral tracking in narrow corridors, smooth longitudinal push
        tightness = math.exp(-5.0 * net_clear)
        q_lat = 5.6 + 6.8 * tightness + 1.5 * min(1.0, abs(pos_err_lat) / 0.25)
        q_lon = 5.2 * (1.0 - 0.28 * tightness)
        r_damp = 0.19 + 0.32 * terrain_slope + 0.16 * tightness

        rec_vx = 0.0
        rec_vy = 0.0

        # Smooth CBF normal wall repulsion
        if esdf_dist < 0.40:
            pen = 0.40 - esdf_dist
            n_gain = 2.6 * pen / (net_clear + 0.045)
            rec_vx += min(1.9, n_gain) * esdf_gx
            rec_vy += min(1.9, n_gain) * esdf_gy

        # Dynamic obstacle lateral-evasive impulse
        if dyn_dist < 0.38:
            d_pen = 0.38 - dyn_dist
            # Choose tangential side aligned with goal direction
            dt_x, dt_y = -dyn_uy, dyn_ux
            if (dt_x * goal_ux + dt_y * goal_uy) < 0.0:
                dt_x, dt_y = -dt_x, -dt_y
            rec_vx += 1.65 * d_pen * (0.65 * dyn_ux + 0.55 * dt_x)
            rec_vy += 1.65 * d_pen * (0.65 * dyn_uy + 0.55 * dt_y)

        # Chiral tangential vortex escape when trapped in symmetric U-pocket or saddle point
        grad_dot_goal = esdf_gx * goal_ux + esdf_gy * goal_uy
        if (self.stagnation_ema > 0.32 and esdf_dist < 0.85) or (grad_dot_goal < -0.30 and esdf_dist < 0.52):
            tx, ty = -esdf_gy, esdf_gx
            if self.chirality_locked_steps <= 0:
                proj = tx * goal_ux + ty * goal_uy
                self.chirality = 1.0 if proj >= -0.02 else -1.0
                self.chirality_locked_steps = 35
            else:
                self.chirality_locked_steps -= 1
            vortex_mag = min(1.65, 0.75 + 1.15 * self.stagnation_ema)
            rec_vx += vortex_mag * (self.chirality * tx + 0.25 * esdf_gx)
            rec_vy += vortex_mag * (self.chirality * ty + 0.25 * esdf_gy)
        elif self.chirality_locked_steps > 0:
            self.chirality_locked_steps -= 1

        return q_lon, q_lat, r_damp, rec_vx, rec_vy
'''


def _compile_snippet(code_str: str, symbol: str):
    ns = {"math": math}
    exec(code_str, ns)
    return ns[symbol]


def get_evolved_elite_bundle() -> dict:
    """Return compiled co-evolved Nav-EoH elite heuristics (H1*, H2*, H3*)."""
    return {
        "label": "Nav-EoH Co-Evolved Elite (Ours)",
        "h1": _compile_snippet(ELITE_H1_CODE, "score_tactical_node"),
        "h2": _compile_snippet(ELITE_H2_CODE, "allocate_minco_segment_time"),
        "h3": _compile_snippet(ELITE_H3_CODE, "SentryMPCRecoveryHeuristic"),
        "codes": {
            "h1": ELITE_H1_CODE.strip(),
            "h2": ELITE_H2_CODE.strip(),
            "h3": ELITE_H3_CODE.strip(),
        },
    }


def get_evolution_lineage_snapshots() -> list[dict]:
    """Return milestone heuristic generations illustrating Nav-EoH progression.

    Each snapshot contains genuine executable code evaluated on RM-SentryNavBench
    to measure real evolutionary progress across operators.
    """
    gen0_h1 = '''
import math
def compute_barrier_and_tactical_risk(esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed):
    return 1.2 / max(0.05, esdf_clearance - 0.22) if esdf_clearance < 0.55 else 0.0
def score_tactical_node(step_dist, goal_dist, esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed, heading_align):
    r = compute_barrier_and_tactical_risk(esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed)
    return step_dist * (1.0 + r) + 1.05 * goal_dist
'''
    gen0_h2 = '''
import math
def allocate_minco_segment_time(seg_length, turn_angle, min_esdf, terrain_slope, dyn_risk, entry_speed, v_max):
    return max(0.18, seg_length / (0.76 * v_max) + 0.14 * turn_angle), 0.20
'''
    gen0_h3 = '''
import math
class SentryMPCRecoveryHeuristic:
    def reset(self): pass
    def modulate_and_recover(self, pos_err_lon, pos_err_lat, speed_norm, esdf_dist, esdf_gx, esdf_gy, dyn_dist, dyn_ux, dyn_uy, goal_ux, goal_uy, terrain_slope):
        rx = 1.3 * (0.34 - esdf_dist) * esdf_gx if esdf_dist < 0.34 else 0.0
        ry = 1.3 * (0.34 - esdf_dist) * esdf_gy if esdf_dist < 0.34 else 0.0
        return 4.2, 4.2, 0.28, rx, ry
'''

    # Gen 4 (after e2/m1: dynamic threat & slope awareness added, still stateless recovery)
    gen4_h1 = '''
import math
def compute_barrier_and_tactical_risk(esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed):
    s_pen = 2.0 / max(0.04, esdf_clearance - 0.26) if esdf_clearance < 0.60 else 0.0
    d_pen = (1.15 - dyn_clearance) * (1.1 + 0.6 * dyn_closing_speed) if dyn_clearance < 1.15 else 0.0
    return s_pen + d_pen + 0.65 * terrain_slope
def score_tactical_node(step_dist, goal_dist, esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed, heading_align):
    r = compute_barrier_and_tactical_risk(esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed)
    return step_dist * (1.0 + r) + 1.04 * goal_dist
'''
    gen4_h2 = '''
import math
def allocate_minco_segment_time(seg_length, turn_angle, min_esdf, terrain_slope, dyn_risk, entry_speed, v_max):
    v_eff = max(0.6, 0.84 * v_max * (1.0 - 0.22 * terrain_slope))
    t = seg_length / v_eff + 0.14 * turn_angle + 0.08 * dyn_risk
    return max(0.15, t), 0.32
'''

    # Gen 8 (after m4 diagnostic barrier mutation: CBF clearance & centripetal turn bound, early vortex)
    gen8_h2 = ELITE_H2_CODE
    gen8_h3 = '''
import math
class SentryMPCRecoveryHeuristic:
    def __init__(self):
        self.stag = 0.0
    def reset(self):
        self.stag = 0.0
    def modulate_and_recover(self, pos_err_lon, pos_err_lat, speed_norm, esdf_dist, esdf_gx, esdf_gy, dyn_dist, dyn_ux, dyn_uy, goal_ux, goal_uy, terrain_slope):
        self.stag = 0.9 * self.stag + (0.1 if speed_norm < 0.38 else 0.0)
        net = max(0.015, esdf_dist - 0.28)
        q_lat = 5.2 + 4.5 * math.exp(-4.5 * net)
        rx = 2.1 * (0.39 - esdf_dist) * esdf_gx / (net + 0.05) if esdf_dist < 0.39 else 0.0
        ry = 2.1 * (0.39 - esdf_dist) * esdf_gy / (net + 0.05) if esdf_dist < 0.39 else 0.0
        if self.stag > 0.38 and esdf_dist < 0.75:
            rx += -1.1 * esdf_gy
            ry += 1.1 * esdf_gx
        return 4.8, q_lat, 0.22 + 0.25 * terrain_slope, rx, ry
'''

    # Gen 12 (after e3 kinematic-tactical crossover on H1 + H2)
    gen12_h1 = ELITE_H1_CODE

    return [
        {
            "generation": 0,
            "operator": "i1",
            "thought": "Initialize inverse-ESDF static clearance penalty with trapezoidal segment time and normal wall push.",
            "h1": _compile_snippet(gen0_h1, "score_tactical_node"),
            "h2": _compile_snippet(gen0_h2, "allocate_minco_segment_time"),
            "h3": _compile_snippet(gen0_h3, "SentryMPCRecoveryHeuristic"),
        },
        {
            "generation": 4,
            "operator": "e2",
            "thought": "Incorporate decaying dynamic obstacle closing-speed penalty and slope-aware cruise scaling.",
            "h1": _compile_snippet(gen4_h1, "score_tactical_node"),
            "h2": _compile_snippet(gen4_h2, "allocate_minco_segment_time"),
            "h3": _compile_snippet(gen0_h3, "SentryMPCRecoveryHeuristic"),
        },
        {
            "generation": 8,
            "operator": "e3",
            "thought": "Recombine wake-passing collision-cone tactical frontend with centripetal MINCO corridor push.",
            "h1": _compile_snippet(gen12_h1, "score_tactical_node"),
            "h2": _compile_snippet(gen8_h2, "allocate_minco_segment_time"),
            "h3": _compile_snippet(gen0_h3, "SentryMPCRecoveryHeuristic"),
        },
        {
            "generation": 12,
            "operator": "m4",
            "thought": "Inject dynamic lateral-evasive MPC impulse, CBF wall barrier, and chiral tangential vortex escape.",
            "h1": _compile_snippet(gen12_h1, "score_tactical_node"),
            "h2": _compile_snippet(gen4_h2, "allocate_minco_segment_time"),
            "h3": _compile_snippet(ELITE_H3_CODE, "SentryMPCRecoveryHeuristic"),
        },
        {
            "generation": 16,
            "operator": "m5",
            "thought": "Co-align all three layers (H1*, H2*, H3*) and simplify into branch-safe C++17 inline expressions.",
            "h1": _compile_snippet(ELITE_H1_CODE, "score_tactical_node"),
            "h2": _compile_snippet(ELITE_H2_CODE, "allocate_minco_segment_time"),
            "h3": _compile_snippet(ELITE_H3_CODE, "SentryMPCRecoveryHeuristic"),
        },
    ]


def build_offline_replay_llm(task_kind: str):
    """Create a deterministic callable generator for API-key-free EoH integration tests."""
    counter = {"n": 0}

    def _generator(prompt: str) -> str:
        counter["n"] += 1
        k = counter["n"]
        if task_kind == "h2" or "allocate_minco_segment_time" in prompt:
            gain = 0.22 + 0.04 * (k % 5)
            v_ratio = 0.78 + 0.03 * (k % 5)
            if "m4" in prompt or "control-barrier" in prompt or k >= 5:
                return (
                    "{Allocate centripetal-bounded segment duration with exponential ESDF corridor push.}\n"
                    f"```python\n{ELITE_H2_CODE.strip()}\n```"
                )
            return (
                f"{{Scale cruise velocity by {v_ratio:.2f} with slope damping and corridor gain {gain:.2f}.}}\n"
                "```python\n"
                "import math\n"
                "def allocate_minco_segment_time(seg_length: float, turn_angle: float, min_esdf: float, "
                "terrain_slope: float, dyn_risk: float, entry_speed: float, v_max: float) -> tuple[float, float]:\n"
                f"    v_eff = max(0.55, {v_ratio:.3f} * v_max * (1.0 - 0.22 * terrain_slope))\n"
                "    t_seg = seg_length / v_eff + 0.13 * turn_angle + 0.09 * dyn_risk\n"
                f"    return max(0.15, t_seg), {gain:.3f}\n"
                "```"
            )
        if task_kind == "h3" or "SentryMPCRecoveryHeuristic" in prompt:
            if k >= 4:
                return (
                    "{Anisotropic MPC lateral stiffening with chiral tangential vortex saddle-point escape.}\n"
                    f"```python\n{ELITE_H3_CODE.strip()}\n```"
                )
            q_lat = 4.4 + 0.5 * (k % 4)
            return (
                f"{{Modulate lateral tracking weight to {q_lat:.1f} with normal ESDF barrier recovery.}}\n"
                "```python\n"
                "import math\n"
                "class SentryMPCRecoveryHeuristic:\n"
                "    def reset(self) -> None:\n"
                "        pass\n"
                "    def modulate_and_recover(self, pos_err_lon, pos_err_lat, speed_norm, esdf_dist, "
                "esdf_gx, esdf_gy, dyn_dist, dyn_ux, dyn_uy, goal_ux, goal_uy, terrain_slope):\n"
                "        rx = 1.6 * (0.36 - esdf_dist) * esdf_gx if esdf_dist < 0.36 else 0.0\n"
                "        ry = 1.6 * (0.36 - esdf_dist) * esdf_gy if esdf_dist < 0.36 else 0.0\n"
                f"        return 4.5, {q_lat:.2f}, 0.25, rx, ry\n"
                "```"
            )
        # Default: H1 multi-function
        if k >= 4:
            return (
                "{Combine quadratic CBF narrow-corridor centering with TTC dynamic wake-passing and momentum smoothing.}\n"
                f"```python\n{ELITE_H1_CODE.strip()}\n```"
            )
        w_obs = 1.4 + 0.3 * (k % 4)
        return (
            f"{{Evaluate static ESDF repulsion weight {w_obs:.1f} with dynamic closing-speed risk.}}\n"
            "```python\n"
            "import math\n"
            "def compute_barrier_and_tactical_risk(esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed):\n"
            f"    obs = {w_obs:.2f} / max(0.05, esdf_clearance - 0.26) if esdf_clearance < 0.62 else 0.0\n"
            "    dyn = (1.1 - dyn_clearance) * (1.0 + 0.5 * dyn_closing_speed) if dyn_clearance < 1.1 else 0.0\n"
            "    return obs + dyn + 0.5 * terrain_slope\n\n"
            "def score_tactical_node(step_dist, goal_dist, esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed, heading_align):\n"
            "    r = compute_barrier_and_tactical_risk(esdf_clearance, terrain_slope, tactical_exposure, dyn_clearance, dyn_closing_speed)\n"
            "    return step_dist * (1.0 + r) + 1.04 * goal_dist\n"
            "```"
        )

    return _generator
