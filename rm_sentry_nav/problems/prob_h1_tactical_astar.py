# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Task H1: EoH Level-2 Multi-Function Problem for ROG-Map Tactical A* Search.

import math

from eoh.config import NavSafetyConfig
from eoh.nav_problem import BaseNavProblem, ScenarioOutcome

from ..arena import build_benchmark_suite
from ..closed_loop_sim import ClosedLoopNavigationSimulator


class TacticalAStarHeuristicProblem(BaseNavProblem):
    """Evolve a two-function tactical & Signed-ESDF-aware frontend node scorer."""

    template_program = '''
import math

def compute_barrier_and_tactical_risk(
    esdf_clearance: float,
    terrain_slope: float,
    tactical_exposure: float,
    dyn_clearance: float,
    dyn_closing_speed: float,
) -> float:
    """Compute dimensionless traversal risk >= 0 from map and dynamic features."""
    if esdf_clearance < 0.62:
        return 1.5 / max(0.05, esdf_clearance - 0.25) + 0.4 * terrain_slope
    return 0.4 * terrain_slope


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
    """Return incremental priority score (lower is better) for candidate node."""
    risk = compute_barrier_and_tactical_risk(
        esdf_clearance,
        terrain_slope,
        tactical_exposure,
        dyn_clearance,
        dyn_closing_speed,
    )
    return step_dist * (1.0 + risk) + 1.05 * goal_dist
'''

    task_description = (
        "Design a two-function tactical kinodynamic A* node-scoring heuristic over a 2.5D "
        "ROG-Map (Signed ESDF, terrain slope, enemy line-of-sight exposure, and predicted "
        "dynamic obstacle clearance/closing speed) for an omni-directional RoboMaster Sentry "
        "robot to minimize travel time and jerk with zero collisions."
    )

    def __init__(
        self,
        split: str = "train",
        partner_h2_code: str | None = None,
        partner_h3_code: str | None = None,
        safety_cfg: NavSafetyConfig | None = None,
        timeout: int = 40,
    ):
        super().__init__(safety_cfg=safety_cfg, timeout=timeout)
        self.scenarios = build_benchmark_suite(split=split)
        self.partner_h2_code = partner_h2_code
        self.partner_h3_code = partner_h3_code

    def _resolve_partners(self):
        h2_fn = None
        h3_cls = None
        if self.partner_h2_code:
            ns2 = {"math": math}
            exec(self.partner_h2_code, ns2)
            h2_fn = ns2.get("allocate_minco_segment_time")
        if self.partner_h3_code:
            ns3 = {"math": math}
            exec(self.partner_h3_code, ns3)
            h3_cls = ns3.get("SentryMPCRecoveryHeuristic")
        return h2_fn, h3_cls

    def simulate_scenarios(self, callable_func) -> list[ScenarioOutcome]:
        sim = ClosedLoopNavigationSimulator()
        h2_fn, h3_cls = self._resolve_partners()
        outcomes = []
        for idx, scen in enumerate(self.scenarios):
            out = sim.run_episode(
                scen,
                h1_astar_fn=callable_func,
                h2_minco_fn=h2_fn,
                h3_mpc_cls_or_obj=h3_cls,
                seed=100 + idx,
            )
            outcomes.append(out)
        return outcomes
