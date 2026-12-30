# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Task H2: EoH Level-1 Single-Function Problem for MINCO Spatio-Temporal Allocation.

import math

from eoh.config import NavSafetyConfig
from eoh.nav_problem import BaseNavProblem, ScenarioOutcome

from ..arena import build_benchmark_suite
from ..closed_loop_sim import ClosedLoopNavigationSimulator


class MincoTimeAllocationProblem(BaseNavProblem):
    """Evolve a MINCO segment time-allocation and corridor repulsion heuristic."""

    template_program = '''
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
    """Return (segment_duration_sec, corridor_repulsion_gain) for a MINCO piece."""
    v_nom = max(0.6, 0.78 * v_max * (1.0 - 0.25 * (turn_angle / math.pi)))
    seg_time = max(0.18, seg_length / v_nom + 0.12 * turn_angle)
    return seg_time, 0.22
'''

    task_description = (
        "Design a single-function spatial-temporal heuristic for piecewise quintic MINCO "
        "trajectory generation that allocates segment duration and ESDF corridor repulsion "
        "gain given segment length, cornering angle, Signed-ESDF clearance, slope, and "
        "dynamic obstacle risk to prevent corner overshoot while minimizing traversal time."
    )

    def __init__(
        self,
        split: str = "train",
        partner_h1_code: str | None = None,
        partner_h3_code: str | None = None,
        safety_cfg: NavSafetyConfig | None = None,
        timeout: int = 40,
    ):
        super().__init__(safety_cfg=safety_cfg, timeout=timeout)
        self.scenarios = build_benchmark_suite(split=split)
        self.partner_h1_code = partner_h1_code
        self.partner_h3_code = partner_h3_code

    def _resolve_partners(self):
        h1_fn = None
        h3_cls = None
        if self.partner_h1_code:
            ns1 = {"math": math}
            exec(self.partner_h1_code, ns1)
            h1_fn = ns1.get("score_tactical_node")
        if self.partner_h3_code:
            ns3 = {"math": math}
            exec(self.partner_h3_code, ns3)
            h3_cls = ns3.get("SentryMPCRecoveryHeuristic")
        return h1_fn, h3_cls

    def simulate_scenarios(self, callable_func) -> list[ScenarioOutcome]:
        sim = ClosedLoopNavigationSimulator()
        h1_fn, h3_cls = self._resolve_partners()
        outcomes = []
        for idx, scen in enumerate(self.scenarios):
            out = sim.run_episode(
                scen,
                h1_astar_fn=h1_fn,
                h2_minco_fn=callable_func,
                h3_mpc_cls_or_obj=h3_cls,
                seed=200 + idx,
            )
            outcomes.append(out)
        return outcomes
