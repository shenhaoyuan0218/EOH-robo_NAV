# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Task H3: EoH Level-3 Stateful Class Problem for 100Hz SE(2) MPC & ESDF Recovery.

import math

from eoh.config import NavSafetyConfig
from eoh.nav_problem import BaseNavProblem, ScenarioOutcome

from ..arena import build_benchmark_suite
from ..closed_loop_sim import ClosedLoopNavigationSimulator


class SE2MPCRecoveryProblem(BaseNavProblem):
    """Evolve a stateful SE(2) MPC tracking modulator and deadlock-breaking ESDF recovery class."""

    template_program = '''
import math

class SentryMPCRecoveryHeuristic:
    """Stateful cost modulator and Signed-ESDF recovery controller for SE(2) MPC."""

    def __init__(self):
        self.stagnation = 0.0

    def reset(self) -> None:
        self.stagnation = 0.0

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
        rec_vx = 1.4 * (0.35 - esdf_dist) * esdf_gx if esdf_dist < 0.34 else 0.0
        rec_vy = 1.4 * (0.35 - esdf_dist) * esdf_gy if esdf_dist < 0.34 else 0.0
        return 4.2, 4.2, 0.28, rec_vx, rec_vy
'''

    task_description = (
        "Design a stateful Python class SentryMPCRecoveryHeuristic for 100Hz omni-directional "
        "SE(2) MPC trajectory tracking and Signed-ESDF safety recovery. Dynamically modulate "
        "(q_lon, q_lat, r_damp) and synthesize deadlock-free recovery velocity (rec_vx, rec_vy) "
        "to escape symmetric U-shaped traps, narrow chicanes, and dynamic robot pinches."
    )

    def __init__(
        self,
        split: str = "train",
        partner_h1_code: str | None = None,
        partner_h2_code: str | None = None,
        safety_cfg: NavSafetyConfig | None = None,
        timeout: int = 40,
    ):
        super().__init__(safety_cfg=safety_cfg, timeout=timeout)
        self.scenarios = build_benchmark_suite(split=split)
        self.partner_h1_code = partner_h1_code
        self.partner_h2_code = partner_h2_code

    def _resolve_partners(self):
        h1_fn = None
        h2_fn = None
        if self.partner_h1_code:
            ns1 = {"math": math}
            exec(self.partner_h1_code, ns1)
            h1_fn = ns1.get("score_tactical_node")
        if self.partner_h2_code:
            ns2 = {"math": math}
            exec(self.partner_h2_code, ns2)
            h2_fn = ns2.get("allocate_minco_segment_time")
        return h1_fn, h2_fn

    def simulate_scenarios(self, callable_func) -> list[ScenarioOutcome]:
        sim = ClosedLoopNavigationSimulator()
        h1_fn, h2_fn = self._resolve_partners()
        outcomes = []
        for idx, scen in enumerate(self.scenarios):
            out = sim.run_episode(
                scen,
                h1_astar_fn=h1_fn,
                h2_minco_fn=h2_fn,
                h3_mpc_cls_or_obj=callable_func,
                seed=300 + idx,
            )
            outcomes.append(out)
        return outcomes
