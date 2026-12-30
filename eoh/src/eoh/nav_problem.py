# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Physics-informed, safety-gated, CVaR risk-sensitive problem formulation
# for real-time autonomous robot navigation heuristics.

import ast
import logging
import warnings
from abc import abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .config import NavSafetyConfig
from .problem import BaseProblem

logger = logging.getLogger("eoh")

_FORBIDDEN_MODULES = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "ctypes",
    "multiprocessing",
    "threading",
    "urllib",
    "http",
}
_FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "open",
    "compile",
    "__import__",
    "globals",
    "locals",
    "getattr",
    "setattr",
}


@dataclass
class ScenarioOutcome:
    """Closed-loop outcome of a single navigation scenario episode."""

    scenario_id: str
    reached_goal: bool
    collided: bool
    deadlocked: bool
    travel_time: float
    path_length: float
    optimal_reference_time: float
    mean_jerk_energy: float
    min_esdf_clearance: float
    mean_call_latency_us: float
    failure_mode: str = "none"
    failure_location: tuple[float, float] = (0.0, 0.0)


@dataclass
class NavMetrics:
    """Aggregated multi-criteria metrics across an arena suite."""

    lexicographic_fitness: float
    success_rate: float
    collision_rate: float
    deadlock_rate: float
    mean_travel_time: float
    normalized_time_ratio: float
    cvar_episode_cost: float
    mean_jerk_energy: float
    worst_min_clearance: float
    mean_latency_us: float
    p99_latency_us: float


@dataclass
class NavDiagnostic:
    """Structured failure diagnostic fed back to Nav-EoH m4/m5 operators."""

    passed_ast_gate: bool = True
    passed_latency_gate: bool = True
    passed_safety_gate: bool = True
    worst_scenarios: list[str] = field(default_factory=list)
    primary_failure_mode: str = "none"
    diagnostic_summary: str = ""
    metrics: Optional[dict] = None


def verify_navigation_ast_safety(code_string: str) -> tuple[bool, str]:
    """Static AST gate ensuring determinism, safety, and real-time structure."""
    try:
        tree = ast.parse(code_string)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    while_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    return False, f"Forbidden import '{root}'"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    return False, f"Forbidden import from '{root}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _FORBIDDEN_CALLS:
                    return False, f"Forbidden builtin call '{node.func.id}'"
        elif isinstance(node, ast.While):
            while_count += 1
            if while_count > 1:
                return False, "Unbounded or multiple while-loops disallowed in real-time heuristic"
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.Yield, ast.AsyncFunctionDef)):
            return False, f"Disallowed non-deterministic construct '{type(node).__name__}'"

    return True, "OK"


class BaseNavProblem(BaseProblem):
    """Safety-gated, CVaR risk-sensitive problem base for robot navigation.

    Subclasses implement `simulate_scenarios(callable_func)` returning a list
    of `ScenarioOutcome` objects across diverse RoboMaster combat scenarios.
    """

    domain_hint: str = (
        "Target platform: Omni-directional RoboMaster Sentry Robot with "
        "ROG-Map 3D occupancy + Signed ESDF, 20Hz MINCO trajectory generation, "
        "and 100Hz SE(2) MPC tracking on an onboard Intel NUC."
    )

    def __init__(
        self,
        safety_cfg: Optional[NavSafetyConfig] = None,
        timeout: int = 40,
        n_processes: int = 1,
    ):
        super().__init__(timeout=timeout, n_processes=n_processes)
        self.safety_cfg = safety_cfg or NavSafetyConfig()

    @abstractmethod
    def simulate_scenarios(self, callable_func) -> list[ScenarioOutcome]:
        """Execute closed-loop or module-in-the-loop arena simulations."""
        ...

    def score_outcomes(
        self, outcomes: list[ScenarioOutcome]
    ) -> tuple[NavMetrics, NavDiagnostic]:
        """Compute lexicographic safety-gated + CVaR risk-aware scalar fitness."""
        cfg = self.safety_cfg
        n = len(outcomes)
        if n == 0:
            raise ValueError("simulate_scenarios returned empty outcome list.")

        episode_costs = []
        worst_records = []
        latencies = []

        n_succ = 0
        n_coll = 0
        n_dead = 0
        min_clear = float("inf")

        for out in outcomes:
            if out.reached_goal and not out.collided:
                n_succ += 1
            if out.collided:
                n_coll += 1
            if out.deadlocked:
                n_dead += 1

            min_clear = min(min_clear, out.min_esdf_clearance)
            latencies.append(out.mean_call_latency_us)

            time_ratio = out.travel_time / max(0.5, out.optimal_reference_time)
            req_clear = cfg.robot_radius + cfg.safe_margin
            margin_deficit = max(0.0, req_clear - out.min_esdf_clearance)
            # Quadratic soft barrier before actual collision
            clearance_cost = cfg.weight_clearance * (margin_deficit / max(0.02, cfg.safe_margin)) ** 2

            ep_cost = (
                cfg.weight_time * time_ratio
                + cfg.weight_jerk * out.mean_jerk_energy
                + clearance_cost
            )
            if out.collided:
                ep_cost += cfg.collision_penalty
            elif out.deadlocked or not out.reached_goal:
                ep_cost += cfg.deadlock_penalty

            episode_costs.append(ep_cost)
            if out.collided or out.deadlocked or margin_deficit > 0.02:
                worst_records.append((ep_cost, out))

        costs_arr = np.asarray(episode_costs, dtype=float)
        mean_cost = float(np.mean(costs_arr))

        # Tail risk: Conditional Value-at-Risk (CVaR) over worst alpha fraction
        k_tail = max(1, int(np.ceil(cfg.cvar_alpha * n)))
        tail_costs = np.sort(costs_arr)[-k_tail:]
        cvar_cost = float(np.mean(tail_costs))

        mean_lat = float(np.mean(latencies))
        p99_lat = float(np.percentile(latencies, 99))
        lat_violation = max(0.0, p99_lat - cfg.max_latency_us) / cfg.max_latency_us
        lat_penalty = cfg.latency_penalty_scale * (lat_violation**2) if lat_violation > 0 else 0.0

        total_fitness = (
            (1.0 - cfg.weight_cvar) * mean_cost
            + cfg.weight_cvar * cvar_cost
            + lat_penalty
        )

        metrics = NavMetrics(
            lexicographic_fitness=float(total_fitness),
            success_rate=n_succ / n,
            collision_rate=n_coll / n,
            deadlock_rate=n_dead / n,
            mean_travel_time=float(np.mean([o.travel_time for o in outcomes])),
            normalized_time_ratio=float(
                np.mean(
                    [
                        o.travel_time / max(0.5, o.optimal_reference_time)
                        for o in outcomes
                    ]
                )
            ),
            cvar_episode_cost=cvar_cost,
            mean_jerk_energy=float(
                np.mean([o.mean_jerk_energy for o in outcomes])
            ),
            worst_min_clearance=float(min_clear),
            mean_latency_us=mean_lat,
            p99_latency_us=p99_lat,
        )

        worst_records.sort(key=lambda item: item[0], reverse=True)
        top_bad = [rec[1] for rec in worst_records[:3]]
        primary_mode = "nominal"
        diag_lines = []
        if n_coll > 0:
            primary_mode = "collision"
            locs = ", ".join(
                f"{o.scenario_id}@({o.failure_location[0]:.1f},{o.failure_location[1]:.1f})[d_min={o.min_esdf_clearance:.3f}m]"
                for o in top_bad
                if o.collided
            )
            diag_lines.append(
                f"SAFETY VIOLATION: Collided in {n_coll}/{n} scenarios ({locs}). "
                f"Increase nonlinear ESDF barrier repulsion when d < {cfg.robot_radius + cfg.safe_margin:.2f}m "
                f"and penalize velocity directed toward negative ESDF gradients."
            )
        if n_dead > 0:
            if primary_mode == "nominal":
                primary_mode = "deadlock"
            d_ids = ", ".join(o.scenario_id for o in top_bad if o.deadlocked)
            diag_lines.append(
                f"DEADLOCK/STALL: Failed to reach goal in {n_dead}/{n} scenarios ({d_ids}). "
                f"Break symmetric ESDF saddle points via tangential vortex guidance or momentum memory."
            )
        if lat_violation > 0:
            if primary_mode == "nominal":
                primary_mode = "latency_exceeded"
            diag_lines.append(
                f"REAL-TIME BUDGET EXCEEDED: p99={p99_lat:.1f}us > {cfg.max_latency_us:.1f}us. "
                f"Vectorize array operations and eliminate nested Python loops."
            )
        if not diag_lines:
            diag_lines.append(
                f"ALL SAFE (SR={metrics.success_rate*100:.1f}%, min_ESDF={min_clear:.3f}m, "
                f"T_ratio={metrics.normalized_time_ratio:.3f}, Jerk={metrics.mean_jerk_energy:.3f}). "
                f"Focus on reducing cornering time and control jerk while preserving clearance."
            )

        diagnostic = NavDiagnostic(
            passed_ast_gate=True,
            passed_latency_gate=(lat_violation == 0.0),
            passed_safety_gate=(n_coll == 0),
            worst_scenarios=[o.scenario_id for o in top_bad],
            primary_failure_mode=primary_mode,
            diagnostic_summary=" ".join(diag_lines),
            metrics=asdict(metrics),
        )
        return metrics, diagnostic

    def evaluate_detailed(
        self, code_string: str
    ) -> tuple[float | None, dict | None]:
        """Run AST safety gate -> compilation -> closed-loop evaluation."""
        ok, reason = verify_navigation_ast_safety(code_string)
        if not ok:
            diag = NavDiagnostic(
                passed_ast_gate=False,
                passed_latency_gate=False,
                passed_safety_gate=False,
                primary_failure_mode="ast_rejected",
                diagnostic_summary=f"AST safety check rejected code: {reason}",
            )
            return None, asdict(diag)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                callable_obj = self._compile_callable(code_string)
                if callable_obj is None:
                    return None, None
                outcomes = self.simulate_scenarios(callable_obj)
                metrics, diag = self.score_outcomes(outcomes)
                if not np.isfinite(metrics.lexicographic_fitness):
                    return None, None
                return metrics.lexicographic_fitness, asdict(diag)
        except Exception as exc:
            logger.debug("  [nav-eval] %s: %s", type(exc).__name__, exc)
            diag = NavDiagnostic(
                passed_ast_gate=True,
                passed_latency_gate=False,
                passed_safety_gate=False,
                primary_failure_mode="runtime_exception",
                diagnostic_summary=f"Runtime exception during simulation: {type(exc).__name__}: {exc}",
            )
            return None, asdict(diag)

    def evaluate_program(self, program_str: str, callable_func) -> float | None:
        outcomes = self.simulate_scenarios(callable_func)
        metrics, _ = self.score_outcomes(outcomes)
        return metrics.lexicographic_fitness
