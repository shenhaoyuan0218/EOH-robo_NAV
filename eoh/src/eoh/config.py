# Copyright (c) 2026 Fei Liu. MIT License.
# Extended in EOH-robo-NAV (Nav-EoH) with safety-gated and diagnostic options.

import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class LLMConfig:
    """Configuration for remote, local, or custom callable LLM backends."""

    api_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    use_local: bool = False
    local_url: Optional[str] = None
    timeout: int = 180
    custom_generator: Optional[Callable[[str], str]] = None


@dataclass
class NavSafetyConfig:
    """Safety, real-time latency, and risk-sensitive fitness parameters."""

    robot_radius: float = 0.28
    safe_margin: float = 0.10
    max_latency_us: float = 1500.0
    cvar_alpha: float = 0.25
    collision_penalty: float = 500.0
    deadlock_penalty: float = 180.0
    latency_penalty_scale: float = 50.0
    weight_time: float = 1.0
    weight_jerk: float = 0.18
    weight_clearance: float = 2.4
    weight_cvar: float = 0.35


@dataclass
class EoHConfig:
    """Internal configuration for EoH and Nav-EoH evolutionary runs."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    pop_size: int = 5
    n_pop: int = 20
    operators: list = field(
        default_factory=lambda: ["e1", "e2", "e3", "m1", "m2", "m4", "m5"]
    )
    operator_weights: Optional[list] = None
    adaptive_operator_selection: bool = True
    enable_diagnostic_feedback: bool = True
    n_parents: int = 2
    num_samplers: int = 1
    num_evaluators: int = 1
    max_sample_nums: Optional[int] = None
    output_dir: str = "./"
    debug: bool = False
    use_seed: bool = False
    seed_path: str = "./seeds/seeds.json"
    use_continue: bool = False
    continue_path: str = "./results/pops/population_generation_0.json"
    continue_id: int = 0

    def __post_init__(self):
        if self.operator_weights is None:
            self.operator_weights = [1.0] * len(self.operators)
        if len(self.operator_weights) != len(self.operators):
            warnings.warn(
                "operator_weights length mismatch, resetting to uniform."
            )
            self.operator_weights = [1.0] * len(self.operators)
        if self.n_parents > self.pop_size or self.n_parents < 2:
            if self.pop_size >= 2:
                warnings.warn("n_parents out of range, resetting to 2.")
                self.n_parents = 2
            else:
                self.n_parents = 1
