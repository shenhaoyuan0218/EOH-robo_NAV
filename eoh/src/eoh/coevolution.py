# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Cooperative Co-Evolution across hierarchical robot navigation layers
# (Frontend Kinodynamic Search H1 <-> MINCO Time-Allocation H2 <-> SE(2) MPC/Recovery H3).

import json
import os
from typing import Callable

from .config import LLMConfig
from .run import EoH


class CoEvolutionEoH:
    """Alternating cooperative co-evolution for coupled navigation modules.

    Eliminates cross-layer impedance mismatch (e.g., aggressive frontend paths
    paired with conservative MPC weights) by iteratively evolving each module
    conditioned on the current best elite context of partner modules.
    """

    def __init__(
        self,
        llm: LLMConfig,
        problem_builders: dict[str, Callable[[dict[str, str]], object]],
        initial_context_codes: dict[str, str],
        rounds: int = 2,
        pop_size: int = 4,
        gens_per_stage: int = 3,
        operators: list[str] | None = None,
        output_dir: str = "./coevolution_results",
    ):
        self.llm = llm
        self.problem_builders = problem_builders
        self.context_codes = dict(initial_context_codes)
        self.rounds = rounds
        self.pop_size = pop_size
        self.gens_per_stage = gens_per_stage
        self.operators = operators or [
            "e1",
            "e2",
            "e3",
            "m1",
            "m2",
            "m4",
            "m5",
        ]
        self.output_dir = output_dir
        self.history: list[dict] = []

    def run(self) -> dict:
        os.makedirs(self.output_dir, exist_ok=True)
        best_per_module: dict[str, dict] = {}

        for r_idx in range(self.rounds):
            for mod_name, builder in self.problem_builders.items():
                stage_dir = os.path.join(
                    self.output_dir, f"round_{r_idx + 1}_{mod_name}"
                )
                problem = builder(dict(self.context_codes))
                runner = EoH(
                    llm=self.llm,
                    problem=problem,
                    pop_size=self.pop_size,
                    n_pop=self.gens_per_stage,
                    operators=self.operators,
                    num_samplers=1,
                    num_evaluators=1,
                    output_dir=stage_dir,
                )
                pop = runner.run()
                if pop:
                    elite = pop[0]
                    prev = best_per_module.get(mod_name)
                    if prev is None or elite["objective"] <= prev["objective"]:
                        best_per_module[mod_name] = elite
                        self.context_codes[mod_name] = elite["code"]
                    self.history.append(
                        {
                            "round": r_idx + 1,
                            "module": mod_name,
                            "best_objective": elite["objective"],
                            "algorithm": elite["algorithm"],
                        }
                    )

        summary_path = os.path.join(
            self.output_dir, "coevolution_summary.json"
        )
        summary = {
            "history": self.history,
            "final_elites": best_per_module,
            "final_codes": self.context_codes,
        }
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return summary
