# Copyright (c) 2026 Fei Liu. MIT License.
# Extended entry point returning the final elite population.

import multiprocessing as _mp
from typing import Optional

from .config import EoHConfig, LLMConfig
from .eoh.eoh import EOH
from .utils.createFolders import create_folders


class EoH:
    """Entry point for EoH and Nav-EoH evolutionary runs."""

    def __init__(
        self,
        llm: LLMConfig,
        problem,
        pop_size: int = 5,
        n_pop: int = 20,
        operators: Optional[list] = None,
        operator_weights: Optional[list] = None,
        adaptive_operator_selection: bool = True,
        enable_diagnostic_feedback: bool = True,
        n_parents: int = 2,
        num_samplers: int = 1,
        num_evaluators: int = 1,
        max_sample_nums: Optional[int] = None,
        n_processes: Optional[int] = None,
        output_dir: str = "./",
        debug: bool = False,
        use_seed: bool = False,
        seed_path: str = "./seeds/seeds.json",
        use_continue: bool = False,
        continue_path: str = "./results/pops/population_generation_0.json",
        continue_id: int = 0,
    ):
        def _resolve(val):
            if val is None:
                return None
            return _mp.cpu_count() if val == -1 else max(1, int(val))

        n_processes = _resolve(n_processes)
        num_samplers = _resolve(num_samplers)
        num_evaluators = _resolve(num_evaluators)

        if n_processes is not None:
            if num_samplers == 1:
                num_samplers = n_processes
            if num_evaluators == 1:
                num_evaluators = n_processes

        problem.n_processes = num_evaluators

        config = EoHConfig(
            llm=llm,
            pop_size=pop_size,
            n_pop=n_pop,
            operators=(
                operators
                if operators is not None
                else ["e1", "e2", "e3", "m1", "m2", "m4", "m5"]
            ),
            operator_weights=operator_weights,
            adaptive_operator_selection=adaptive_operator_selection,
            enable_diagnostic_feedback=enable_diagnostic_feedback,
            n_parents=n_parents,
            num_samplers=num_samplers,
            num_evaluators=num_evaluators,
            max_sample_nums=max_sample_nums,
            output_dir=output_dir,
            debug=debug,
            use_seed=use_seed,
            seed_path=seed_path,
            use_continue=use_continue,
            continue_path=continue_path,
            continue_id=continue_id,
        )
        create_folders(config.output_dir)
        self._config = config
        self._problem = problem

    def run(self) -> list[dict]:
        return EOH(self._config, self._problem).run()
