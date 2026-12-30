# Copyright (c) 2026 Fei Liu. MIT License.
# Extended in EOH-robo-NAV with physics-informed navigation operators:
#   e3: Kinematic-Tactical Decoupled Crossover
#   m4: Diagnostic-Guided Safety-Barrier & Deadlock-Breaking Mutation
#   m5: Real-Time Vectorization & C++17 Transpilability Simplification

import ast
import logging
import multiprocessing
import os
import random
import re
import signal
import sys
import threading
import warnings

import numpy as np

try:
    from joblib import Parallel, delayed
except ImportError:  # pragma: no cover
    Parallel = delayed = None

_MP_CTX = multiprocessing.get_context("spawn")
_START_METHOD_LOCK = threading.Lock()
logger = logging.getLogger("eoh")


def _eval_worker_detailed(queue, problem, code):
    """Subprocess entry point returning (fitness, diagnostic_dict)."""
    if sys.platform != "win32":
        os.setsid()
    try:
        if hasattr(problem, "evaluate_detailed"):
            res = problem.evaluate_detailed(code)
            queue.put(res)
        else:
            queue.put((problem.evaluate(code), None))
    except Exception:
        queue.put((None, None))


def _kill_process_tree(proc):
    pid = proc.pid

    def _signal_group(sig):
        if sys.platform != "win32" and pid is not None:
            try:
                os.killpg(os.getpgid(pid), sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    _signal_group(signal.SIGTERM)
    proc.terminate()
    proc.join(3)
    if proc.is_alive():
        _signal_group(signal.SIGKILL)
        proc.kill()
        proc.join(3)


def _eval_with_timeout(problem, code, timeout, return_diag: bool = False):
    """Run evaluation in an isolated subprocess with hard timeout."""
    with _START_METHOD_LOCK:
        if multiprocessing.get_start_method(allow_none=False) != "spawn":
            multiprocessing.set_start_method("spawn", force=True)
    queue = _MP_CTX.Queue()
    proc = _MP_CTX.Process(
        target=_eval_worker_detailed, args=(queue, problem, code)
    )
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        _kill_process_tree(proc)
        return (None, None) if return_diag else None
    try:
        score, diag = queue.get_nowait()
        return (score, diag) if return_diag else score
    except Exception:
        return (None, None) if return_diag else None


from ..llm.interface_LLM import InterfaceLLM
from ..problem import (
    _detect_template_kind,
    _extract_import_lines,
    _get_entry_name,
)


def parent_selection(pop, m):
    if not pop:
        raise ValueError("Cannot select parents from an empty population.")
    ranks = list(range(len(pop)))
    probs = [1.0 / (rank + 1 + len(pop)) for rank in ranks]
    return random.choices(pop, weights=probs, k=m)


class Evolution:
    """Prompt construction, LLM querying, extraction, and operator dispatch."""

    def __init__(self, config, problem):
        self.task = problem.task_description
        self.domain_hint = getattr(problem, "domain_hint", "")
        self.template = problem.template_program
        self.func_name = _get_entry_name(problem.template_program)
        self._template_kind = _detect_template_kind(problem.template_program)
        self._template_import_prefix = _extract_import_lines(
            problem.template_program
        )

        self.interface_eval = problem
        self.debug = config.debug
        self.n_processes = problem.n_processes
        self.timeout = problem.timeout
        self.n_parents = config.n_parents
        self.enable_diagnostic_feedback = getattr(
            config, "enable_diagnostic_feedback", True
        )

        if not self.debug:
            warnings.filterwarnings("ignore")

        self.llm = InterfaceLLM(
            config.llm.api_endpoint,
            config.llm.api_key,
            config.llm.model,
            config.llm.use_local,
            config.llm.local_url,
            timeout=config.llm.timeout,
            custom_generator=config.llm.custom_generator,
        )

    def _func_spec(self) -> str:
        if self._template_kind == "class":
            verb = "implement the following Python class"
        elif self._template_kind == "multi_function":
            verb = "implement the following Python functions"
        else:
            verb = "implement the following Python function"
        return (
            f"{verb}:\n"
            f"```python\n{self.template.strip()}\n```\n"
            "Do not give additional explanations."
        )

    def _format_diagnostic(self, parent: dict) -> str:
        if not self.enable_diagnostic_feedback:
            return ""
        info = parent.get("other_inf")
        if isinstance(info, dict) and info.get("diagnostic_summary"):
            return f"\nClosed-loop telemetry diagnostic: {info['diagnostic_summary']}\n"
        return ""

    def _parent_block(self, parents: list) -> str:
        chunks = []
        for idx, p in enumerate(parents):
            diag_str = self._format_diagnostic(p)
            obj_str = (
                f" (Fitness: {p['objective']})"
                if p.get("objective") is not None
                else ""
            )
            chunks.append(
                f"No.{idx + 1} algorithm{obj_str} and the corresponding code are:\n"
                f"{p['algorithm']}{diag_str}\n{p['code']}"
            )
        return "\n".join(chunks)

    def _keep_interface_clause(self) -> str:
        if self._template_kind == "class":
            return "keeping the class interface (name, method signatures, inputs, and outputs) unchanged"
        if self._template_kind == "multi_function":
            return "keeping all function names, inputs, and outputs unchanged"
        return "keeping the function name, inputs, and outputs unchanged"

    def _build_prompt(self, operator: str, parents=None) -> str:
        spec = self._func_spec()
        header = (
            f"{self.task}\n{self.domain_hint}\n".strip()
            if self.domain_hint
            else self.task
        )

        if operator == "i1":
            return (
                f"{header}\n"
                "First, describe your new algorithm and main steps in one sentence. "
                f"The description must be inside a brace. Next, {spec}"
            )
        if operator == "e1":
            block = self._parent_block(parents)
            return (
                f"{header}\n"
                f"I have {len(parents)} existing algorithms with their codes as follows:\n{block}\n"
                "Please help me create a new algorithm that has a totally different form from the given ones.\n"
                "First, describe your new algorithm and main steps in one sentence. "
                f"The description must be inside a brace. Next, {spec}"
            )
        if operator == "e2":
            block = self._parent_block(parents)
            return (
                f"{header}\n"
                f"I have {len(parents)} existing algorithms with their codes as follows:\n{block}\n"
                "Please help me create a new algorithm that has a totally different form from the given ones "
                "but can be motivated from them.\n"
                "Firstly, identify the common backbone idea in the provided algorithms. "
                "Secondly, based on the backbone idea describe your new algorithm in one sentence. "
                f"The description must be inside a brace. Thirdly, {spec}"
            )
        if operator == "e3":
            # [Nav-EoH Extension] Kinematic-Tactical Decoupled Crossover
            block = self._parent_block(parents)
            return (
                f"{header}\n"
                f"I have {len(parents)} navigation heuristics with closed-loop diagnostics:\n{block}\n"
                "Synthesize a hybrid robotics heuristic by decoupling and recombining: "
                "(1) the strongest geometric smoothness / kinematic feasibility mechanism from one parent, and "
                "(2) the strongest Signed-ESDF clearance / dynamic obstacle collision-cone / tactical positioning "
                "mechanism from another parent.\n"
                "First, describe your synthesized kinematic-tactical heuristic in one sentence inside a brace. "
                f"Next, {spec}"
            )
        if operator == "m1":
            diag_str = self._format_diagnostic(parents)
            return (
                f"{header}\n"
                "I have one algorithm with its code as follows.\n"
                f"Algorithm description: {parents['algorithm']}{diag_str}\nCode:\n{parents['code']}\n"
                "Please assist me in creating a new algorithm that has a different form but can be a "
                "modified version of the algorithm provided.\n"
                "First, describe your new algorithm and main steps in one sentence. "
                f"The description must be inside a brace. Next, {spec}"
            )
        if operator == "m2":
            diag_str = self._format_diagnostic(parents)
            return (
                f"{header}\n"
                "I have one algorithm with its code as follows.\n"
                f"Algorithm description: {parents['algorithm']}{diag_str}\nCode:\n{parents['code']}\n"
                "Please identify the main algorithm parameters and assist me in creating a new algorithm "
                "that has different parameter settings or adaptive state-dependent scaling.\n"
                "First, describe your new algorithm and main steps in one sentence. "
                f"The description must be inside a brace. Next, {spec}"
            )
        if operator == "m3":
            keep_str = self._keep_interface_clause()
            return (
                "First, identify the main components in the code below. "
                "Next, analyze whether any can be overfit to in-distribution instances. "
                "Then, simplify the components to enhance generalization to out-of-distribution instances. "
                f"Finally, provide the revised code {keep_str}.\n"
                f"{parents['code']}\nDo not give additional explanations."
            )
        if operator == "m4":
            # [Nav-EoH Extension] Diagnostic-Guided Safety-Barrier & Deadlock-Breaking Mutation
            diag_str = self._format_diagnostic(parents)
            return (
                f"{header}\n"
                f"Existing heuristic description: {parents['algorithm']}\n"
                f"{diag_str}"
                f"Code:\n{parents['code']}\n"
                "Address the diagnosed physical failure mode: "
                "if collisions or narrow-corridor scrapes occurred, introduce a smooth control-barrier-like "
                "nonlinear ESDF clearance penalty and directional velocity damping toward obstacles; "
                "if deadlocks or saddle-point oscillations occurred, add a tangential vortex term "
                "(orthogonal to the ESDF gradient) or stagnation-escape momentum.\n"
                "First, describe your safety/deadlock-remediated heuristic in one sentence inside a brace. "
                f"Next, {spec}"
            )
        if operator == "m5":
            # [Nav-EoH Extension] Real-Time Vectorization & C++17 Transpilability Mutation
            keep_str = self._keep_interface_clause()
            return (
                f"{header}\n"
                f"Existing heuristic description: {parents['algorithm']}\n"
                f"Code:\n{parents['code']}\n"
                "Refactor and optimize this heuristic for hard real-time execution (<100 microseconds) "
                "and direct C++17 header-only transpilation for ROS 2 Humble: "
                "replace Python loops with branchless arithmetic or vectorized expressions, clamp divisions "
                "with safe epsilons (1e-6) to guarantee numerical stability, and remove redundant terms "
                f"while {keep_str}.\n"
                "First, describe your real-time optimized heuristic in one sentence inside a brace. "
                f"Next, {spec}"
            )
        raise ValueError(f"Unknown operator: {operator}")

    def _extract(self, response: str):
        if not response:
            return [], []

        code = re.findall(r"```(?:python)?\n(.*?)```", response, re.DOTALL)
        if not code:
            start = re.search(
                r"^(?:import |from |def |class |@)", response, re.MULTILINE
            )
            if start:
                candidate = response[start.start() :].strip()
                lines = candidate.splitlines()
                for trim in range(len(lines)):
                    snippet = "\n".join(lines[: len(lines) - trim]).strip()
                    if not snippet:
                        break
                    try:
                        ast.parse(snippet)
                        code = [snippet]
                        break
                    except SyntaxError:
                        continue

        code = [
            re.sub(r"^\s*\{[^}]*\}\s*\n+", "", c, flags=re.DOTALL).strip()
            for c in code
        ]
        code = [c for c in code if c]

        if "```" in response:
            pre_code = response[: response.find("```")].strip()
        elif code:
            idx = response.find(code[0][:60]) if code[0] else -1
            pre_code = response[:idx].strip() if idx > 0 else response.strip()
        else:
            pre_code = response.strip()

        algorithm = re.findall(r"\{([^{}]{8,})\}", pre_code)
        if not algorithm and pre_code:
            algorithm = [pre_code]

        return algorithm, code

    def _prepend_imports(self, code: str) -> str:
        if not self._template_import_prefix:
            return code
        missing = [
            line
            for line in self._template_import_prefix.splitlines()
            if line and line not in code
        ]
        if not missing:
            return code
        return "\n".join(missing) + "\n" + code

    def _call_llm(self, prompt: str):
        for _ in range(4):
            response = self.llm.get_response(prompt)
            algorithm, code = self._extract(response)
            if algorithm and code:
                return self._prepend_imports(code[0]), algorithm[0]
        return None, None

    def _generate(self, population: list, operator: str):
        if operator == "i1":
            parents = None
            prompt = self._build_prompt("i1")
        elif operator in ("e1", "e2", "e3"):
            if not population:
                raise ValueError(
                    f"Operator '{operator}' requires a non-empty population."
                )
            k = min(self.n_parents, len(population))
            parents = parent_selection(population, max(1, k))
            prompt = self._build_prompt(operator, parents)
        elif operator in ("m1", "m2", "m3", "m4", "m5"):
            if not population:
                raise ValueError(
                    f"Operator '{operator}' requires a non-empty population."
                )
            parents = parent_selection(population, 1)[0]
            prompt = self._build_prompt(operator, parents)
        else:
            raise ValueError(f"Unknown operator: {operator}")

        code, algorithm = self._call_llm(prompt)
        return parents, code, algorithm

    def generate_code(self, population: list, operator: str):
        parents, code, algorithm = self._generate(population, operator)
        if code is None:
            return None, None, None

        n_retry = 0
        while self._is_duplicate(population, code) and n_retry < 2:
            _, code, algorithm = self._generate(population, operator)
            if code is None:
                return None, None, None
            n_retry += 1

        return parents, code, algorithm

    def evaluate_seeds(self, seeds: list) -> list:
        results = [
            _eval_with_timeout(
                self.interface_eval,
                s["code"],
                self.timeout,
                return_diag=True,
            )
            for s in seeds
        ]
        population = []
        for seed, (fitness, diag) in zip(seeds, results):
            if fitness is not None:
                rounded = float(np.round(fitness, 5))
                if not np.isfinite(rounded):
                    continue
                population.append(
                    {
                        "algorithm": seed["algorithm"],
                        "code": seed["code"],
                        "objective": rounded,
                        "other_inf": diag,
                    }
                )
        return population

    def _is_duplicate(self, population: list, code: str) -> bool:
        return any(ind["code"] == code for ind in population)
