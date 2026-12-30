# Copyright (c) 2026 Fei Liu. MIT License.
# Base problem abstraction preserved for 100% backward compatibility with EoH.

import ast
import itertools
import logging
import sys
import types
import warnings
from abc import ABC, abstractmethod

_module_counter = itertools.count()
logger = logging.getLogger("eoh")


def _extract_import_lines(template_program: str) -> str:
    """Return all top-level import statements from template_program."""
    tree = ast.parse(template_program)
    lines = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            lines.append(ast.unparse(node))
    return "\n".join(lines)


def _detect_template_kind(template_program: str) -> str:
    """Return structural kind: 'class', 'multi_function', or 'function'."""
    tree = ast.parse(template_program)
    if any(isinstance(n, ast.ClassDef) for n in tree.body):
        return "class"
    top_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    return "multi_function" if len(top_funcs) > 1 else "function"


def _get_entry_name(template_program: str) -> str:
    """Return primary callable name to look up after exec()."""
    tree = ast.parse(template_program)
    top_classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    if top_classes:
        return top_classes[0]
    top_funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if top_funcs:
        return top_funcs[-1]
    raise ValueError(
        "No function or class definition found in template_program."
    )


class BaseProblem(ABC):
    """Base class for all EoH optimization tasks."""

    template_program: str = ""
    task_description: str = ""

    def __init__(self, timeout: int = 40, n_processes: int = 1):
        import multiprocessing

        self.timeout = timeout
        self.n_processes = (
            multiprocessing.cpu_count() if n_processes == -1 else n_processes
        )

    def _compile_callable(self, code_string: str):
        """Compile code_string into an isolated module and return entry obj."""
        import math
        import numpy as np

        module = types.ModuleType(
            f"heuristic_module_{next(_module_counter)}"
        )
        import_prefix = _extract_import_lines(self.template_program)
        if import_prefix:
            exec(import_prefix, module.__dict__)
        module.__dict__.setdefault("np", np)
        module.__dict__.setdefault("math", math)
        exec(code_string, module.__dict__)
        sys.modules[module.__name__] = module
        entry_name = _get_entry_name(self.template_program)
        return getattr(module, entry_name, None)

    def evaluate(self, code_string: str) -> float | None:
        """Compile code_string and delegate to evaluate_program."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                callable_obj = self._compile_callable(code_string)
                if callable_obj is None:
                    return None
                return self.evaluate_program(code_string, callable_obj)
        except Exception as exc:
            logger.debug(
                "  [eval] %s: %s", type(exc).__name__, exc, exc_info=True
            )
            return None

    def evaluate_detailed(self, code_string: str) -> tuple[float | None, dict | None]:
        """Return (fitness, diagnostic_dict). Default wraps evaluate()."""
        score = self.evaluate(code_string)
        return score, None

    @abstractmethod
    def evaluate_program(self, program_str: str, callable_func) -> float | None:
        """Evaluate a generated callable and return float fitness (lower is better)."""
        ...
