# Copyright (c) 2026 Fei Liu. MIT License.
# Extended in EOH-robo-NAV with Adaptive Operator Selection (AOS) and
# closed-loop diagnostic telemetry retention.

from concurrent.futures import ThreadPoolExecutor, as_completed
import heapq
import json
import logging
import multiprocessing
import os
import random
import threading
import time

import numpy as np

from ..utils.logger import setup_logger
from .evolution import Evolution, _eval_with_timeout

logger = logging.getLogger("eoh")


def _normalize_fitness(fitness):
    if fitness is None:
        return None
    rounded = float(np.round(fitness, 5))
    if not np.isfinite(rounded):
        return None
    return rounded


def population_management(pop, size):
    pop = [ind for ind in pop if ind["objective"] is not None]
    if not pop:
        return pop
    seen = set()
    unique = []
    for ind in sorted(pop, key=lambda x: x["objective"]):
        if ind["objective"] not in seen:
            seen.add(ind["objective"])
            unique.append(ind)
    return heapq.nsmallest(
        min(size, len(unique)), unique, key=lambda x: x["objective"]
    )


class EOH:
    """Asynchronous steady-state EoH loop with diagnostic-guided AOS."""

    _SAMPLE_BATCH = 200

    def __init__(self, config, problem):
        self.operators = list(config.operators)
        self.operator_weights = list(config.operator_weights)
        self.adaptive_os = getattr(
            config, "adaptive_operator_selection", True
        )
        self.pop_size = config.pop_size
        self.n_pop = config.n_pop
        self.output_path = config.output_dir
        self.config = config
        self.problem = problem

        self.num_samplers = max(1, int(config.num_samplers))
        self.num_evaluators = max(1, int(config.num_evaluators))
        self.max_sample_nums = config.max_sample_nums

        self._sample_count = 0
        self._best_obj = None
        self._samples_buffer = []
        self._samples_flushed = 0
        self._op_rewards = {op: 1.0 for op in self.operators}
        self._op_counts = {op: 1 for op in self.operators}

        self._lock = threading.Lock()
        self._eval_executor = None
        self._evo_reserved = 0
        self._evo_registered = 0
        self._gen_offset = 0

        try:
            if multiprocessing.get_start_method(allow_none=True) != "spawn":
                multiprocessing.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

        log_path = os.path.join(config.output_dir, "results", "run_log.txt")
        self._logger = setup_logger(log_path, config.debug)

        random.seed(2026)
        self.evolution = Evolution(config, problem)

    def _log_header(self, cfg):
        ops = " ".join(self.operators)
        llm = cfg.llm
        init_n = 2 * self.pop_size
        budget = (
            self.max_sample_nums
            if self.max_sample_nums is not None
            else self.n_pop * self.pop_size
        )
        model_label = (
            "custom-callable"
            if llm.custom_generator is not None
            else f"{llm.model} @ {llm.api_endpoint}"
        )
        for line in [
            "=" * 58,
            "  Nav-EoH (Physics-Informed Evolution of Heuristics)",
            f"  LLM      : {model_label}",
            f"  EC       : gen={self.n_pop}  pop={self.pop_size}  ops=[{ops}]",
            f"  Sampling : init={init_n}  evo_budget={budget}  AOS={self.adaptive_os}",
            f"  Pipeline : samplers={self.num_samplers}  evaluators={self.num_evaluators}",
            "=" * 58,
        ]:
            self._logger.info(line)

    def _update_operator_credit(self, op: str, obj: float | None, prev_best: float | None):
        if not self.adaptive_os or op not in self._op_counts:
            return
        self._op_counts[op] += 1
        if obj is None:
            reward = 0.05
        elif prev_best is None or obj < prev_best:
            reward = 2.5
        elif obj < prev_best * 1.15:
            reward = 1.0
        else:
            reward = 0.25
        # Exponential moving average credit assignment
        self._op_rewards[op] = 0.8 * self._op_rewards[op] + 0.2 * reward

    def _select_operator(self):
        if not self.adaptive_os:
            return random.choices(
                self.operators, weights=self.operator_weights, k=1
            )[0]
        eff_weights = [
            base_w * max(0.15, self._op_rewards.get(op, 1.0))
            for op, base_w in zip(self.operators, self.operator_weights)
        ]
        return random.choices(self.operators, weights=eff_weights, k=1)[0]

    def _record(self, op: str, offspring) -> bool:
        self._sample_count += 1
        prev_best = self._best_obj

        if offspring is None:
            score_str = "None (gen failed)"
            obj = None
        elif offspring.get("objective") is None:
            score_str = "None (gate/eval)"
            obj = None
        else:
            obj = offspring["objective"]
            score_str = f"{obj:.5f}"

        self._update_operator_credit(op, obj, prev_best)
        is_new_best = obj is not None and (
            self._best_obj is None or obj < self._best_obj
        )
        if is_new_best:
            self._best_obj = obj

        best_str = f"{self._best_obj:.5f}" if self._best_obj is not None else "N/A"
        marker = "  *" if is_new_best else ""
        self._logger.info(
            f"  #{self._sample_count:<4} [{op:<2}]  {score_str:<16}  best={best_str}{marker}"
        )
        self._write_sample(op, offspring, is_new_best)
        return is_new_best

    def _write_sample(self, op: str, offspring, is_new_best: bool):
        record = {
            "sample_order": self._sample_count,
            "operator": op,
            "algorithm": offspring.get("algorithm") if offspring else None,
            "code": offspring.get("code") if offspring else None,
            "objective": offspring.get("objective") if offspring else None,
            "diagnostic": offspring.get("other_inf") if offspring else None,
        }
        self._samples_buffer.append(record)
        if len(self._samples_buffer) >= self._SAMPLE_BATCH:
            self._flush_samples()
        if is_new_best:
            path = os.path.join(
                self.output_path, "results", "samples", "samples_best.json"
            )
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(record, fh, indent=2)
            except OSError:
                pass

    def _flush_samples(self):
        if not self._samples_buffer:
            return
        lo = self._samples_flushed + 1
        hi = self._samples_flushed + len(self._samples_buffer)
        path = os.path.join(
            self.output_path, "results", "samples", f"samples_{lo}~{hi}.json"
        )
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self._samples_buffer, fh, indent=2)
            self._samples_flushed += len(self._samples_buffer)
            self._samples_buffer = []
        except OSError:
            pass

    def run(self) -> list[dict]:
        self._log_header(self.config)
        t0 = time.time()
        self._eval_executor = ThreadPoolExecutor(
            max_workers=self.num_evaluators, thread_name_prefix="eoh-eval"
        )
        try:
            population, n_start = self._init_population(t0)
            population = self._run_evolution(population, n_start, t0)
        finally:
            self._eval_executor.shutdown(wait=True)
            self._flush_samples()

        elapsed = (time.time() - t0) / 60.0
        best = population[0]["objective"] if population else "N/A"
        self._logger.info("=" * 58)
        self._logger.info(
            f"  Evolution finished. best={best} samples={self._sample_count} time={elapsed:.2f}m"
        )
        self._logger.info("=" * 58)
        return population

    def _build_offspring(self, population_snapshot, operator):
        try:
            _, code, algorithm = self.evolution.generate_code(
                population_snapshot, operator
            )
        except Exception:
            return None
        if code is None:
            return None

        try:
            fitness, diag = self._eval_executor.submit(
                _eval_with_timeout,
                self.problem,
                code,
                self.problem.timeout,
                True,
            ).result()
        except Exception:
            fitness, diag = None, None

        return {
            "algorithm": algorithm,
            "code": code,
            "objective": _normalize_fitness(fitness),
            "other_inf": diag,
        }

    def _sampler_worker(self, population_ref, target, t0):
        while True:
            with self._lock:
                if self._evo_reserved >= target:
                    return
                self._evo_reserved += 1
                snapshot = list(population_ref[0])
                op = self._select_operator()

            off = None
            try:
                off = self._build_offspring(snapshot, op)
            except Exception:
                pass

            with self._lock:
                self._record(op, off)
                if off and off["objective"] is not None:
                    population_ref[0].append(off)
                    population_ref[0] = population_management(
                        population_ref[0], self.pop_size
                    )
                self._evo_registered += 1
                self._checkpoint_if_due(population_ref[0], t0)

    def _run_evolution(self, population, n_start, t0):
        remaining_gens = max(0, self.n_pop - n_start)
        target = (
            self.max_sample_nums
            if self.max_sample_nums is not None
            else remaining_gens * self.pop_size
        )
        self._gen_offset = n_start
        self._evo_reserved = 0
        self._evo_registered = 0
        if target <= 0 or not population:
            return population

        population_ref = [population]
        n_threads = max(1, min(self.num_samplers, target))
        threads = [
            threading.Thread(
                target=self._sampler_worker,
                args=(population_ref, target, t0),
                name=f"eoh-sampler-{idx}",
                daemon=True,
            )
            for idx in range(n_threads)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        final_pop = population_ref[0]
        if final_pop:
            final_gen = self._gen_offset + -(
                -self._evo_registered // self.pop_size
            )
            self._save(final_pop, final_gen)
        return final_pop

    def _checkpoint_if_due(self, population, t0):
        if self._evo_registered % self.pop_size != 0:
            return
        gen = self._gen_offset + self._evo_registered // self.pop_size
        if population:
            self._save(population, gen)

    def _init_population(self, t0):
        cfg = self.config
        if cfg.use_seed:
            with open(cfg.seed_path, encoding="utf-8") as fh:
                seeds = json.load(fh)
            population = self.evolution.evaluate_seeds(seeds)
            if not population:
                raise RuntimeError("Seed initialization produced no valid individuals.")
            population = population_management(population, self.pop_size)
            self._save(population, 0)
            return population, 0

        n_init = 2 * self.pop_size
        raw_population = []
        with ThreadPoolExecutor(
            max_workers=max(1, min(self.num_samplers, n_init)),
            thread_name_prefix="eoh-init",
        ) as init_pool:
            futures = [
                init_pool.submit(self._build_offspring, [], "i1")
                for _ in range(n_init)
            ]
            for fut in as_completed(futures):
                ind = fut.result()
                with self._lock:
                    self._record("i1", ind)
                if ind and ind["objective"] is not None:
                    raw_population.append(ind)

        population = population_management(raw_population, self.pop_size)
        if not population:
            raise RuntimeError("Initial population is empty.")
        self._save(population, 0)
        return population, 0

    def _save_checkpoint(self, population, gen):
        path = os.path.join(
            self.output_path,
            "results",
            "pops",
            f"population_generation_{gen}.json",
        )
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(population, fh, indent=2)

    def _save(self, population, gen):
        self._save_checkpoint(population, gen)
        best_path = os.path.join(
            self.output_path,
            "results",
            "pops_best",
            f"population_generation_{gen}.json",
        )
        with open(best_path, "w", encoding="utf-8") as fh:
            json.dump(population[0], fh, indent=2)
