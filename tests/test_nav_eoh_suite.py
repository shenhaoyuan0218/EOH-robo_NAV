# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# End-to-end unit and integration tests for Nav-EoH engine, AST safety gate,
# Python-to-C++17 transpiler, closed-loop Sentry simulator, and CoEvolutionEoH.

import os
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT_DIR, "eoh", "src"))
sys.path.insert(0, ROOT_DIR)

from eoh import (  # noqa: E402
    CoEvolutionEoH,
    EoH,
    LLMConfig,
    PythonToCpp17Transpiler,
)
from eoh.nav_problem import verify_navigation_ast_safety  # noqa: E402
from rm_sentry_nav import (  # noqa: E402
    ClosedLoopNavigationSimulator,
    build_benchmark_suite,
    get_baseline_bundle,
    get_evolved_elite_bundle,
)
from rm_sentry_nav.evolved_heuristics import (  # noqa: E402
    ELITE_H1_CODE,
    ELITE_H2_CODE,
    ELITE_H3_CODE,
    build_offline_replay_llm,
)
from rm_sentry_nav.problems import (  # noqa: E402
    MincoTimeAllocationProblem,
    SE2MPCRecoveryProblem,
    TacticalAStarHeuristicProblem,
)


class TestNavEoHSuite(unittest.TestCase):
    def test_ast_safety_gate(self):
        ok, _ = verify_navigation_ast_safety(ELITE_H1_CODE)
        self.assertTrue(ok)

        malicious = "import os\ndef f(x):\n    os.system('echo bad')\n    return x\n"
        ok_bad, reason = verify_navigation_ast_safety(malicious)
        self.assertFalse(ok_bad)
        self.assertIn("Forbidden import", reason)

        unbounded = "def f(x):\n    while True:\n        pass\n    while x > 0:\n        x -= 1\n"
        ok_loop, _ = verify_navigation_ast_safety(unbounded)
        self.assertFalse(ok_loop)

    def test_transpiler_and_cpp17_compilation(self):
        transpiler = PythonToCpp17Transpiler(namespace="sentry_eoh_gen")
        cpp_code = transpiler.transpile_function(
            ELITE_H1_CODE, return_cpp_type="double"
        )
        self.assertIn("inline double score_tactical_node", cpp_code)

        # Verify actual C++17 compilation of both generated header and ROS 2 adapter headers
        inc_dir = os.path.join(
            ROOT_DIR, "ros2_navi_minco_bit_adapter", "include"
        )
        with tempfile.TemporaryDirectory() as tmpd:
            gen_hdr = os.path.join(tmpd, "gen_h1.hpp")
            harness_cpp = os.path.join(tmpd, "check.cpp")
            with open(gen_hdr, "w", encoding="utf-8") as fh:
                fh.write(cpp_code)
            with open(harness_cpp, "w", encoding="utf-8") as fh:
                fh.write(
                    '#include "gen_h1.hpp"\n'
                    '#include "sentry_eoh_heuristics/evolved_heuristics.hpp"\n'
                    '#include "sentry_eoh_heuristics/standalone_tactical_fsm.hpp"\n'
                    "int main() {\n"
                    "  double s = sentry_eoh::score_tactical_node(0.2, 5.0, 0.45, 0.1, 0.2, 1.2, 0.5, 0.9);\n"
                    "  auto alloc = sentry_eoh::allocate_minco_segment_time(0.8, 0.5, 0.42, 0.1, 0.3, 1.5, 2.7);\n"
                    "  sentry_eoh::SentryMpcRecoveryHeuristic rec;\n"
                    "  auto cmd = rec.modulate_and_recover(0.1, 0.05, 1.2, 0.38, 1.0, 0.0, 0.9, 0.0, 1.0, 1.0, 0.0, 0.0);\n"
                    "  sentry_eoh::StandaloneTacticalFsm fsm({{2.0, 3.0}}, {1.0, 1.0});\n"
                    "  sentry_eoh::RefereeSnapshot ref{true, 400, 400, 150, false, {0.0, 0.0}};\n"
                    "  std::array<double, 2> goal{};\n"
                    "  fsm.step(ref, {1.5, 2.0}, 0.5, &goal);\n"
                    "  return (s > 0.0 && alloc.segmentDurationSec > 0.0 && cmd.qLat > 0.0) ? 0 : 1;\n"
                    "}\n"
                )
            bin_out = os.path.join(tmpd, "check_bin")
            proc = subprocess.run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{tmpd}",
                    f"-I{inc_dir}",
                    harness_cpp,
                    "-o",
                    bin_out,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"clang++ failed:\n{proc.stderr}",
            )
            run_proc = subprocess.run([bin_out], capture_output=True)
            self.assertEqual(run_proc.returncode, 0)

    def test_closed_loop_simulation_and_elite_superiority(self):
        scenarios = build_benchmark_suite("ood")
        sim = ClosedLoopNavigationSimulator()
        bit_base = get_baseline_bundle("BIT_ROG_MINCO_MPC")
        elite = get_evolved_elite_bundle()

        u_pocket = scenarios[0]  # ood_s1_symmetric_u_pocket
        out_elite = sim.run_episode(
            u_pocket,
            h1_astar_fn=elite["h1"],
            h2_minco_fn=elite["h2"],
            h3_mpc_cls_or_obj=elite["h3"],
            seed=42,
        )
        out_bit = sim.run_episode(
            u_pocket,
            h1_astar_fn=bit_base["h1"],
            h2_minco_fn=bit_base["h2"],
            h3_mpc_cls_or_obj=bit_base["h3"],
            seed=42,
        )
        self.assertTrue(out_elite.reached_goal)
        self.assertFalse(out_elite.collided)
        self.assertLessEqual(out_elite.travel_time, out_bit.travel_time)

    def test_eoh_async_pipeline_and_coevolution(self):
        with tempfile.TemporaryDirectory() as tmpd:
            llm = LLMConfig(custom_generator=build_offline_replay_llm("h2"))
            prob = MincoTimeAllocationProblem(
                split="train",
                partner_h1_code=ELITE_H1_CODE,
                partner_h3_code=ELITE_H3_CODE,
                timeout=30,
            )
            runner = EoH(
                llm=llm,
                problem=prob,
                pop_size=2,
                n_pop=2,
                operators=["e3", "m4", "m5"],
                num_samplers=1,
                num_evaluators=1,
                output_dir=tmpd,
            )
            pop = runner.run()
            self.assertGreaterEqual(len(pop), 1)
            self.assertIsNotNone(pop[0]["objective"])

            # Verify CoEvolutionEoH across coupled modules
            co_dir = os.path.join(tmpd, "co_evo")
            co_llm = LLMConfig(custom_generator=build_offline_replay_llm("auto"))
            co_runner = CoEvolutionEoH(
                llm=co_llm,
                problem_builders={
                    "h2": lambda ctx: MincoTimeAllocationProblem(
                        split="train",
                        partner_h1_code=ctx["h1"],
                        partner_h3_code=ctx["h3"],
                    ),
                    "h3": lambda ctx: SE2MPCRecoveryProblem(
                        split="train",
                        partner_h1_code=ctx["h1"],
                        partner_h2_code=ctx["h2"],
                    ),
                },
                initial_context_codes={
                    "h1": ELITE_H1_CODE,
                    "h2": ELITE_H2_CODE,
                    "h3": ELITE_H3_CODE,
                },
                rounds=1,
                pop_size=2,
                gens_per_stage=1,
                output_dir=co_dir,
            )
            summary = co_runner.run()
            self.assertEqual(len(summary["history"]), 2)


if __name__ == "__main__":
    unittest.main()
