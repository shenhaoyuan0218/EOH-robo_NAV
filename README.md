# EOH-robo-NAV (`Nav-EoH`)

**Physics-Informed Cooperative Evolution of Heuristics for Adversarial Omni-Directional Sentry Robot Navigation**

`EOH-robo-NAV` is a deep robotics research extension of [**EoH (Evolution of Heuristics, ICML 2024 Oral)**](https://github.com/FeiLiu36/EOH) tailored for **RoboMaster Sentry autonomous navigation**. Building upon the open-source ROS 2 Humble navigation architecture of **BIT Dream Team (`Walker152/navi_minco_bit`)** while incorporating dynamic obstacle prediction insights from **ZJU Hello World (`Polyacetone/HWSentryNav26`)**, `Nav-EoH` replaces brittle hand-tuned navigation heuristics across frontend search, MINCO trajectory optimization, and $\text{SE}(2)$ MPC recovery with safety-verified, cooperatively evolved heuristics compiled directly into C++17.

[中文文档与战队落地指南 (Chinese Guide)](./README_CN.md) | [RM2026 开源导航调研报告](./docs/RM2026_NAV_SURVEY_AND_ARCHITECTURE.md) | [arXiv Paper PDF](./paper/Nav_EoH_RoboMaster_Sentry_arXiv.pdf)

---

## Key Contributions

1. **Safety-Gated & $\text{CVaR}_{\alpha}$ Risk-Sensitive EoH (`eoh.BaseNavProblem`)**: Extends `BaseProblem` with static AST determinism checks, microsecond real-time latency gating, collision-barrier penalties, and tail-risk Conditional Value-at-Risk ($\text{CVaR}_{0.25}$) scoring to eliminate corner-cutting reward hacking.
2. **Diagnostic-Driven Robotics Operators (`e3`, `m4`, `m5`) & Adaptive Operator Selection (AOS)**: Feeds structured closed-loop failure telemetry (collision clearance, U-trap saddle-point deadlocks, runtime latency) back into LLM evolution prompts.
3. **Three-Layer Cooperative Co-Evolution (`eoh.CoEvolutionEoH`)**: Simultaneously evolves:
   - **Task $H_1^*$ (Level-2 Multi-Function)**: Tactical Kinodynamic $A^*$ node scoring over 2.5D `ROG-Map` Signed ESDF, slope semantics, line-of-sight exposure, and dynamic collision cones;
   - **Task $H_2^*$ (Level-1 Single-Function)**: Piecewise quintic `MINCO` centripetal-safe segment time allocation and adaptive corridor repulsion;
   - **Task $H_3^*$ (Level-3 Stateful Class)**: 100Hz $\text{SE}(2)$ MPC anisotropic stiffness modulation and stateful chiral tangential vortex escape from symmetric deadlocks.
4. **BehaviorTree-Free Standalone Tactical FSM & ROS 2 Humble C++17 Adapter (`ros2_navi_minco_bit_adapter`)**: Includes an AST-based Python-to-C++17 header-only transpiler (`eoh.PythonToCpp17Transpiler`) and a standalone ROS 2 supervisor node that operates independently without requiring an external `BehaviorTree.CPP` stack, while preserving a clean override topic (`/behavior_tree/target_pose`) for future integration.

---

## Repository Structure

```text
EOH-robo-NAV/
├── eoh/                            # Extended Nav-EoH core library (v1.1.0)
├── rm_sentry_nav/                  # 2.5D ROG-Map + MINCO + SE(2) MPC closed-loop simulator & benchmark
├── ros2_navi_minco_bit_adapter/    # Drop-in ROS 2 Humble C++17 package for BIT navi_minco_bit
├── experiments/                    # Reproducible quantitative benchmarks & publication figure scripts
├── tests/                          # Unit, closed-loop, and clang++ C++17 compilation test suite
├── docs/                           # Survey of SMBU / BIT / ZJU RM2026 navigation stacks
└── paper/                          # Full arXiv LaTeX source (main.tex, references.bib) + compiled PDF
```

---

## Quick Start

### 1. Run Unit & C++17 Compilation Tests

```bash
python3 tests/test_nav_eoh_suite.py -v
```

### 2. Reproduce Full Benchmark & Paper Figures

```bash
python3 experiments/run_full_benchmark.py
MPLCONFIGDIR=/tmp/mpl python3 experiments/generate_paper_figures.py
```

### 3. Run Online Nav-EoH Evolution with Your LLM API Key

```python
from eoh import CoEvolutionEoH, LLMConfig
from rm_sentry_nav.evolved_heuristics import ELITE_H1_CODE, ELITE_H2_CODE, ELITE_H3_CODE
from rm_sentry_nav.problems import (
    MincoTimeAllocationProblem,
    SE2MPCRecoveryProblem,
    TacticalAStarHeuristicProblem,
)

llm = LLMConfig(
    api_endpoint="api.deepseek.com",
    api_key="YOUR_API_KEY",
    model="deepseek-chat",
)

co_eoh = CoEvolutionEoH(
    llm=llm,
    problem_builders={
        "h1": lambda ctx: TacticalAStarHeuristicProblem(
            split="train", partner_h2_code=ctx["h2"], partner_h3_code=ctx["h3"]
        ),
        "h2": lambda ctx: MincoTimeAllocationProblem(
            split="train", partner_h1_code=ctx["h1"], partner_h3_code=ctx["h3"]
        ),
        "h3": lambda ctx: SE2MPCRecoveryProblem(
            split="train", partner_h1_code=ctx["h1"], partner_h2_code=ctx["h2"]
        ),
    },
    initial_context_codes={"h1": ELITE_H1_CODE, "h2": ELITE_H2_CODE, "h3": ELITE_H3_CODE},
    rounds=2,
    pop_size=6,
    gens_per_stage=5,
)
co_eoh.run()
```

### 4. Build ROS 2 Humble Package Alongside `navi_minco_bit`

```bash
# Inside your ROS 2 Humble workspace src/ alongside Walker152/navi_minco_bit:
cp -R ros2_navi_minco_bit_adapter ~/sentry_ws/src/sentry_eoh_heuristics
cd ~/sentry_ws && colcon build --packages-select sentry_eoh_heuristics --cmake-args -DCMAKE_BUILD_TYPE=Release
```
