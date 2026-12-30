# EOH-robo-NAV：基于物理先验启发式协同演化的 RoboMaster 哨兵自主导航深度拓展研究

本项目基于 **EoH (Evolution of Heuristics, ICML 2024 Oral)** 框架，结合 RoboMaster 2026 赛季开源哨兵导航算法（以**北京理工大学追梦战队 `Walker152/navi_minco_bit`** 为核心架构基座，并融合**浙江大学 Hello World 战队 `Polyacetone/HWSentryNav26`** 的衰减速度动态障碍物预测思想），完成了面向对抗环境下高速全向哨兵机器人的算法自动演化研究与工程落地包。

## 核心交付物导航

1. **三套开源导航框架深度调研与架构设计**：[`docs/RM2026_NAV_SURVEY_AND_ARCHITECTURE.md`](./docs/RM2026_NAV_SURVEY_AND_ARCHITECTURE.md)
   - 详尽对比深北莫 `pb2025_sentry_nav`、北理工 `navi_minco_bit`（社区文章 `1940848`）与浙大 `HWSentryNav26`（社区文章 `1938205`）；
   - 阐明在**尚未拿到战队自有行为树代码**的情况下，如何依托北理工架构的底层规划 FSM + 本项目提供的 `StandaloneTacticalFsm` 实现无行为树独立闭环运行，并在未来行为树到位后通过 `/behavior_tree/target_pose` 零修改无缝挂载。
2. **深度拓展后的 `Nav-EoH` 核心框架源码**：[`eoh/`](./eoh/)
   - `eoh/src/eoh/nav_problem.py`：AST 静态安全审计、微秒级延迟门控与 $\text{CVaR}_{0.25}$ 尾部风险敏感多目标适应度；
   - `eoh/src/eoh/eoh/evolution.py`：新增物理诊断驱动算子 `e3`（运动学-战术解耦交叉）、`m4`（安全屏障与切向涡旋破死锁变异）、`m5`（实时无分支向量化与 C++17 转译精简）；
   - `eoh/src/eoh/coevolution.py`：跨前端搜索 ($H_1$)、MINCO 时空轨迹 ($H_2$)、$\text{SE}(2)$ MPC 与脱困 ($H_3$) 的三层交替协同演化器；
   - `eoh/src/eoh/transpiler.py`：Python AST 到 ROS 2 C++17 Header-Only 内联代码的自动转译器。
3. **哨兵导航连续物理闭环仿真与评测基准 (`RM-SentryNavBench`)**：[`rm_sentry_nav/`](./rm_sentry_nav/)
   - 含 2.5D `ROG-Map` 精确 Signed ESDF 与梯度场、斜坡地形打滑、火力暴露场、多敌车动态拦截及对称 U 型口袋/窄 S 弯等 16 个对抗与泛化测试场景。
4. **ROS 2 Humble C++17 实车/Gazebo 插件包**：[`ros2_navi_minco_bit_adapter/`](./ros2_navi_minco_bit_adapter/)
   - 头文件 `evolved_heuristics.hpp` 已通过 `clang++ -std=c++17 -O3 -Wall -Wextra -Werror` 严格编译校验，单次调用耗时低至 **0.01~0.04 微秒**。
5. **arXiv 格式学术论文（LaTeX 完整源码 + 编译好的 PDF）**：[`paper/`](./paper/)
   - LaTeX 源码：[`paper/main.tex`](./paper/main.tex) & [`paper/references.bib`](./paper/references.bib)
   - 编译后论文 PDF：[`paper/Nav_EoH_RoboMaster_Sentry_arXiv.pdf`](./paper/Nav_EoH_RoboMaster_Sentry_arXiv.pdf)

## 一键复现实验与编译指南

```bash
# 1. 运行全部单元测试（含 C++17 编译校验、AST 安全门控与协同演化流水线测试）
python3 tests/test_nav_eoh_suite.py -v

# 2. 运行 16 场景 x 3 随机种子完整对比实验、消融实验与延迟基准
python3 experiments/run_full_benchmark.py

# 3. 基于实测 JSON 数据重新生成全部论文矢量 PDF 插图
MPLCONFIGDIR=/tmp/mpl python3 experiments/generate_paper_figures.py

# 4. 编译 arXiv LaTeX 论文
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
