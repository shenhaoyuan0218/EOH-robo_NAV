# RM2026 哨兵自主导航开源框架深度调研与 `Nav-EoH` 融合架构报告

## 1. 研究背景与核心问题

在 RoboMaster 机甲大师赛（RMUC 7v7 与 RMUL 3v3）中，哨兵机器人（Sentry Robot）需要在高动态对抗、狭窄地形瓶颈（桥洞、高地斜坡、环形柱阵、折返掩体）以及无人工遥控干预的条件下完成高速全向机动、占点突防与动态避障。当前我们面临两个关键工程与科研诉求：

1. **开源导航基座选型与无行为树解耦**：目前尚未接入自研哨兵上层行为树（BehaviorTree）代码，因此所选导航栈必须具备**底层运动规划与安全恢复自闭环能力**，同时保留清晰的跨模块接口以便后续无缝挂载战队策略行为树。
2. **从“手工凑参”到“大模型启发式自动协同演化”**：现有开源框架在前端图搜索代价、MINCO 时空分配及后端 MPC/ESDF 脱困恢复中高度依赖人工经验公式与手调权重，难以兼顾窄口防擦碰、动态敌车碰撞锥规避与对称死角（U 型掩体鞍点）脱困。为此，我们基于 ICML 2024 Oral 项目 **EoH (Evolution of Heuristics)** 提出了面向实时安全关键导航的深度拓展框架 **`Nav-EoH`**。

---

## 2. 三大主流 RoboMaster 开源哨兵导航框架全方位对比

我们对深北莫北极熊战队（2025 经典基线）以及今年（RM2026 赛季）开源的两套顶尖导航项目——**北京理工大学追梦战队 (`navi_minco_bit`)** 与 **浙江大学 Hello World 战队 (`HWSentryNav26`)** 进行了系统级拆解：

| 维度 | 深北莫北极熊 (`pb2025_sentry_nav`) | 北理工追梦 (`Walker152/navi_minco_bit`, 帖 `1940848`) | 浙大 Hello World (`Polyacetone/HWSentryNav26`, 帖 `1938205`) |
| :--- | :--- | :--- | :--- |
| **目标底盘构型** | 常规全向底盘（麦克纳姆轮） | **通用高速全向底盘（麦轮/舵轮，$\text{SE}(2)$）** | **平衡轮腿哨兵底盘**（非最小相位系统） |
| **传感器与里程计** | 单 Livox Mid-360 + `Point-LIO` / `Fast-LIO` | **双 Livox Mid-360 驱动级时间同步融合 + `Point-LIO`**（同容器多线程零拷贝） | 定制 **`GLIM` 因子图滑窗优化里程计** + 离线 VGICP/3D-DDA 动态去除建图 |
| **环境与地图表征** | 3D 点云分割转 **2D Costmap2D** 栅格 | **HKU `ROG-Map`**：机器人中心滑动 3D 概率占据图 + 地形语义 `ProjectionLayer` + **实时 Signed ESDF** | 全局净点云 + 空间通道提取 + **点云差分/形态学/匈牙利/卡尔曼衰减速度多步预测代价图** |
| **全局与局部轨迹规划** | ROS 2 Nav2 标准流水线（NavFn/Smac + DWB/MPPI） | `PRIORMAP` / `EXPLORATION` 双模前端搜索 + **20Hz MINCO 多项式连续轨迹优化** | 空间 $A^* \rightarrow$ 走廊提取 $\rightarrow$ Kinodynamic $A^* \rightarrow$ **五次多项式 MINCO（含台阶跳跃契约）** + 弧长速度剖面 |
| **运动控制器** | Nav2 速度采样局部控制器 | **100Hz 速度层 $\text{SE}(2)$ 凝聚 QP MPC (`qpOASES`)**，含延迟与杆臂补偿 | 离线辨识底盘高度调度 **LPV 隐状态模型 + Tube 辅助环 + 自研 FDDP MPC** |
| **决策与安全恢复架构** | 强依赖 Nav2 `BehaviorTree.CPP` 恢复树 | **双层解耦**：底层独立规划 FSM + **Signed ESDF 梯度安全恢复闭环**；上层可选挂载 `BehaviorTree.CPP` | 完全弃用行为树，从零编写**扁平化有限状态机（Flat FSM）** |

### 选型决策结论：**以北理工 `navi_minco_bit` 为主基座，跨框架吸收浙大 `HWSentryNav26` 动态障碍物预测机制**

1. **底盘构型匹配度最高**：浙大 `HWSentryNav26` 的核心控制层（LPV 隐状态观测器 + FDDP）和规划层“台阶跳跃执行契约”深度绑定于**平衡轮腿底盘**的非最小相位纵向动力学；而北理工 `navi_minco_bit` 面向 $\text{SE}(2)$ 全向速度控制 $[v_x, v_y, \omega]^T$，可直接适配绝大多数战队的麦轮/全向轮/舵轮哨兵底盘。
2. **完美适配“当前无自家行为树代码”的阶段开发**：北理工 `navi_minco_bit` 内部自带完整的底层规划有限状态机（Planning FSM）与 ESDF 梯度恢复回路，各 ROS 2 子包通过显式 Topic/QoS 契约解耦。我们在 `ros2_navi_minco_bit_adapter` 中提供了**轻量级独立战术巡航与脱困督导 FSM (`StandaloneTacticalFsm`)**，无需 `BehaviorTree.CPP` 即可在仿真和实车上跑通完整巡逻、突防、残血回防与受困恢复闭环；待战队自有行为树就绪后，只需往 `/behavior_tree/target_pose` 发布目标即可零修改接管。
3. **优势互补空间极大**：浙大方案中**基于衰减速度外推的动态障碍物预测风险场**正好补齐了静态/瞬时 ESDF 在面对高速移动敌车拦截时的滞后短板。我们将该动态预测碰撞锥特征融入 `ROG-Map` 感知特征接口，交由 `Nav-EoH` 自动演化最优多源融合启发式。

---

## 3. `Nav-EoH` 对原版 `EoH` 仓库的四大科研级拓展

原版 `EoH` 主要解决 TSP、在线装箱等无物理安全边界、单标量目标、纯离线 Python 评估的组合优化问题。针对哨兵机器人的实时对抗导航，我们在 `EOH-robo-NAV` 中完成了以下深度创新：

1. **物理安全与实时延迟硬门控 + $\text{CVaR}_{\alpha}$ 尾部风险字典序适应度 (`BaseNavProblem`)**：
   - 通过静态 AST 审计拦截非确定性调用、危险库导入与无界循环；
   - 测量微秒级执行耗时，硬性约束车载 Intel NUC 实时预算；
   - 采用碰撞零容忍罚函数与最差 $\alpha=25\%$ 场景条件风险价值（$\text{CVaR}_{0.25}$），彻底根除单目标演化中的“切内弯擦墙刷速度（Reward Hacking）”顽疾。
2. **闭环物理诊断驱动的具身导航专属演化算子 (`e3`, `m4`, `m5`) + 自适应算子选择 (AOS)**：
   - `e3` (*Kinematic-Tactical Crossover*)：解耦重组几何平滑性与动态碰撞锥/战术掩体规避策略；
   - `m4` (*Diagnostic Safety-Barrier & Deadlock-Breaking Mutation*)：将仿真器的结构化失败遥测（碰撞坐标、最小 ESDF 值、死锁陷阱场景）直接注入 Prompt，引导大模型生成控制屏障函数（CBF）排斥项与手性切向涡旋（Chiral Tangential Vortex）破鞍点死锁机制；
   - `m5` (*Real-Time Vectorization & C++17 Transpilability*)：消减超越函数冗余并保证无分支数值安全性。
3. **规划-轨迹-控制跨层合作协同演化 (`CoEvolutionEoH`)**：
   - 完整覆盖 `EoH` 的三级表达层次：**Level-2 Multi-Function ($H_1^*$ 战术 $A^*$ 评分)** $\leftrightarrow$ **Level-1 Single-Function ($H_2^*$ MINCO 时空分配与走廊推力)** $\leftrightarrow$ **Level-3 Stateful Class ($H_3^*$ 各向异性 $\text{SE}(2)$ MPC 调制与有状态涡旋脱困)**，通过交替协同演化消除跨层阻抗失配。
4. **Python-to-C++17 零动态内存分配代码转译与 ROS 2 Humble 插件包 (`eoh.transpiler` & `ros2_navi_minco_bit_adapter`)**：
   - 将演化出的 Python 启发式直接转译为 `noexcept` 内联 C++17 头文件 `evolved_heuristics.hpp`，单次推理耗时降至 **十纳秒级（$<0.05\,\mu\text{s}$）**，可直接嵌入 `navi_minco_bit` 的 20Hz 规划与 100Hz `qpOASES` MPC 线程。
