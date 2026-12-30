# Copyright (c) 2026 EOH-robo-NAV Authors. MIT License.
# Generates 5 publication-grade vector PDF figures from real benchmark JSON data
# for the arXiv LaTeX paper.

import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT_DIR, "eoh", "src"))
sys.path.insert(0, ROOT_DIR)

from rm_sentry_nav import build_benchmark_suite  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "SMBU_Nav2_2D": "#7f8c8d",
    "BIT_ROG_MINCO_MPC": "#2980b9",
    "ZJU_PredField_MINCO": "#16a085",
    "Vanilla_EoH_NoGate": "#e67e22",
    "Nav_EoH_Indep": "#8e44ad",
    "Nav_EoH_CoEvo": "#c0392b",
}


def plot_fig1_evolution_convergence(data: dict, fig_dir: str):
    lineage = data["evolution_lineage"]
    gens = [item["generation"] for item in lineage]
    ops = [item["operator"] for item in lineage]
    fit_all = [item["overall"]["lexicographic_fitness"] for item in lineage]
    cvar_all = [item["overall"]["cvar_episode_cost"] for item in lineage]
    sr_id = [item["in_distribution"]["success_rate"] * 100.0 for item in lineage]
    sr_ood = [item["ood_stress"]["success_rate"] * 100.0 for item in lineage]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))

    ax1.plot(
        gens,
        fit_all,
        marker="o",
        linewidth=2.2,
        color="#c0392b",
        label="Risk-Aware Total Fitness $J_{\\mathrm{Nav}}$",
    )
    ax1.plot(
        gens,
        cvar_all,
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color="#2c3e50",
        label="Tail Risk $\\mathrm{CVaR}_{0.25}$ Cost",
    )
    for g, f_val, op in zip(gens, fit_all, ops):
        ax1.annotate(
            f"[{op}]",
            xy=(g, f_val),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#900C3F",
        )
    ax1.set_yscale("log")
    ax1.set_xlabel("Cooperative Evolution Generation")
    ax1.set_ylabel("Objective Cost (Log Scale, Lower is Better)")
    ax1.set_title("(a) Safety-Gated & $\\mathrm{CVaR}_{0.25}$ Fitness Convergence")
    ax1.set_xticks(gens)
    ax1.legend(loc="upper right")

    ax2.plot(
        gens,
        sr_id,
        marker="^",
        linewidth=2.2,
        color="#2980b9",
        label="In-Distribution Arena Suite (12 Scenarios)",
    )
    ax2.plot(
        gens,
        sr_ood,
        marker="D",
        linewidth=2.2,
        color="#c0392b",
        label="Zero-Shot OOD Trap & Chicane Suite (4 Scenarios)",
    )
    ax2.set_xlabel("Cooperative Evolution Generation")
    ax2.set_ylabel("Closed-Loop Success Rate (%)")
    ax2.set_ylim(-5, 108)
    ax2.set_xticks(gens)
    ax2.set_title("(b) In-Distribution vs. Zero-Shot OOD Generalization")
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_evolution_convergence.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig2_arena_trajectories(data: dict, fig_dir: str):
    traces = data["qualitative_traces"]
    scen_map = {s.scenario_id: s for s in build_benchmark_suite("all")}
    panel_Order = [
        ("rmuc_s3_base_defense_sprint", "(a) RMUC 7v7 Base-Defense Highland Sprint"),
        ("dyn_s4_portal_ambush", "(b) Dynamic Portal Ambush (Dual Interceptors)"),
        ("ood_s1_symmetric_u_pocket", "(c) Zero-Shot OOD Symmetric U-Pocket Trap"),
        ("ood_s4_dense_pillar_forest", "(d) Zero-Shot OOD Dense Pillar Crossfire"),
    ]
    method_styles = [
        ("BIT_ROG_MINCO_MPC", "BIT-MINCO-MPC", "#2980b9", "--", 1.7),
        ("ZJU_PredField_MINCO", "ZJU-PredField", "#16a085", "-.", 1.7),
        ("Vanilla_EoH_NoGate", "Vanilla-EoH (Ungated)", "#e67e22", ":", 1.8),
        ("Nav_EoH_CoEvo", "Nav-EoH Co-Evo (Ours)", "#c0392b", "-", 2.5),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.8))
    for ax, (sid, title) in zip(axes.flat, panel_Order):
        scen = scen_map[sid]
        rmap = scen.rog_map

        # Plot Signed ESDF background field
        xs = np.linspace(0.0, rmap.width, rmap.nx)
        ys = np.linspace(0.0, rmap.height, rmap.ny)
        ax.contourf(
            xs,
            ys,
            np.clip(rmap.esdf_grid.T, 0.0, 2.2),
            levels=14,
            cmap="YlGnBu",
            alpha=0.30,
        )

        # Draw terrain slope patches
        for tp in rmap.terrains:
            rect = mpatches.Rectangle(
                (tp.xmin, tp.ymin),
                tp.xmax - tp.xmin,
                tp.ymax - tp.ymin,
                facecolor="#f39c12",
                alpha=0.22,
                edgecolor="#d35400",
                linestyle="--",
                linewidth=0.9,
            )
            ax.add_patch(rect)

        # Draw static walls/obstacles
        for box in rmap.obstacles:
            rect = mpatches.Rectangle(
                (box.xmin, box.ymin),
                box.xmax - box.xmin,
                box.ymax - box.ymin,
                facecolor="#2c3e50",
                edgecolor="#1a252f",
                alpha=0.88,
            )
            ax.add_patch(rect)

        # Draw dynamic obstacle initial positions and velocity vectors
        for dobs in scen.dynamic_obstacles:
            circ = mpatches.Circle(
                (dobs.x0, dobs.y0),
                radius=dobs.radius,
                facecolor="#8e44ad",
                alpha=0.45,
                edgecolor="#5b2c6f",
                linewidth=1.1,
            )
            ax.add_patch(circ)
            if abs(dobs.vx) + abs(dobs.vy) > 0.05:
                ax.arrow(
                    dobs.x0,
                    dobs.y0,
                    0.45 * dobs.vx,
                    0.45 * dobs.vy,
                    head_width=0.22,
                    head_length=0.22,
                    fc="#6c3483",
                    ec="#6c3483",
                    alpha=0.75,
                )

        # Plot robot trajectories
        scen_tr = traces.get(sid, {})
        for m_key, m_lbl, col, ls, lw in method_styles:
            if m_key not in scen_tr:
                continue
            pts = np.asarray(scen_tr[m_key]["positions"])
            out = scen_tr[m_key]["outcome"]
            if len(pts) > 1:
                ax.plot(pts[:, 0], pts[:, 1], color=col, linestyle=ls, linewidth=lw, label=m_lbl)
                if out["collided"]:
                    ax.scatter(pts[-1, 0], pts[-1, 1], marker="x", s=65, color=col, linewidths=2.2, zorder=6)
                elif out["deadlocked"]:
                    ax.scatter(pts[-1, 0], pts[-1, 1], marker="s", s=42, color=col, zorder=6)

        ax.scatter(
            scen.start_pose[0],
            scen.start_pose[1],
            marker="o",
            s=65,
            color="#27ae60",
            edgecolors="black",
            zorder=7,
            label="Start" if sid == panel_Order[0][0] else None,
        )
        ax.scatter(
            scen.goal_pose[0],
            scen.goal_pose[1],
            marker="*",
            s=125,
            color="#f1c40f",
            edgecolors="black",
            zorder=7,
            label="Goal" if sid == panel_Order[0][0] else None,
        )
        ax.set_xlim(0.0, rmap.width)
        ax.set_ylim(0.0, rmap.height)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel("$x$ (m)")
        ax.set_ylabel("$y$ (m)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(fig_dir, "fig2_arena_trajectories.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig3_family_breakdown(data: dict, fig_dir: str):
    main_comp = data["main_comparison"]
    families = ["RMUL_3v3", "RMUC_7v7", "DYNAMIC_GAUNTLET", "OOD_TRAP"]
    fam_labels = ["RMUL 3v3\nCombat", "RMUC 7v7\nHighland/Bridge", "Dynamic\nGauntlet", "Zero-Shot OOD\nTrap/Chicane"]
    method_keys = [
        ("SMBU_Nav2_2D", "SMBU-Nav2-2D"),
        ("BIT_ROG_MINCO_MPC", "BIT-MINCO-MPC"),
        ("ZJU_PredField_MINCO", "ZJU-PredField"),
        ("Vanilla_EoH_NoGate", "Vanilla-EoH"),
        ("Nav_EoH_Indep", "Nav-EoH-Indep"),
        ("Nav_EoH_CoEvo", "Nav-EoH-CoEvo (Ours)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8))
    x = np.arange(len(families))
    width = 0.13

    for idx, (m_key, m_lbl) in enumerate(method_keys):
        offset = (idx - 2.5) * width
        srs = [
            main_comp[m_key]["per_family"][f]["success_rate"] * 100.0
            for f in families
        ]
        trs = [
            main_comp[m_key]["per_family"][f]["normalized_time_ratio"]
            for f in families
        ]
        ax1.bar(x + offset, srs, width, label=m_lbl, color=COLORS[m_key], edgecolor="black", linewidth=0.4)
        ax2.bar(x + offset, trs, width, label=m_lbl, color=COLORS[m_key], edgecolor="black", linewidth=0.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels(fam_labels)
    ax1.set_ylabel("Success Rate (%) $\\uparrow$")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) Navigation Success Rate by Scenario Family")

    ax2.set_xticks(x)
    ax2.set_xticklabels(fam_labels)
    ax2.set_ylabel("Normalized Travel Time Ratio ($T / T_{\\mathrm{ref}}$) $\\downarrow$")
    ax2.set_title("(b) Traversal Agility Ratio Across Families")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(fig_dir, "fig3_family_and_ood_breakdown.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig4_ablation_and_pareto(data: dict, fig_dir: str):
    main_comp = data["main_comparison"]
    abl = data["ablations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8))

    # Left: Safety vs Agility Pareto scatter
    short_names = {
        "SMBU_Nav2_2D": "SMBU-Nav2",
        "BIT_ROG_MINCO_MPC": "BIT-MINCO-MPC",
        "ZJU_PredField_MINCO": "ZJU-PredField",
        "Vanilla_EoH_NoGate": "Vanilla-EoH (Ungated)",
        "Nav_EoH_Indep": "Nav-EoH-Indep",
        "Nav_EoH_CoEvo": "Nav-EoH-CoEvo (Ours)",
    }
    label_offsets = {
        "SMBU_Nav2_2D": (-68, -11),
        "BIT_ROG_MINCO_MPC": (6, 4),
        "ZJU_PredField_MINCO": (8, -6),
        "Vanilla_EoH_NoGate": (-108, -12),
        "Nav_EoH_Indep": (-12, -16),
        "Nav_EoH_CoEvo": (7, 4),
    }
    for m_key, s_lbl in short_names.items():
        ov = main_comp[m_key]["overall"]
        t_val = ov["mean_travel_time"]
        safe_rate = (1.0 - ov["collision_rate"] - ov["deadlock_rate"]) * 100.0
        ax1.scatter(
            t_val,
            safe_rate,
            s=130,
            color=COLORS[m_key],
            edgecolors="black",
            linewidth=1.0,
            zorder=5,
        )
        ax1.annotate(
            s_lbl,
            xy=(t_val, safe_rate),
            xytext=label_offsets[m_key],
            textcoords="offset points",
            fontsize=8.1,
            fontweight="bold" if m_key == "Nav_EoH_CoEvo" else "normal",
        )

    ax1.set_xlim(6.15, 10.15)
    ax1.set_xlabel("Mean Episode Travel Time (s) $\\downarrow$")
    ax1.set_ylabel("Collision- & Deadlock-Free Rate (%) $\\uparrow$")
    ax1.set_ylim(-5, 108)
    ax1.set_title("(a) Safety vs. Agility Trade-Off Frontier")

    # Right: Ablation horizontal bars (Success Rate & Collision Rate)
    abl_order = [
        ("BIT_Base", "BIT Base (Manual)"),
        ("Only_H1_TacticalAStar", "+ Evolved H1* (Frontend)"),
        ("Only_H2_MincoTime", "+ Evolved H2* (MINCO)"),
        ("Only_H3_VortexMPC", "+ Evolved H3* (Vortex MPC)"),
        ("No_m4_DiagnosticOp", "Nav-EoH w/o m4 Op"),
        ("No_SafetyGate_CVaR", "Nav-EoH w/o Safety Gate"),
        ("Full_Nav_EoH_CoEvo", "Full Nav-EoH Co-Evo"),
    ]
    y = np.arange(len(abl_order))
    sr_vals = [abl[k]["overall"]["success_rate"] * 100.0 for k, _ in abl_order]
    cr_vals = [abl[k]["overall"]["collision_rate"] * 100.0 for k, _ in abl_order]
    lbls = [l for _, l in abl_order]

    ax2.barh(y + 0.17, sr_vals, height=0.34, color="#2ecc71", edgecolor="black", linewidth=0.5, label="Success Rate (%)")
    ax2.barh(y - 0.17, cr_vals, height=0.34, color="#e74c3c", edgecolor="black", linewidth=0.5, label="Collision Rate (%)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("(b) Component & Operator Ablation Study")
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_ablation_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_fig5_realtime_latency(data: dict, fig_dir: str):
    lat = data["latency_benchmark"]
    mods = ["H1_astar", "H2_minco", "H3_mpc"]
    mod_labels = [
        "$H_1^*$ Tactical $A^*$\n(Per Node Eval)",
        "$H_2^*$ MINCO Time\n(Per Segment)",
        "$H_3^*$ SE(2) MPC/Vortex\n(100Hz Control Step)",
    ]
    py_us = [lat["python_us"][m] for m in mods]
    cpp_us = [lat["cpp17_O3_us"][m] for m in mods]
    speedups = [lat["speedup_x"][m] for m in mods]

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    x = np.arange(len(mods))
    w = 0.32

    b1 = ax.bar(x - w / 2, py_us, w, label="Python 3 Prototype", color="#5dade2", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, cpp_us, w, label="Transpiled ROS 2 C++17 (-O3)", color="#c0392b", edgecolor="black", linewidth=0.6)

    for idx, (rect, sp) in enumerate(zip(b2, speedups)):
        ax.annotate(
            f"{cpp_us[idx]*1000:.1f} ns\n({sp:.0f}$\\times$)",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#900C3F",
        )
    for idx, rect in enumerate(b1):
        ax.annotate(
            f"{py_us[idx]:.2f} $\\mu$s",
            xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
        )

    ax.axhline(100.0, color="#2c3e50", linestyle="--", linewidth=1.1, label="1% of 100Hz MPC Period (100 $\\mu$s)")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 350.0)
    ax.set_xticks(x)
    ax.set_xticklabels(mod_labels)
    ax.set_ylabel("Per-Invocation Latency ($\\mu$s, Log Scale)")
    ax.set_title("Onboard Execution Latency: Python vs. Header-Only C++17")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5_realtime_latency.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    res_path = os.path.join(ROOT_DIR, "experiments", "results", "benchmark_results.json")
    with open(res_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    fig_dir = os.path.join(ROOT_DIR, "paper", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    plot_fig1_evolution_convergence(data, fig_dir)
    plot_fig2_arena_trajectories(data, fig_dir)
    plot_fig3_family_breakdown(data, fig_dir)
    plot_fig4_ablation_and_pareto(data, fig_dir)
    plot_fig5_realtime_latency(data, fig_dir)
    print(f"Generated all 5 vector PDF figures in {fig_dir}")


if __name__ == "__main__":
    main()
