#!/usr/bin/env python3
"""
Generate all publication-grade Communications Biology figures (300 DPI PNG + deterministic
metadata-free Vector PDF) into `figures/` directly from audited JSON/NPZ/TSV outputs.

Generates:
  - fig1_discovery_goodhart.{png,pdf}
  - fig2_ablation_evolution.{png,pdf}
  - fig3_pareto_frontier.{png,pdf}
  - fig4_three_oracle_blind24.{png,pdf}
  - fig5_rfdiffusion_two_oracle.{png,pdf}
  - fig6_tts_scaling.{png,pdf}
  - fig7_megascale_wetlab.{png,pdf}
  - figS1_threshold_sensitivity.{png,pdf}
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
REPO_ROOT = BASE_DIR if (BASE_DIR / "autoresearch").is_dir() else BASE_DIR.parent
FIG_DIR = BASE_DIR / "figures"

# Okabe-Ito colorblind-safe palette
C_GRAY = "#6C757D"
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_DARK = "#1F2937"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.6,
        "axes.titlesize": 8.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=11.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=C_DARK,
    )


def save_fig_pair(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.png", dpi=300)
    fig.savefig(fig_dir / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def compute_pareto_frontier(rows: List[Dict[str, Any]]) -> List[str]:
    passing = [r for r in rows if r["gate"]]
    frontier: List[str] = []
    for r in passing:
        dominated = False
        for o in passing:
            if o["method"] == r["method"]:
                continue
            if (o["pass_80"] >= r["pass_80"] and o["targets_covered"] >= r["targets_covered"]) and (
                o["pass_80"] > r["pass_80"] or o["targets_covered"] > r["targets_covered"]
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(r["method"])
    return frontier


def build_fig1_discovery(fig_dir: Path) -> None:
    d = REPO_ROOT / "autoresearch" / "dev_bench_npu_real_v2"
    audit = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "ablation_table_real_120.json").read_text(encoding="utf-8"))
    bench = dict(np.load(d / "dev_bench.npz", allow_pickle=False))
    meta = json.loads((d / "dev_bench_meta.json").read_text(encoding="utf-8"))

    tm = np.asarray(bench["ortho_sc_tm"], dtype=np.float64)
    rmsd = np.asarray(bench["ortho_sc_rmsd"], dtype=np.float64)
    plddt = np.asarray(bench["ortho_plddt"], dtype=np.float64)
    passed = ((tm > 0.80) & (rmsd < 2.0) & (plddt > 80.0)).astype(float)
    temps = np.asarray(meta["candidate_temps"], dtype=np.float64)
    s_struct = np.asarray(bench["s_struct"], dtype=np.float64)

    temp_vals = sorted(np.unique(temps))
    pass_rates, pass_se, mpnn_means, mpnn_se = [], [], [], []
    for t in temp_vals:
        m = temps == t
        p = float(np.mean(passed[m]))
        n = float(np.sum(m))
        pass_rates.append(p * 100.0)
        pass_se.append(100.0 * np.sqrt(p * (1.0 - p) / n))
        mpnn_means.append(float(np.mean(s_struct[m])))
        mpnn_se.append(float(np.std(s_struct[m], ddof=1) / np.sqrt(n)))

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.65))
    fig.subplots_adjust(wspace=0.56, left=0.065, right=0.98, top=0.88, bottom=0.17)

    # Panel a: Empirical Goodhart inversion across sampling temperature
    x = np.arange(len(temp_vals))
    bars = ax1.bar(
        x - 0.17,
        pass_rates,
        width=0.34,
        yerr=pass_se,
        capsize=3.8,
        color=C_BLUE,
        edgecolor=C_DARK,
        linewidth=0.85,
        label="ESMFold Pass@80 (%)",
    )
    ax1.set_ylabel("Real ESMFold Pass@80 (%)", color=C_BLUE)
    ax1.set_ylim(0, 64)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"T = {t:.2f}\n(n = 40)" for t in temp_vals])
    ax1.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax1, "a", x=-0.16, y=1.06)
    ax1.set_title("Goodhart inversion across sampling temperature", pad=8)

    for idx_b, (b, v, se) in enumerate(zip(bars, pass_rates, pass_se)):
        y_off = 1.4 if idx_b != 1 else 1.5
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + se + y_off,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=C_BLUE,
            fontweight="bold",
        )

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.errorbar(
        x + 0.17,
        mpnn_means,
        yerr=mpnn_se,
        marker="o",
        markersize=6.2,
        linewidth=2.0,
        capsize=3.8,
        color=C_ORANGE,
        label=r"ProteinMPNN log-likelihood ($s_{\mathrm{struct}}$)",
    )
    ax1_r.set_ylabel(r"ProteinMPNN score ($s_{\mathrm{struct}}$)", color=C_ORANGE)
    ax1_r.set_ylim(-1.08, -0.82)
    for idx_pt, (xi, ym, yse) in enumerate(zip(x + 0.17, mpnn_means, mpnn_se)):
        if idx_pt == 0:
            ax1_r.text(xi + 0.05, ym - 0.006, f"{ym:.3f}", ha="left", va="top", fontsize=7.8, color=C_ORANGE, fontweight="bold")
        else:
            ax1_r.text(xi + 0.05, ym + yse + 0.004, f"{ym:.3f}", ha="left", va="bottom", fontsize=7.8, color=C_ORANGE, fontweight="bold")

    ax1.annotate(
        "Goodhart peak:\nhighest proxy score,\nlower foldability",
        xy=(0.22, 46.8),
        xytext=(1.18, 54.0),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2, connectionstyle="arc3,rad=0.10"),
        fontsize=7.6,
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.8),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.94, fontsize=7.1)

    # Panel b: Length-controlled partial Spearman rho
    corrs = audit["partial_correlations"]
    labels = [
        "ProteinMPNN\n" + r"($s_{\mathrm{struct}}$)",
        "ESM-2 650M\n" + r"($s_{\mathrm{seq}}$)",
        "Sequence Shannon\nentropy",
        "H1 epistemic\n" + r"($-|z_{\mathrm{struct}} - z_{\mathrm{seq}}|$)",
        "H6 spectral\n" + r"entropy ($S_{\mathrm{spec}}$)",
        "H6 negative\n" + r"anisotropy ($-A$)",
    ]
    order_map = {
        "ProteinMPNN (s_struct)": 0,
        "ESM-2 650M (s_seq)": 1,
        "Seq Shannon Entropy": 2,
        "He1 Disagreement (-|zs-zq|)": 3,
        "H6 Spectral Entropy": 4,
        "H6 -Anisotropy": 5,
    }
    corrs_sorted = sorted(corrs, key=lambda r: order_map[r["signal"]])
    p_sctm = [c["partial_scTM"] for c in corrs_sorted]
    p_plddt = [c["partial_pLDDT"] for c in corrs_sorted]

    y = np.arange(len(labels))
    h = 0.36
    b1 = ax2.barh(y + h / 2, p_sctm, height=h, color=C_GREEN, edgecolor=C_DARK, linewidth=0.7, label=r"Partial $\rho$ vs. scTM $|$ $L$")
    b2 = ax2.barh(y - h / 2, p_plddt, height=h, color=C_SKY, edgecolor=C_DARK, linewidth=0.7, label=r"Partial $\rho$ vs. pLDDT $|$ $L$")
    ax2.axvline(0.0, color=C_DARK, linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.set_xlim(-0.04, 0.65)
    ax2.set_xlabel(r"Length-controlled partial Spearman $\rho$ ($N = 120$)")
    ax2.grid(axis="x", linestyle=":", alpha=0.35)
    add_panel_label(ax2, "b", x=-0.24, y=1.06)
    ax2.set_title("Length-controlled predictor validity", pad=8)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.3)

    for bar in list(b1) + list(b2):
        w = bar.get_width()
        ax2.text(w + 0.012, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", ha="left", fontsize=7.6, color=C_DARK)

    save_fig_pair(fig, fig_dir, "fig1_discovery_goodhart")


def build_fig2_ablation(fig_dir: Path) -> None:
    exp_dir = REPO_ROOT / "autoresearch" / "real_npu_experiment"
    audit = json.loads((exp_dir / "ablation_table_real_120.json").read_text(encoding="utf-8"))
    pooled = json.loads((exp_dir / "pooled_sensitivity_audit.json").read_text(encoding="utf-8"))
    he1_p2 = next(
        m["key_thresholds"]["plddt_80.0"]["p_two_sided"]
        for m in pooled["v2_120"]["methods"]
        if "He1" in m["method"]
    )
    rows = audit["ablation"]
    short_names = [
        "All-120",
        "MPNN Only",
        "ESM-2 Only",
        "Uncal. Mean",
        "H1 Only",
        "H6 Only",
        "He1 v1",
    ]
    pass_pct = [r["top30_pass"] * 100.0 for r in rows]
    err_lo = [(r["top30_pass"] - r["top30_ci_lo"]) * 100.0 for r in rows]
    err_hi = [(r["top30_ci_hi"] - r["top30_pass"]) * 100.0 for r in rows]
    ggap = [r["top30_ggap"] for r in rows]
    colors = [C_GRAY, C_ORANGE, C_SKY, C_GOLD, C_PURPLE, C_BLUE, C_GREEN]

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.98, top=0.88, bottom=0.20)

    x = np.arange(len(rows))
    bars = ax1.bar(
        x,
        pass_pct,
        yerr=[err_lo, err_hi],
        capsize=3.5,
        color=colors,
        edgecolor=C_DARK,
        linewidth=0.85,
        width=0.60,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=24, ha="right")
    ax1.set_ylabel("Global Top-30 ESMFold Pass@80 (%)")
    ax1.set_ylim(0, 99)
    ax1.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax1, "a", x=-0.12, y=1.06)
    ax1.set_title("Pilot ablation (Top-30 Pass@80, 95% bootstrap CI)", pad=8)

    for i, (b, pct, hi, g) in enumerate(zip(bars, pass_pct, err_hi, ggap)):
        tag = "*" if i == len(rows) - 1 else ""
        ax1.text(
            b.get_x() + b.get_width() / 2,
            pct + hi + 2.2,
            f"{pct:.1f}%{tag}\n(GG={g:+.2f})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if i == len(rows) - 1 else "normal",
            color=C_DARK,
        )

    ax1.annotate(
        f"vs. MPNN Only: +26.7 pp\n(two-sided $P = {he1_p2:.4f}$)\n10-fold LOBO = 56.7%",
        xy=(5.40, 84.0),
        xytext=(0.10, 84.0),
        va="center",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.35),
        fontsize=8.0,
        color=C_DARK,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=C_GREEN, lw=0.9),
    )

    log_path = exp_dir / "autoresearch_log.tsv"
    exp_ids, metrics, bests, statuses = [], [], [], []
    with log_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            exp_ids.append(row["exp_id"])
            metrics.append(float(row["metric"]))
            bests.append(float(row["best_metric"]))
            statuses.append(row["status"])

    xi = np.arange(len(exp_ids))
    ax2.plot(xi, bests, linestyle="--", color=C_GREEN, linewidth=1.9, label="Best-So-Far Frontier")
    for idx, (eid, mval, st) in enumerate(zip(exp_ids, metrics, statuses)):
        is_imp = "IMPROVED" in st
        ax2.scatter(
            idx,
            mval,
            s=105 if is_imp else 88,
            marker="o" if is_imp else "X",
            color=C_GREEN if is_imp else C_ORANGE,
            edgecolor=C_DARK,
            linewidth=0.85,
            zorder=5,
            label=(
                "IMPROVED (Kept)"
                if is_imp and idx == 0
                else ("REVERTED (Auto-Rollback)" if not is_imp and idx == 3 else None)
            ),
        )
        offset_y = 0.0045 if idx != 3 else -0.0085
        va = "bottom" if idx != 3 else "top"
        ax2.text(
            idx,
            mval + offset_y,
            f"{mval:.4f}\n({'KEPT' if is_imp else 'REVERT'})",
            ha="center",
            va=va,
            fontsize=7.6,
            color=C_DARK,
        )

    ax2.set_xticks(xi)
    ax2.set_xticklabels(
        ["Step 0\nBaseline", "Step 1\nZ-norm H6", "Step 2\nRebalance", "Step 3\n+PartRatio", "Step 4\nAsym. abl."]
    )
    ax2.set_ylabel("Composite Metric (Top-4 + Top-30)")
    ax2.set_ylim(0.375, 0.454)
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax2, "b", x=-0.14, y=1.06)
    ax2.set_title("Keep/revert evolution trajectory", pad=8)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    save_fig_pair(fig, fig_dir, "fig2_ablation_evolution")


def build_fig3_pareto(fig_dir: Path) -> None:
    pareto = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "pareto_hybrid_audit.json").read_text(encoding="utf-8"))
    dev_rows = pareto["dev_results"]
    blind_rows = pareto["blind_results"]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25))
    fig.subplots_adjust(wspace=0.30, left=0.06, right=0.988, top=0.84, bottom=0.21)

    def _plot_panel(
        ax: plt.Axes,
        rows: List[Dict[str, Any]],
        panel_letter: str,
        title: str,
        xlabel: str,
        offsets: Dict[str, Tuple[int, int, str]],
        xlim: Tuple[float, float],
        ylim: Tuple[float, float],
    ) -> None:
        hyb = [r for r in rows if r["family"] == "hybrid"]
        res = [r for r in rows if r["family"] in ("resid", "resid_cap")]
        cap = [r for r in rows if r["family"] == "v1_cap"]
        base_m = [r for r in rows if r["family"] == "baseline"]

        if hyb:
            ax.plot(
                [r["targets_covered"] for r in hyb],
                [r["pass_80"] * 100.0 for r in hyb],
                "-o", color=C_SKY, linewidth=1.4, markersize=3.8, label=r"He1-Hybrid ($\alpha \in [0, 1]$)", zorder=3,
            )
        if res:
            ax.scatter(
                [r["targets_covered"] for r in res],
                [r["pass_80"] * 100.0 for r in res],
                marker="D", s=34, color=C_PURPLE, edgecolor=C_DARK, linewidths=0.7, zorder=4, label="He1-Resid / Cap",
            )
        if cap:
            ax.plot(
                [r["targets_covered"] for r in cap],
                [r["pass_80"] * 100.0 for r in cap],
                "--s", color=C_GREEN, linewidth=1.4, markersize=4.2, label=r"He1-v1-Cap ($m$)", zorder=5,
            )
        for r in base_m:
            if not r["gate"]:
                continue
            col = C_GRAY if "MPNN" in r["method"] else C_BLUE
            mk = "*" if "He1 v1" in r["method"] else ("^" if "He1 v2" in r["method"] else "X")
            sz = 105 if mk == "*" else 60
            ax.scatter(
                [r["targets_covered"]], [r["pass_80"] * 100.0],
                marker=mk, s=sz, color=col, edgecolor=C_DARK, linewidths=0.7, zorder=6, label=r["method"],
            )

        frontier = set(compute_pareto_frontier([r for r in rows if r.get("family") != "dev_frozen"]))
        f_pts = sorted([r for r in rows if r["method"] in frontier], key=lambda x: (x["targets_covered"], -x["pass_80"]))
        if len(f_pts) >= 2:
            ax.plot(
                [r["targets_covered"] for r in f_pts],
                [r["pass_80"] * 100.0 for r in f_pts],
                color=C_ORANGE, linewidth=1.9, linestyle="-", alpha=0.88, label="Pareto Frontier", zorder=2,
            )
        for r in f_pts:
            m = r["method"]
            if m not in offsets:
                continue
            dx, dy, ha = offsets[m]
            lbl = m.replace("He1-", "").replace(" (Global Z)", "")
            if "alpha=" in lbl:
                lbl = lbl.replace("alpha=", r"$\alpha$=")
            if "(m=" in lbl:
                lbl = lbl.replace("(m=", r"($m$=")
            ax.annotate(
                lbl,
                (r["targets_covered"], r["pass_80"] * 100.0),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=6.6,
                fontweight="bold",
                color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
                zorder=7,
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        add_panel_label(ax, panel_letter, x=-0.16, y=1.06)
        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ESMFold Pass@80 (%)")
        ax.grid(True, linestyle="--", alpha=0.3)

    # Panel a: Place Hybrid(alpha=0.8) cleanly in empty right whitespace of (11, 33.33),
    # completely clear of He1-Resid(alpha=0.50) diamond at (10, 30.77) and Hybrid(alpha=0.5) at (10, 35.90).
    dev_offsets = {
        "He1-Hybrid(alpha=0.1)": (5, 3, "left"),
        "He1-Hybrid(alpha=0.4)": (5, 3, "left"),
        "He1-Hybrid(alpha=0.5)": (5, 4, "left"),
        "He1-Hybrid(alpha=0.8)": (5, 2, "left"),
    }
    _plot_panel(
        axes[0],
        dev_rows,
        "a",
        "Dev Pooled-11 LOBO (N = 156)",
        "Targets covered (/11)",
        dev_offsets,
        xlim=(5.5, 12.8),
        ylim=(23.0, 56.5),
    )

    blind_offsets = {
        "He1 v1 (Global Z)": (-5, 4, "right"),
        "He1-v1-Cap(m=8)": (5, 2, "left"),
        "He1-Hybrid(alpha=0.4)": (5, 2, "left"),
        "He1-Hybrid(alpha=0.5)": (-6, -11, "right"),
    }
    _plot_panel(
        axes[1],
        blind_rows,
        "b",
        "Blind-24 zero-shot (N = 384)",
        "Targets covered (/24)",
        blind_offsets,
        xlim=(12.3, 21.9),
        ylim=(46.2, 70.8),
    )
    axes[1].legend(loc="lower left", fontsize=5.8, frameon=True, edgecolor="#E5E7EB", labelspacing=0.22)

    key_names = [
        "ProteinMPNN Only",
        "He1 v1 (Global Z)",
        "He1-Pareto-Hybrid (Dev Frozen)",
        "He1-Pareto-Resid (Dev Frozen)",
        "He1-Pareto-Cap (Dev Frozen)",
        "He1 v2 (Length-Stratified)",
    ]
    key_rows = [next(r for r in blind_rows if r["method"] == k) for k in key_names]
    short = ["MPNN", "He1 v1", "Hybrid*", "Resid*", "Cap*", "He1 v2"]
    cols = [C_GRAY, C_BLUE, C_SKY, C_PURPLE, C_GREEN, C_ORANGE]
    x = np.arange(len(key_rows))
    w = 0.36
    p80_v = [r["pass_80"] * 100.0 for r in key_rows]
    cov_v = [r["coverage_frac"] * 100.0 for r in key_rows]
    b1 = axes[2].bar(x - w / 2, p80_v, width=w, color=cols, edgecolor=C_DARK, linewidth=0.6, label="Pass@80 (%)")
    b2 = axes[2].bar(x + w / 2, cov_v, width=w, color=cols, alpha=0.45, hatch="//", edgecolor=C_DARK, linewidth=0.6, label="Coverage (%)")
    for b, v in list(zip(b1, p80_v)) + list(zip(b2, cov_v)):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, rotation=16, ha="right", fontsize=7.5)
    axes[2].set_ylim(0, 114)
    axes[2].set_ylabel("Percentage (%)")
    add_panel_label(axes[2], "c", x=-0.16, y=1.06)
    axes[2].set_title("Dev-frozen transfer on Blind-24", pad=8)
    axes[2].legend(loc="upper right", fontsize=6.4, frameon=True, edgecolor="#E5E7EB", ncol=2)
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    save_fig_pair(fig, fig_dir, "fig3_pareto_frontier")


def build_fig4_three_oracle(fig_dir: Path) -> None:
    report = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "three_oracle_test24_audit.json").read_text(encoding="utf-8"))
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25))
    fig.subplots_adjust(wspace=0.35, left=0.06, right=0.955, top=0.84, bottom=0.23)

    rows = report["methods"]
    names = [
        r["method"]
        .replace(" (Dev Frozen)", "*")
        .replace(" (Global Z)", "")
        .replace(" (Length-Stratified)", " (Strat)")
        .replace("ProteinMPNN Only", "MPNN Only")
        .replace("He1-Pareto-", "")
        for r in rows
    ]
    cols = [C_GRAY, C_BLUE, C_SKY, C_GREEN, C_PURPLE, C_ORANGE][: len(rows)]
    x = np.arange(len(rows))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, [r["chai1_pass_80"] * 100 for r in rows], width=w, color=cols, alpha=0.55, edgecolor=C_DARK, linewidth=0.6, label="Chai-1 Pass@80")
    b2 = axes[0].bar(x + w / 2, [r["consensus_3oracle_pass_80"] * 100 for r in rows], width=w, color=cols, edgecolor=C_DARK, linewidth=0.6, label="3-Oracle Cons@80")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=5.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=7.3)
    # Extra vertical headroom prevents legend box from clipping Resid* (83.3)
    axes[0].set_ylim(0, 126)
    axes[0].set_ylabel("Pass rate (%)")
    add_panel_label(axes[0], "a", x=-0.16, y=1.06)
    axes[0].set_title("Chai-1 and 3-oracle consensus (N = 205)", pad=8)
    axes[0].legend(loc="upper right", ncol=2, fontsize=6.1, frameon=True, edgecolor="#E5E7EB")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    axes[1].scatter(
        [r["targets_covered"] for r in rows],
        [r["consensus_3oracle_pass_80"] * 100 for r in rows],
        s=66, c=cols, edgecolor=C_DARK, linewidths=0.7, zorder=4,
    )
    ann_offsets = {
        "MPNN Only": (5, 4, "left"),
        "He1 v1": (5, 2, "left"),
        "Hybrid*": (5, 3, "left"),
        "Cap*": (5, -9, "left"),
        "Resid*": (-5, 4, "right"),
        "He1 v2 (Strat)": (-5, 5, "right"),
    }
    for r, nm in zip(rows, names):
        dx, dy, ha = ann_offsets.get(nm, (5, 4, "left"))
        axes[1].annotate(
            nm,
            (r["targets_covered"], r["consensus_3oracle_pass_80"] * 100),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=6.8,
            fontweight="bold",
            color=C_DARK,
        )
    axes[1].set_xlim(12.2, 22.0)
    axes[1].set_ylim(40.0, 66.5)
    axes[1].set_xlabel("Targets covered (/24)")
    axes[1].set_ylabel("3-Oracle Cons Pass@80 (%)")
    add_panel_label(axes[1], "b", x=-0.16, y=1.06)
    axes[1].set_title("3-oracle coverage–foldability", pad=8)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    mat = np.array(report["cross_oracle_spearman_3x3"]["scTM"], dtype=np.float64)
    lbls = report["cross_oracle_spearman_3x3"]["labels"]
    im = axes[2].imshow(mat, vmin=0.0, vmax=1.0, cmap="Blues")
    axes[2].set_xticks(range(3))
    axes[2].set_xticklabels(lbls, fontsize=7.6)
    axes[2].set_yticks(range(3))
    axes[2].set_yticklabels(lbls, fontsize=7.6)
    for i in range(3):
        for j in range(3):
            axes[2].text(
                j,
                i,
                f"{mat[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=7.6,
                color="white" if mat[i, j] > 0.55 else C_DARK,
                fontweight="bold",
            )
    add_panel_label(axes[2], "c", x=-0.16, y=1.06)
    axes[2].set_title("Cross-oracle scTM concordance", pad=8)
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label(r"Spearman $\rho$", fontsize=7.6)

    save_fig_pair(fig, fig_dir, "fig4_three_oracle_blind24")


def build_fig5_rfdiffusion(fig_dir: Path) -> None:
    audit_path = REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "rfdiffusion_ablation_audit_full.json"
    boltz_path = REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "rfdiffusion_k60_two_oracle_audit.json"
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    boltz_report = json.loads(boltz_path.read_text(encoding="utf-8"))
    by_name = {r["method"]: r for r in report["rows"]}
    by_name_b = {r["method"]: r for r in boltz_report["rows"]}

    specs = [
        ("MPNN Only", "ProteinMPNN Only", C_GRAY),
        ("ESM-2 Only", "ESM-2 650M Only", C_SKY),
        ("MPNN+Gate", "MPNN + Sanity Gate", "#9CA3AF"),
        ("ESM-2+Gate", "ESM-2 + Sanity Gate", "#7DD3FC"),
        ("He1 v1", "He1 v1 (Global Z)", C_BLUE),
        ("Hybrid*", "He1-Pareto-Hybrid (alpha=0.1)", C_GREEN),
        ("He1 v2", "He1 v2 (Length-Stratified)", C_ORANGE),
    ]

    stats = []
    for short_lbl, full_name, col in specs:
        r = by_name[full_name]
        rb = by_name_b[full_name]
        stats.append({
            "label": short_lbl,
            "color": col,
            "esm_vgeom": r["valid_geom_pass"] * 100.0,
            "blz_vgeom": rb["boltz_valid_geom_pass"] * 100.0,
            "blz_vp80": rb["boltz_valid_pass_80"] * 100.0,
            "cov": int(r["targets_covered"]),
            "n_bb": int(r["num_backbones"]),
            "gate": bool(r["joint_gate_pass"]),
            "len_alloc": r["len_allocation"],
        })

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25))
    fig.subplots_adjust(wspace=0.31, left=0.06, right=0.988, top=0.84, bottom=0.23)

    x = np.arange(len(stats))
    cols = [s["color"] for s in stats]
    w = 0.38

    # Panel a: Two-Oracle Valid GeomPass (%)
    esm_vals = [s["esm_vgeom"] for s in stats]
    blz_vals = [s["blz_vgeom"] for s in stats]
    be = axes[0].bar(x - w / 2, esm_vals, width=w, color=cols, edgecolor=C_DARK, linewidth=0.6, label="ESMFold")
    bb = axes[0].bar(x + w / 2, blz_vals, width=w, color=cols, alpha=0.55, hatch="//", edgecolor=C_DARK, linewidth=0.6, label="Boltz-1")
    for idx_s, (b1, b2, s) in enumerate(zip(be, bb, stats)):
        axes[0].text(b1.get_x() + b1.get_width() / 2, s["esm_vgeom"] + 1.3, f"{s['esm_vgeom']:.0f}", ha="center", va="bottom", fontsize=5.6)
        axes[0].text(b2.get_x() + b2.get_width() / 2, s["blz_vgeom"] + 1.3, f"{s['blz_vgeom']:.0f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
        top_y = max(s["esm_vgeom"], s["blz_vgeom"]) + 9.2
        badge = "PASS" if s["gate"] else "FAIL"
        badge_col = C_GREEN if s["gate"] else "#B91C1C"
        axes[0].text(x[idx_s], top_y, badge, ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=badge_col)
    axes[0].annotate(
        "He1 v2: #1 Boltz-1 85.4%\n(+35.8 pp, $P < 10^{-4}$)",
        xy=(6.19, 102.5),
        xytext=(-0.35, 122.0),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95, connectionstyle="arc3,rad=-0.04"),
        fontsize=6.0,
        fontweight="bold",
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF7ED", ec=C_ORANGE, lw=0.7),
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s["label"] for s in stats], rotation=22, ha="right", fontsize=7.0)
    axes[0].set_ylim(0, 150.0)
    axes[0].set_ylabel("Valid GeomPass (%)")
    add_panel_label(axes[0], "a", x=-0.16, y=1.06)
    axes[0].set_title("Two-oracle valid GeomPass", pad=8)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=6.0, frameon=True, edgecolor="#E5E7EB", ncol=2)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    # Panel b: Backbone Coverage (/60) & Boltz-1 Valid Pass@80 (%)
    cov_pct = [s["cov"] / float(s["n_bb"]) * 100.0 for s in stats]
    bp80_vals = [s["blz_vp80"] for s in stats]
    bc = axes[1].bar(x - w / 2, cov_pct, width=w, color=cols, edgecolor=C_DARK, linewidth=0.6, label="Cov (/60)")
    bp = axes[1].bar(x + w / 2, bp80_vals, width=w, color=cols, alpha=0.45, hatch="//", edgecolor=C_DARK, linewidth=0.6, label="Boltz Valid@80")
    axes[1].axhline(45.0 / 60.0 * 100.0, color=C_DARK, linestyle=":", linewidth=0.9, label="Gate (45/60)")
    for b, s in zip(bc, stats):
        axes[1].text(b.get_x() + b.get_width() / 2 - 0.02, cov_pct[stats.index(s)] + 1.6, f"{s['cov']}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    for b, s in zip(bp, stats):
        axes[1].text(b.get_x() + b.get_width() / 2 + 0.02, s["blz_vp80"] + 1.6, f"{s['blz_vp80']:.1f}", ha="center", va="bottom", fontsize=5.4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s["label"] for s in stats], rotation=22, ha="right", fontsize=7.0)
    axes[1].set_ylim(0, 118.0)
    axes[1].set_ylabel("Percentage (%)")
    add_panel_label(axes[1], "b", x=-0.16, y=1.06)
    axes[1].set_title("Coverage and Boltz-1 Valid@80", pad=8)
    axes[1].legend(loc="upper right", fontsize=5.9, frameon=True, ncol=2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    # Panel c: Top-240 Length Stratum Allocation
    lengths_vals = [80, 100, 120, 140, 160, 180]
    lx = np.arange(len(lengths_vals))
    bw = 0.25
    alloc_esm2 = [int(stats[1]["len_alloc"][str(L)]) for L in lengths_vals]
    alloc_v1 = [int(stats[4]["len_alloc"][str(L)]) for L in lengths_vals]
    alloc_v2 = [int(stats[6]["len_alloc"][str(L)]) for L in lengths_vals]

    axes[2].bar(lx - bw, alloc_esm2, width=bw, color=C_SKY, edgecolor=C_DARK, linewidth=0.5, label="ESM-2 (short skew)")
    axes[2].bar(lx, alloc_v1, width=bw, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"He1 v1 ($\rho = +0.39$)")
    axes[2].bar(lx + bw, alloc_v2, width=bw, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label=r"He1 v2 ($\rho = 0.00$)")
    axes[2].axhline(40.0, color=C_DARK, linestyle="--", linewidth=0.85, label="Uniform (40/240)")
    axes[2].set_xticks(lx)
    axes[2].set_xticklabels([rf"$L={L}$" for L in lengths_vals], fontsize=7.2)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Selected in Top-240")
    add_panel_label(axes[2], "c", x=-0.16, y=1.06)
    axes[2].set_title("Length allocation (Top-240)", pad=8)
    axes[2].legend(loc="upper right", fontsize=6.1, frameon=True)
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    save_fig_pair(fig, fig_dir, "fig5_rfdiffusion_two_oracle")


def build_fig6_tts_scaling(fig_dir: Path) -> None:
    audit_path = REPO_ROOT / "autoresearch" / "tts_scaling_ablation" / "tts_scaling_audit.json"
    if not audit_path.exists():
        raise FileNotFoundError(f"Missing TTS scaling audit JSON: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    rows = audit["rows"]
    budgets = [int(b) for b in audit["budgets"]]
    x = np.arange(len(budgets))

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))
    fig.subplots_adjust(wspace=0.30, left=0.06, right=0.985, top=0.84, bottom=0.28)

    method_specs = [
        ("ProteinMPNN Only", "MPNN Only", C_ORANGE, "--", "o"),
        ("ESM-2 650M Only", "ESM-2 Only", C_GOLD, "--", "s"),
        ("MPNN + Sanity Gate", "MPNN+Gate", C_GRAY, "-.", "v"),
        ("ESM-2 + Sanity Gate", "ESM-2+Gate", C_PURPLE, "-.", "^"),
        ("He1 v1 (Global Z)", "He1 v1", C_SKY, "-", "D"),
        ("He1-Pareto-Hybrid (alpha=0.1)", "He1-Hybrid*", C_BLUE, "-", "P"),
        ("He1 v2 (Length-Stratified)", "He1 v2", C_GREEN, "-", "o"),
    ]

    def _series(method: str, key: str) -> np.ndarray:
        by_b = {int(r["budget_per_bb"]): r for r in rows if r["method"] == method}
        return np.asarray([float(by_b[b][key]) for b in budgets], dtype=np.float64)

    def _ci_series(method: str, key: str) -> Tuple[np.ndarray, np.ndarray]:
        by_b = {int(r["budget_per_bb"]): r for r in rows if r["method"] == method}
        lo = np.asarray([float(by_b[b][key][0]) for b in budgets], dtype=np.float64)
        hi = np.asarray([float(by_b[b][key][1]) for b in budgets], dtype=np.float64)
        return lo, hi

    # Panel a: Boltz-1 Valid GeomPass (%) across scaling B
    ax = axes[0]
    legend_handles = []
    legend_labels = []
    for m_key, lbl, col, ls, mk in method_specs:
        y = _series(m_key, "boltz_valid_geom_pass") * 100.0
        lw = 2.1 if "He1" in m_key else 1.5
        (line_h,) = ax.plot(x, y, linestyle=ls, marker=mk, markersize=5, linewidth=lw, color=col, label=lbl)
        legend_handles.append(line_h)
        legend_labels.append(lbl)
        if m_key in ("ProteinMPNN Only", "He1 v2 (Length-Stratified)"):
            lo, hi = _ci_series(m_key, "boltz_valid_geom_ci")
            ax.fill_between(x, lo * 100.0, hi * 100.0, color=col, alpha=0.12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}\n({18*b})" for b in budgets])
    ax.set_ylabel("Boltz-1 Valid GeomPass (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax, "a", x=-0.16, y=1.06)
    ax.set_title("Boltz-1 de novo validity vs. budget", pad=8)

    # Panel b: Dual-Oracle Consensus Pareto-F1 across scaling B
    ax = axes[1]
    for m_key, lbl, col, ls, mk in method_specs:
        y = _series(m_key, "cons2_pareto_f1_geom")
        lw = 2.1 if "He1" in m_key else 1.5
        ax.plot(x, y, linestyle=ls, marker=mk, markersize=5, linewidth=lw, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_ylabel("2-Oracle consensus Pareto-F1")
    ax.set_ylim(0.10, 0.90)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax, "b", x=-0.16, y=1.06)
    ax.set_title("Dual-oracle consensus Pareto-F1", pad=8)

    # Panel c: Score-Length Spearman rho vs Budget B
    ax = axes[2]
    ax.axhline(0.0, color=C_DARK, linestyle="--", linewidth=1.0, alpha=0.65)
    for m_key, lbl, col, ls, mk in method_specs:
        y = _series(m_key, "score_length_spearman")
        lw = 2.1 if "He1" in m_key else 1.5
        ax.plot(x, y, linestyle=ls, marker=mk, markersize=5, linewidth=lw, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_ylabel(r"Score–length Spearman $\rho$")
    ax.set_ylim(-0.75, 0.65)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax, "c", x=-0.16, y=1.06)
    ax.set_title("Length-bias drift across budgets", pad=8)

    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.01),
        ncol=7,
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#E5E7EB",
        fontsize=7.3,
        columnspacing=1.1,
        handlelength=2.0,
    )

    save_fig_pair(fig, fig_dir, "fig6_tts_scaling")


def build_fig7_megascale_wetlab(fig_dir: Path) -> None:
    audit_path = REPO_ROOT / "autoresearch" / "megascale_wetlab_audit" / "megascale_wetlab_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    c1 = audit["cohort1_within_domain"]

    c1_by_m = {r["method"]: r for r in c1["rows"]}
    feat = c1["feature_partial_correlations"]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.45))
    fig.subplots_adjust(wspace=0.37, left=0.06, right=0.985, top=0.83, bottom=0.27)

    # Panel a: Cohort 1 Folded >1 & Stable >2 kcal/mol across methods
    ax = axes[0]
    order = [
        ("ProteinMPNN Only", "MPNN"),
        ("ESM-2 650M Only", "ESM-2"),
        ("MPNN + Sanity Gate", "MPNN+G"),
        ("ESM-2 + Sanity Gate", "ESM-2+G"),
        ("H1 Only (Rank Disagr.)", "H1 Only"),
        ("H6 v1 (Spectral Geom.)", "H6 v1"),
        ("He1 v1 (Global Z)", "He1 v1"),
        ("He1-Pareto-Hybrid (alpha=0.1)", "Hybrid*"),
        ("He1 v2 (Length-Stratified)", "He1 v2"),
    ]
    x = np.arange(len(order))
    w = 0.38
    f1_vals = [c1_by_m[k]["folded_gt1_rate"] * 100.0 for k, _ in order]
    f1_err_lo = [c1_by_m[k]["folded_gt1_rate"] * 100.0 - c1_by_m[k]["folded_gt1_ci"][0] * 100.0 for k, _ in order]
    f1_err_hi = [c1_by_m[k]["folded_gt1_ci"][1] * 100.0 - c1_by_m[k]["folded_gt1_rate"] * 100.0 for k, _ in order]
    f2_vals = [c1_by_m[k]["folded_gt2_rate"] * 100.0 for k, _ in order]

    b1 = ax.bar(x - w / 2, f1_vals, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.55, label=r"Folded ($\Delta G > 1\ \mathrm{kcal\,mol}^{-1}$)")
    ax.errorbar(x - w / 2, f1_vals, yerr=[f1_err_lo, f1_err_hi], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0)
    b2 = ax.bar(x + w / 2, f2_vals, width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.55, hatch="//", label=r"Stable ($\Delta G > 2\ \mathrm{kcal\,mol}^{-1}$)")
    b1[4].set_facecolor(C_GREEN)
    b2[4].set_facecolor("#7CE0C3")
    ax.axhline(c1["base_folded_gt1"] * 100.0, color=C_GRAY, linestyle=":", linewidth=1.0, label="Pool baseline (>1)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], rotation=30, ha="right", fontsize=7.0)
    ax.set_ylabel("Wet-lab success rate (%)")
    ax.set_ylim(0, 138)
    add_panel_label(ax, "a", x=-0.16, y=1.06)
    ax.set_title("Wet-lab stability triage (N = 1,440)", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", ncol=1, fontsize=6.0)
    ax.text(4 - w / 2, f1_vals[4] + 4.5, f"{f1_vals[4]:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_GREEN)

    # Panel b: Mechanistic split — length-controlled partial Spearman
    ax = axes[1]
    sig_labels = [
        r"ProteinMPNN" + "\n" + r"($s_{\mathrm{struct}}$)",
        r"ESM-2" + "\n" + r"($s_{\mathrm{seq}}$)",
        r"Spectral entropy" + "\n" + r"(H6 $S_{\mathrm{spec}}$)",
        r"Neg. anisotropy" + "\n" + r"(H6 $-A$)",
    ]
    a120 = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "ablation_table_real_120.json").read_text(encoding="utf-8"))
    a120_pc = {r["signal"]: r["partial_scTM"] for r in a120["partial_correlations"]}
    gen_vals = [
        a120_pc["ProteinMPNN (s_struct)"],
        a120_pc["ESM-2 650M (s_seq)"],
        a120_pc["H6 Spectral Entropy"],
        a120_pc["H6 -Anisotropy"],
    ]
    nat_dg_vals = [
        feat["NATURAL_720"]["s_struct_partial_rho"],
        feat["NATURAL_720"]["s_seq_partial_rho"],
        feat["NATURAL_720"]["spec_ent_partial_rho"],
        feat["NATURAL_720"]["neg_aniso_partial_rho"],
    ]
    dn_dg_vals = [
        feat["DENOVO_720"]["s_struct_partial_rho"],
        feat["DENOVO_720"]["s_seq_partial_rho"],
        feat["DENOVO_720"]["spec_ent_partial_rho"],
        feat["DENOVO_720"]["neg_aniso_partial_rho"],
    ]
    y = np.arange(len(sig_labels))
    h = 0.25
    ax.barh(y - h, gen_vals, height=h, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label=r"Natural gen. scTM $|$ $L$")
    ax.barh(y, nat_dg_vals, height=h, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"Wet-lab $\Delta G$ natural ($n=720$)")
    ax.barh(y + h, dn_dg_vals, height=h, color=C_GREEN, edgecolor=C_DARK, linewidth=0.5, label=r"Wet-lab $\Delta G$ de novo ($n=720$)")
    ax.axvline(0.0, color=C_DARK, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(sig_labels, fontsize=7.2)
    ax.set_ylim(3.55, -1.35)
    ax.set_xlim(-0.26, 0.70)
    ax.set_xlabel(r"Length-controlled partial Spearman $\rho$")
    add_panel_label(ax, "b", x=-0.30, y=1.06)
    ax.set_title(r"Signal inversion: collapse vs. $\Delta G_{\mathrm{folding}}$", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="none", ncol=1, fontsize=6.0)

    # Panel c: Cohort 1 coverage vs AUROC (>1 kcal/mol)
    ax = axes[2]
    scatter_specs = [
        ("ProteinMPNN Only", "MPNN", C_ORANGE, "o", (-8, 8)),
        ("ESM-2 + Sanity Gate", "ESM-2+G", C_PURPLE, "^", (6, -4)),
        ("H1 Only (Rank Disagr.)", "H1 Only\n(PF1 = 0.754)", C_GREEN, "*", (-20, -24)),
        ("H6 v1 (Spectral Geom.)", "H6 v1", C_GRAY, "X", (6, -3)),
        ("He1 v1 (Global Z)", "He1 v1", C_SKY, "D", (-24, 9)),
        ("He1-Pareto-Hybrid (alpha=0.1)", "Hybrid*", C_BLUE, "P", (5, -13)),
        ("He1 v2 (Length-Stratified)", "He1 v2", C_GOLD, "s", (-14, 9)),
    ]
    for m_key, lbl, col, mk, (ox, oy) in scatter_specs:
        r = c1_by_m[m_key]
        cov = r["targets_covered"]
        auc = r["auroc_gt1"]
        sz = 115 if mk == "*" else 55
        ax.scatter([cov], [auc], color=col, marker=mk, s=sz, edgecolors=C_DARK, linewidths=0.7, zorder=4)
        ax.annotate(lbl, (cov, auc), xytext=(ox, oy), textcoords="offset points", fontsize=6.7, fontweight="bold" if "H1" in lbl else "normal")
    ax.axhline(0.50, color=C_GRAY, linestyle="--", linewidth=0.85, alpha=0.7)
    ax.set_xlabel("Domains covered (/60)")
    ax.set_ylabel(r"Wet-lab AUROC ($\Delta G > 1\ \mathrm{kcal\,mol}^{-1}$)")
    ax.set_xlim(18, 42)
    ax.set_ylim(0.41, 0.74)
    ax.grid(True, linestyle=":", alpha=0.35)
    add_panel_label(ax, "c", x=-0.16, y=1.06)
    ax.set_title("Coverage vs. stability AUROC", pad=8)

    save_fig_pair(fig, fig_dir, "fig7_megascale_wetlab")


def build_figS1_threshold_sensitivity(fig_dir: Path) -> None:
    audit = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "pooled_sensitivity_audit.json").read_text(encoding="utf-8"))
    taus = [70.0, 72.0, 74.0, 75.0, 76.0, 77.0, 77.5, 78.0, 79.0, 80.0]
    keys = [f"plddt_{t:.1f}" for t in taus]

    method_styles = [
        ("He1 Evolved (Ours)", "He1 v1 (Global Z)", C_GREEN, "-", "o", 2.3, 4.8),
        ("H6 Only (Spectral Geom.)", "H6 Only (Spectral Geom.)", C_BLUE, "--", "s", 2.0, 4.4),
        ("ESM-2 650M Only", "ESM-2 650M Only", C_GOLD, "-.", "^", 1.7, 4.2),
        ("ProteinMPNN Only", "ProteinMPNN Only", C_ORANGE, "-", "D", 1.9, 4.3),
        ("All Unfiltered", "All Unfiltered", C_GRAY, ":", "x", 1.5, 4.2),
    ]

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.55))
    fig.subplots_adjust(wspace=0.25, left=0.065, right=0.98, top=0.79, bottom=0.16)

    for panel_letter, ax, vname, title in [
        ("a", ax1, "pooled_unique11_156", "Pooled Unique-11 targets (N = 156, Top-39)"),
        ("b", ax2, "v3_clean_96", "Strict clean Dev-6 targets (N = 96, Top-24)"),
    ]:
        view = audit[vname]
        by_m = {m["method"]: m for m in view["methods"]}

        ax.axvspan(75.0, 80.0, color="#FFF3CD", alpha=0.55, zorder=0, label="ESMFold fp16 [75, 80] zone")

        for m_name, disp_lbl, col, ls, mk, lw, ms in method_styles:
            sw = by_m[m_name]["threshold_sweep"]
            vals = [sw[k] * 100.0 for k in keys]
            ax.plot(
                taus,
                vals,
                color=col,
                linestyle=ls,
                marker=mk,
                linewidth=lw,
                markersize=ms,
                label=disp_lbl,
                zorder=3,
            )

        ax.axvline(80.0, color=C_DARK, linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axvline(77.5, color=C_DARK, linestyle=":", linewidth=0.9, alpha=0.6)
        add_panel_label(ax, panel_letter, x=-0.11, y=1.05)
        ax.set_title(title, pad=8)
        ax.set_xlabel(r"ESMFold pLDDT cutoff $\tau$ ($\mathrm{scTM} > 0.80$, $\mathrm{scRMSD} < 2.0\ \mathrm{\AA}$)")
        ax.set_ylabel("Pass rate (%)")
        ax.set_xlim(69.5, 80.6)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        frac_75_80 = view["esmfold_distribution"]["frac_plddt_75_to_80"] * 100.0
        ax.text(
            77.5,
            11.0,
            f"{frac_75_80:.1f}% of designs\nfall in pLDDT [75, 80]",
            ha="center",
            va="center",
            fontsize=7.6,
            color="#7C4D00",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9E6", edgecolor="#E6C27A", lw=0.8),
        )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=7.8,
    )

    save_fig_pair(fig, fig_dir, "figS1_threshold_sensitivity")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-megascale", action="store_true")
    parser.add_argument("--only-fig2", action="store_true")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.only_fig2:
        build_fig2_ablation(FIG_DIR)
        print("Built fig2_ablation_evolution.{png,pdf}")
        return 0
    if args.only_megascale:
        build_fig7_megascale_wetlab(FIG_DIR)
        print("Built fig7_megascale_wetlab.{png,pdf}")
        return 0

    builders = [
        ("fig1_discovery_goodhart", build_fig1_discovery),
        ("fig2_ablation_evolution", build_fig2_ablation),
        ("fig3_pareto_frontier", build_fig3_pareto),
        ("fig4_three_oracle_blind24", build_fig4_three_oracle),
        ("fig5_rfdiffusion_two_oracle", build_fig5_rfdiffusion),
        ("fig6_tts_scaling", build_fig6_tts_scaling),
        ("fig7_megascale_wetlab", build_fig7_megascale_wetlab),
        ("figS1_threshold_sensitivity", build_figS1_threshold_sensitivity),
    ]
    for stem, fn in builders:
        fn(FIG_DIR)
        print(f"Built {stem}.{{png,pdf}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
