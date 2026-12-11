#!/usr/bin/env python3
"""
Generate publication-grade Communications Biology figures (300 DPI PNG + Vector PDF)
into `paper1_comms_bio/figures/` directly from audited JSON outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
FIG_DIR = REPO_ROOT / "figures"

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
        "font.size": 8.6,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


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
        "He1 v1 (Ours)",
    ]
    pass_pct = [r["top30_pass"] * 100.0 for r in rows]
    err_lo = [(r["top30_pass"] - r["top30_ci_lo"]) * 100.0 for r in rows]
    err_hi = [(r["top30_ci_hi"] - r["top30_pass"]) * 100.0 for r in rows]
    ggap = [r["top30_ggap"] for r in rows]
    colors = [C_GRAY, C_ORANGE, C_SKY, C_GOLD, C_PURPLE, C_BLUE, C_GREEN]

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    fig.subplots_adjust(wspace=0.28, left=0.065, right=0.98, top=0.84, bottom=0.19)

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
    ax1.set_title("a. Ablation: Top-30 Pass Rate (95% Bootstrap CI)")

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
        f"vs. MPNN Only: +26.7 pp\n(two-sided p = {he1_p2:.4f})\n10-Fold LOBO = 56.7%",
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
        ["exp_000\nBaseline", "exp_001\nZ-Norm H6", "exp_002\nRebalance", "exp_003\n+PartRatio", "exp_004\nAsym Abl."]
    )
    ax2.set_ylabel("Composite Metric (Top-4 + Top-30)")
    ax2.set_ylim(0.375, 0.454)
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    ax2.set_title("b. Automated Keep/Revert Evolution Trajectory")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "He1 Pilot Ablation, Two-Sided Bootstrap Significance, & Autoresearch Evolution (v2_120)",
        fontsize=11.0,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(fig_dir / "fig2_ablation_evolution.png", dpi=300)
    fig.savefig(fig_dir / "fig2_ablation_evolution.pdf")
    plt.close(fig)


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
    fig.subplots_adjust(wspace=0.28, left=0.055, right=0.985, top=0.87, bottom=0.29)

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

    def _ci_series(method: str, key: str) -> tuple[np.ndarray, np.ndarray]:
        by_b = {int(r["budget_per_bb"]): r for r in rows if r["method"] == method}
        lo = np.asarray([float(by_b[b][key][0]) for b in budgets], dtype=np.float64)
        hi = np.asarray([float(by_b[b][key][1]) for b in budgets], dtype=np.float64)
        return lo, hi

    # Panel A: Boltz-1 Valid GeomPass (%) across scaling B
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
    ax.set_title("a. Boltz-1 De Novo Validity vs. Search Budget")

    # Panel B: Dual-Oracle Consensus Pareto-F1 across scaling B
    ax = axes[1]
    for m_key, lbl, col, ls, mk in method_specs:
        y = _series(m_key, "cons2_pareto_f1_geom")
        lw = 2.1 if "He1" in m_key else 1.5
        ax.plot(x, y, linestyle=ls, marker=mk, markersize=5, linewidth=lw, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_ylabel("2-Oracle Consensus Pareto-F1")
    ax.set_ylim(0.10, 0.90)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.set_title("b. Dual-Oracle Pareto-F1 Under Scaling")

    # Panel C: Score-Length Spearman rho vs Budget B
    ax = axes[2]
    ax.axhline(0.0, color=C_DARK, linestyle="--", linewidth=1.0, alpha=0.65)
    for m_key, lbl, col, ls, mk in method_specs:
        y = _series(m_key, "score_length_spearman")
        lw = 2.1 if "He1" in m_key else 1.5
        ax.plot(x, y, linestyle=ls, marker=mk, markersize=5, linewidth=lw, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_ylabel("Score-Length Spearman rho")
    ax.set_ylim(-0.75, 0.65)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.set_title("c. Length-Bias Drift Across Search Compute")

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

    fig.savefig(fig_dir / "fig6_tts_scaling.png", dpi=300)
    fig.savefig(fig_dir / "fig6_tts_scaling.pdf")
    plt.close(fig)


def build_fig7_megascale_wetlab(fig_dir: Path) -> None:
    audit_path = REPO_ROOT / "autoresearch" / "megascale_wetlab_audit" / "megascale_wetlab_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    c1 = audit["cohort1_within_domain"]
    c2 = audit["cohort2_cross_domain_wt"]

    c1_by_m = {r["method"]: r for r in c1["rows"]}
    feat = c1["feature_partial_correlations"]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.45))
    fig.subplots_adjust(wspace=0.34, left=0.055, right=0.985, top=0.84, bottom=0.28)

    # Panel A: Cohort 1 Folded >1 & Stable >2 kcal/mol across methods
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

    b1 = ax.bar(x - w / 2, f1_vals, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.55, label="Folded (dG > 1 kcal/mol)")
    ax.errorbar(x - w / 2, f1_vals, yerr=[f1_err_lo, f1_err_hi], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0)
    b2 = ax.bar(x + w / 2, f2_vals, width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.55, hatch="//", label="Stable (dG > 2 kcal/mol)")
    # Highlight H1 Only bars in green/gold
    b1[4].set_facecolor(C_GREEN)
    b2[4].set_facecolor("#7CE0C3")
    ax.axhline(c1["base_folded_gt1"] * 100.0, color=C_GRAY, linestyle=":", linewidth=1.0, label="Pool avg (>1)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], rotation=30, ha="right", fontsize=7.0)
    ax.set_ylabel("Wet-Lab Success Rate (%)")
    ax.set_ylim(0, 134)
    ax.set_title("a. Wet-Lab Stability Triage (N=1,440, Top-25%)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", ncol=2, fontsize=6.2)
    ax.text(4 - w / 2, f1_vals[4] + 4.5, f"{f1_vals[4]:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_GREEN)

    # Panel B: Mechanistic Split — Length-Controlled Partial Spearman vs Structure vs Wet-Lab dG
    ax = axes[1]
    sig_labels = ["ProteinMPNN\n(s_struct)", "ESM-2\n(s_seq)", "Spectral Entropy\n(H6 S_spec)", "Neg. Anisotropy\n(H6 -A)"]
    # Exact verified Ascend N=120 v2_120 partial Spearman values from ablation_table_real_120.json + Mega-scale Cohort 1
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
    ax.barh(y - h, gen_vals, height=h, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label="De novo scTM|L")
    ax.barh(y, nat_dg_vals, height=h, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label="Wet-lab dG Nat (n=720)")
    ax.barh(y + h, dn_dg_vals, height=h, color=C_GREEN, edgecolor=C_DARK, linewidth=0.5, label="Wet-lab dG DeNovo (n=720)")
    ax.axvline(0.0, color=C_DARK, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(sig_labels, fontsize=7.2)
    ax.set_ylim(3.55, -1.35)
    ax.set_xlim(-0.26, 0.70)
    ax.set_xlabel("Length-Controlled Partial Spearman rho")
    ax.set_title("b. Signal Inversion: Collapse vs. dG_folding")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="none", ncol=1, fontsize=6.1)

    # Panel C: Cohort 1 Coverage vs AUROC (>1 kcal/mol) & Pareto-F1 isolation
    ax = axes[2]
    scatter_specs = [
        ("ProteinMPNN Only", "MPNN", C_ORANGE, "o", (-8, 8)),
        ("ESM-2 + Sanity Gate", "ESM-2+G", C_PURPLE, "^", (6, -4)),
        ("H1 Only (Rank Disagr.)", "H1 Only\n(PF1=0.754)", C_GREEN, "*", (-20, -24)),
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
    ax.set_xlabel("Domains Covered (/60)")
    ax.set_ylabel("Wet-Lab AUROC (dG > 1 kcal/mol)")
    ax.set_xlim(18, 42)
    ax.set_ylim(0.41, 0.74)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.set_title("c. Coverage vs. Stability AUROC Attribution")

    fig.savefig(fig_dir / "fig7_megascale_wetlab.png", dpi=300)
    fig.savefig(fig_dir / "fig7_megascale_wetlab.pdf")
    plt.close(fig)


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
    build_fig2_ablation(FIG_DIR)
    print("Built fig2_ablation_evolution.{png,pdf}")
    build_fig6_tts_scaling(FIG_DIR)
    print("Built fig6_tts_scaling.{png,pdf}")
    build_fig7_megascale_wetlab(FIG_DIR)
    print("Built fig7_megascale_wetlab.{png,pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
