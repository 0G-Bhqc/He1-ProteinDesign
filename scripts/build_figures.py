#!/usr/bin/env python3
"""
Generate all publication-grade figures (300 DPI PNG + deterministic CreationDate=None Vector PDF)
for Paper 1 packages directly from audited JSON/NPZ outputs, integrating ESM-IF1 comparators.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
REPO_ROOT = PKG_DIR if (PKG_DIR / "autoresearch").is_dir() else PKG_DIR.parent
FIG_DIR = PKG_DIR / "figures"

# Okabe-Ito colorblind-safe palette
C_GRAY = "#6C757D"
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_DARK = "#1F2937"
C_TEAL = "#0E7490"
C_CRIMSON = "#9D174D"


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
        "legend.fontsize": 7.0,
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
        x, y, letter, transform=ax.transAxes,
        fontsize=11.0, fontweight="bold", va="bottom", ha="left", color=C_DARK,
    )


def save_fig_pair(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    png_path = fig_dir / f"{stem}.png"
    pdf_path = fig_dir / f"{stem}.pdf"
    for path, kwargs in ((png_path, {"dpi": 300}), (pdf_path, {"metadata": {"CreationDate": None}})):
        for attempt in range(3):
            try:
                path.unlink(missing_ok=True)
                fig.savefig(path, **kwargs)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(0.25)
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


def build_fig1_discovery(fig_dir: Path, stem: str = "fig1_goodhart_inversion") -> None:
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

    x = np.arange(len(temp_vals))
    bars = ax1.bar(
        x - 0.17, pass_rates, width=0.34, yerr=pass_se, capsize=3.8,
        color=C_BLUE, edgecolor=C_DARK, linewidth=0.85, label="ESMFold Pass@80 (%)",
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
        ax1.text(b.get_x() + b.get_width() / 2, v + se + y_off, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=C_BLUE, fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.errorbar(
        x + 0.17, mpnn_means, yerr=mpnn_se, marker="o", markersize=6.2,
        linewidth=2.0, capsize=3.8, color=C_ORANGE, label=r"ProteinMPNN log-likelihood ($s_{\mathrm{struct}}$)",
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
        xy=(0.22, 46.8), xytext=(1.18, 54.0),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2, connectionstyle="arc3,rad=0.10"),
        fontsize=7.6, color=C_DARK, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.8),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.94, fontsize=7.1)

    corrs = audit["partial_correlations"]
    labels = [
        "ProteinMPNN\n" + r"($s_{\mathrm{struct}}$)",
        "ESM-2 650M\n" + r"($s_{\mathrm{seq}}$)",
        "Sequence Shannon\nentropy",
        "RC disagreement\n" + r"($-|z_{\mathrm{struct}} - z_{\mathrm{seq}}|$)",
        "SG spectral\n" + r"entropy ($S_{\mathrm{spec}}$)",
        "SG negative\n" + r"anisotropy ($-A$)",
    ]
    order_map = {
        "ProteinMPNN (s_struct)": 0, "ESM-2 650M (s_seq)": 1,
        "Seq Shannon Entropy": 2, "He1 Disagreement (-|zs-zq|)": 3,
        "H6 Spectral Entropy": 4, "H6 -Anisotropy": 5,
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

    save_fig_pair(fig, fig_dir, stem)


def build_ext_fig1_ablation(fig_dir: Path, stem: str = "ext_fig1_component_ablation") -> None:
    exp_dir = REPO_ROOT / "autoresearch" / "real_npu_experiment"
    audit = json.loads((exp_dir / "ablation_table_real_120.json").read_text(encoding="utf-8"))
    pooled = json.loads((exp_dir / "pooled_sensitivity_audit.json").read_text(encoding="utf-8"))
    if1_audit = json.loads((REPO_ROOT / "autoresearch" / "esm_if1_baseline" / "esm_if1_comparator_audit.json").read_text(encoding="utf-8"))
    if1_v2 = {r["method"]: r for r in if1_audit["v2_120"]}
    he1_p2 = next(m["key_thresholds"]["plddt_80.0"]["p_two_sided"] for m in pooled["v2_120"]["methods"] if "He1" in m["method"])

    rows = list(audit["ablation"])
    if1_only = if1_v2["ESM-IF1 Only"]
    if1_xf = if1_v2["He1-CrossFam v1 (IF1+ESM2)"]

    short_names = ["All-120", "MPNN Only", "ESM-2 Only", "IF1 Only", "Uncal. Mean", "RC Only", "SG Only", "He1-Global", "He1 (IF1)"]
    pass_pct = [
        rows[0]["top30_pass"] * 100.0, rows[1]["top30_pass"] * 100.0, rows[2]["top30_pass"] * 100.0,
        if1_only["pass_80"] * 100.0,
        rows[3]["top30_pass"] * 100.0, rows[4]["top30_pass"] * 100.0, rows[5]["top30_pass"] * 100.0,
        rows[6]["top30_pass"] * 100.0, if1_xf["pass_80"] * 100.0,
    ]
    err_lo = [
        (rows[0]["top30_pass"] - rows[0]["top30_ci_lo"]) * 100.0,
        (rows[1]["top30_pass"] - rows[1]["top30_ci_lo"]) * 100.0,
        (rows[2]["top30_pass"] - rows[2]["top30_ci_lo"]) * 100.0,
        (if1_only["pass_80"] - if1_only["ci80_lo"]) * 100.0,
        (rows[3]["top30_pass"] - rows[3]["top30_ci_lo"]) * 100.0,
        (rows[4]["top30_pass"] - rows[4]["top30_ci_lo"]) * 100.0,
        (rows[5]["top30_pass"] - rows[5]["top30_ci_lo"]) * 100.0,
        (rows[6]["top30_pass"] - rows[6]["top30_ci_lo"]) * 100.0,
        (if1_xf["pass_80"] - if1_xf["ci80_lo"]) * 100.0,
    ]
    err_hi = [
        (rows[0]["top30_ci_hi"] - rows[0]["top30_pass"]) * 100.0,
        (rows[1]["top30_ci_hi"] - rows[1]["top30_pass"]) * 100.0,
        (rows[2]["top30_ci_hi"] - rows[2]["top30_pass"]) * 100.0,
        (if1_only["ci80_hi"] - if1_only["pass_80"]) * 100.0,
        (rows[3]["top30_ci_hi"] - rows[3]["top30_pass"]) * 100.0,
        (rows[4]["top30_ci_hi"] - rows[4]["top30_pass"]) * 100.0,
        (rows[5]["top30_ci_hi"] - rows[5]["top30_pass"]) * 100.0,
        (rows[6]["top30_ci_hi"] - rows[6]["top30_pass"]) * 100.0,
        (if1_xf["ci80_hi"] - if1_xf["pass_80"]) * 100.0,
    ]
    ggap = [
        rows[0]["top30_ggap"], rows[1]["top30_ggap"], rows[2]["top30_ggap"],
        if1_only["goodhart_gap_vs_mpnn75"],
        rows[3]["top30_ggap"], rows[4]["top30_ggap"], rows[5]["top30_ggap"],
        rows[6]["top30_ggap"], if1_xf["goodhart_gap_vs_mpnn75"],
    ]
    colors = [C_GRAY, C_ORANGE, C_SKY, C_TEAL, C_GOLD, C_PURPLE, C_BLUE, C_GREEN, C_CRIMSON]

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.75))
    fig.subplots_adjust(wspace=0.28, left=0.065, right=0.985, top=0.88, bottom=0.21)

    x = np.arange(len(short_names))
    bars = ax1.bar(x, pass_pct, yerr=[err_lo, err_hi], capsize=3.2, color=colors, edgecolor=C_DARK, linewidth=0.8, width=0.62)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=26, ha="right", fontsize=7.4)
    ax1.set_ylabel("Global Top-30 ESMFold Pass@80 (%)")
    ax1.set_ylim(0, 102)
    ax1.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax1, "a", x=-0.12, y=1.06)
    ax1.set_title("Component ablation & cross-family ESM-IF1 comparison", pad=8)

    for i, (b, pct, hi, g) in enumerate(zip(bars, pass_pct, err_hi, ggap)):
        tag = "*" if i == 7 else ""
        ax1.text(b.get_x() + b.get_width() / 2, pct + hi + 1.8, f"{pct:.1f}%{tag}\n({g:+.2f})", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if i in (7, 8) else "normal", color=C_DARK)

    ax1.annotate(
        f"He1-Global vs. MPNN: +26.7 pp ($P={he1_p2:.4f}$)\nCross-family IF1 rescue: 23.3% -> 60.0%",
        xy=(7.0, 86.0), xytext=(0.15, 89.0), va="center",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.25),
        fontsize=7.3, color=C_DARK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_GREEN, lw=0.85),
    )

    # Panel b: Anti-Goodhart separation (Goodhart gap vs. Top-30 Pass@80)
    plddts = [
        rows[0]["top30_pLDDT"], rows[1]["top30_pLDDT"], rows[2]["top30_pLDDT"],
        if1_only["mean_pLDDT"], rows[3]["top30_pLDDT"], rows[4]["top30_pLDDT"],
        rows[5]["top30_pLDDT"], rows[6]["top30_pLDDT"], if1_xf["mean_pLDDT"],
    ]
    ax2.set_xlim(-0.46, 0.84)
    ax2.set_ylim(16, 72)
    ax2.axvspan(-0.46, 0.0, ymin=(50.0 - 16.0) / (72.0 - 16.0), ymax=1.0, color="#ECFDF5", alpha=0.65, zorder=0)
    ax2.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=0.95, zorder=1)
    ax2.text(-0.435, 70.2, "Anti-Goodhart regime\n(GG < 0, Pass@80 >= 50%)", fontsize=6.8, color="#065F46", fontweight="bold", va="top", ha="left")
    offsets_b = {
        "All-120": (-6, -12, "right"),
        "MPNN Only": (-7, 4, "right"),
        "ESM-2 Only": (7, 5, "left"),
        "IF1 Only": (7, -6, "left"),
        "Uncal. Mean": (7, -4, "left"),
        "RC Only": (7, 4, "left"),
        "SG Only": (8, -6, "left"),
        "He1-Global": (8, -11, "left"),
        "He1 (IF1)": (8, 3, "left"),
    }
    for i, (nm, g, pct, col, pld) in enumerate(zip(short_names, ggap, pass_pct, colors, plddts)):
        is_he1 = i in (7, 8)
        ax2.scatter(
            g, pct, s=140 if is_he1 else 62, marker="*" if is_he1 else "o",
            color=col, edgecolor=C_DARK, linewidth=0.8, zorder=5,
        )
        ox, oy, ha = offsets_b[nm]
        lbl = f"{nm} ({pld:.1f})" if is_he1 else nm
        ax2.annotate(
            lbl, (g, pct), xytext=(ox, oy), textcoords="offset points", ha=ha,
            fontsize=7.1 if is_he1 else 6.8, fontweight="bold" if is_he1 else "normal",
            color=C_DARK, zorder=6,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.8),
        )

    ax2.set_xlabel(r"Goodhart gap (Top-25% proxy $-$ Pass@80)")
    ax2.set_ylabel("Global Top-30 ESMFold Pass@80 (%)")
    ax2.grid(True, linestyle=":", alpha=0.35)
    add_panel_label(ax2, "b", x=-0.14, y=1.06)
    ax2.set_title("Anti-Goodhart enrichment (pLDDT in parens.)", pad=8)

    save_fig_pair(fig, fig_dir, stem)


def build_fig2_pareto(fig_dir: Path, stem: str = "fig2_pareto_frontier") -> None:
    pareto = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "pareto_hybrid_audit.json").read_text(encoding="utf-8"))
    if1_audit = json.loads((REPO_ROOT / "autoresearch" / "esm_if1_baseline" / "esm_if1_comparator_audit.json").read_text(encoding="utf-8"))
    if1_b24 = {r["method"]: r for r in if1_audit["blind24"]}
    dev_rows = pareto["dev_results"]
    blind_rows = pareto["blind_results"]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.4))
    fig.subplots_adjust(wspace=0.31, left=0.06, right=0.988, top=0.84, bottom=0.22)

    def _plot_panel(ax, rows, panel_letter, title, xlabel, offsets, xlim, ylim, show_if1=False):
        hyb = [r for r in rows if r["family"] == "hybrid"]
        res = [r for r in rows if r["family"] in ("resid", "resid_cap")]
        cap = [r for r in rows if r["family"] == "v1_cap"]
        base_m = [r for r in rows if r["family"] == "baseline"]

        if hyb:
            ax.plot([r["targets_covered"] for r in hyb], [r["pass_80"] * 100.0 for r in hyb], "-o", color=C_SKY, linewidth=1.4, markersize=3.8, label=r"He1-Hybrid ($\alpha \in [0, 1]$)", zorder=3)
        if res:
            ax.scatter([r["targets_covered"] for r in res], [r["pass_80"] * 100.0 for r in res], marker="D", s=34, color=C_PURPLE, edgecolor=C_DARK, linewidths=0.7, zorder=4, label="He1-Resid / Cap")
        if cap:
            ax.plot([r["targets_covered"] for r in cap], [r["pass_80"] * 100.0 for r in cap], "--s", color=C_GREEN, linewidth=1.4, markersize=4.2, label=r"He1-Global-Cap ($m$)", zorder=5)
        for r in base_m:
            if not r["gate"]:
                continue
            col = C_GRAY if "MPNN" in r["method"] else C_BLUE
            mk = "*" if "He1 v1" in r["method"] else ("^" if "He1 v2" in r["method"] else "X")
            sz = 105 if mk == "*" else 60
            disp_m = r["method"].replace("He1 v1 (Global Z)", "He1-Global").replace("He1 v2 (Length-Stratified)", "He1-Stratified")
            ax.scatter([r["targets_covered"]], [r["pass_80"] * 100.0], marker=mk, s=sz, color=col, edgecolor=C_DARK, linewidths=0.7, zorder=6, label=disp_m)

        if show_if1:
            if1_g = if1_b24["ESM-IF1 + Sanity Gate"]
            if1_h = if1_b24["He1-CrossFam v1 (IF1+ESM2)"]
            ax.scatter([if1_g["targets_covered"]], [if1_g["pass_80"] * 100.0], marker="v", s=58, color=C_TEAL, edgecolor=C_DARK, linewidths=0.7, zorder=6, label="ESM-IF1+Gate")
            ax.scatter([if1_h["targets_covered"]], [if1_h["pass_80"] * 100.0], marker="P", s=68, color=C_CRIMSON, edgecolor=C_DARK, linewidths=0.7, zorder=6, label="He1-CrossFam (IF1+E2)")
            ax.annotate("IF1+G", (if1_g["targets_covered"], if1_g["pass_80"] * 100.0), xytext=(5, -5), textcoords="offset points", ha="left", fontsize=6.1, fontweight="bold", color=C_TEAL, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=7)
            ax.annotate("IF1+E2 He1", (if1_h["targets_covered"], if1_h["pass_80"] * 100.0), xytext=(-6, -3), textcoords="offset points", ha="right", fontsize=6.1, fontweight="bold", color=C_CRIMSON, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=7)

        frontier = set(compute_pareto_frontier([r for r in rows if r.get("family") != "dev_frozen"]))
        f_pts = sorted([r for r in rows if r["method"] in frontier], key=lambda x: (x["targets_covered"], -x["pass_80"]))
        if len(f_pts) >= 2:
            ax.plot([r["targets_covered"] for r in f_pts], [r["pass_80"] * 100.0 for r in f_pts], color=C_ORANGE, linewidth=1.9, linestyle="-", alpha=0.88, label="MPNN-He1 Pareto", zorder=2)
        for r in f_pts:
            m = r["method"]
            if m not in offsets:
                continue
            dx, dy, ha = offsets[m]
            lbl = m.replace("He1-v1-Cap", "Global-Cap").replace("He1 v1 (Global Z)", "He1-Global").replace("He1-", "").replace("alpha=", r"$\alpha$=").replace("(m=", r"($m$=")
            ax.annotate(lbl, (r["targets_covered"], r["pass_80"] * 100.0), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6.4, fontweight="bold", color=C_DARK, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=7)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        add_panel_label(ax, panel_letter, x=-0.16, y=1.06)
        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ESMFold Pass@80 (%)")
        ax.grid(True, linestyle="--", alpha=0.3)

    _plot_panel(
        axes[0], dev_rows, "a", "Calibration-11 CV (N = 156)", "Targets covered (/11)",
        {"He1-Hybrid(alpha=0.1)": (5, 3, "left"), "He1-Hybrid(alpha=0.4)": (5, 3, "left"), "He1-Hybrid(alpha=0.5)": (5, 4, "left"), "He1-Hybrid(alpha=0.8)": (5, 2, "left")},
        xlim=(5.5, 12.8), ylim=(23.0, 56.5),
    )
    _plot_panel(
        axes[1], blind_rows, "b", "Blind-24 generalization & ESM-IF1", "Targets covered (/24)",
        {"He1 v1 (Global Z)": (-5, 4, "right"), "He1-v1-Cap(m=8)": (5, 2, "left"), "He1-Hybrid(alpha=0.4)": (5, 2, "left"), "He1-Hybrid(alpha=0.5)": (-6, -11, "right")},
        xlim=(12.3, 22.8), ylim=(44.5, 72.0), show_if1=True,
    )
    axes[1].legend(loc="lower left", fontsize=5.3, frameon=True, edgecolor="#E5E7EB", labelspacing=0.18, ncol=1)

    key_rows_spec = [
        ("MPNN", next(r for r in blind_rows if r["method"] == "ProteinMPNN Only"), C_GRAY),
        ("IF1+G", if1_b24["ESM-IF1 + Sanity Gate"], C_TEAL),
        ("He1-G", next(r for r in blind_rows if r["method"] == "He1 v1 (Global Z)"), C_BLUE),
        ("Hybrid*", next(r for r in blind_rows if r["method"] == "He1-Pareto-Hybrid (Dev Frozen)"), C_SKY),
        ("IF1-He1", if1_b24["He1-CrossFam v1 (IF1+ESM2)"], C_CRIMSON),
        ("Cap*", next(r for r in blind_rows if r["method"] == "He1-Pareto-Cap (Dev Frozen)"), C_GREEN),
        ("He1-S", next(r for r in blind_rows if r["method"] == "He1 v2 (Length-Stratified)"), C_ORANGE),
    ]
    short = [k for k, _, _ in key_rows_spec]
    cols = [c for _, _, c in key_rows_spec]
    p80_v = [r["pass_80"] * 100.0 for _, r, _ in key_rows_spec]
    cov_v = [r["coverage_frac"] * 100.0 for _, r, _ in key_rows_spec]

    x = np.arange(len(key_rows_spec))
    w = 0.37
    b1 = axes[2].bar(x - w / 2, p80_v, width=w, color=cols, edgecolor=C_DARK, linewidth=0.6, label="Pass@80 (%)")
    b2 = axes[2].bar(x + w / 2, cov_v, width=w, color=cols, alpha=0.45, hatch="//", edgecolor=C_DARK, linewidth=0.6, label="Coverage (%)")
    for b, v in list(zip(b1, p80_v)) + list(zip(b2, cov_v)):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.3)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, rotation=22, ha="right", fontsize=7.2)
    axes[2].set_ylim(0, 114)
    axes[2].set_ylabel("Percentage (%)")
    add_panel_label(axes[2], "c", x=-0.16, y=1.06)
    axes[2].set_title("Blind-24 transfer & ESM-IF1 comparator", pad=8)
    axes[2].legend(loc="upper right", fontsize=6.2, frameon=True, edgecolor="#E5E7EB", ncol=2)
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    save_fig_pair(fig, fig_dir, stem)


def build_fig3_three_oracle(fig_dir: Path, stem: str = "fig3_three_oracle_blind24") -> None:
    report = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "three_oracle_test24_audit.json").read_text(encoding="utf-8"))
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25))
    fig.subplots_adjust(wspace=0.35, left=0.06, right=0.955, top=0.84, bottom=0.23)

    rows = report["methods"]
    names = [
        r["method"].replace(" (Dev Frozen)", "*").replace("He1 v1 (Global Z)", "He1-Global").replace("He1 v2 (Length-Stratified)", "He1-Strat").replace("ProteinMPNN Only", "MPNN Only").replace("He1-Pareto-", "")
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
    axes[0].set_ylim(0, 126)
    axes[0].set_ylabel("Pass rate (%)")
    add_panel_label(ax=axes[0], letter="a", x=-0.16, y=1.06)
    axes[0].set_title("Chai-1 and 3-oracle consensus (N = 205)", pad=8)
    axes[0].legend(loc="upper right", ncol=2, fontsize=6.1, frameon=True, edgecolor="#E5E7EB")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    axes[1].scatter([r["targets_covered"] for r in rows], [r["consensus_3oracle_pass_80"] * 100 for r in rows], s=66, c=cols, edgecolor=C_DARK, linewidths=0.7, zorder=4)
    ann_offsets = {"MPNN Only": (5, 4, "left"), "He1-Global": (5, 2, "left"), "Hybrid*": (5, 3, "left"), "Cap*": (5, -9, "left"), "Resid*": (-5, 4, "right"), "He1-Strat": (-5, 5, "right")}
    for r, nm in zip(rows, names):
        dx, dy, ha = ann_offsets.get(nm, (5, 4, "left"))
        axes[1].annotate(nm, (r["targets_covered"], r["consensus_3oracle_pass_80"] * 100), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=6.8, fontweight="bold", color=C_DARK)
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
            axes[2].text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7.6, color="white" if mat[i, j] > 0.55 else C_DARK, fontweight="bold")
    add_panel_label(axes[2], "c", x=-0.16, y=1.06)
    axes[2].set_title("Cross-oracle scTM concordance", pad=8)
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label(r"Spearman $\rho$", fontsize=7.6)

    save_fig_pair(fig, fig_dir, stem)


def build_fig4_rfdiffusion(fig_dir: Path, stem: str = "fig4_rfdiffusion_two_oracle") -> None:
    report = json.loads((REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "rfdiffusion_ablation_audit_full.json").read_text(encoding="utf-8"))
    boltz_report = json.loads((REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "rfdiffusion_k60_two_oracle_audit.json").read_text(encoding="utf-8"))
    if1_audit = json.loads((REPO_ROOT / "autoresearch" / "esm_if1_baseline" / "esm_if1_comparator_audit.json").read_text(encoding="utf-8"))
    by_name = {r["method"]: r for r in report["rows"]}
    by_name_b = {r["method"]: r for r in boltz_report["rows"]}
    by_if1 = {r["method"]: r for r in if1_audit["rfdiffusion_k60"]}

    specs = [
        ("MPNN Only", "ProteinMPNN Only", C_GRAY, False),
        ("IF1 Only", "ESM-IF1 Only", C_TEAL, True),
        ("ESM-2 Only", "ESM-2 650M Only", C_SKY, False),
        ("MPNN+Gate", "MPNN + Sanity Gate", "#9CA3AF", False),
        ("IF1+Gate", "ESM-IF1 + Sanity Gate", C_CRIMSON, True),
        ("ESM-2+Gate", "ESM-2 + Sanity Gate", "#7DD3FC", False),
        ("He1-Global", "He1 v1 (Global Z)", C_BLUE, False),
        ("Hybrid*", "He1-Pareto-Hybrid (alpha=0.1)", C_GREEN, False),
        ("He1-Stratified", "He1 v2 (Length-Stratified)", C_ORANGE, False),
    ]

    stats = []
    for short_lbl, full_name, col, is_if1 in specs:
        if is_if1:
            r = by_if1[full_name]
            stats.append({
                "label": short_lbl, "color": col, "is_if1": True,
                "esm_vgeom": r["valid_geom_pass"] * 100.0,
                "blz_vgeom": None, "blz_vp80": None,
                "cov": int(r["targets_covered"]), "n_bb": int(r["n_targets_total"]),
                "gate": bool(r["gate"] and r["targets_covered"] >= 45),
                "esm_vp80": r["valid_pass_80"] * 100.0,
            })
        else:
            r = by_name[full_name]
            rb = by_name_b[full_name]
            stats.append({
                "label": short_lbl, "color": col, "is_if1": False,
                "esm_vgeom": r["valid_geom_pass"] * 100.0,
                "blz_vgeom": rb["boltz_valid_geom_pass"] * 100.0,
                "blz_vp80": rb["boltz_valid_pass_80"] * 100.0,
                "cov": int(r["targets_covered"]), "n_bb": int(r["num_backbones"]),
                "gate": bool(r["joint_gate_pass"]),
                "len_alloc": r["len_allocation"],
            })

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45))
    fig.subplots_adjust(wspace=0.31, left=0.055, right=0.988, top=0.84, bottom=0.24)

    x = np.arange(len(stats))
    w = 0.38
    # Panel a: ESMFold + Boltz-1 Valid GeomPass (note IF1 shows exact ESMFold bar; Boltz evaluated on overlap only)
    for idx_s, s in enumerate(stats):
        if s["is_if1"]:
            axes[0].bar(x[idx_s], s["esm_vgeom"], width=w * 1.4, color=s["color"], edgecolor=C_DARK, linewidth=0.6, label="ESMFold (IF1)" if idx_s == 1 else None)
            axes[0].text(x[idx_s], s["esm_vgeom"] + 1.5, f"{s['esm_vgeom']:.0f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
            top_y = s["esm_vgeom"] + 10.5
        else:
            b1 = axes[0].bar(x[idx_s] - w / 2, s["esm_vgeom"], width=w, color=s["color"], edgecolor=C_DARK, linewidth=0.6, label="ESMFold" if idx_s == 0 else None)
            b2 = axes[0].bar(x[idx_s] + w / 2, s["blz_vgeom"], width=w, color=s["color"], alpha=0.55, hatch="//", edgecolor=C_DARK, linewidth=0.6, label="Boltz-1" if idx_s == 0 else None)
            axes[0].text(x[idx_s] - w / 2, s["esm_vgeom"] + 1.3, f"{s['esm_vgeom']:.0f}", ha="center", va="bottom", fontsize=5.3)
            axes[0].text(x[idx_s] + w / 2, s["blz_vgeom"] + 1.3, f"{s['blz_vgeom']:.0f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
            top_y = max(s["esm_vgeom"], s["blz_vgeom"]) + 10.2
        badge = "PASS" if s["gate"] else "FAIL"
        badge_col = C_GREEN if s["gate"] else "#B91C1C"
        axes[0].text(x[idx_s], top_y, badge, ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=badge_col)

    axes[0].annotate(
        "Un-gated IF1 collapses (30%)\n57.9% fail sequence sanity;\nHe1-Stratified #1 Boltz 85.4%",
        xy=(1.0, 46.0), xytext=(-0.15, 118.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
        fontsize=5.8, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF7ED", ec=C_ORANGE, lw=0.7),
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s["label"] for s in stats], rotation=26, ha="right", fontsize=6.7)
    axes[0].set_ylim(0, 152.0)
    axes[0].set_ylabel("Valid GeomPass (%)")
    add_panel_label(axes[0], "a", x=-0.15, y=1.06)
    axes[0].set_title("ESMFold & Boltz-1 valid GeomPass", pad=8)
    axes[0].legend(loc="upper right", fontsize=5.8, frameon=True, edgecolor="#E5E7EB")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    # Panel b: Coverage (/60) & Boltz-1 Valid Pass@80 (for the 7 full-Boltz methods)
    full7 = [s for s in stats if not s["is_if1"]]
    x7 = np.arange(len(full7))
    cols7 = [s["color"] for s in full7]
    cov_pct = [s["cov"] / float(s["n_bb"]) * 100.0 for s in full7]
    bp80_vals = [s["blz_vp80"] for s in full7]
    bc = axes[1].bar(x7 - w / 2, cov_pct, width=w, color=cols7, edgecolor=C_DARK, linewidth=0.6, label="Cov (/60)")
    bp = axes[1].bar(x7 + w / 2, bp80_vals, width=w, color=cols7, alpha=0.45, hatch="//", edgecolor=C_DARK, linewidth=0.6, label="Boltz Valid@80")
    axes[1].axhline(45.0 / 60.0 * 100.0, color=C_DARK, linestyle=":", linewidth=0.9, zorder=2, label="Gate (45/60)")
    for b, s in zip(bc, full7):
        axes[1].text(
            b.get_x() + b.get_width() / 2 - 0.02,
            s["cov"] / float(s["n_bb"]) * 100.0 + 1.6,
            f"{s['cov']}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold",
            zorder=5,
            bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
        )
    for b, s in zip(bp, full7):
        axes[1].text(
            b.get_x() + b.get_width() / 2 + 0.02,
            s["blz_vp80"] + 1.6,
            f"{s['blz_vp80']:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.4,
            zorder=5,
            bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
        )
    axes[1].set_xticks(x7)
    axes[1].set_xticklabels([s["label"] for s in full7], rotation=24, ha="right", fontsize=6.9)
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
    alloc_esm2 = [int(by_name["ESM-2 650M Only"]["len_allocation"][str(L)]) for L in lengths_vals]
    alloc_v1 = [int(by_name["He1 v1 (Global Z)"]["len_allocation"][str(L)]) for L in lengths_vals]
    alloc_v2 = [int(by_name["He1 v2 (Length-Stratified)"]["len_allocation"][str(L)]) for L in lengths_vals]

    axes[2].bar(lx - bw, alloc_esm2, width=bw, color=C_SKY, edgecolor=C_DARK, linewidth=0.5, label="ESM-2 (short skew)")
    axes[2].bar(lx, alloc_v1, width=bw, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"He1-Global ($\rho = +0.39$)")
    axes[2].bar(lx + bw, alloc_v2, width=bw, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label=r"He1-Stratified ($\rho = 0.00$)")
    axes[2].axhline(40.0, color=C_DARK, linestyle="--", linewidth=0.85, label="Uniform (40/240)")
    axes[2].set_xticks(lx)
    axes[2].set_xticklabels([rf"$L={L}$" for L in lengths_vals], fontsize=7.2)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Selected in Top-240")
    add_panel_label(axes[2], "c", x=-0.16, y=1.06)
    axes[2].set_title("Length allocation (Top-240)", pad=8)
    axes[2].legend(loc="upper right", fontsize=6.1, frameon=True)
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    save_fig_pair(fig, fig_dir, stem)


def build_fig5_tts_scaling(fig_dir: Path, stem: str = "fig5_tts_scaling") -> None:
    audit = json.loads((REPO_ROOT / "autoresearch" / "tts_scaling_ablation" / "tts_scaling_audit.json").read_text(encoding="utf-8"))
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
        ("He1 v1 (Global Z)", "He1-Global", C_SKY, "-", "D"),
        ("He1-Pareto-Hybrid (alpha=0.1)", "He1-Hybrid*", C_BLUE, "-", "P"),
        ("He1 v2 (Length-Stratified)", "He1-Stratified", C_GREEN, "-", "o"),
    ]

    def _series(method: str, key: str) -> np.ndarray:
        by_b = {int(r["budget_per_bb"]): r for r in rows if r["method"] == method}
        return np.asarray([float(by_b[b][key]) for b in budgets], dtype=np.float64)

    def _ci_series(method: str, key: str) -> Tuple[np.ndarray, np.ndarray]:
        by_b = {int(r["budget_per_bb"]): r for r in rows if r["method"] == method}
        return np.asarray([float(by_b[b][key][0]) for b in budgets]), np.asarray([float(by_b[b][key][1]) for b in budgets])

    legend_handles, legend_labels = [], []
    ax = axes[0]
    for m_key, lbl, col, ls, mk in method_specs:
        y = _series(m_key, "boltz_valid_geom_pass") * 100.0
        (lh,) = ax.plot(x, y, linestyle=ls, marker=mk, markersize=5, linewidth=2.1 if "He1" in m_key else 1.5, color=col, label=lbl)
        legend_handles.append(lh)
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

    ax = axes[1]
    for m_key, lbl, col, ls, mk in method_specs:
        ax.plot(x, _series(m_key, "cons2_pareto_f1_geom"), linestyle=ls, marker=mk, markersize=5, linewidth=2.1 if "He1" in m_key else 1.5, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_ylabel("2-Oracle consensus Pareto-F1")
    ax.set_ylim(0.10, 0.90)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax, "b", x=-0.16, y=1.06)
    ax.set_title("Dual-oracle consensus Pareto-F1", pad=8)

    ax = axes[2]
    ax.axhline(0.0, color=C_DARK, linestyle="--", linewidth=1.0, alpha=0.65)
    for m_key, lbl, col, ls, mk in method_specs:
        ax.plot(x, _series(m_key, "score_length_spearman"), linestyle=ls, marker=mk, markersize=5, linewidth=2.1 if "He1" in m_key else 1.5, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_ylabel(r"Score–length Spearman $\rho$")
    ax.set_ylim(-0.75, 0.65)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    add_panel_label(ax, "c", x=-0.16, y=1.06)
    ax.set_title("Length-bias drift across budgets", pad=8)

    fig.legend(legend_handles, legend_labels, loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=7, frameon=True, facecolor="#F9FAFB", edgecolor="#E5E7EB", fontsize=7.3, columnspacing=1.1, handlelength=2.0)
    save_fig_pair(fig, fig_dir, stem)


def build_fig6_megascale_wetlab(fig_dir: Path, stem: str = "fig6_megascale_wetlab") -> None:
    audit = json.loads((REPO_ROOT / "autoresearch" / "megascale_wetlab_audit" / "megascale_wetlab_audit.json").read_text(encoding="utf-8"))
    if1_audit = json.loads((REPO_ROOT / "autoresearch" / "esm_if1_baseline" / "esm_if1_comparator_audit.json").read_text(encoding="utf-8"))
    c1 = audit["cohort1_within_domain"]
    c1_by_m = {r["method"]: r for r in c1["rows"]}
    for r in if1_audit["megascale_cohort1"]:
        c1_by_m[r["method"]] = r
    feat = c1["feature_partial_correlations"]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    fig.subplots_adjust(wspace=0.36, left=0.055, right=0.985, top=0.83, bottom=0.28)

    # Panel a: Include ESM-IF1 Only, H1(IF1+ESM2), He1-CrossFam alongside MPNN/H1/He1
    ax = axes[0]
    order = [
        ("ProteinMPNN Only", "MPNN"),
        ("ESM-IF1 Only", "IF1 Only"),
        ("ESM-2 650M Only", "ESM-2"),
        ("MPNN + Sanity Gate", "MPNN+G"),
        ("H1 Only (Rank Disagr.)", "RC (MPNN)"),
        ("H1 (ESM-IF1 + ESM-2)", "RC (IF1)"),
        ("H6 v1 (Spectral Geom.)", "SG-Global"),
        ("He1 v1 (Global Z)", "He1-Global"),
        ("He1-CrossFam v1 (IF1+ESM2)", "He1 (IF1)"),
        ("He1 v2 (Length-Stratified)", "He1-Strat"),
    ]
    x = np.arange(len(order))
    w = 0.38
    f1_vals = [c1_by_m[k]["folded_gt1_rate"] * 100.0 for k, _ in order]
    f1_err_lo = [c1_by_m[k]["folded_gt1_rate"] * 100.0 - c1_by_m[k]["folded_gt1_ci"][0] * 100.0 for k, _ in order]
    f1_err_hi = [c1_by_m[k]["folded_gt1_ci"][1] * 100.0 - c1_by_m[k]["folded_gt1_rate"] * 100.0 for k, _ in order]
    f2_vals = [c1_by_m[k]["folded_gt2_rate"] * 100.0 for k, _ in order]

    b1 = ax.bar(x - w / 2, f1_vals, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"Folded ($\Delta G > 1\ \mathrm{kcal\,mol}^{-1}$)")
    ax.errorbar(x - w / 2, f1_vals, yerr=[f1_err_lo, f1_err_hi], fmt="none", ecolor=C_DARK, elinewidth=0.85, capsize=1.8)
    b2 = ax.bar(x + w / 2, f2_vals, width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.5, hatch="//", label=r"Stable ($\Delta G > 2\ \mathrm{kcal\,mol}^{-1}$)")
    for idx_h in (4, 5):
        b1[idx_h].set_facecolor(C_GREEN)
        b2[idx_h].set_facecolor("#7CE0C3")
    b1[1].set_facecolor(C_TEAL)
    b2[1].set_facecolor("#67E8F9")
    b1[8].set_facecolor(C_CRIMSON)
    b2[8].set_facecolor("#F9A8D4")

    ax.axhline(c1["base_folded_gt1"] * 100.0, color=C_GRAY, linestyle=":", linewidth=1.0, label="Pool baseline (>1)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], rotation=32, ha="right", fontsize=6.7)
    ax.set_ylabel("Wet-lab success rate (%)")
    ax.set_ylim(0, 142)
    add_panel_label(ax, "a", x=-0.16, y=1.06)
    ax.set_title("Wet-lab stability triage (N = 1,440)", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", ncol=1, fontsize=5.8)
    ax.text(4 - w / 2 - 0.10, f1_vals[4] + 4.8, f"{f1_vals[4]:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_GREEN)
    ax.text(5 - w / 2 + 0.14, f1_vals[5] + 4.8, f"{f1_vals[5]:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_GREEN)

    # Panel b: Mechanistic split
    ax = axes[1]
    sig_labels = [
        r"ProteinMPNN" + "\n" + r"($s_{\mathrm{struct}}$)",
        r"ESM-2" + "\n" + r"($s_{\mathrm{seq}}$)",
        r"Spectral entropy" + "\n" + r"(SG $S_{\mathrm{spec}}$)",
        r"Neg. anisotropy" + "\n" + r"(SG $-A$)",
    ]
    a120 = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "ablation_table_real_120.json").read_text(encoding="utf-8"))
    a120_pc = {r["signal"]: r["partial_scTM"] for r in a120["partial_correlations"]}
    gen_vals = [a120_pc["ProteinMPNN (s_struct)"], a120_pc["ESM-2 650M (s_seq)"], a120_pc["H6 Spectral Entropy"], a120_pc["H6 -Anisotropy"]]
    nat_dg_vals = [feat["NATURAL_720"]["s_struct_partial_rho"], feat["NATURAL_720"]["s_seq_partial_rho"], feat["NATURAL_720"]["spec_ent_partial_rho"], feat["NATURAL_720"]["neg_aniso_partial_rho"]]
    dn_dg_vals = [feat["DENOVO_720"]["s_struct_partial_rho"], feat["DENOVO_720"]["s_seq_partial_rho"], feat["DENOVO_720"]["spec_ent_partial_rho"], feat["DENOVO_720"]["neg_aniso_partial_rho"]]
    y = np.arange(len(sig_labels))
    h = 0.25
    ax.barh(y - h, gen_vals, height=h, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.5, label=r"Natural gen. scTM $|$ $L$")
    ax.barh(y, nat_dg_vals, height=h, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"Wet-lab $\Delta G$ natural ($n=720$)")
    ax.barh(y + h, dn_dg_vals, height=h, color=C_GREEN, edgecolor=C_DARK, linewidth=0.5, label=r"Wet-lab $\Delta G$ de novo ($n=720$)")
    ax.axvline(0.0, color=C_DARK, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(sig_labels, fontsize=7.0)
    ax.set_ylim(3.55, -1.35)
    ax.set_xlim(-0.26, 0.70)
    ax.set_xlabel(r"Length-controlled partial Spearman $\rho$")
    add_panel_label(ax, "b", x=-0.30, y=1.06)
    ax.set_title(r"Signal inversion: collapse vs. $\Delta G_{\mathrm{folding}}$", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="none", ncol=1, fontsize=5.8)

    # Panel c: Cohort 1 coverage vs AUROC (>1 kcal/mol) incl. ESM-IF1 + H1(IF1+E2)
    ax = axes[2]
    scatter_specs = [
        ("ProteinMPNN Only", "MPNN", C_ORANGE, "o", (-10, 8)),
        ("ESM-IF1 Only", "IF1", C_TEAL, "v", (-16, 7)),
        ("ESM-2 + Sanity Gate", "ESM-2+G", C_PURPLE, "^", (5, -4)),
        ("H1 Only (Rank Disagr.)", "RC(MPNN)\nPF1=0.754", C_GREEN, "*", (-24, -22)),
        ("H1 (ESM-IF1 + ESM-2)", "RC(IF1+E2)\nPF1=0.796", "#047857", "*", (-16, -24)),
        ("H6 v1 (Spectral Geom.)", "SG-Global", C_GRAY, "X", (5, -3)),
        ("He1-CrossFam v1 (IF1+ESM2)", "He1(IF1)", C_CRIMSON, "P", (-10, -14)),
        ("He1 v1 (Global Z)", "He1-Global", C_SKY, "D", (-24, 9)),
        ("He1-Pareto-Hybrid (alpha=0.1)", "Hybrid*", C_BLUE, "P", (5, -13)),
        ("He1 v2 (Length-Stratified)", "He1-Strat", C_GOLD, "s", (-16, 8)),
    ]
    for m_key, lbl, col, mk, (ox, oy) in scatter_specs:
        r = c1_by_m[m_key]
        cov = r["targets_covered"]
        auc = r["auroc_gt1"]
        sz = 115 if mk == "*" else 52
        ax.scatter([cov], [auc], color=col, marker=mk, s=sz, edgecolors=C_DARK, linewidths=0.7, zorder=4)
        ax.annotate(lbl, (cov, auc), xytext=(ox, oy), textcoords="offset points", fontsize=6.1, fontweight="bold" if "H1" in lbl or "IF1" in lbl else "normal")
    ax.axhline(0.50, color=C_GRAY, linestyle="--", linewidth=0.85, alpha=0.7)
    ax.set_xlabel("Domains covered (/60)")
    ax.set_ylabel(r"Wet-lab AUROC ($\Delta G > 1\ \mathrm{kcal\,mol}^{-1}$)")
    ax.set_xlim(18, 45.5)
    ax.set_ylim(0.41, 0.74)
    ax.grid(True, linestyle=":", alpha=0.35)
    add_panel_label(ax, "c", x=-0.16, y=1.06)
    ax.set_title("Coverage vs. stability AUROC", pad=8)

    save_fig_pair(fig, fig_dir, stem)


def build_ext_fig2_threshold_sensitivity(fig_dir: Path, stem: str = "ext_fig2_threshold_sensitivity") -> None:
    audit = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "pooled_sensitivity_audit.json").read_text(encoding="utf-8"))
    taus = [70.0, 72.0, 74.0, 75.0, 76.0, 77.0, 77.5, 78.0, 79.0, 80.0]
    keys = [f"plddt_{t:.1f}" for t in taus]
    method_styles = [
        ("He1 Evolved (Ours)", "He1-Global", C_GREEN, "-", "o", 2.3, 4.8),
        ("H6 Only (Spectral Geom.)", "SG Only (Spectral Geom.)", C_BLUE, "--", "s", 2.0, 4.4),
        ("ESM-2 650M Only", "ESM-2 650M Only", C_GOLD, "-.", "^", 1.7, 4.2),
        ("ProteinMPNN Only", "ProteinMPNN Only", C_ORANGE, "-", "D", 1.9, 4.3),
        ("All Unfiltered", "All Unfiltered", C_GRAY, ":", "x", 1.5, 4.2),
    ]

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.55))
    fig.subplots_adjust(wspace=0.25, left=0.065, right=0.98, top=0.79, bottom=0.16)

    for panel_letter, ax, vname, title in [
        ("a", ax1, "pooled_unique11_156", "Calibration-11 targets (N = 156, Top-39)"),
        ("b", ax2, "v3_clean_96", "Clean-6 targets (N = 96, Top-24)"),
    ]:
        view = audit[vname]
        by_m = {m["method"]: m for m in view["methods"]}
        ax.axvspan(75.0, 80.0, color="#FFF3CD", alpha=0.55, zorder=0, label="ESMFold pLDDT [75, 80] zone")
        for m_name, disp_lbl, col, ls, mk, lw, ms in method_styles:
            sw = by_m[m_name]["threshold_sweep"]
            ax.plot(taus, [sw[k] * 100.0 for k in keys], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=disp_lbl, zorder=3)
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
        ax.text(77.5, 11.0, f"{frac_75_80:.1f}% of designs\nfall in pLDDT [75, 80]", ha="center", va="center", fontsize=7.6, color="#7C4D00", bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9E6", edgecolor="#E6C27A", lw=0.8))

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=3, frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=7.8)
    save_fig_pair(fig, fig_dir, stem)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig1_goodhart_inversion", build_fig1_discovery),
        ("fig2_component_ablation", build_ext_fig1_ablation),
        ("fig3_pareto_frontier", build_fig2_pareto),
        ("fig4_three_oracle_blind24", build_fig3_three_oracle),
        ("fig5_rfdiffusion_two_oracle", build_fig4_rfdiffusion),
        ("fig6_tts_scaling", build_fig5_tts_scaling),
        ("fig7_megascale_wetlab", build_fig6_megascale_wetlab),
        ("figS1_threshold_sensitivity", build_ext_fig2_threshold_sensitivity),
    ]
    for stem, fn in builders:
        fn(FIG_DIR, stem)
        print(f"Built {stem}.{{png,pdf}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
