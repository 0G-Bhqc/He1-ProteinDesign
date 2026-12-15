#!/usr/bin/env python3
"""
Generate all publication-grade figures (300 DPI PNG + deterministic CreationDate=None Vector PDF)
for Paper 1 packages directly from audited JSON/NPZ outputs, integrating ESM-IF1 comparators.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.interpolate import CubicSpline

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
REPO_ROOT = PKG_DIR if (PKG_DIR / "autoresearch").is_dir() else PKG_DIR.parent
FIG_DIR = PKG_DIR / "figures"

# ---------------------------------------------------------------------------
# Nature Computational Science / ACS Publication Palette (colorblind-safe)
# ---------------------------------------------------------------------------
C_INK = "#1E293B"         # Primary text / dark ink
C_SPINE = "#334155"       # Hairline axis spines
C_GRID = "#E2E8F0"        # Subtle gridlines
C_MUTED = "#94A3B8"       # Unfiltered / secondary baseline
C_SLATE = "#64748B"       # Primary single-proxy baseline (MPNN Only)
C_SLATE_LT = "#CBD5E1"    # Soft slate tint
C_FAIL = "#C2410C"        # Goodhart alert / collapse (terracotta)
C_FAIL_LT = "#FDBA74"     # Soft warm tint
C_FAIL_BG = "#FFF7ED"     # Subtle alert background
C_IF1 = "#9D174D"         # Cross-family comparator (ESM-IF1 burgundy)
C_IF1_LT = "#F9A8D4"      # Soft rose tint
C_OCEAN = "#0369A1"       # Deep ocean blue (He1-Global / structural)
C_SKY = "#0284C7"         # Steel blue (ESM-2 / Hybrid)
C_SKY_LT = "#BAE6FD"      # Soft sky tint
C_TEAL = "#0F766E"        # Nature deep teal (He1 / RC)
C_EMERALD = "#059669"     # Focal winner (He1-Stratified / RC / Anti-Goodhart)
C_MINT_LT = "#99F6E4"     # Soft mint tint
C_MINT_BG = "#ECFDF5"     # Subtle emerald quadrant tint
C_PLUM = "#7C3AED"        # Residual / sensitivity accent
C_PLUM_LT = "#DDD6FE"     # Soft plum tint
C_AMBER = "#D97706"       # Secondary warm accent (Uncalibrated / ESM-2 TTS)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "font.size": 8.4,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": C_INK,
        "axes.labelsize": 8.4,
        "axes.labelcolor": C_INK,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "xtick.color": C_SPINE,
        "ytick.color": C_SPINE,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "grid.color": C_GRID,
        "grid.linewidth": 0.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.13, y: float = 1.07) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=11.5, fontweight="bold", va="bottom", ha="left", color=C_INK,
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


def _find_pdb_path(pdb_name: str = "24OQ.pdb") -> Optional[Path]:
    candidates = [
        REPO_ROOT / "public_repo" / "shared_infra" / "foldbench_post2023_clean" / "test_clean_80pct_LOCKED" / pdb_name,
        REPO_ROOT / "shared_infra" / "foldbench_post2023_clean" / "test_clean_80pct_LOCKED" / pdb_name,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def draw_protein_ribbon(
    ax: plt.Axes,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    pdb_name: str = "24OQ.pdb",
    lw_base: float = 3.2,
    max_ca: int = 110,
    zorder: int = 3,
) -> None:
    """Render a smooth depth-sorted 3D C-alpha backbone vector ribbon from a locked Blind-24 PDB."""
    pdb_path = _find_pdb_path(pdb_name)
    coords: List[List[float]] = []
    if pdb_path is not None:
        for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                try:
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                except ValueError:
                    continue
    if len(coords) < 12:
        t = np.linspace(0, 4.5 * np.pi, 60)
        pts = np.column_stack([np.cos(t) * (1 + 0.25 * np.sin(2 * t)), np.sin(t), np.linspace(-1, 1, 60)])
    else:
        pts = np.asarray(coords[:max_ca], dtype=np.float64)

    pts = pts - pts.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    proj = pts @ vt.T
    # Normalize x, y to [-1, 1] and keep z for depth sorting
    span = max(np.ptp(proj[:, 0]), np.ptp(proj[:, 1]), 1e-6)
    px = proj[:, 0] / (0.5 * span)
    py = proj[:, 1] / (0.5 * span)
    pz = proj[:, 2]
    pz = (pz - pz.min()) / max(np.ptp(pz), 1e-6)

    u = np.linspace(0.0, 1.0, len(px))
    u_fine = np.linspace(0.0, 1.0, 260)
    sx = CubicSpline(u, px)(u_fine) * rx + cx
    sy = CubicSpline(u, py)(u_fine) * ry + cy
    sz = CubicSpline(u, pz)(u_fine)

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "nat_ribbon", ["#0369A1", "#0284C7", "#0F766E", "#059669"]
    )
    segs = [(i, float(0.5 * (sz[i] + sz[i + 1]))) for i in range(len(u_fine) - 1)]
    segs.sort(key=lambda item: item[1])

    for idx, depth in segs:
        col = cmap(idx / (len(u_fine) - 1))
        # Subtle dark halo for 3D crossing clarity + glossy core + inner highlight
        lw = lw_base * (0.78 + 0.36 * depth)
        ax.plot(sx[idx:idx + 2], sy[idx:idx + 2], color="#0F172A", lw=lw + 1.05, solid_capstyle="round", alpha=0.35 + 0.25 * depth, zorder=zorder + depth)
        ax.plot(sx[idx:idx + 2], sy[idx:idx + 2], color=col, lw=lw, solid_capstyle="round", alpha=0.88 + 0.12 * depth, zorder=zorder + depth + 0.01)
        ax.plot(sx[idx:idx + 2], sy[idx:idx + 2], color="white", lw=lw * 0.26, solid_capstyle="round", alpha=0.28 + 0.25 * depth, zorder=zorder + depth + 0.02)


# ---------------------------------------------------------------------------
# Figure 1: Mechanistic Overview + Goodhart Inversion + Partial Validity
# ---------------------------------------------------------------------------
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
    fig = plt.figure(figsize=(10.8, 6.7))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.98, 1.0], hspace=0.33, wspace=0.40, left=0.065, right=0.965, top=0.955, bottom=0.085)

    # ---- Panel a: Mechanistic Two-Regime Framework Schematic ----
    ax0 = fig.add_subplot(gs[0, :])
    ax0.set_xlim(0, 100)
    ax0.set_ylim(0, 44)
    ax0.axis("off")
    add_panel_label(ax0, "a", x=-0.02, y=1.02)
    ax0.text(50, 42.3, "Training-free He1 framework: decoupling cross-family consensus (RC) and spectral geometry (SG)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_INK)

    # Zone 1: Backbone + Candidates
    ax0.add_patch(FancyBboxPatch((1.0, 4.5), 17.5, 33.5, boxstyle="round,pad=0.3,rounding_size=1.8", fc="#F8FAFC", ec="#CBD5E1", lw=0.8))
    ax0.text(9.75, 35.3, "Backbone & Pool", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK)
    draw_protein_ribbon(ax0, cx=9.75, cy=22.2, rx=6.5, ry=8.5, pdb_name="24OQ.pdb", lw_base=2.5, max_ca=95, zorder=3)
    ax0.text(9.75, 9.8, "Natural / de novo", ha="center", va="center", fontsize=7.1, color=C_SLATE)
    ax0.text(9.75, 6.6, "2,904 synth. + 1,779 exp.", ha="center", va="center", fontsize=6.7, color=C_INK, fontweight="bold")

    # Arrow 1 -> 2
    ax0.annotate("", xy=(22.0, 21.2), xytext=(19.0, 21.2), arrowprops=dict(arrowstyle="-|>", color=C_SPINE, lw=1.1, mutation_scale=10))

    # Zone 2: Decoupled Scorers (RC & SG)
    ax0.add_patch(FancyBboxPatch((22.4, 22.3), 42.2, 15.7, boxstyle="round,pad=0.3,rounding_size=1.6", fc="#F0F9FF", ec=C_OCEAN, lw=0.85))
    ax0.text(24.0, 35.5, "1. Cross-Family Rank Consensus (RC)", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_OCEAN)
    ax0.text(24.0, 31.3, "MPNN / ESM-IF1  +  ESM-2 650M  →  length-stratified quantiles", ha="left", va="center", fontsize=7.2, color=C_INK)
    ax0.text(24.0, 26.8, r"$\mathrm{RC}(i) = \mu_i - 0.65\,|z_{\mathrm{struct},i} - z_{\mathrm{seq},i}|$", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C_INK)
    # Mini schematic rank-agreement scatter inside RC box
    rx_pts = np.array([54.0, 56.2, 58.1, 60.0, 62.1])
    ry_pts = np.array([25.2, 27.1, 29.0, 31.2, 33.4])
    ax0.plot([53.5, 62.8], [24.8, 34.0], color=C_OCEAN, lw=1.0, ls="--", alpha=0.6)
    ax0.scatter(rx_pts, ry_pts, s=16, color=C_EMERALD, zorder=5)
    ax0.scatter([55.2, 61.2], [32.8, 25.6], s=14, color=C_FAIL, marker="x", lw=1.1, zorder=5)

    ax0.add_patch(FancyBboxPatch((22.4, 4.5), 42.2, 15.7, boxstyle="round,pad=0.3,rounding_size=1.6", fc=C_MINT_BG, ec=C_TEAL, lw=0.85))
    ax0.text(24.0, 17.7, "2. Sanity & Spectral Geometry (SG)", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_TEAL)
    ax0.text(24.0, 13.5, r"Entropy $\geq$ 2.20 bits, GRAVY $\in$ [−1.5, +1.5], $f_{\max} \leq$ 0.40, run $\leq$ 6", ha="left", va="center", fontsize=7.0, color=C_INK)
    ax0.text(24.0, 8.9, r"64×64 Gram SVD → spectral entropy $S_{\mathrm{spec}}$ & anisotropy $-A$", ha="left", va="center", fontsize=7.2, fontweight="bold", color=C_INK)
    # Mini singular-value bar spectrum inside SG box
    sv_x = np.linspace(54.2, 62.0, 6)
    sv_h = np.array([5.8, 4.6, 3.7, 3.0, 2.3, 1.8])
    for sx_i, sh_i in zip(sv_x, sv_h):
        ax0.plot([sx_i, sx_i], [6.5, 6.5 + sh_i], color=C_TEAL, lw=2.3, solid_capstyle="butt")

    # Arrows 2 -> 3 (two-regime bifurcation)
    ax0.annotate("", xy=(68.5, 30.2), xytext=(65.0, 30.2), arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.1, mutation_scale=10))
    ax0.annotate("", xy=(68.5, 30.2), xytext=(65.0, 14.5), arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=0.95, ls="--", mutation_scale=9))
    ax0.annotate("", xy=(68.5, 12.2), xytext=(65.0, 28.0), arrowprops=dict(arrowstyle="-|>", color=C_OCEAN, lw=1.1, mutation_scale=10))

    # Zone 3: Two-Regime Deployment Cards
    ax0.add_patch(FancyBboxPatch((69.0, 22.3), 29.8, 15.7, boxstyle="round,pad=0.3,rounding_size=1.6", fc="#FFFFFF", ec=C_EMERALD, lw=1.1))
    ax0.text(70.5, 35.3, "Regime I: De Novo & 16× TTS (RC + SG)", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C_EMERALD)
    ax0.text(70.5, 30.6, "• 85.4% Boltz-1 valid GP (0 decoys)", ha="left", va="center", fontsize=7.2, color=C_INK)
    ax0.text(70.5, 26.2, "• Blind-24 F1 = 0.694 (18/24–21/24 cov.)", ha="left", va="center", fontsize=7.2, color=C_INK)

    ax0.add_patch(FancyBboxPatch((69.0, 4.5), 29.8, 15.7, boxstyle="round,pad=0.3,rounding_size=1.6", fc="#FFFFFF", ec=C_OCEAN, lw=1.1))
    ax0.text(70.5, 17.5, "Regime II: Natural Wet-Lab (RC only)", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C_OCEAN)
    ax0.text(70.5, 12.8, "• 93.1% folded ΔG > 1 (MPNN + ESM-2)", ha="left", va="center", fontsize=7.2, color=C_INK)
    ax0.text(70.5, 8.4, "• 92.2% across 42/60 doms (IF1 + ESM-2)", ha="left", va="center", fontsize=7.2, color=C_INK)

    # ---- Panel b: Goodhart Inversion Across Temperature ----
    ax1 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(temp_vals))
    bars = ax1.bar(
        x - 0.17, pass_rates, width=0.33, yerr=pass_se, capsize=3.2,
        color=C_OCEAN, edgecolor="none", error_kw=dict(ecolor=C_INK, lw=0.85),
        label="ESMFold Pass@80 (%)", zorder=3,
    )
    ax1.set_ylabel("Real ESMFold Pass@80 (%)", color=C_OCEAN, fontweight="bold")
    ax1.set_ylim(0, 62)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"T = {t:.2f}\n(n = 40)" for t in temp_vals])
    ax1.grid(axis="y", zorder=0)
    add_panel_label(ax1, "b", x=-0.16, y=1.08)
    ax1.set_title("Goodhart inversion across temperature", pad=16)

    for b, v, se in zip(bars, pass_rates, pass_se):
        ax1.text(b.get_x() + b.get_width() / 2, v + se + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, color=C_OCEAN, fontweight="bold")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["right"].set_color(C_FAIL)
    ax1_r.spines["right"].set_linewidth(0.75)
    ax1_r.tick_params(axis="y", colors=C_FAIL)
    ax1_r.errorbar(
        x + 0.17, mpnn_means, yerr=mpnn_se, marker="o", markersize=5.6,
        linewidth=2.0, capsize=3.2, color=C_FAIL, elinewidth=0.9,
        label=r"ProteinMPNN score ($s_{\mathrm{struct}}$)", zorder=4,
    )
    ax1_r.set_ylabel(r"ProteinMPNN score ($s_{\mathrm{struct}}$)", color=C_FAIL, fontweight="bold")
    ax1_r.set_ylim(-1.06, -0.84)
    for idx_pt, (xi, ym, yse) in enumerate(zip(x + 0.17, mpnn_means, mpnn_se)):
        if idx_pt == 0:
            ax1_r.text(xi + 0.03, ym - yse - 0.005, f"{ym:.3f}".replace("-", "−"), ha="center", va="top", fontsize=7.5, color=C_FAIL, fontweight="bold")
        else:
            ax1_r.text(xi + 0.04, ym + yse + 0.004, f"{ym:.3f}".replace("-", "−"), ha="left", va="bottom", fontsize=7.5, color=C_FAIL, fontweight="bold")

    ax1.annotate(
        "Goodhart peak:\nhighest proxy, lower foldability",
        xy=(0.21, 45.5), xytext=(1.05, 53.5),
        arrowprops=dict(arrowstyle="-|>", color=C_FAIL, lw=1.0, connectionstyle="arc3,rad=0.14"),
        fontsize=7.1, color=C_FAIL, fontweight="bold", ha="left",
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.0, 0.99), ncol=2, frameon=False, fontsize=7.0, columnspacing=1.0, handletextpad=0.4)

    # ---- Panel c: Length-Controlled Predictor Validity ----
    ax2 = fig.add_subplot(gs[1, 1])
    corrs = audit["partial_correlations"]
    labels = [
        "ProteinMPNN\n" + r"($s_{\mathrm{struct}}$)",
        "ESM-2 650M\n" + r"($s_{\mathrm{seq}}$)",
        "Shannon\nentropy",
        "RC disagr.\n" + r"($-|z_s - z_q|$)",
        "SG spectral\n" + r"entropy ($S_{\mathrm{spec}}$)",
        "SG neg.\n" + r"anisotropy ($-A$)",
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
    h = 0.35
    cols_sctm = [C_SLATE, C_SLATE, C_SKY, C_OCEAN, C_EMERALD, C_EMERALD]
    cols_pld = [C_SLATE_LT, C_SLATE_LT, C_SKY_LT, C_SKY_LT, C_MINT_LT, C_MINT_LT]
    b1 = ax2.barh(y + h / 2, p_sctm, height=h, color=cols_sctm, edgecolor="none", label=r"Partial $\rho$ vs. scTM $|$ $L$", zorder=3)
    b2 = ax2.barh(y - h / 2, p_plddt, height=h, color=cols_pld, edgecolor="none", label=r"Partial $\rho$ vs. pLDDT $|$ $L$", zorder=3)
    ax2.axvline(0.0, color=C_SPINE, linewidth=0.75, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.4)
    ax2.set_xlim(-0.03, 0.65)
    ax2.set_xlabel(r"Length-controlled partial Spearman $\rho$ ($N = 120$)")
    ax2.grid(axis="x", zorder=0)
    add_panel_label(ax2, "c", x=-0.24, y=1.08)
    ax2.set_title("Length-controlled predictor validity", pad=16)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.2)
    for bar in list(b1) + list(b2):
        w = bar.get_width()
        ax2.text(w + 0.011, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", ha="left", fontsize=7.3, color=C_INK, fontweight="bold" if w > 0.45 else "normal")

    save_fig_pair(fig, fig_dir, stem)


# ---------------------------------------------------------------------------
# Extended Data Fig 1 / Fig 2: Component Ablation & Anti-Goodhart Separation
# ---------------------------------------------------------------------------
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
    # Semantic grouping: muted slate baselines, sky ablations, emerald & burgundy winners
    colors = [C_MUTED, C_FAIL, C_SKY, "#BE185D", C_SLATE, C_OCEAN, C_TEAL, C_EMERALD, C_IF1]

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35))
    fig.subplots_adjust(wspace=0.26, left=0.06, right=0.985, top=0.87, bottom=0.20)

    x = np.arange(len(short_names))
    bars = ax1.bar(
        x, pass_pct, yerr=[err_lo, err_hi], capsize=2.8, color=colors,
        edgecolor="none", width=0.62, error_kw=dict(ecolor=C_INK, lw=0.85), zorder=3,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=24, ha="right", fontsize=7.5)
    ax1.set_ylabel("Global Top-30 ESMFold Pass@80 (%)")
    ax1.set_ylim(0, 106)
    ax1.grid(axis="y", zorder=0)
    add_panel_label(ax1, "a", x=-0.12, y=1.06)
    ax1.set_title("Component ablation & cross-family ESM-IF1", pad=10)

    for i, (b, pct, hi, g) in enumerate(zip(bars, pass_pct, err_hi, ggap)):
        tag = "*" if i == 7 else ""
        g_str = f"{g:+.2f}".replace("-", "−")
        ax1.text(
            b.get_x() + b.get_width() / 2, pct + hi + 1.8,
            f"{pct:.1f}%{tag}\n({g_str})", ha="center", va="bottom",
            fontsize=6.5, fontweight="bold" if i in (7, 8) else "normal",
            color=C_INK,
        )

    # Clean significance brackets at top
    ax1.plot([1, 1, 7, 7], [90.0, 93.0, 93.0, 90.0], color=C_EMERALD, lw=1.0)
    ax1.text(4.0, 94.0, f"He1-Global vs. MPNN: +26.7 pp (P = {he1_p2:.4f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_EMERALD)
    ax1.text(8.0, 97.5, "IF1 rescue: 23.3% → 60.0%", ha="right", va="bottom", fontsize=7.0, fontweight="bold", color=C_IF1)

    # Panel b: Anti-Goodhart separation
    plddts = [
        rows[0]["top30_pLDDT"], rows[1]["top30_pLDDT"], rows[2]["top30_pLDDT"],
        if1_only["mean_pLDDT"], rows[3]["top30_pLDDT"], rows[4]["top30_pLDDT"],
        rows[5]["top30_pLDDT"], rows[6]["top30_pLDDT"], if1_xf["mean_pLDDT"],
    ]
    ax2.set_xlim(-0.46, 0.84)
    ax2.set_ylim(16, 72)
    ax2.axvspan(-0.46, 0.0, ymin=(50.0 - 16.0) / (72.0 - 16.0), ymax=1.0, color=C_MINT_BG, alpha=0.85, zorder=0)
    ax2.axvline(0.0, color=C_SLATE, linestyle="--", linewidth=0.85, zorder=1)
    ax2.axhline(50.0, xmin=0.0, xmax=(0.0 - (-0.46)) / (0.84 - (-0.46)), color=C_EMERALD, linestyle=":", linewidth=0.8, alpha=0.65, zorder=1)
    ax2.text(-0.435, 69.8, "Anti-Goodhart regime\n(GG < 0, Pass@80 ≥ 50%)", fontsize=7.0, color="#065F46", fontweight="bold", va="top", ha="left")

    # Subtle improvement arrows
    ax2.annotate("", xy=(ggap[7] + 0.03, pass_pct[7] - 1.5), xytext=(ggap[1] - 0.03, pass_pct[1] + 1.5), arrowprops=dict(arrowstyle="-|>", color=C_EMERALD, lw=1.0, ls="--", connectionstyle="arc3,rad=0.18", alpha=0.55), zorder=2)
    ax2.annotate("", xy=(ggap[8] + 0.03, pass_pct[8] - 2.0), xytext=(ggap[3] - 0.02, pass_pct[3] + 2.0), arrowprops=dict(arrowstyle="-|>", color=C_IF1, lw=1.0, ls="--", connectionstyle="arc3,rad=-0.18", alpha=0.55), zorder=2)

    offsets_b = {
        "All-120": (-6, -11, "right"),
        "MPNN Only": (-7, 5, "right"),
        "ESM-2 Only": (7, 4, "left"),
        "IF1 Only": (7, -5, "left"),
        "Uncal. Mean": (7, -4, "left"),
        "RC Only": (7, 4, "left"),
        "SG Only": (8, -6, "left"),
        "He1-Global": (8, -14, "left"),
        "He1 (IF1)": (9, 4, "left"),
    }
    for i, (nm, g, pct, col, pld) in enumerate(zip(short_names, ggap, pass_pct, colors, plddts)):
        is_he1 = i in (7, 8)
        ax2.scatter(
            g, pct, s=150 if is_he1 else 58, marker="*" if is_he1 else "o",
            color=col, edgecolor="white" if not is_he1 else C_INK, linewidth=0.7, zorder=5,
        )
        ox, oy, ha = offsets_b[nm]
        lbl = f"{nm} ({pld:.1f})" if is_he1 else nm
        ax2.annotate(
            lbl, (g, pct), xytext=(ox, oy), textcoords="offset points", ha=ha,
            fontsize=7.3 if is_he1 else 7.0, fontweight="bold" if is_he1 else "normal",
            color=C_INK, zorder=6,
        )

    ax2.set_xlabel("Goodhart gap (Top-25% proxy − Pass@80)")
    ax2.set_ylabel("Global Top-30 ESMFold Pass@80 (%)")
    ax2.grid(True, zorder=0)
    add_panel_label(ax2, "b", x=-0.13, y=1.06)
    ax2.set_title("Anti-Goodhart separation (mean pLDDT)", pad=10)

    save_fig_pair(fig, fig_dir, stem)


# ---------------------------------------------------------------------------
# Fig 2 / Fig 3: Pareto Frontier & Blind-24 Generalization
# ---------------------------------------------------------------------------
def build_fig2_pareto(fig_dir: Path, stem: str = "fig2_pareto_frontier") -> None:
    pareto = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "pareto_hybrid_audit.json").read_text(encoding="utf-8"))
    if1_audit = json.loads((REPO_ROOT / "autoresearch" / "esm_if1_baseline" / "esm_if1_comparator_audit.json").read_text(encoding="utf-8"))
    if1_b24 = {r["method"]: r for r in if1_audit["blind24"]}
    dev_rows = pareto["dev_results"]
    blind_rows = pareto["blind_results"]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.15))
    fig.subplots_adjust(wspace=0.28, left=0.055, right=0.985, top=0.78, bottom=0.19)

    legend_items: Dict[str, Any] = {}

    def _plot_panel(ax, rows, panel_letter, title, xlabel, offsets, xlim, ylim, show_if1=False):
        hyb = [r for r in rows if r["family"] == "hybrid"]
        res = [r for r in rows if r["family"] in ("resid", "resid_cap")]
        cap = [r for r in rows if r["family"] == "v1_cap"]
        base_m = [r for r in rows if r["family"] == "baseline"]

        if hyb:
            (h,) = ax.plot([r["targets_covered"] for r in hyb], [r["pass_80"] * 100.0 for r in hyb], "-o", color=C_SKY, linewidth=1.4, markersize=3.8, zorder=3)
            legend_items[r"He1-Hybrid ($\alpha \in [0, 1]$)"] = h
        if res:
            h = ax.scatter([r["targets_covered"] for r in res], [r["pass_80"] * 100.0 for r in res], marker="D", s=34, color=C_PLUM, edgecolor="white", linewidths=0.6, zorder=4)
            legend_items["He1-Resid / Cap"] = h
        if cap:
            (h,) = ax.plot([r["targets_covered"] for r in cap], [r["pass_80"] * 100.0 for r in cap], "--s", color=C_TEAL, linewidth=1.35, markersize=4.0, zorder=5)
            legend_items[r"He1-Global-Cap ($m$)"] = h
        for r in base_m:
            if not r["gate"]:
                continue
            col = C_SLATE if "MPNN" in r["method"] else (C_OCEAN if "He1 v1" in r["method"] else C_EMERALD)
            mk = "*" if "He1 v1" in r["method"] else ("^" if "He1 v2" in r["method"] else "X")
            sz = 125 if mk == "*" else 62
            disp_m = r["method"].replace("He1 v1 (Global Z)", "He1-Global").replace("He1 v2 (Length-Stratified)", "He1-Stratified")
            h = ax.scatter([r["targets_covered"]], [r["pass_80"] * 100.0], marker=mk, s=sz, color=col, edgecolor=C_INK if mk == "*" else "white", linewidths=0.65, zorder=6)
            legend_items[disp_m] = h

        if show_if1:
            if1_g = if1_b24["ESM-IF1 + Sanity Gate"]
            if1_h = if1_b24["He1-CrossFam v1 (IF1+ESM2)"]
            h1 = ax.scatter([if1_g["targets_covered"]], [if1_g["pass_80"] * 100.0], marker="v", s=58, color="#BE185D", edgecolor="white", linewidths=0.6, zorder=6)
            h2 = ax.scatter([if1_h["targets_covered"]], [if1_h["pass_80"] * 100.0], marker="P", s=72, color=C_IF1, edgecolor="white", linewidths=0.6, zorder=6)
            legend_items["ESM-IF1+Gate"] = h1
            legend_items["He1 (IF1+ESM-2)"] = h2
            ax.annotate("IF1+Gate", (if1_g["targets_covered"], if1_g["pass_80"] * 100.0), xytext=(6, -4), textcoords="offset points", ha="left", fontsize=6.6, fontweight="bold", color="#BE185D", zorder=7)
            ax.annotate("IF1+E2 He1", (if1_h["targets_covered"], if1_h["pass_80"] * 100.0), xytext=(7, -6), textcoords="offset points", ha="left", fontsize=6.6, fontweight="bold", color=C_IF1, zorder=7)

        frontier = set(compute_pareto_frontier([r for r in rows if r.get("family") != "dev_frozen"]))
        f_pts = sorted([r for r in rows if r["method"] in frontier], key=lambda x: (x["targets_covered"], -x["pass_80"]))
        if len(f_pts) >= 2:
            fx = [r["targets_covered"] for r in f_pts]
            fy = [r["pass_80"] * 100.0 for r in f_pts]
            (hf,) = ax.plot(fx, fy, color=C_FAIL, linewidth=1.9, linestyle="-", alpha=0.85, zorder=2)
            legend_items["Pareto frontier"] = hf
        for r in f_pts:
            m = r["method"]
            if m not in offsets:
                continue
            dx, dy, ha = offsets[m]
            lbl = m.replace("He1-v1-Cap", "Global-Cap").replace("He1 v1 (Global Z)", "He1-Global").replace("He1-", "").replace("alpha=", "α = ").replace("(m=", "(m = ")
            ax.annotate(lbl, (r["targets_covered"], r["pass_80"] * 100.0), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=6.7, fontweight="bold", color=C_INK, zorder=7)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        add_panel_label(ax, panel_letter, x=-0.16, y=1.07)
        ax.set_title(title, pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ESMFold Pass@80 (%)")
        ax.grid(True, zorder=0)

    _plot_panel(
        axes[0], dev_rows, "a", "Calibration-11 CV (N = 156)", "Targets covered (/11)",
        {"He1-Hybrid(alpha=0.1)": (6, 2, "left"), "He1-Hybrid(alpha=0.4)": (6, 3, "left"), "He1-Hybrid(alpha=0.5)": (6, 4, "left"), "He1-Hybrid(alpha=0.8)": (6, 2, "left")},
        xlim=(5.4, 12.9), ylim=(23.0, 56.0),
    )
    _plot_panel(
        axes[1], blind_rows, "b", "Blind-24 generalization & ESM-IF1", "Targets covered (/24)",
        {"He1 v1 (Global Z)": (-6, 5, "right"), "He1-v1-Cap(m=8)": (6, 5, "left"), "He1-Hybrid(alpha=0.4)": (6, 3, "left"), "He1-Hybrid(alpha=0.5)": (-6, -11, "right")},
        xlim=(12.2, 22.8), ylim=(44.5, 72.5), show_if1=True,
    )

    # Shared frameless top legend for panels a & b
    fig.legend(
        list(legend_items.values()), list(legend_items.keys()),
        loc="upper center", bbox_to_anchor=(0.37, 0.985), ncol=5,
        frameon=False, fontsize=7.0, columnspacing=1.1, handletextpad=0.4,
    )

    # Panel c: Paired solid vs soft-tint bars (zero hatching)
    key_rows_spec = [
        ("MPNN", next(r for r in blind_rows if r["method"] == "ProteinMPNN Only"), C_SLATE, C_SLATE_LT),
        ("IF1+Gate", if1_b24["ESM-IF1 + Sanity Gate"], "#BE185D", C_IF1_LT),
        ("He1-Global", next(r for r in blind_rows if r["method"] == "He1 v1 (Global Z)"), C_OCEAN, C_SKY_LT),
        ("Hybrid*", next(r for r in blind_rows if r["method"] == "He1-Pareto-Hybrid (Dev Frozen)"), C_SKY, C_SKY_LT),
        ("He1 (IF1)", if1_b24["He1-CrossFam v1 (IF1+ESM2)"], C_IF1, C_IF1_LT),
        ("Cap*", next(r for r in blind_rows if r["method"] == "He1-Pareto-Cap (Dev Frozen)"), C_TEAL, C_MINT_LT),
        ("He1-Strat", next(r for r in blind_rows if r["method"] == "He1 v2 (Length-Stratified)"), C_EMERALD, C_MINT_LT),
    ]
    short = [k for k, _, _, _ in key_rows_spec]
    cols_s = [c for _, _, c, _ in key_rows_spec]
    cols_t = [ct for _, _, _, ct in key_rows_spec]
    p80_v = [r["pass_80"] * 100.0 for _, r, _, _ in key_rows_spec]
    cov_v = [r["coverage_frac"] * 100.0 for _, r, _, _ in key_rows_spec]

    x = np.arange(len(key_rows_spec))
    w = 0.37
    b1 = axes[2].bar(x - w / 2, p80_v, width=w, color=cols_s, edgecolor="none", label="Pass@80 (%)", zorder=3)
    b2 = axes[2].bar(x + w / 2, cov_v, width=w, color=cols_t, edgecolor=cols_s, linewidth=0.55, label="Coverage (%)", zorder=3)
    for b, v in list(zip(b1, p80_v)) + list(zip(b2, cov_v)):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color=C_INK)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, rotation=24, ha="right", fontsize=7.2)
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Percentage (%)")
    add_panel_label(axes[2], "c", x=-0.16, y=1.07)
    axes[2].set_title("Blind-24 transfer & ESM-IF1", pad=10)
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=7.0)
    axes[2].grid(axis="y", zorder=0)

    save_fig_pair(fig, fig_dir, stem)


# ---------------------------------------------------------------------------
# Fig 3 / Fig 4: Three-Oracle Blind-24 Consensus & Concordance Heatmap
# ---------------------------------------------------------------------------
def build_fig3_three_oracle(fig_dir: Path, stem: str = "fig3_three_oracle_blind24") -> None:
    report = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "three_oracle_test24_audit.json").read_text(encoding="utf-8"))
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.85))
    fig.subplots_adjust(wspace=0.33, left=0.055, right=0.96, top=0.83, bottom=0.22)

    rows = report["methods"]
    names = [
        r["method"].replace(" (Dev Frozen)", "*").replace("He1 v1 (Global Z)", "He1-Global").replace("He1 v2 (Length-Stratified)", "He1-Strat").replace("ProteinMPNN Only", "MPNN Only").replace("He1-Pareto-", "")
        for r in rows
    ]
    cols_s = [C_SLATE, C_OCEAN, C_SKY, C_TEAL, C_PLUM, C_EMERALD][: len(rows)]
    cols_t = [C_SLATE_LT, C_SKY_LT, C_SKY_LT, C_MINT_LT, C_PLUM_LT, C_MINT_LT][: len(rows)]
    x = np.arange(len(rows))
    w = 0.36

    b1 = axes[0].bar(x - w / 2, [r["chai1_pass_80"] * 100 for r in rows], width=w, color=cols_t, edgecolor=cols_s, linewidth=0.55, label="Chai-1 Pass@80", zorder=3)
    b2 = axes[0].bar(x + w / 2, [r["consensus_3oracle_pass_80"] * 100 for r in rows], width=w, color=cols_s, edgecolor="none", label="3-Oracle Cons@80", zorder=3)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0, color=C_INK)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=7.3)
    axes[0].set_ylim(0, 120)
    axes[0].set_ylabel("Pass rate (%)")
    add_panel_label(axes[0], "a", x=-0.16, y=1.08)
    axes[0].set_title("Chai-1 & 3-oracle consensus (N = 205)", pad=14)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False, fontsize=7.0)
    axes[0].grid(axis="y", zorder=0)

    # Panel b: 3-oracle coverage-foldability + improvement arrow
    mpnn_r = rows[0]
    he1_g_r = rows[1]
    axes[1].annotate(
        "", xy=(he1_g_r["targets_covered"] - 0.15, he1_g_r["consensus_3oracle_pass_80"] * 100 - 0.25),
        xytext=(mpnn_r["targets_covered"] + 0.15, mpnn_r["consensus_3oracle_pass_80"] * 100 + 0.25),
        arrowprops=dict(arrowstyle="-|>", color=C_OCEAN, lw=1.0, ls="--", alpha=0.55), zorder=2,
    )
    axes[1].scatter([r["targets_covered"] for r in rows], [r["consensus_3oracle_pass_80"] * 100 for r in rows], s=74, c=cols_s, edgecolor="white", linewidths=0.75, zorder=4)
    ann_offsets = {"MPNN Only": (6, 4, "left"), "He1-Global": (6, 2, "left"), "Hybrid*": (6, 3, "left"), "Cap*": (6, -9, "left"), "Resid*": (-6, 5, "right"), "He1-Strat": (-6, 5, "right")}
    for r, nm in zip(rows, names):
        dx, dy, ha = ann_offsets.get(nm, (6, 4, "left"))
        axes[1].annotate(nm, (r["targets_covered"], r["consensus_3oracle_pass_80"] * 100), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.0, fontweight="bold", color=C_INK)
    axes[1].set_xlim(12.2, 22.0)
    axes[1].set_ylim(40.0, 66.5)
    axes[1].set_xlabel("Targets covered (/24)")
    axes[1].set_ylabel("3-Oracle Cons Pass@80 (%)")
    add_panel_label(axes[1], "b", x=-0.16, y=1.08)
    axes[1].set_title("3-oracle coverage–foldability", pad=14)
    axes[1].grid(True, zorder=0)

    # Panel c: Focused [0.60, 1.00] GnBu heatmap with white cell dividers
    mat = np.array(report["cross_oracle_spearman_3x3"]["scTM"], dtype=np.float64)
    lbls = report["cross_oracle_spearman_3x3"]["labels"]
    im = axes[2].imshow(mat, vmin=0.60, vmax=1.00, cmap="GnBu")
    axes[2].set_xticks(range(3))
    axes[2].set_xticklabels(lbls, fontsize=7.6)
    axes[2].set_yticks(range(3))
    axes[2].set_yticklabels(lbls, fontsize=7.6)
    axes[2].set_xticks(np.arange(-0.5, 3, 1), minor=True)
    axes[2].set_yticks(np.arange(-0.5, 3, 1), minor=True)
    axes[2].grid(which="minor", color="white", linestyle="-", linewidth=2.0)
    axes[2].tick_params(which="minor", bottom=False, left=False)
    for sp in axes[2].spines.values():
        sp.set_visible(False)
    for i in range(3):
        for j in range(3):
            axes[2].text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8.0, color="white" if mat[i, j] > 0.82 else C_INK, fontweight="bold")
    add_panel_label(axes[2], "c", x=-0.16, y=1.08)
    axes[2].set_title("Cross-oracle scTM concordance", pad=14)
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.outline.set_linewidth(0.5)
    cbar.set_label(r"Spearman $\rho$", fontsize=7.6)

    save_fig_pair(fig, fig_dir, stem)


# ---------------------------------------------------------------------------
# Fig 4 / Fig 5: RFdiffusion K=60 Two-Oracle Decoy Rescue & Length Parity
# ---------------------------------------------------------------------------
def build_fig4_rfdiffusion(fig_dir: Path, stem: str = "fig4_rfdiffusion_two_oracle") -> None:
    report = json.loads((REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "rfdiffusion_ablation_audit_full.json").read_text(encoding="utf-8"))
    boltz_report = json.loads((REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "rfdiffusion_k60_two_oracle_audit.json").read_text(encoding="utf-8"))
    if1_audit = json.loads((REPO_ROOT / "autoresearch" / "esm_if1_baseline" / "esm_if1_comparator_audit.json").read_text(encoding="utf-8"))
    by_name = {r["method"]: r for r in report["rows"]}
    by_name_b = {r["method"]: r for r in boltz_report["rows"]}
    by_if1 = {r["method"]: r for r in if1_audit["rfdiffusion_k60"]}

    specs = [
        ("MPNN Only", "ProteinMPNN Only", C_FAIL, C_FAIL_LT, False),
        ("IF1 Only", "ESM-IF1 Only", "#BE185D", C_IF1_LT, True),
        ("ESM-2 Only", "ESM-2 650M Only", C_AMBER, "#FDE68A", False),
        ("MPNN+Gate", "MPNN + Sanity Gate", C_SLATE, C_SLATE_LT, False),
        ("IF1+Gate", "ESM-IF1 + Sanity Gate", C_IF1, C_IF1_LT, True),
        ("ESM-2+Gate", "ESM-2 + Sanity Gate", C_SKY, C_SKY_LT, False),
        ("He1-Global", "He1 v1 (Global Z)", C_OCEAN, C_SKY_LT, False),
        ("Hybrid*", "He1-Pareto-Hybrid (alpha=0.1)", C_TEAL, C_MINT_LT, False),
        ("He1-Stratified", "He1 v2 (Length-Stratified)", C_EMERALD, C_MINT_LT, False),
    ]

    stats = []
    for short_lbl, full_name, col, col_t, is_if1 in specs:
        if is_if1:
            r = by_if1[full_name]
            stats.append({
                "label": short_lbl, "color": col, "color_t": col_t, "is_if1": True,
                "esm_vgeom": r["valid_geom_pass"] * 100.0,
                "blz_vgeom": None, "blz_vp80": None,
                "cov": int(r["targets_covered"]), "n_bb": int(r["n_targets_total"]),
                "gate": bool(r["gate"] and r["targets_covered"] >= 45),
            })
        else:
            r = by_name[full_name]
            rb = by_name_b[full_name]
            stats.append({
                "label": short_lbl, "color": col, "color_t": col_t, "is_if1": False,
                "esm_vgeom": r["valid_geom_pass"] * 100.0,
                "blz_vgeom": rb["boltz_valid_geom_pass"] * 100.0,
                "blz_vp80": rb["boltz_valid_pass_80"] * 100.0,
                "cov": int(r["targets_covered"]), "n_bb": int(r["num_backbones"]),
                "gate": bool(r["joint_gate_pass"]),
            })

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    fig.subplots_adjust(wspace=0.29, left=0.052, right=0.985, top=0.82, bottom=0.22)

    x = np.arange(len(stats))
    w = 0.38
    for idx_s, s in enumerate(stats):
        if s["is_if1"]:
            axes[0].bar(x[idx_s], s["esm_vgeom"], width=w * 1.3, color=s["color"], edgecolor="none", label="ESMFold (IF1)" if idx_s == 1 else None, zorder=3)
            axes[0].text(x[idx_s], s["esm_vgeom"] + 1.5, f"{s['esm_vgeom']:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_INK)
        else:
            axes[0].bar(x[idx_s] - w / 2, s["esm_vgeom"], width=w, color=s["color"], edgecolor="none", label="ESMFold" if idx_s == 0 else None, zorder=3)
            axes[0].bar(x[idx_s] + w / 2, s["blz_vgeom"], width=w, color=s["color_t"], edgecolor=s["color"], linewidth=0.55, label="Boltz-1" if idx_s == 0 else None, zorder=3)
            axes[0].text(x[idx_s] - w / 2, s["esm_vgeom"] + 1.4, f"{s['esm_vgeom']:.0f}", ha="center", va="bottom", fontsize=5.7, color=C_INK)
            axes[0].text(x[idx_s] + w / 2, s["blz_vgeom"] + 1.4, f"{s['blz_vgeom']:.0f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_INK)
        # Aligned top status strip (eliminates jagged PASS/FAIL stamps)
        sym = "PASS" if s["gate"] else "FAIL"
        sym_col = C_EMERALD if s["gate"] else C_FAIL
        axes[0].text(x[idx_s], 103.5, sym, ha="center", va="center", fontsize=5.8, fontweight="bold", color=sym_col)

    axes[0].axhline(98.0, color=C_GRID, lw=0.7, zorder=1)
    axes[0].annotate(
        "Un-gated IF1: 30% (57.9% decoys)\nHe1-Stratified: 85.4% Boltz-1",
        xy=(1.0, 38.0), xytext=(0.2, 122.0),
        arrowprops=dict(arrowstyle="-|>", color="#BE185D", lw=0.95, connectionstyle="arc3,rad=0.15"),
        fontsize=6.6, fontweight="bold", color=C_INK,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s["label"] for s in stats], rotation=26, ha="right", fontsize=6.9)
    axes[0].set_ylim(0, 138.0)
    axes[0].set_ylabel("Valid GeomPass (%)")
    add_panel_label(axes[0], "a", x=-0.15, y=1.08)
    axes[0].set_title("ESMFold & Boltz-1 valid GeomPass", pad=14)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=6.8)
    axes[0].grid(axis="y", zorder=0)

    # Panel b: Coverage (/60) & Boltz-1 Valid@80 (no hatching)
    full7 = [s for s in stats if not s["is_if1"]]
    x7 = np.arange(len(full7))
    cols7_s = [s["color"] for s in full7]
    cols7_t = [s["color_t"] for s in full7]
    cov_pct = [s["cov"] / float(s["n_bb"]) * 100.0 for s in full7]
    bp80_vals = [s["blz_vp80"] for s in full7]
    bc = axes[1].bar(x7 - w / 2, cov_pct, width=w, color=cols7_s, edgecolor="none", label="Cov (/60)", zorder=3)
    bp = axes[1].bar(x7 + w / 2, bp80_vals, width=w, color=cols7_t, edgecolor=cols7_s, linewidth=0.55, label="Boltz Valid@80", zorder=3)
    axes[1].axhline(75.0, color=C_SPINE, linestyle=":", linewidth=0.9, zorder=2, label="Gate (45/60)")
    for b, s in zip(bc, full7):
        axes[1].text(
            b.get_x() + b.get_width() / 2 - 0.02,
            s["cov"] / float(s["n_bb"]) * 100.0 + 1.8,
            f"{s['cov']}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_INK,
            zorder=5, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
        )
    for b, s in zip(bp, full7):
        axes[1].text(
            b.get_x() + b.get_width() / 2 + 0.02,
            s["blz_vp80"] + 1.8,
            f"{s['blz_vp80']:.1f}", ha="center", va="bottom", fontsize=5.7, color=C_INK,
            zorder=5, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88),
        )
    axes[1].set_xticks(x7)
    axes[1].set_xticklabels([s["label"] for s in full7], rotation=24, ha="right", fontsize=7.0)
    axes[1].set_ylim(0, 108.0)
    axes[1].set_ylabel("Percentage (%)")
    add_panel_label(axes[1], "b", x=-0.16, y=1.08)
    axes[1].set_title("Coverage & Boltz-1 Valid@80", pad=14)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=6.7)
    axes[1].grid(axis="y", zorder=0)

    # Panel c: Clean multi-line length allocation parity
    lengths_vals = [80, 100, 120, 140, 160, 180]
    lx = np.arange(len(lengths_vals))
    alloc_esm2 = [int(by_name["ESM-2 650M Only"]["len_allocation"][str(L)]) for L in lengths_vals]
    alloc_v1 = [int(by_name["He1 v1 (Global Z)"]["len_allocation"][str(L)]) for L in lengths_vals]
    alloc_v2 = [int(by_name["He1 v2 (Length-Stratified)"]["len_allocation"][str(L)]) for L in lengths_vals]

    axes[2].axhspan(36, 44, color=C_MINT_BG, alpha=0.75, zorder=0)
    axes[2].axhline(40.0, color=C_SLATE, linestyle="--", linewidth=0.9, label="Uniform (40/240)", zorder=1)
    axes[2].plot(lx, alloc_esm2, "--^", color=C_AMBER, lw=1.7, markersize=5.2, label="ESM-2 (short skew)", zorder=3)
    axes[2].plot(lx, alloc_v1, "-s", color=C_OCEAN, lw=1.7, markersize=4.8, label="He1-Global (ρ = +0.39)", zorder=4)
    axes[2].plot(lx, alloc_v2, "-o", color=C_EMERALD, lw=2.3, markersize=5.6, label="He1-Stratified (ρ = 0.00)", zorder=5)
    axes[2].set_xticks(lx)
    axes[2].set_xticklabels([f"L={L}" for L in lengths_vals], fontsize=7.4)
    axes[2].set_ylim(0, 102)
    axes[2].set_ylabel("Selected in Top-240")
    add_panel_label(axes[2], "c", x=-0.16, y=1.08)
    axes[2].set_title("Length allocation parity (Top-240)", pad=14)
    axes[2].legend(loc="upper right", frameon=False, fontsize=6.7)
    axes[2].grid(axis="y", zorder=0)

    save_fig_pair(fig, fig_dir, stem)


# ---------------------------------------------------------------------------
# Fig 5 / Fig 6: 16x Test-Time Compute Scaling
# ---------------------------------------------------------------------------
def build_fig5_tts_scaling(fig_dir: Path, stem: str = "fig5_tts_scaling") -> None:
    audit = json.loads((REPO_ROOT / "autoresearch" / "tts_scaling_ablation" / "tts_scaling_audit.json").read_text(encoding="utf-8"))
    rows = audit["rows"]
    budgets = [int(b) for b in audit["budgets"]]
    x = np.arange(len(budgets))

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))
    fig.subplots_adjust(wspace=0.29, left=0.055, right=0.965, top=0.86, bottom=0.25)

    method_specs = [
        ("ProteinMPNN Only", "MPNN Only", C_FAIL, "--", "o", 1.5),
        ("ESM-2 650M Only", "ESM-2 Only", C_AMBER, "--", "s", 1.5),
        ("MPNN + Sanity Gate", "MPNN+Gate", C_SLATE, "-.", "v", 1.4),
        ("ESM-2 + Sanity Gate", "ESM-2+Gate", C_PLUM, "-.", "^", 1.4),
        ("He1 v1 (Global Z)", "He1-Global", C_SKY, "-", "D", 1.8),
        ("He1-Pareto-Hybrid (alpha=0.1)", "He1-Hybrid*", C_OCEAN, "-", "P", 1.9),
        ("He1 v2 (Length-Stratified)", "He1-Stratified", C_EMERALD, "-", "o", 2.4),
    ]

    def _series(method: str, key: str) -> np.ndarray:
        by_b = {int(r["budget_per_bb"]): r for r in rows if r["method"] == method}
        return np.asarray([float(by_b[b][key]) for b in budgets], dtype=np.float64)

    def _ci_series(method: str, key: str) -> Tuple[np.ndarray, np.ndarray]:
        by_b = {int(r["budget_per_bb"]): r for r in rows if r["method"] == method}
        return np.asarray([float(by_b[b][key][0]) for b in budgets]), np.asarray([float(by_b[b][key][1]) for b in budgets])

    legend_handles, legend_labels = [], []
    ax = axes[0]
    for m_key, lbl, col, ls, mk, lw in method_specs:
        y = _series(m_key, "boltz_valid_geom_pass") * 100.0
        (lh,) = ax.plot(x, y, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw, color=col, label=lbl, zorder=4 if "Stratified" in lbl else 3)
        legend_handles.append(lh)
        legend_labels.append(lbl)
        if m_key in ("ProteinMPNN Only", "He1 v2 (Length-Stratified)"):
            lo, hi = _ci_series(m_key, "boltz_valid_geom_ci")
            ax.fill_between(x, lo * 100.0, hi * 100.0, color=col, alpha=0.11, zorder=1)
    # Direct right-edge endpoint labels (B=128)
    ax.text(4.12, _series("He1 v2 (Length-Stratified)", "boltz_valid_geom_pass")[-1] * 100.0 - 2.0, "88.9%", fontsize=6.8, fontweight="bold", color=C_EMERALD, va="center")
    ax.text(4.12, _series("ProteinMPNN Only", "boltz_valid_geom_pass")[-1] * 100.0 + 1.0, "16.7%", fontsize=6.8, fontweight="bold", color=C_FAIL, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}\n({18*b})" for b in budgets])
    ax.set_xlim(-0.25, 4.65)
    ax.set_ylabel("Boltz-1 Valid GeomPass (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", zorder=0)
    add_panel_label(ax, "a", x=-0.16, y=1.06)
    ax.set_title("Boltz-1 de novo validity vs. budget", pad=10)

    ax = axes[1]
    for m_key, lbl, col, ls, mk, lw in method_specs:
        ax.plot(x, _series(m_key, "cons2_pareto_f1_geom"), linestyle=ls, marker=mk, markersize=4.8, linewidth=lw, color=col, zorder=4 if "Stratified" in lbl else 3)
    ax.text(4.12, _series("He1 v2 (Length-Stratified)", "cons2_pareto_f1_geom")[-1], "0.71", fontsize=6.8, fontweight="bold", color=C_EMERALD, va="center")
    ax.text(4.12, _series("ProteinMPNN Only", "cons2_pareto_f1_geom")[-1] + 0.01, "0.18", fontsize=6.8, fontweight="bold", color=C_FAIL, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_xlim(-0.25, 4.65)
    ax.set_ylabel("2-Oracle consensus Pareto-F1")
    ax.set_ylim(0.10, 0.88)
    ax.grid(axis="y", zorder=0)
    add_panel_label(ax, "b", x=-0.16, y=1.06)
    ax.set_title("Dual-oracle consensus Pareto-F1", pad=10)

    ax = axes[2]
    ax.axhline(0.0, color=C_SLATE, linestyle="--", linewidth=0.9, alpha=0.75, zorder=1)
    for m_key, lbl, col, ls, mk, lw in method_specs:
        ax.plot(x, _series(m_key, "score_length_spearman"), linestyle=ls, marker=mk, markersize=4.8, linewidth=lw, color=col, zorder=4 if "Stratified" in lbl else 3)
    ax.text(4.12, _series("He1 v2 (Length-Stratified)", "score_length_spearman")[-1], "+0.23", fontsize=6.8, fontweight="bold", color=C_EMERALD, va="center")
    ax.text(4.12, _series("ESM-2 650M Only", "score_length_spearman")[-1], "−0.61", fontsize=6.8, fontweight="bold", color=C_AMBER, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in budgets])
    ax.set_xlim(-0.25, 4.65)
    ax.set_ylabel(r"Score–length Spearman $\rho$")
    ax.set_ylim(-0.74, 0.62)
    ax.grid(axis="y", zorder=0)
    add_panel_label(ax, "c", x=-0.16, y=1.06)
    ax.set_title("Length-bias drift across budgets", pad=10)

    fig.legend(legend_handles, legend_labels, loc="lower center", bbox_to_anchor=(0.51, 0.015), ncol=7, frameon=False, fontsize=7.3, columnspacing=1.0, handlelength=2.1)
    save_fig_pair(fig, fig_dir, stem)


# ---------------------------------------------------------------------------
# Fig 6 / Fig 7: Mega-Scale Wet-Lab Proteolysis Mechanistic Dissociation
# ---------------------------------------------------------------------------
def build_fig6_megascale_wetlab(fig_dir: Path, stem: str = "fig6_megascale_wetlab") -> None:
    audit = json.loads((REPO_ROOT / "autoresearch" / "megascale_wetlab_audit" / "megascale_wetlab_audit.json").read_text(encoding="utf-8"))
    if1_audit = json.loads((REPO_ROOT / "autoresearch" / "esm_if1_baseline" / "esm_if1_comparator_audit.json").read_text(encoding="utf-8"))
    c1 = audit["cohort1_within_domain"]
    c1_by_m = {r["method"]: r for r in c1["rows"]}
    for r in if1_audit["megascale_cohort1"]:
        c1_by_m[r["method"]] = r
    feat = c1["feature_partial_correlations"]

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.35))
    fig.subplots_adjust(wspace=0.40, left=0.075, right=0.985, top=0.83, bottom=0.14)

    # Panel a: Horizontal Cleveland dot-and-interval plot (zero rotated label clutter)
    ax = axes[0]
    order = [
        ("ProteinMPNN Only", "MPNN Only", C_SLATE),
        ("ESM-IF1 Only", "IF1 Only", "#BE185D"),
        ("ESM-2 650M Only", "ESM-2 Only", C_SKY),
        ("MPNN + Sanity Gate", "MPNN+Gate", C_SLATE),
        ("H1 Only (Rank Disagr.)", "RC (MPNN)", C_EMERALD),
        ("H1 (ESM-IF1 + ESM-2)", "RC (IF1)", C_TEAL),
        ("H6 v1 (Spectral Geom.)", "SG-Global", C_FAIL),
        ("He1 v1 (Global Z)", "He1-Global", C_OCEAN),
        ("He1-CrossFam v1 (IF1+ESM2)", "He1 (IF1)", C_IF1),
        ("He1 v2 (Length-Stratified)", "He1-Stratified", C_OCEAN),
    ]
    y_pos = np.arange(len(order))[::-1]
    base_pct = c1["base_folded_gt1"] * 100.0
    ax.axvline(base_pct, color=C_SLATE, linestyle=":", linewidth=1.0, label="Pool baseline (79.2%)", zorder=1)

    for idx_y, (m_key, lbl, col) in zip(y_pos, order):
        r = c1_by_m[m_key]
        f1 = r["folded_gt1_rate"] * 100.0
        lo = r["folded_gt1_ci"][0] * 100.0
        hi = r["folded_gt1_ci"][1] * 100.0
        f2 = r["folded_gt2_rate"] * 100.0
        is_rc = "RC" in lbl
        ax.hlines(idx_y, lo, hi, color=col, lw=2.2 if is_rc else 1.4, alpha=0.85, zorder=2)
        ax.scatter([f1], [idx_y], s=54 if is_rc else 38, color=col, edgecolor="white", lw=0.6, zorder=4, label=r"Folded ($\Delta G > 1$)" if idx_y == y_pos[0] else None)
        ax.scatter([f2], [idx_y], s=32, marker="D", color="white", edgecolor=col, lw=1.1, zorder=4, label=r"Stable ($\Delta G > 2$)" if idx_y == y_pos[0] else None)
        if is_rc:
            ax.text(hi + 1.0, idx_y, f"{f1:.1f}%", va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in order], fontsize=7.3)
    for ticklabel, (_, lbl, col) in zip(ax.get_yticklabels(), order):
        if "RC" in lbl:
            ticklabel.set_fontweight("bold")
            ticklabel.set_color(col)
    ax.set_xlim(46, 102)
    ax.set_xlabel("Wet-lab success rate (%)")
    ax.grid(axis="x", zorder=0)
    add_panel_label(ax, "a", x=-0.28, y=1.10)
    ax.set_title("Wet-lab stability triage (N = 1,440)", pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 0.99), ncol=2, frameon=False, fontsize=6.4, columnspacing=0.8)

    # Panel b: Diverging Sign-Inversion Panel with direct value annotations
    ax = axes[1]
    sig_labels = [
        "ProteinMPNN\n" + r"($s_{\mathrm{struct}}$)",
        "ESM-2\n" + r"($s_{\mathrm{seq}}$)",
        "Spectral ent.\n" + r"(SG $S_{\mathrm{spec}}$)",
        "Neg. aniso.\n" + r"(SG $-A$)",
    ]
    a120 = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "ablation_table_real_120.json").read_text(encoding="utf-8"))
    a120_pc = {r["signal"]: r["partial_scTM"] for r in a120["partial_correlations"]}
    gen_vals = [a120_pc["ProteinMPNN (s_struct)"], a120_pc["ESM-2 650M (s_seq)"], a120_pc["H6 Spectral Entropy"], a120_pc["H6 -Anisotropy"]]
    nat_dg_vals = [feat["NATURAL_720"]["s_struct_partial_rho"], feat["NATURAL_720"]["s_seq_partial_rho"], feat["NATURAL_720"]["spec_ent_partial_rho"], feat["NATURAL_720"]["neg_aniso_partial_rho"]]
    dn_dg_vals = [feat["DENOVO_720"]["s_struct_partial_rho"], feat["DENOVO_720"]["s_seq_partial_rho"], feat["DENOVO_720"]["spec_ent_partial_rho"], feat["DENOVO_720"]["neg_aniso_partial_rho"]]

    y = np.arange(len(sig_labels))
    h = 0.25
    ax.axvspan(-0.24, 0.0, color=C_FAIL_BG, alpha=0.85, zorder=0)
    b_g = ax.barh(y - h, gen_vals, height=h, color=C_FAIL, edgecolor="none", label=r"Natural gen. scTM $|$ $L$", zorder=3)
    b_n = ax.barh(y, nat_dg_vals, height=h, color=C_OCEAN, edgecolor="none", label=r"Wet-lab $\Delta G$ natural ($n=720$)", zorder=3)
    b_d = ax.barh(y + h, dn_dg_vals, height=h, color=C_EMERALD, edgecolor="none", label=r"Wet-lab $\Delta G$ de novo ($n=720$)", zorder=3)
    ax.axvline(0.0, color=C_SPINE, linewidth=0.85, zorder=2)

    for bar in list(b_g) + list(b_n) + list(b_d):
        w = bar.get_width()
        if abs(w) >= 0.09:
            ha = "left" if w >= 0 else "right"
            dx = 0.012 if w >= 0 else -0.012
            ax.text(w + dx, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}".replace("-", "−"), va="center", ha=ha, fontsize=6.0, color=C_INK)

    ax.set_yticks(y)
    ax.set_yticklabels(sig_labels, fontsize=7.2)
    ax.set_ylim(3.55, -0.70)
    ax.set_xlim(-0.24, 0.66)
    ax.set_xlabel(r"Length-controlled partial Spearman $\rho$")
    ax.grid(axis="x", zorder=0)
    add_panel_label(ax, "b", x=-0.30, y=1.07)
    ax.set_title(r"Signal inversion: collapse vs. $\Delta G_{\mathrm{folding}}$", pad=14)
    ax.legend(loc="upper right", frameon=False, fontsize=6.4)

    # Panel c: Coverage vs AUROC with non-overlapping leader lines
    ax = axes[2]
    ax.axvspan(35.0, 47.0, ymin=(0.64 - 0.41) / (0.74 - 0.41), ymax=1.0, color=C_MINT_BG, alpha=0.85, zorder=0)
    ax.axhline(0.50, color=C_SLATE, linestyle="--", linewidth=0.85, alpha=0.75, zorder=1)

    scatter_specs = [
        ("ProteinMPNN Only", "MPNN", C_SLATE, "o", (-10, 9), False, "center"),
        ("ESM-IF1 Only", "IF1", "#BE185D", "v", (-12, 8), False, "center"),
        ("ESM-2 + Sanity Gate", "ESM-2+G", C_SKY, "^", (7, -2), False, "left"),
        ("H1 Only (Rank Disagr.)", "RC (MPNN)\nPF1 = 0.754", C_EMERALD, "*", (-12, -20), True, "right"),
        ("H1 (ESM-IF1 + ESM-2)", "RC (IF1+E2)\nPF1 = 0.796", C_TEAL, "*", (8, -20), True, "left"),
        ("H6 v1 (Spectral Geom.)", "SG-Global", C_FAIL, "X", (7, -3), False, "left"),
        ("He1-CrossFam v1 (IF1+ESM2)", "He1 (IF1)", C_IF1, "P", (-8, -17), True, "right"),
        ("He1 v1 (Global Z)", "He1-Global", C_OCEAN, "D", (-26, 12), True, "right"),
        ("He1-Pareto-Hybrid (alpha=0.1)", "Hybrid*", C_SKY, "P", (9, -12), True, "left"),
        ("He1 v2 (Length-Stratified)", "He1-Strat", C_OCEAN, "s", (-10, 9), False, "center"),
    ]
    for m_key, lbl, col, mk, (ox, oy), use_arrow, ha_val in scatter_specs:
        r = c1_by_m[m_key]
        cov = r["targets_covered"]
        auc = r["auroc_gt1"]
        sz = 135 if mk == "*" else 54
        ax.scatter([cov], [auc], color=col, marker=mk, s=sz, edgecolors="white" if mk != "*" else C_INK, linewidths=0.65, zorder=4)
        ap = dict(arrowstyle="-", color=C_MUTED, lw=0.65) if use_arrow else None
        ax.annotate(
            lbl, (cov, auc), xytext=(ox, oy), textcoords="offset points", ha=ha_val,
            fontsize=6.4, fontweight="bold" if "RC" in lbl or "IF1" in lbl else "normal",
            color=col if "RC" in lbl else C_INK, arrowprops=ap, zorder=6,
        )
    ax.set_xlabel("Domains covered (/60)")
    ax.set_ylabel(r"Wet-lab AUROC ($\Delta G > 1\ \mathrm{kcal\,mol}^{-1}$)")
    ax.set_xlim(18.5, 46.8)
    ax.set_ylim(0.41, 0.74)
    ax.grid(True, zorder=0)
    add_panel_label(ax, "c", x=-0.16, y=1.07)
    ax.set_title("Coverage vs. stability AUROC", pad=14)

    save_fig_pair(fig, fig_dir, stem)


# ---------------------------------------------------------------------------
# Extended Data Fig 2 / Fig S1: Threshold Sensitivity
# ---------------------------------------------------------------------------
def build_ext_fig2_threshold_sensitivity(fig_dir: Path, stem: str = "ext_fig2_threshold_sensitivity") -> None:
    audit = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "pooled_sensitivity_audit.json").read_text(encoding="utf-8"))
    taus = [70.0, 72.0, 74.0, 75.0, 76.0, 77.0, 77.5, 78.0, 79.0, 80.0]
    keys = [f"plddt_{t:.1f}" for t in taus]
    method_styles = [
        ("He1 Evolved (Ours)", "He1-Global", C_EMERALD, "-", "o", 2.3, 4.6),
        ("H6 Only (Spectral Geom.)", "SG Only (Spectral Geom.)", C_OCEAN, "--", "s", 1.8, 4.2),
        ("ESM-2 650M Only", "ESM-2 650M Only", C_AMBER, "-.", "^", 1.5, 4.2),
        ("ProteinMPNN Only", "ProteinMPNN Only", C_FAIL, "-", "D", 1.6, 4.0),
        ("All Unfiltered", "All Unfiltered", C_MUTED, ":", "x", 1.5, 4.2),
    ]

    configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.15))
    fig.subplots_adjust(wspace=0.24, left=0.065, right=0.98, top=0.79, bottom=0.16)

    for panel_letter, ax, vname, title in [
        ("a", ax1, "pooled_unique11_156", "Calibration-11 targets (N = 156, Top-39)"),
        ("b", ax2, "v3_clean_96", "Clean-6 targets (N = 96, Top-24)"),
    ]:
        view = audit[vname]
        by_m = {m["method"]: m for m in view["methods"]}
        ax.axvspan(75.0, 80.0, color="#FEF3C7", alpha=0.45, zorder=0, label="ESMFold pLDDT [75, 80] zone")
        for m_name, disp_lbl, col, ls, mk, lw, ms in method_styles:
            sw = by_m[m_name]["threshold_sweep"]
            ax.plot(taus, [sw[k] * 100.0 for k in keys], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=disp_lbl, zorder=3)
        ax.axvline(80.0, color=C_SPINE, linestyle="--", linewidth=0.85, alpha=0.75)
        ax.axvline(77.5, color=C_SLATE, linestyle=":", linewidth=0.85, alpha=0.65)
        add_panel_label(ax, panel_letter, x=-0.11, y=1.06)
        ax.set_title(title, pad=10)
        ax.set_xlabel(r"ESMFold pLDDT cutoff $\tau$ ($\mathrm{scTM} > 0.80$, $\mathrm{scRMSD} < 2.0\ \mathrm{\AA}$)")
        ax.set_ylabel("Pass rate (%)")
        ax.set_xlim(69.5, 80.6)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", zorder=0)
        frac_75_80 = view["esmfold_distribution"]["frac_plddt_75_to_80"] * 100.0
        ax.text(77.5, 11.5, f"{frac_75_80:.1f}% of designs\nfall in pLDDT [75, 80]", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#92400E")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=3, frameon=False, fontsize=7.6, columnspacing=1.3)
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
