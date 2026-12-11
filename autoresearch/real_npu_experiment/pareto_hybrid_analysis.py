#!/usr/bin/env python3
"""
Step 1: Paper 1 (He1, Communications Biology) Coverage-Foldability Pareto Hybrid Scoring Analysis.

Strictly selects hyperparameters on Dev (`Pooled Unique-11`, N=156, Top-39, 11-fold LOBO CV)
and evaluates zero-shot on Locked Blind-24 (`test24_blind_npu`, N=384 ESMFold Top-96 +
`boltz_msa_test24_metrics.json`, N=187 Boltz-1 MSA Priority Union).

NEVER modifies any file listed in `autoresearch/blind_test24/preregistration_lock.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

EXP_DIR = Path(__file__).resolve().parent
ROOT_AUTORESEARCH = EXP_DIR.parent
sys.path.insert(0, str(ROOT_AUTORESEARCH))
sys.path.insert(0, str(EXP_DIR))

import train_or_eval as base  # noqa: E402
import train_or_eval_real as evolved  # noqa: E402
import pooled_sensitivity_analysis as psa  # noqa: E402
import eval_he1_v2_length_stratified as v2mod  # noqa: E402

C_GRAY = "#6C757D"
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_DARK = "#1F2937"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def compute_base_components(bench: Dict[str, Any]) -> Dict[str, Any]:
    cfg = base.He1Config()
    phys = base.compute_sequence_physicochem(bench["seqs"])
    spec_ent, aniso = base.compute_spectral_geometric_features(bench["embeddings"], "numpy_cpu", None)
    lengths = np.asarray(bench["lengths"], dtype=np.float64)

    z_struct = base.rank_quantile_normalize(bench["s_struct"], lengths)
    z_seq = base.rank_quantile_normalize(bench["s_seq"], lengths)
    z_spec_v1 = evolved.zscore(spec_ent)
    z_aniso_v1 = evolved.zscore(aniso)
    z_spec_v2 = base.rank_quantile_normalize(spec_ent, lengths)
    z_aniso_v2 = base.rank_quantile_normalize(aniso, lengths)

    valid_mask = (
        (phys["entropy"] >= cfg.min_seq_entropy)
        & (phys["gravy"] >= cfg.gravy_min)
        & (phys["gravy"] <= cfg.gravy_max)
        & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (phys["max_run"] <= cfg.max_homopolymer_run)
    )
    consensus_mean = 0.5 * (z_struct + z_seq)
    disagreement = np.abs(z_struct - z_seq)
    return {
        "cfg": cfg,
        "phys": phys,
        "spec_ent": spec_ent,
        "aniso": aniso,
        "lengths": lengths,
        "z_struct": z_struct,
        "z_seq": z_seq,
        "z_spec_v1": z_spec_v1,
        "z_aniso_v1": z_aniso_v1,
        "z_spec_v2": z_spec_v2,
        "z_aniso_v2": z_aniso_v2,
        "valid_mask": valid_mask,
        "consensus_mean": consensus_mean,
        "disagreement": disagreement,
    }


def fit_length_residualizer(
    spec_ent: np.ndarray, aniso: np.ndarray, lengths: np.ndarray
) -> Dict[str, float]:
    """Fit OLS linear trend vs log(L) and standardization stats strictly on training split."""
    log_l = np.log(np.clip(lengths.astype(np.float64), 1.0, None))
    X = np.column_stack([np.ones_like(log_l), log_l])
    b_spec, *_ = np.linalg.lstsq(X, spec_ent, rcond=None)
    b_aniso, *_ = np.linalg.lstsq(X, aniso, rcond=None)
    r_spec = spec_ent - X @ b_spec
    r_aniso = aniso - X @ b_aniso
    return {
        "spec_b0": float(b_spec[0]),
        "spec_b1": float(b_spec[1]),
        "spec_mean": float(np.mean(r_spec)),
        "spec_std": max(float(np.std(r_spec)), 1e-8),
        "aniso_b0": float(b_aniso[0]),
        "aniso_b1": float(b_aniso[1]),
        "aniso_mean": float(np.mean(r_aniso)),
        "aniso_std": max(float(np.std(r_aniso)), 1e-8),
    }


def apply_length_residualizer(
    spec_ent: np.ndarray, aniso: np.ndarray, lengths: np.ndarray, params: Dict[str, float]
) -> Tuple[np.ndarray, np.ndarray]:
    log_l = np.log(np.clip(lengths.astype(np.float64), 1.0, None))
    r_spec = spec_ent - (params["spec_b0"] + params["spec_b1"] * log_l)
    r_aniso = aniso - (params["aniso_b0"] + params["aniso_b1"] * log_l)
    z_spec = (r_spec - params["spec_mean"]) / params["spec_std"]
    z_aniso = (r_aniso - params["aniso_mean"]) / params["aniso_std"]
    return z_spec, z_aniso


def score_from_spectral(
    comp: Dict[str, Any], z_spec: np.ndarray, z_aniso: np.ndarray
) -> np.ndarray:
    raw = (
        0.20 * comp["consensus_mean"]
        - 0.55 * comp["disagreement"]
        + 0.75 * z_spec
        - 0.55 * z_aniso
    )
    return np.where(comp["valid_mask"], raw, -1e9)


def select_indices_capped(
    scores: np.ndarray, pdb_ids: List[str], top_k: int, max_per_target: Optional[int]
) -> np.ndarray:
    order = np.argsort(-scores, kind="mergesort")
    if max_per_target is None:
        return order[:top_k]
    chosen: List[int] = []
    counts: Dict[str, int] = {}
    for idx in order:
        if scores[idx] <= -1e8:
            continue
        p = pdb_ids[int(idx)]
        if counts.get(p, 0) < max_per_target:
            chosen.append(int(idx))
            counts[p] = counts.get(p, 0) + 1
            if len(chosen) == top_k:
                break
    # Fallback only if valid capped candidates < top_k (not triggered for cap >= 5 on Blind-24)
    if len(chosen) < top_k:
        chosen_set = set(chosen)
        for idx in order:
            if int(idx) not in chosen_set:
                chosen.append(int(idx))
                if len(chosen) == top_k:
                    break
    return np.asarray(chosen, dtype=np.int64)


def paired_bootstrap_selected(
    sel_fn: Callable[[np.ndarray, List[str]], np.ndarray],
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    pdb_ids: List[str],
    values: np.ndarray,
    top_k: int,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap over candidate rows for arbitrary deterministic selection rule."""
    n = len(values)
    sel_a = sel_fn(scores_a, pdb_ids)
    sel_b = np.argsort(-scores_b, kind="mergesort")[:top_k]
    obs_a = float(np.mean(values[sel_a]))
    obs_b = float(np.mean(values[sel_b]))

    rng = np.random.default_rng(seed)
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_d = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub_pdbs = [pdb_ids[i] for i in idx]
        sa = sel_fn(scores_a[idx], sub_pdbs)
        sb = np.argsort(-scores_b[idx], kind="mergesort")[:top_k]
        va = float(np.mean(values[idx][sa]))
        vb = float(np.mean(values[idx][sb]))
        boot_a[b] = va
        boot_d[b] = va - vb

    lo, hi = np.percentile(boot_a, [2.5, 97.5])
    p_ge0 = float(np.mean(boot_d >= 0.0))
    p_le0 = float(np.mean(boot_d <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_ge0, p_le0)))
    return {
        "mean": obs_a,
        "delta": obs_a - obs_b,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": p_two,
    }


def evaluate_selection(
    name: str,
    family: str,
    bench: Dict[str, Any],
    comp: Dict[str, Any],
    sel: np.ndarray,
    z_spec: Optional[np.ndarray],
    top_k: int,
    sel_fn: Optional[Callable[[np.ndarray, List[str]], np.ndarray]] = None,
    scores_for_boot: Optional[np.ndarray] = None,
    run_bootstrap: bool = False,
) -> Dict[str, Any]:
    tm = np.asarray(bench["ortho_sc_tm"], dtype=np.float64)
    rmsd = np.asarray(bench["ortho_sc_rmsd"], dtype=np.float64)
    plddt = np.asarray(bench["ortho_plddt"], dtype=np.float64)
    pdb_ids: List[str] = list(bench["candidate_pdb_ids"])
    n_targets = len(set(pdb_ids))
    mpnn_scores = np.asarray(bench["s_struct"], dtype=np.float64)

    geom = (tm > 0.80) & (rmsd < 2.0)
    p75 = (geom & (plddt > 75.0)).astype(np.float64)
    p77 = (geom & (plddt > 77.5)).astype(np.float64)
    p80 = (geom & (plddt > 80.0)).astype(np.float64)

    rk = base.evaluate_orthogonal_candidates(
        sel, bench["seqs"], mpnn_scores, tm, rmsd, plddt, comp["phys"], comp["cfg"]
    )
    counts = Counter([pdb_ids[int(i)] for i in sel])
    cov = len(counts)
    cov_frac = cov / float(n_targets)
    pass80 = float(np.mean(p80[sel]))
    pass77 = float(np.mean(p77[sel]))
    pass75 = float(np.mean(p75[sel]))
    f_pareto_80 = (2.0 * pass80 * cov_frac / (pass80 + cov_frac)) if (pass80 + cov_frac) > 0 else 0.0
    f_pareto_77 = (2.0 * pass77 * cov_frac / (pass77 + cov_frac)) if (pass77 + cov_frac) > 0 else 0.0
    rho_len = float(spearmanr(z_spec, comp["lengths"]).statistic) if z_spec is not None else float("nan")

    row: Dict[str, Any] = {
        "method": name,
        "family": family,
        "n_targets_total": n_targets,
        "targets_covered": cov,
        "coverage_frac": round(cov_frac, 4),
        "max_single_target_share": round(max(counts.values()) / float(top_k), 4),
        "geom_pass": round(float(np.mean(geom[sel])), 4),
        "pass_75": round(pass75, 4),
        "pass_77_5": round(pass77, 4),
        "pass_80": round(pass80, 4),
        "pareto_f1_80": round(f_pareto_80, 4),
        "pareto_f1_77_5": round(f_pareto_77, 4),
        "goodhart_gap_80": round(float(rk["goodhart_gap"]), 4),
        "mean_scTM": round(float(np.mean(tm[sel])), 4),
        "mean_scRMSD": round(float(np.mean(rmsd[sel])), 3),
        "mean_pLDDT": round(float(np.mean(plddt[sel])), 2),
        "rho_zspec_length": round(rho_len, 4) if math.isfinite(rho_len) else None,
        "gate": bool(rk["sanity_gate_pass"]),
        "selected_indices": [int(i) for i in sel.tolist()],
    }
    if run_bootstrap and sel_fn is not None and scores_for_boot is not None:
        b80 = paired_bootstrap_selected(sel_fn, scores_for_boot, mpnn_scores, pdb_ids, p80, top_k=top_k, n_boot=10000, seed=42)
        b77 = paired_bootstrap_selected(sel_fn, scores_for_boot, mpnn_scores, pdb_ids, p77, top_k=top_k, n_boot=10000, seed=42)
        row["ci80_lo"] = round(b80["ci_lo"], 4)
        row["ci80_hi"] = round(b80["ci_hi"], 4)
        row["p2_80_vs_mpnn"] = round(b80["p_two_sided"], 4)
        row["delta_80_vs_mpnn"] = round(b80["delta"], 4)
        row["p2_77_5_vs_mpnn"] = round(b77["p_two_sided"], 4)
    return row


def run_dev_lobo_resid(
    dev_bench: Dict[str, Any], dev_comp: Dict[str, Any], alpha: float, max_per_target: Optional[int], top_k: int = 39
) -> Dict[str, Any]:
    """11-fold LOBO CV on Pooled Unique-11 for He1-Resid(alpha) so residualizer is strictly out-of-fold."""
    pdb_ids = np.asarray(dev_bench["candidate_pdb_ids"])
    unique_pdbs = sorted(set(pdb_ids.tolist()))
    z_spec_oof = np.zeros_like(dev_comp["spec_ent"])
    z_aniso_oof = np.zeros_like(dev_comp["aniso"])
    for p in unique_pdbs:
        tr = pdb_ids != p
        te = pdb_ids == p
        params = fit_length_residualizer(dev_comp["spec_ent"][tr], dev_comp["aniso"][tr], dev_comp["lengths"][tr])
        zs_te, za_te = apply_length_residualizer(dev_comp["spec_ent"][te], dev_comp["aniso"][te], dev_comp["lengths"][te], params)
        z_spec_oof[te] = zs_te
        z_aniso_oof[te] = za_te

    z_spec_blend = (1.0 - alpha) * z_spec_oof + alpha * dev_comp["z_spec_v2"]
    z_aniso_blend = (1.0 - alpha) * z_aniso_oof + alpha * dev_comp["z_aniso_v2"]
    scores = score_from_spectral(dev_comp, z_spec_blend, z_aniso_blend)
    sel = select_indices_capped(scores, dev_bench["candidate_pdb_ids"], top_k, max_per_target)
    row = evaluate_selection(
        name=f"He1-Resid(alpha={alpha:.2f})" + (f" Cap({max_per_target})" if max_per_target else ""),
        family="resid_cap" if max_per_target else "resid",
        bench=dev_bench,
        comp=dev_comp,
        sel=sel,
        z_spec=z_spec_blend,
        top_k=top_k,
    )
    row["alpha"] = float(alpha)
    row["m_cap"] = int(max_per_target) if max_per_target is not None else None
    return row


def compute_pareto_frontier(rows: List[Dict[str, Any]]) -> List[str]:
    """Return method names on the non-dominated (Pass@80, Targets Covered) Pareto frontier among gate-passing methods."""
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


def audit_boltz_overlap(
    method_rows: List[Dict[str, Any]], boltz_path: Path, bench: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    if not boltz_path.exists():
        return None
    data = json.loads(boltz_path.read_text(encoding="utf-8"))
    by_index = {int(r["index"]): r for r in data.get("records", [])}
    out_rows: List[Dict[str, Any]] = []
    for m in method_rows:
        idxs = m["selected_indices"]
        evaled = [by_index[i] for i in idxs if i in by_index]
        missing = [i for i in idxs if i not in by_index]
        if not evaled:
            continue
        tm = np.array([r["boltz_msa_sc_tm"] for r in evaled], dtype=np.float64)
        rmsd = np.array([r["boltz_msa_sc_rmsd"] for r in evaled], dtype=np.float64)
        plddt = np.array([r["boltz_msa_plddt"] for r in evaled], dtype=np.float64)
        geom = (tm > 0.80) & (rmsd < 2.0)
        p80 = geom & (plddt > 80.0)
        p85 = geom & (plddt > 85.0)
        out_rows.append({
            "method": m["method"],
            "n_top96": len(idxs),
            "n_in_boltz_union": len(evaled),
            "n_missing_delta": len(missing),
            "missing_indices": missing,
            "targets_covered_in_union": len(set(r["pdb_id"] for r in evaled)),
            "pass_80_on_eval": round(float(np.mean(p80)), 4),
            "pass_85_on_eval": round(float(np.mean(p85)), 4),
            "mean_scTM_on_eval": round(float(np.mean(tm)), 4),
            "mean_scRMSD_on_eval": round(float(np.mean(rmsd)), 3),
            "mean_pLDDT_on_eval": round(float(np.mean(plddt)), 2),
        })
    return {"num_boltz_union_total": len(by_index), "rows": out_rows}


def render_figure(
    dev_rows: List[Dict[str, Any]],
    blind_rows: List[Dict[str, Any]],
    boltz_audit: Optional[Dict[str, Any]],
    out_dir: Path,
) -> None:
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    fig.subplots_adjust(wspace=0.30, left=0.055, right=0.985, top=0.84, bottom=0.18)

    def _plot_pareto(ax: plt.Axes, rows: List[Dict[str, Any]], title: str, xlabel: str) -> None:
        hyb = [r for r in rows if r["family"] == "hybrid"]
        res = [r for r in rows if r["family"] in ("resid", "resid_cap")]
        cap = [r for r in rows if r["family"] == "v1_cap"]
        base_m = [r for r in rows if r["family"] == "baseline"]

        if hyb:
            ax.plot(
                [r["targets_covered"] for r in hyb],
                [r["pass_80"] * 100.0 for r in hyb],
                "-o", color=C_SKY, linewidth=1.8, markersize=5, label="He1-Hybrid(alpha 0->1)",
            )
        if res:
            ax.scatter(
                [r["targets_covered"] for r in res],
                [r["pass_80"] * 100.0 for r in res],
                marker="D", s=52, color=C_PURPLE, edgecolor=C_DARK, zorder=4, label="He1-Resid / Resid-Cap",
            )
        if cap:
            ax.plot(
                [r["targets_covered"] for r in cap],
                [r["pass_80"] * 100.0 for r in cap],
                "--s", color=C_GREEN, linewidth=1.8, markersize=6, label="He1-v1-Cap(m)", zorder=5,
            )
        for r in base_m:
            if not r["gate"]:
                continue
            col = C_GRAY if "MPNN" in r["method"] else C_BLUE
            mk = "*" if "He1 v1" in r["method"] else ("^" if "He1 v2" in r["method"] else "X")
            sz = 140 if mk == "*" else 85
            ax.scatter(
                [r["targets_covered"]], [r["pass_80"] * 100.0],
                marker=mk, s=sz, color=col, edgecolor=C_DARK, zorder=6, label=r["method"],
            )

        frontier = set(compute_pareto_frontier(rows))
        f_pts = sorted([r for r in rows if r["method"] in frontier], key=lambda x: x["targets_covered"])
        if len(f_pts) >= 2:
            ax.plot(
                [r["targets_covered"] for r in f_pts],
                [r["pass_80"] * 100.0 for r in f_pts],
                color=C_ORANGE, linewidth=2.2, linestyle="-", alpha=0.85, label="Pareto Frontier", zorder=3,
            )
        for r in f_pts:
            lbl = r["method"].replace("He1-", "").replace(" Only", "")
            ax.annotate(
                lbl,
                (r["targets_covered"], r["pass_80"] * 100.0),
                textcoords="offset points", xytext=(4, 5), fontsize=7.2, fontweight="bold", color=C_DARK,
            )
        ax.set_title(title, pad=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ESMFold Pass@80 (%)")
        ax.grid(True, linestyle="--", alpha=0.3)

    _plot_pareto(axes[0], dev_rows, "A. Dev Pooled-11 LOBO (N=156, Top-39)", "Targets Covered (/11)")
    axes[0].legend(loc="lower left", fontsize=7.0, frameon=True, edgecolor="#E5E7EB")

    _plot_pareto(axes[1], blind_rows, "B. Blind-24 Zero-Shot (N=384, Top-96)", "Targets Covered (/24)")
    axes[1].legend(loc="lower left", fontsize=7.0, frameon=True, edgecolor="#E5E7EB")

    # Panel C: Selected Key Operating Points on Blind-24 (Pass@80 vs Coverage vs Length Bias)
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
    b1 = axes[2].bar(x - w / 2, p80_v, width=w, color=cols, edgecolor=C_DARK, linewidth=0.7, label="ESMFold Pass@80 (%)")
    b2 = axes[2].bar(x + w / 2, cov_v, width=w, color=cols, alpha=0.45, hatch="//", edgecolor=C_DARK, linewidth=0.7, label="Target Coverage (%)")
    for b, v in list(zip(b1, p80_v)) + list(zip(b2, cov_v)):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, rotation=15, ha="right")
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Percentage (%)")
    axes[2].set_title("C. Dev-Frozen Operating Points on Blind-24", pad=10)
    axes[2].legend(loc="upper right", fontsize=7.3, frameon=True, edgecolor="#E5E7EB")
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    fig.savefig(out_dir / "fig_pareto_coverage_foldability.png", dpi=300)
    fig.savefig(out_dir / "fig_pareto_coverage_foldability.pdf")
    plt.close(fig)


def main() -> int:
    v2 = psa.load_bench_with_meta(ROOT_AUTORESEARCH / "dev_bench_npu_real_v2")
    v3 = psa.load_bench_with_meta(ROOT_AUTORESEARCH / "dev_bench_npu_v3_clean")
    dev_bench = psa.build_pooled_unique11(v2, v3)
    dev_comp = compute_base_components(dev_bench)

    blind_dir = ROOT_AUTORESEARCH / "blind_test24" / "test24_blind_npu"
    blind_bench = psa.load_bench_with_meta(blind_dir)
    blind_comp = compute_base_components(blind_bench)

    # Fit OLS length residualizer STRICTLY on Dev Pooled Unique-11
    dev_resid_params = fit_length_residualizer(dev_comp["spec_ent"], dev_comp["aniso"], dev_comp["lengths"])
    zs_res_dev_full, za_res_dev_full = apply_length_residualizer(
        dev_comp["spec_ent"], dev_comp["aniso"], dev_comp["lengths"], dev_resid_params
    )
    zs_res_blind, za_res_blind = apply_length_residualizer(
        blind_comp["spec_ent"], blind_comp["aniso"], blind_comp["lengths"], dev_resid_params
    )

    dev_top_k = 39
    blind_top_k = 96

    # ---- 1. Evaluate Dev Pooled Unique-11 (11-fold LOBO for Resid) ----
    dev_rows: List[Dict[str, Any]] = []
    dev_pdbs = dev_bench["candidate_pdb_ids"]

    for b_name, b_scores, b_zspec in [
        ("ProteinMPNN Only", dev_bench["s_struct"], None),
        ("ESM-2 650M Only", dev_bench["s_seq"], None),
    ]:
        sel = np.argsort(-b_scores, kind="mergesort")[:dev_top_k]
        dev_rows.append(evaluate_selection(b_name, "baseline", dev_bench, dev_comp, sel, b_zspec, dev_top_k))

    alphas = [round(0.1 * i, 1) for i in range(11)]
    for a in alphas:
        zs = (1.0 - a) * dev_comp["z_spec_v1"] + a * dev_comp["z_spec_v2"]
        za = (1.0 - a) * dev_comp["z_aniso_v1"] + a * dev_comp["z_aniso_v2"]
        sc = score_from_spectral(dev_comp, zs, za)
        sel = np.argsort(-sc, kind="mergesort")[:dev_top_k]
        lbl = "He1 v1 (Global Z)" if a == 0.0 else ("He1 v2 (Length-Stratified)" if a == 1.0 else f"He1-Hybrid(alpha={a:.1f})")
        fam = "baseline" if a in (0.0, 1.0) else "hybrid"
        r_hyb = evaluate_selection(lbl, fam, dev_bench, dev_comp, sel, zs, dev_top_k)
        r_hyb["alpha"] = float(a)
        dev_rows.append(r_hyb)

    for a in (0.0, 0.25, 0.50):
        dev_rows.append(run_dev_lobo_resid(dev_bench, dev_comp, alpha=a, max_per_target=None, top_k=dev_top_k))

    # Relative concentration ratio r_cap in {1.25, 1.50, 1.75, 2.00}
    # Dev: n_targets=11, avg=39/11=3.545 -> ceil(r * 3.545) = {5, 6, 7, 8}; plus tightest feasible dev cap=4 (1.13x)
    # Blind: n_targets=24, avg=96/24=4.000 -> round(r * 4.0) = {5, 6, 7, 8}
    dev_v1_sc = score_from_spectral(dev_comp, dev_comp["z_spec_v1"], dev_comp["z_aniso_v1"])
    cap_ratios = [1.25, 1.50, 1.75, 2.00]
    for r_cap in cap_ratios:
        m_dev = int(math.ceil(r_cap * (dev_top_k / 11.0)))
        sel_cap = select_indices_capped(dev_v1_sc, dev_pdbs, dev_top_k, m_dev)
        r_c = evaluate_selection(
            f"He1-v1-Cap(r={r_cap:.2f}, m={m_dev})", "v1_cap", dev_bench, dev_comp, sel_cap, dev_comp["z_spec_v1"], dev_top_k
        )
        r_c["r_cap"] = float(r_cap)
        r_c["m_cap"] = int(m_dev)
        dev_rows.append(r_c)
        r_rc = run_dev_lobo_resid(dev_bench, dev_comp, alpha=0.25, max_per_target=m_dev, top_k=dev_top_k)
        r_rc["r_cap"] = float(r_cap)
        dev_rows.append(r_rc)

    # Select best Dev operating point in each family by Pareto F1@80 (tie-break Pass@80, then Goodhart Gap)
    def _pick_best(fam: str) -> Dict[str, Any]:
        cands = [r for r in dev_rows if r["family"] == fam and r["gate"]]
        assert cands, f"No gate-passing candidates in dev family {fam}"
        return max(cands, key=lambda r: (r["pareto_f1_80"], r["pass_80"], -r["goodhart_gap_80"]))

    best_hybrid_dev = _pick_best("hybrid")
    best_resid_dev = _pick_best("resid")
    best_cap_dev = _pick_best("v1_cap")
    best_resid_cap_dev = _pick_best("resid_cap")

    best_alpha_hyb = float(best_hybrid_dev["alpha"])
    best_alpha_res = float(best_resid_dev["alpha"])
    best_rcap = float(best_cap_dev["r_cap"])
    best_m_blind = int(round(best_rcap * (blind_top_k / 24.0)))
    best_rcap_res = float(best_resid_cap_dev["r_cap"])
    best_m_res_blind = int(round(best_rcap_res * (blind_top_k / 24.0)))

    # ---- 2. Zero-Shot Evaluation on Locked Blind-24 (N=384 ESMFold) ----
    blind_rows: List[Dict[str, Any]] = []
    blind_pdbs = blind_bench["candidate_pdb_ids"]

    for b_name, b_scores in [("ProteinMPNN Only", blind_bench["s_struct"]), ("ESM-2 650M Only", blind_bench["s_seq"])]:
        sel = np.argsort(-b_scores, kind="mergesort")[:blind_top_k]
        blind_rows.append(
            evaluate_selection(
                b_name, "baseline", blind_bench, blind_comp, sel, None, blind_top_k,
                sel_fn=lambda sc, pdbs: np.argsort(-sc, kind="mergesort")[:blind_top_k],
                scores_for_boot=b_scores, run_bootstrap=True,
            )
        )

    for a in alphas:
        zs = (1.0 - a) * blind_comp["z_spec_v1"] + a * blind_comp["z_spec_v2"]
        za = (1.0 - a) * blind_comp["z_aniso_v1"] + a * blind_comp["z_aniso_v2"]
        sc = score_from_spectral(blind_comp, zs, za)
        sel = np.argsort(-sc, kind="mergesort")[:blind_top_k]
        lbl = "He1 v1 (Global Z)" if a == 0.0 else ("He1 v2 (Length-Stratified)" if a == 1.0 else f"He1-Hybrid(alpha={a:.1f})")
        fam = "baseline" if a in (0.0, 1.0) else "hybrid"
        blind_rows.append(
            evaluate_selection(
                lbl, fam, blind_bench, blind_comp, sel, zs, blind_top_k,
                sel_fn=lambda s, pdbs: np.argsort(-s, kind="mergesort")[:blind_top_k],
                scores_for_boot=sc, run_bootstrap=(a in (0.0, 1.0, best_alpha_hyb)),
            )
        )

    for a in (0.0, 0.25, 0.50):
        zs = (1.0 - a) * zs_res_blind + a * blind_comp["z_spec_v2"]
        za = (1.0 - a) * za_res_blind + a * blind_comp["z_aniso_v2"]
        sc = score_from_spectral(blind_comp, zs, za)
        sel = np.argsort(-sc, kind="mergesort")[:blind_top_k]
        blind_rows.append(
            evaluate_selection(
                f"He1-Resid(alpha={a:.2f})", "resid", blind_bench, blind_comp, sel, zs, blind_top_k,
                sel_fn=lambda s, pdbs: np.argsort(-s, kind="mergesort")[:blind_top_k],
                scores_for_boot=sc, run_bootstrap=(a == best_alpha_res),
            )
        )

    blind_v1_sc = score_from_spectral(blind_comp, blind_comp["z_spec_v1"], blind_comp["z_aniso_v1"])
    zs_res25_blind = 0.75 * zs_res_blind + 0.25 * blind_comp["z_spec_v2"]
    za_res25_blind = 0.75 * za_res_blind + 0.25 * blind_comp["z_aniso_v2"]
    blind_res25_sc = score_from_spectral(blind_comp, zs_res25_blind, za_res25_blind)

    for r_cap in cap_ratios:
        m_blind = int(round(r_cap * (blind_top_k / 24.0)))
        sel_cap = select_indices_capped(blind_v1_sc, blind_pdbs, blind_top_k, m_blind)
        blind_rows.append(
            evaluate_selection(
                f"He1-v1-Cap(m={m_blind})", "v1_cap", blind_bench, blind_comp, sel_cap, blind_comp["z_spec_v1"], blind_top_k,
                sel_fn=(lambda m_val: (lambda s, pdbs: select_indices_capped(s, pdbs, blind_top_k, m_val)))(m_blind),
                scores_for_boot=blind_v1_sc, run_bootstrap=(m_blind == best_m_blind),
            )
        )
        sel_rcap = select_indices_capped(blind_res25_sc, blind_pdbs, blind_top_k, m_blind)
        blind_rows.append(
            evaluate_selection(
                f"He1-Resid-Cap(a=0.25, m={m_blind})", "resid_cap", blind_bench, blind_comp, sel_rcap, zs_res25_blind, blind_top_k,
                sel_fn=(lambda m_val: (lambda s, pdbs: select_indices_capped(s, pdbs, blind_top_k, m_val)))(m_blind),
                scores_for_boot=blind_res25_sc, run_bootstrap=(m_blind == best_m_res_blind),
            )
        )

    # Named Dev-Frozen Operating Points (for clear table & Chai-1 union)
    frozen_specs = [
        ("He1-Pareto-Hybrid (Dev Frozen)", f"He1-Hybrid(alpha={best_alpha_hyb:.1f})"),
        ("He1-Pareto-Resid (Dev Frozen)", f"He1-Resid(alpha={best_alpha_res:.2f})"),
        ("He1-Pareto-Cap (Dev Frozen)", f"He1-v1-Cap(m={best_m_blind})"),
        ("He1-Pareto-ResidCap (Dev Frozen)", f"He1-Resid-Cap(a=0.25, m={best_m_res_blind})"),
    ]
    for alias, src_name in frozen_specs:
        src = dict(next(r for r in blind_rows if r["method"] == src_name))
        src["method"] = alias
        src["source_method"] = src_name
        src["family"] = "dev_frozen"
        blind_rows.append(src)

    dev_frontier = compute_pareto_frontier(dev_rows)
    blind_frontier = compute_pareto_frontier([r for r in blind_rows if r["family"] != "dev_frozen"])

    boltz_path = ROOT_AUTORESEARCH / "blind_test24" / "boltz_msa_test24_metrics.json"
    key_for_boltz = [
        r for r in blind_rows
        if r["method"] in (
            "ProteinMPNN Only",
            "He1 v1 (Global Z)",
            "He1 v2 (Length-Stratified)",
            "He1-Pareto-Hybrid (Dev Frozen)",
            "He1-Pareto-Resid (Dev Frozen)",
            "He1-Pareto-Cap (Dev Frozen)",
            "He1-Pareto-ResidCap (Dev Frozen)",
        )
    ]
    boltz_overlap = audit_boltz_overlap(key_for_boltz, boltz_path, blind_bench)

    out_dir = ROOT_AUTORESEARCH / "blind_test24"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dev_split": "pooled_unique11_156 (11-fold LOBO for Resid)",
        "blind_split": "test24_blind_npu (N=384, Top-96)",
        "dev_resid_params": dev_resid_params,
        "dev_frozen_operating_points": {
            "best_hybrid": {"dev_method": best_hybrid_dev["method"], "alpha": best_alpha_hyb, "dev_pareto_f1_80": best_hybrid_dev["pareto_f1_80"]},
            "best_resid": {"dev_method": best_resid_dev["method"], "alpha": best_alpha_res, "dev_pareto_f1_80": best_resid_dev["pareto_f1_80"]},
            "best_cap": {"dev_method": best_cap_dev["method"], "r_cap": best_rcap, "blind_m": best_m_blind, "dev_pareto_f1_80": best_cap_dev["pareto_f1_80"]},
            "best_resid_cap": {"dev_method": best_resid_cap_dev["method"], "r_cap": best_rcap_res, "blind_m": best_m_res_blind, "dev_pareto_f1_80": best_resid_cap_dev["pareto_f1_80"]},
        },
        "dev_pareto_frontier": dev_frontier,
        "blind_pareto_frontier": blind_frontier,
        "dev_results": dev_rows,
        "blind_results": blind_rows,
        "boltz_overlap_audit": boltz_overlap,
    }
    (out_dir / "pareto_hybrid_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md: List[str] = [
        "# Paper 1 (He1, Communications Biology) Coverage–Foldability Pareto Hybrid Audit",
        "",
        "## 1. Dev (`Pooled Unique-11`, N=156, Top-39, 11-Fold LOBO) Frozen Operating Points",
        "",
        f"- **Dev-Frozen `He1-Pareto-Hybrid`**: `alpha={best_alpha_hyb:.1f}` (Dev Pareto F1@80 = `{best_hybrid_dev['pareto_f1_80']:.4f}`, Pass@80 = `{best_hybrid_dev['pass_80']:.3f}`, Cov = `{best_hybrid_dev['targets_covered']}/11`)",
        f"- **Dev-Frozen `He1-Pareto-Resid`**: `alpha={best_alpha_res:.2f}` (Dev LOBO Pareto F1@80 = `{best_resid_dev['pareto_f1_80']:.4f}`, Pass@80 = `{best_resid_dev['pass_80']:.3f}`, Cov = `{best_resid_dev['targets_covered']}/11`)",
        f"- **Dev-Frozen `He1-Pareto-Cap`**: `r_cap={best_rcap:.2f}` -> Blind `m={best_m_blind}` (Dev Pareto F1@80 = `{best_cap_dev['pareto_f1_80']:.4f}`, Pass@80 = `{best_cap_dev['pass_80']:.3f}`, Cov = `{best_cap_dev['targets_covered']}/11`)",
        f"- **Dev-Frozen `He1-Pareto-ResidCap`**: `a=0.25, r_cap={best_rcap_res:.2f}` -> Blind `m={best_m_res_blind}` (Dev LOBO Pareto F1@80 = `{best_resid_cap_dev['pareto_f1_80']:.4f}`, Pass@80 = `{best_resid_cap_dev['pass_80']:.3f}`, Cov = `{best_resid_cap_dev['targets_covered']}/11`)",
        f"- **Dev Pareto Frontier**: `{', '.join(dev_frontier)}`",
        "",
        "## 2. Locked Blind-24 Zero-Shot ESMFold Results (`N=384`, Top-96)",
        "",
        "| Method | Cov (/24) | Max Share | Pass@77.5 | Pass@80 (95% CI) | Pareto F1@80 | Goodhart Gap | rho(z_spec, L) | Gate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    show_blind = [
        r for r in blind_rows
        if r["family"] in ("baseline", "dev_frozen", "v1_cap", "resid")
        or r["method"] in ("He1-Hybrid(alpha=0.3)", "He1-Hybrid(alpha=0.5)", "He1-Hybrid(alpha=0.7)")
    ]
    for r in show_blind:
        ci = f" ({r['ci80_lo']:.3f}-{r['ci80_hi']:.3f})" if "ci80_lo" in r else ""
        rho_s = f"{r['rho_zspec_length']:+.4f}" if r["rho_zspec_length"] is not None else "---"
        md.append(
            f"| {r['method']} | {r['targets_covered']}/24 | {r['max_single_target_share']:.1%} | "
            f"{r['pass_77_5']:.3f} | {r['pass_80']:.3f}{ci} | {r['pareto_f1_80']:.4f} | "
            f"{r['goodhart_gap_80']:+.4f} | {rho_s} | {'PASS' if r['gate'] else 'FAIL'} |"
        )
    md.append(f"\n- **Blind-24 Pareto Frontier**: `{', '.join(blind_frontier)}`")

    if boltz_overlap is not None:
        md.extend([
            "",
            f"## 3. Blind-24 Boltz-1 (`--use_msa_server`, N={boltz_overlap['num_boltz_union_total']}) Overlap & Delta Check",
            "",
            "| Method | In Union (/96) | Missing Delta | Eval Cov | Boltz Pass@80 | Boltz Pass@85 | scTM | pLDDT |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for br in boltz_overlap["rows"]:
            md.append(
                f"| {br['method']} | {br['n_in_boltz_union']}/96 | {br['n_missing_delta']} | "
                f"{br['targets_covered_in_union']}/24 | {br['pass_80_on_eval']:.3f} | {br['pass_85_on_eval']:.3f} | "
                f"{br['mean_scTM_on_eval']:.4f} | {br['mean_pLDDT_on_eval']:.2f} |"
            )

    (out_dir / "pareto_hybrid_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    render_figure(dev_rows, blind_rows, boltz_overlap, out_dir)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
