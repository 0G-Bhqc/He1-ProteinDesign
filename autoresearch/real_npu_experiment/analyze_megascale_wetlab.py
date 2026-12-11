#!/usr/bin/env python3
"""
Experiment A Audit: Zero-Shot Retrospective Validation on Tsuboyama et al. (Nature 2023)
Mega-Scale Folding Stability (Cohort 1: N=1,440 variants across 60 domains; Cohort 2: N=339 WTs).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr

EXP_DIR = Path(__file__).resolve().parent
ROOT_AUTORESEARCH = EXP_DIR.parent
sys.path.insert(0, str(ROOT_AUTORESEARCH))
sys.path.insert(0, str(EXP_DIR))

import train_or_eval as base  # noqa: E402
import train_or_eval_real as evolved  # noqa: E402
import pooled_sensitivity_analysis as psa  # noqa: E402


def compute_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC without requiring sklearn."""
    pos = labels > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.argsort(np.argsort(scores)) + 1.0
    # Average ties
    uniq, inv, cnts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        avg_ranks = np.zeros_like(scores, dtype=np.float64)
        order = np.argsort(scores, kind="mergesort")
        i = 0
        while i < len(scores):
            j = i + 1
            while j < len(scores) and scores[order[j]] == scores[order[i]]:
                j += 1
            r = 0.5 * ((i + 1) + j)
            avg_ranks[order[i:j]] = r
            i = j
        ranks = avg_ranks
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pareto_f1(rate: float, cov_frac: float) -> float:
    if rate + cov_frac <= 0.0:
        return 0.0
    return float(2.0 * rate * cov_frac / (rate + cov_frac))


def build_method_scores(
    s_struct: np.ndarray,
    s_seq: np.ndarray,
    lengths: np.ndarray,
    spec_ent: np.ndarray,
    aniso: np.ndarray,
    valid_mask: np.ndarray,
) -> List[Tuple[str, np.ndarray]]:
    z_struct = base.rank_quantile_normalize(s_struct, lengths)
    z_seq = base.rank_quantile_normalize(s_seq, lengths)
    mu = 0.5 * (z_struct + z_seq)
    dis = np.abs(z_struct - z_seq)

    z_spec_v1 = evolved.zscore(spec_ent)
    z_aniso_v1 = evolved.zscore(aniso)
    z_spec_v2 = base.rank_quantile_normalize(spec_ent, lengths)
    z_aniso_v2 = base.rank_quantile_normalize(aniso, lengths)
    z_spec_hyb = 0.9 * z_spec_v1 + 0.1 * z_spec_v2
    z_aniso_hyb = 0.9 * z_aniso_v1 + 0.1 * z_aniso_v2

    return [
        ("ProteinMPNN Only", s_struct),
        ("ESM-2 650M Only", s_seq),
        ("MPNN + Sanity Gate", np.where(valid_mask, s_struct, -1e9)),
        ("ESM-2 + Sanity Gate", np.where(valid_mask, s_seq, -1e9)),
        ("H1 Only (Rank Disagr.)", np.where(valid_mask, mu - 0.65 * dis, -1e9)),
        ("H6 v1 (Spectral Geom.)", np.where(valid_mask, 0.75 * z_spec_v1 - 0.55 * z_aniso_v1, -1e9)),
        ("He1 v1 (Global Z)", np.where(valid_mask, 0.20 * mu - 0.55 * dis + 0.75 * z_spec_v1 - 0.55 * z_aniso_v1, -1e9)),
        ("He1-Pareto-Hybrid (alpha=0.1)", np.where(valid_mask, 0.20 * mu - 0.55 * dis + 0.75 * z_spec_hyb - 0.55 * z_aniso_hyb, -1e9)),
        ("He1 v2 (Length-Stratified)", np.where(valid_mask, 0.20 * mu - 0.55 * dis + 0.75 * z_spec_v2 - 0.55 * z_aniso_v2, -1e9)),
    ]


def analyze_cohort1(ms_dir: Path) -> Dict[str, Any]:
    arrs = np.load(ms_dir / "megascale_cohort1_scores.npz")
    meta = json.loads((ms_dir / "megascale_cohort1_meta.json").read_text(encoding="utf-8"))

    lengths = np.asarray(arrs["lengths"], dtype=np.int64)
    is_nat = np.asarray(arrs["is_natural"], dtype=bool)
    dg = np.asarray(arrs["dG_ML"], dtype=np.float64)
    s_struct = np.asarray(arrs["s_struct"], dtype=np.float64)
    s_seq = np.asarray(arrs["s_seq"], dtype=np.float64)
    spec_ent = np.asarray(arrs["spec_ent"], dtype=np.float64)
    aniso = np.asarray(arrs["aniso"], dtype=np.float64)
    seqs = meta["seqs"]
    wt_names = np.asarray(meta["wt_names"])

    for nm, a in [("dG_ML", dg), ("s_struct", s_struct), ("s_seq", s_seq), ("spec_ent", spec_ent), ("aniso", aniso)]:
        if np.any(~np.isfinite(a)):
            raise ValueError(f"Cohort 1 has non-finite values in {nm}")

    cfg = base.He1Config()
    phys = base.compute_sequence_physicochem(seqs)
    valid_mask = (
        (phys["entropy"] >= cfg.min_seq_entropy)
        & (phys["gravy"] >= cfg.gravy_min)
        & (phys["gravy"] <= cfg.gravy_max)
        & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (phys["max_run"] <= cfg.max_homopolymer_run)
    )

    folded_1 = (dg > 1.0).astype(np.float64)
    folded_2 = (dg > 2.0).astype(np.float64)
    n_total = len(dg)
    n_dom = len(set(wt_names.tolist()))
    top_k = n_total // 4  # 360 = Top-25%

    methods = build_method_scores(s_struct, s_seq, lengths, spec_ent, aniso, valid_mask)
    esm2_gated_sc = dict(methods)["ESM-2 + Sanity Gate"]

    rows: List[Dict[str, Any]] = []
    for name, sc in methods:
        sel = np.argsort(-sc, kind="mergesort")[:top_k]
        cov = len(set(wt_names[sel].tolist()))
        cov_frac = cov / float(n_dom)

        b_dg_mpnn = psa.paired_bootstrap_binary(sc, s_struct, dg, top_k=top_k, n_boot=10000, seed=42)
        b_f1_mpnn = psa.paired_bootstrap_binary(sc, s_struct, folded_1, top_k=top_k, n_boot=10000, seed=42)
        b_f2_mpnn = psa.paired_bootstrap_binary(sc, s_struct, folded_2, top_k=top_k, n_boot=10000, seed=42)
        b_f1_esmg = psa.paired_bootstrap_binary(sc, esm2_gated_sc, folded_1, top_k=top_k, n_boot=10000, seed=42)

        # Within-domain top-4 mean folded rate
        dom_f1_vals = []
        for dom in sorted(set(wt_names.tolist())):
            m = wt_names == dom
            idx_m = np.where(m)[0]
            top4_local = idx_m[np.argsort(-sc[idx_m], kind="mergesort")[:4]]
            dom_f1_vals.append(float(np.mean(folded_1[top4_local])))

        rows.append({
            "method": name,
            "n_selected": int(len(sel)),
            "targets_covered": cov,
            "cov_frac": round(cov_frac, 4),
            "sanity_invalid_count": int(np.sum(~valid_mask[sel])),
            "mean_dG_ML": round(float(np.mean(dg[sel])), 3),
            "mean_dG_ci": [round(float(b_dg_mpnn["ci_lo"]), 3), round(float(b_dg_mpnn["ci_hi"]), 3)],
            "p_vs_mpnn_dG": round(float(b_dg_mpnn["p_two_sided"]), 4),
            "folded_gt1_rate": round(float(np.mean(folded_1[sel])), 4),
            "folded_gt1_ci": [round(float(b_f1_mpnn["ci_lo"]), 4), round(float(b_f1_mpnn["ci_hi"]), 4)],
            "p_vs_mpnn_folded_gt1": round(float(b_f1_mpnn["p_two_sided"]), 4),
            "p_vs_esm2gate_folded_gt1": round(float(b_f1_esmg["p_two_sided"]), 4),
            "folded_gt2_rate": round(float(np.mean(folded_2[sel])), 4),
            "p_vs_mpnn_folded_gt2": round(float(b_f2_mpnn["p_two_sided"]), 4),
            "pareto_f1_gt1": round(compute_pareto_f1(float(np.mean(folded_1[sel])), cov_frac), 4),
            "within_domain_top4_folded_gt1": round(float(np.mean(dom_f1_vals)), 4),
            "auroc_gt1": round(compute_auc(folded_1, sc), 4),
            "auroc_gt2": round(compute_auc(folded_2, sc), 4),
            "spearman_all": round(float(spearmanr(sc, dg).statistic), 4),
            "partial_rho_all_given_L": round(float(psa.partial_spearman(sc, dg, lengths)), 4),
            "partial_rho_nat_given_L": round(float(psa.partial_spearman(sc[is_nat], dg[is_nat], lengths[is_nat])), 4),
            "partial_rho_denovo_given_L": round(float(psa.partial_spearman(sc[~is_nat], dg[~is_nat], lengths[~is_nat])), 4),
        })

    # Also feature-level partial Spearman (without sanity clamp)
    feat_corr = {}
    for label, mask in [
        ("ALL_1440", np.ones(n_total, dtype=bool)),
        ("NATURAL_720", is_nat),
        ("DENOVO_720", ~is_nat),
    ]:
        feat_corr[label] = {
            "n": int(np.sum(mask)),
            "folded_gt1_base_rate": round(float(np.mean(folded_1[mask])), 4),
            "mean_dG_ML": round(float(np.mean(dg[mask])), 3),
            "s_struct_partial_rho": round(float(psa.partial_spearman(s_struct[mask], dg[mask], lengths[mask])), 4),
            "s_seq_partial_rho": round(float(psa.partial_spearman(s_seq[mask], dg[mask], lengths[mask])), 4),
            "spec_ent_partial_rho": round(float(psa.partial_spearman(spec_ent[mask], dg[mask], lengths[mask])), 4),
            "neg_aniso_partial_rho": round(float(psa.partial_spearman(-aniso[mask], dg[mask], lengths[mask])), 4),
        }

    return {
        "n_total": n_total,
        "n_domains": n_dom,
        "n_natural_domains": 30,
        "n_denovo_domains": 30,
        "top_k": top_k,
        "base_folded_gt1": round(float(np.mean(folded_1)), 4),
        "base_folded_gt2": round(float(np.mean(folded_2)), 4),
        "base_mean_dG": round(float(np.mean(dg)), 3),
        "rows": rows,
        "feature_partial_correlations": feat_corr,
    }


def analyze_cohort2(ms_dir: Path) -> Dict[str, Any]:
    c2_json = json.loads((ms_dir / "megascale_cohort2_wt.json").read_text(encoding="utf-8"))
    rows_raw = c2_json["rows"]

    out: Dict[str, Any] = {}
    for subset_name, filter_fn in [
        ("DENOVO_WT", lambda r: not r["is_natural"]),
        ("NATURAL_WT", lambda r: r["is_natural"]),
        ("ALL_WT", lambda r: True),
    ]:
        sub = [r for r in rows_raw if filter_fn(r)]
        n = len(sub)
        lengths = np.asarray([r["length"] for r in sub], dtype=np.int64)
        dg = np.asarray([r["dG_ML"] for r in sub], dtype=np.float64)
        ss = np.asarray([r["s_struct"] for r in sub], dtype=np.float64)
        sq = np.asarray([r["s_seq"] for r in sub], dtype=np.float64)
        se = np.asarray([r["spec_ent"] for r in sub], dtype=np.float64)
        an = np.asarray([r["aniso"] for r in sub], dtype=np.float64)
        seqs = [r["seq"] for r in sub]

        cfg = base.He1Config()
        phys = base.compute_sequence_physicochem(seqs)
        valid_mask = (
            (phys["entropy"] >= cfg.min_seq_entropy)
            & (phys["gravy"] >= cfg.gravy_min)
            & (phys["gravy"] <= cfg.gravy_max)
            & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
            & (phys["max_run"] <= cfg.max_homopolymer_run)
        )

        f1 = (dg > 1.0).astype(np.float64)
        f2 = (dg > 2.0).astype(np.float64)
        top_k = max(n // 4, 1)

        methods = build_method_scores(ss, sq, lengths, se, an, valid_mask)
        m_rows = []
        for name, sc in methods:
            sel = np.argsort(-sc, kind="mergesort")[:top_k]
            b_dg = psa.paired_bootstrap_binary(sc, ss, dg, top_k=top_k, n_boot=10000, seed=42)
            b_f2 = psa.paired_bootstrap_binary(sc, ss, f2, top_k=top_k, n_boot=10000, seed=42)
            m_rows.append({
                "method": name,
                "n_selected": top_k,
                "mean_dG_ML": round(float(np.mean(dg[sel])), 3),
                "p_vs_mpnn_dG": round(float(b_dg["p_two_sided"]), 4),
                "folded_gt1_rate": round(float(np.mean(f1[sel])), 4),
                "folded_gt2_rate": round(float(np.mean(f2[sel])), 4),
                "p_vs_mpnn_folded_gt2": round(float(b_f2["p_two_sided"]), 4),
                "auroc_gt2": round(compute_auc(f2, sc), 4),
                "spearman_dG": round(float(spearmanr(sc, dg).statistic), 4),
                "partial_rho_dG_given_L": round(float(psa.partial_spearman(sc, dg, lengths)), 4),
            })

        out[subset_name] = {
            "n_domains": n,
            "base_mean_dG": round(float(np.mean(dg)), 3),
            "base_folded_gt1": round(float(np.mean(f1)), 4),
            "base_folded_gt2": round(float(np.mean(f2)), 4),
            "rows": m_rows,
        }
    return out


def main() -> int:
    ms_dir = ROOT_AUTORESEARCH / "megascale_wetlab_audit"
    c1 = analyze_cohort1(ms_dir)
    c2 = analyze_cohort2(ms_dir)

    report = {
        "source": "Tsuboyama et al. (Nature 2023) RosettaCommons/MegaScale dataset2 + AlphaFold_model_PDBs",
        "cohort1_within_domain": c1,
        "cohort2_cross_domain_wt": c2,
    }
    (ms_dir / "megascale_wetlab_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# Mega-Scale Wet-Lab Folding Stability Zero-Shot Audit (Tsuboyama et al., *Nature* 2023)",
        "",
        f"## Cohort 1: Within-Domain Thermodynamic Triage (`N={c1['n_total']}` across `M={c1['n_domains']}` domains: 30 Natural + 30 De Novo, Top-25% = `{c1['top_k']}`)",
        f"- **Unfiltered Pool Baseline**: `Mean dG = {c1['base_mean_dG']:.3f} kcal/mol`, `Folded (>1 kcal/mol) = {c1['base_folded_gt1']:.4f}`, `Stable (>2 kcal/mol) = {c1['base_folded_gt2']:.4f}`",
        "",
        "| Method | Cov (/60) | Mean dG (p vs MPNN) | Folded >1 (p vs MPNN) | Stable >2 (p vs MPNN) | Pareto-F1 | AUROC (>1 / >2) | Partial rho (Nat / DeNovo) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in c1["rows"]:
        md.append(
            f"| {r['method']} | {r['targets_covered']}/60 | "
            f"{r['mean_dG_ML']:.3f} ({r['p_vs_mpnn_dG']:.4f}) | "
            f"{r['folded_gt1_rate']:.3f} ({r['p_vs_mpnn_folded_gt1']:.4f}) | "
            f"{r['folded_gt2_rate']:.3f} ({r['p_vs_mpnn_folded_gt2']:.4f}) | "
            f"{r['pareto_f1_gt1']:.3f} | {r['auroc_gt1']:.3f} / {r['auroc_gt2']:.3f} | "
            f"{r['partial_rho_nat_given_L']:+.3f} / {r['partial_rho_denovo_given_L']:+.3f} |"
        )
    md.extend([
        "",
        "### Cohort 1 Raw Feature Partial Spearman vs Wet-Lab dG | L",
    ])
    for lbl, vals in c1["feature_partial_correlations"].items():
        md.append(
            f"- `{lbl} (n={vals['n']})`: `s_struct={vals['s_struct_partial_rho']:+.4f}`, "
            f"`s_seq={vals['s_seq_partial_rho']:+.4f}`, `spec_ent={vals['spec_ent_partial_rho']:+.4f}`, "
            f"`neg_aniso={vals['neg_aniso_partial_rho']:+.4f}`"
        )
    for key in ["DENOVO_WT", "NATURAL_WT"]:
        sub = c2[key]
        md.extend([
            "",
            f"## Cohort 2: {key} (`N={sub['n_domains']}` unique WTs, Top-25% = `{max(sub['n_domains']//4,1)}`, Base dG=`{sub['base_mean_dG']:.3f}`, >2=`{sub['base_folded_gt2']:.3f}`)",
            "",
            "| Method | Mean dG (p vs MPNN) | Folded >1 | Stable >2 (p vs MPNN) | AUROC >2 | Spearman dG | Partial rho|L |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in sub["rows"]:
            md.append(
                f"| {r['method']} | {r['mean_dG_ML']:.3f} ({r['p_vs_mpnn_dG']:.4f}) | "
                f"{r['folded_gt1_rate']:.3f} | {r['folded_gt2_rate']:.3f} ({r['p_vs_mpnn_folded_gt2']:.4f}) | "
                f"{r['auroc_gt2']:.3f} | {r['spearman_dG']:+.3f} | {r['partial_rho_dG_given_L']:+.3f} |"
            )

    (ms_dir / "megascale_wetlab_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Saved megascale_wetlab_audit.{json,md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
