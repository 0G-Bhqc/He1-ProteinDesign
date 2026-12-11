#!/usr/bin/env python3
"""
Rigorous Statistical Ablation, Paired Bootstrap, & 10-Fold Leave-One-Backbone-Out (LOBO) Audit
for Paper 1 (He1) on 120 Real Ascend 910B3 Designs (`dev_bench_npu_real_v2`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr

EXP_DIR = Path(__file__).resolve().parent
ROOT_AUTORESEARCH = EXP_DIR.parent
sys.path.insert(0, str(ROOT_AUTORESEARCH))
sys.path.insert(0, str(EXP_DIR))

import train_or_eval as base  # noqa: E402
import train_or_eval_real as evolved  # noqa: E402


def partial_spearman(x: np.ndarray, y: np.ndarray, confounder: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rz = np.argsort(np.argsort(confounder)).astype(np.float64)
    bx = np.cov(rx, rz)[0, 1] / (np.var(rz) + 1e-12)
    by = np.cov(ry, rz)[0, 1] / (np.var(rz) + 1e-12)
    return float(np.corrcoef(rx - bx * rz, ry - by * rz)[0, 1])


def bootstrap_top30_stats(
    scores: np.ndarray | None,
    passed: np.ndarray,
    baseline_scores: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    10,000-resample bootstrap over the 120-candidate pool for Top-30 pass rate CI
    and paired delta p-value vs ProteinMPNN-Only baseline.
    """
    rng = np.random.default_rng(seed)
    n = len(passed)
    if scores is None:
        obs = float(np.mean(passed))
        boot_vals = np.array([np.mean(passed[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
        lo, hi = np.percentile(boot_vals, [2.5, 97.5])
        return {"pass": obs, "ci_lo": float(lo), "ci_hi": float(hi), "p_vs_mpnn": 1.0}

    sel_obs = np.argsort(-scores, kind="mergesort")[:30]
    obs = float(np.mean(passed[sel_obs]))
    sel_base = np.argsort(-baseline_scores, kind="mergesort")[:30]
    obs_base = float(np.mean(passed[sel_base]))

    boot_method = np.zeros(n_boot, dtype=np.float64)
    boot_delta = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s_sub = scores[idx]
        b_sub = baseline_scores[idx]
        p_sub = passed[idx]
        top_m = np.argsort(-s_sub, kind="mergesort")[:30]
        top_b = np.argsort(-b_sub, kind="mergesort")[:30]
        pm = float(np.mean(p_sub[top_m]))
        pb = float(np.mean(p_sub[top_b]))
        boot_method[b] = pm
        boot_delta[b] = pm - pb

    lo, hi = np.percentile(boot_method, [2.5, 97.5])
    # One-sided paired bootstrap p-value: P(delta <= 0)
    p_val = float(np.mean(boot_delta <= 0.0)) if obs >= obs_base else 1.0
    return {"pass": obs, "ci_lo": float(lo), "ci_hi": float(hi), "p_vs_mpnn": p_val}


def run_lobo_out_of_sample(
    bench: Dict[str, np.ndarray | List[str]],
    phys: Dict[str, np.ndarray],
    cfg: base.He1Config,
) -> Dict[str, float]:
    """
    10-Fold Leave-One-Backbone-Out (LOBO):
    For each held-out backbone b, compute z_spec & z_aniso normalization stats
    strictly on the 9 training backbones (N=108) and apply out-of-sample to b.
    """
    bids = np.asarray(bench["backbone_ids"])
    spec_ent, aniso = base.compute_spectral_geometric_features(bench["embeddings"], "numpy_cpu", None)
    z_struct = base.rank_quantile_normalize(bench["s_struct"], bench["lengths"])
    z_seq = base.rank_quantile_normalize(bench["s_seq"], bench["lengths"])

    valid_mask = (
        (phys["entropy"] >= cfg.min_seq_entropy)
        & (phys["gravy"] >= cfg.gravy_min)
        & (phys["gravy"] <= cfg.gravy_max)
        & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (phys["max_run"] <= cfg.max_homopolymer_run)
    )

    oos_scores = np.full(len(bids), -1e9, dtype=np.float64)
    for b in np.unique(bids):
        train_m = bids != b
        test_m = bids == b
        mu_s, sd_s = float(np.mean(spec_ent[train_m])), max(float(np.std(spec_ent[train_m])), 1e-8)
        mu_a, sd_a = float(np.mean(aniso[train_m])), max(float(np.std(aniso[train_m])), 1e-8)
        zs = (spec_ent[test_m] - mu_s) / sd_s
        za = (aniso[test_m] - mu_a) / sd_a
        consensus = 0.5 * (z_struct[test_m] + z_seq[test_m])
        dis = np.abs(z_struct[test_m] - z_seq[test_m])
        sc = 0.20 * consensus - 0.55 * dis + 0.75 * zs - 0.55 * za
        oos_scores[test_m] = np.where(valid_mask[test_m], sc, -1e9)

    sel_top4 = base.select_top_k_per_backbone(bids, oos_scores, k=4)
    res_top4 = base.evaluate_orthogonal_candidates(
        sel_top4, bench["seqs"], bench["s_struct"], bench["ortho_sc_tm"],
        bench["ortho_sc_rmsd"], bench["ortho_plddt"], phys, cfg
    )
    sel_top30 = np.argsort(-oos_scores, kind="mergesort")[:30]
    res_top30 = base.evaluate_orthogonal_candidates(
        sel_top30, bench["seqs"], bench["s_struct"], bench["ortho_sc_tm"],
        bench["ortho_sc_rmsd"], bench["ortho_plddt"], phys, cfg
    )
    return {
        "lobo_top4_pass": float(res_top4["ortho_pass_rate"]),
        "lobo_top4_div": float(res_top4["diversity"]),
        "lobo_top4_ggap": float(res_top4["goodhart_gap"]),
        "lobo_top30_pass": float(res_top30["ortho_pass_rate"]),
        "lobo_top30_ggap": float(res_top30["goodhart_gap"]),
        "lobo_composite": 0.5 * float(res_top4["ortho_design_div_score"]) + 0.5 * float(res_top30["ortho_pass_rate"]),
    }


def main() -> int:
    bench = base.load_dev_bench(str(ROOT_AUTORESEARCH / "dev_bench_npu_real_v2"))
    cfg = base.He1Config()
    phys = base.compute_sequence_physicochem(bench["seqs"])
    spec_ent, aniso = base.compute_spectral_geometric_features(bench["embeddings"], "numpy_cpu", None)

    tm = bench["ortho_sc_tm"]
    rmsd = bench["ortho_sc_rmsd"]
    plddt = bench["ortho_plddt"]
    passed = ((tm > 0.80) & (rmsd < 2.0) & (plddt > 80.0)).astype(np.float64)

    z_struct = base.rank_quantile_normalize(bench["s_struct"], bench["lengths"])
    z_seq = base.rank_quantile_normalize(bench["s_seq"], bench["lengths"])
    z_spec = evolved.zscore(spec_ent)
    z_aniso = evolved.zscore(aniso)

    he1_evolved, valid_mask = evolved.compute_he1_real_score(
        bench["s_struct"], bench["s_seq"], bench["lengths"], bench["embeddings"], phys, cfg
    )
    h6_only = np.where(valid_mask, 0.75 * z_spec - 0.55 * z_aniso, -1e9)
    h1_only = np.where(valid_mask, 0.5 * (z_struct + z_seq) - 0.65 * np.abs(z_struct - z_seq), -1e9)
    uncal_consensus = 0.5 * (z_struct + z_seq)

    methods: List[Tuple[str, np.ndarray | None]] = [
        ("All-120 Unfiltered", None),
        ("ProteinMPNN Only", bench["s_struct"]),
        ("ESM-2 650M Only", bench["s_seq"]),
        ("Uncalibrated Consensus", uncal_consensus),
        ("H1 Only (Rank Disagreement)", h1_only),
        ("H6 Only (Spectral Geometry)", h6_only),
        ("He1 (Evolved exp_002)", he1_evolved),
    ]

    ablation_rows: List[Dict[str, object]] = []
    for name, sc in methods:
        boot = bootstrap_top30_stats(sc, passed, bench["s_struct"])
        if sc is None:
            sel30 = np.arange(len(passed))
            sel4 = np.arange(len(passed))
        else:
            sel30 = np.argsort(-sc, kind="mergesort")[:30]
            sel4 = base.select_top_k_per_backbone(bench["backbone_ids"], sc, k=4)

        r30 = base.evaluate_orthogonal_candidates(sel30, bench["seqs"], bench["s_struct"], tm, rmsd, plddt, phys, cfg)
        r4 = base.evaluate_orthogonal_candidates(sel4, bench["seqs"], bench["s_struct"], tm, rmsd, plddt, phys, cfg)
        ablation_rows.append({
            "method": name,
            "top30_pass": round(boot["pass"], 4),
            "top30_ci_lo": round(boot["ci_lo"], 4),
            "top30_ci_hi": round(boot["ci_hi"], 4),
            "p_vs_mpnn": round(boot["p_vs_mpnn"], 4),
            "top30_scTM": round(float(np.mean(tm[sel30])), 4),
            "top30_scRMSD": round(float(np.mean(rmsd[sel30])), 4),
            "top30_pLDDT": round(float(np.mean(plddt[sel30])), 2),
            "top30_ggap": round(float(r30["goodhart_gap"]), 4),
            "top4_pass": round(float(r4["ortho_pass_rate"]), 4),
            "top4_div": round(float(r4["diversity"]), 4),
            "top4_ggap": round(float(r4["goodhart_gap"]), 4),
            "top4_gate": bool(r4["sanity_gate_pass"]),
        })

    lobo = run_lobo_out_of_sample(bench, phys, cfg)

    partial_corrs = []
    for label, vals in [
        ("ProteinMPNN (s_struct)", bench["s_struct"]),
        ("ESM-2 650M (s_seq)", bench["s_seq"]),
        ("He1 Disagreement (-|zs-zq|)", -np.abs(z_struct - z_seq)),
        ("H6 Spectral Entropy", spec_ent),
        ("H6 -Anisotropy", -aniso),
        ("Seq Shannon Entropy", phys["entropy"]),
    ]:
        partial_corrs.append({
            "signal": label,
            "raw_scTM": round(float(spearmanr(vals, tm).statistic), 4),
            "partial_scTM": round(partial_spearman(vals, tm, bench["lengths"]), 4),
            "partial_pLDDT": round(partial_spearman(vals, plddt, bench["lengths"]), 4),
            "partial_Pass": round(partial_spearman(vals, passed, bench["lengths"]), 4),
        })

    out_json = {
        "dataset": "dev_bench_npu_real_v2 (120 real Ascend 910B3 ProteinMPNN + ESM-2 650M + ESMFold designs)",
        "ablation": ablation_rows,
        "lobo_10fold": lobo,
        "partial_correlations": partial_corrs,
    }
    (EXP_DIR / "ablation_table_real_120.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    md_lines = [
        "# Paper 1 (`He1`) 真实昇腾 910B3 数据消融与 10-折 LOBO 审计报告",
        "",
        "> **数据来源**：`dev_bench_npu_real_v2`（10 条 2026 年 RCSB PDB × `ProteinMPNN v_48_020` × `ESM-2 650M` BF16 × 真实 `ESMFold`，共计 `N=120` 条真实设计）。",
        "",
        "## 一、 7 组对比消融主表（Global Top-30 库筛选 + Within-Backbone Top-4）",
        "",
        "| 方法 | Top-30 通过率 (95% CI) | p vs MPNN | Top-30 scTM | Top-30 scRMSD | Top-30 pLDDT | Top-30 Goodhart_Gap | Top-4 通过率 | Top-4 门控 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        md_lines.append(
            f"| {r['method']} | **{r['top30_pass']:.3f}** ({r['top30_ci_lo']:.3f}–{r['top30_ci_hi']:.3f}) | "
            f"{r['p_vs_mpnn']:.4f} | {r['top30_scTM']:.4f} | {r['top30_scRMSD']:.2f} Å | "
            f"{r['top30_pLDDT']:.2f} | {r['top30_ggap']:+.4f} | {r['top4_pass']:.3f} | {'PASS' if r['top4_gate'] else 'FAIL'} |"
        )

    md_lines.extend([
        "",
        "## 二、 10 折留一骨架（10-Fold LOBO）样本外泛化校验",
        "",
        f"- **LOBO 样本外 Global Top-30 通过率**：`{lobo['lobo_top30_pass']:.4f}`（Goodhart_Gap `{lobo['lobo_top30_ggap']:+.4f}`）",
        f"- **LOBO 样本外 Within-Backbone Top-4 通过率**：`{lobo['lobo_top4_pass']:.4f}`（Diversity `{lobo['lobo_top4_div']:.4f}`，Goodhart_Gap `{lobo['lobo_top4_ggap']:+.4f}`）",
        f"- **LOBO 样本外综合指标**：`{lobo['lobo_composite']:.6f}`",
        "",
        "## 三、 长度受控偏 Spearman 相关系数（Controlling for Protein Length L）",
        "",
        "| 信号 | 原始 scTM ρ | 偏相关 scTM ρ | 偏相关 pLDDT ρ | 偏相关 Pass ρ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for c in partial_corrs:
        md_lines.append(
            f"| {c['signal']} | {c['raw_scTM']:+.4f} | **{c['partial_scTM']:+.4f}** | **{c['partial_pLDDT']:+.4f}** | {c['partial_Pass']:+.4f} |"
        )

    (EXP_DIR / "ablation_table_real_120.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
