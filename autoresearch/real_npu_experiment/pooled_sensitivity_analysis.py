#!/usr/bin/env python3
"""
Pooled Unique-Target & Multi-Threshold Sensitivity Audit for Paper 1 (He1).
Combines real Huawei Ascend 910B3 designs from `dev_bench_npu_real_v2` (N=120)
and `dev_bench_npu_v3_clean` (N=96) into 3 evaluation views:
  1. `v2_120`: 10 post-2023 PDBs (N=120, Top-30 = 25%)
  2. `v3_clean_96`: 6 strictly deduplicated dev_clean_20pct PDBs (N=96, Top-24 = 25%)
  3. `pooled_unique11_156`: 6 v3_clean PDBs (N=96) + 5 non-overlapping unique v2 PDBs (N=60)
     = 11 strictly unique UniProt clusters (N=156, Top-39 = 25%)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

EXP_DIR = Path(__file__).resolve().parent
ROOT_AUTORESEARCH = EXP_DIR.parent
sys.path.insert(0, str(ROOT_AUTORESEARCH))
sys.path.insert(0, str(EXP_DIR))

import train_or_eval as base  # noqa: E402
import train_or_eval_real as evolved  # noqa: E402


PLDDT_THRESHOLDS = [70.0, 72.0, 74.0, 75.0, 76.0, 77.0, 77.5, 78.0, 79.0, 80.0]
KEY_THRESHOLDS = [75.0, 77.5, 80.0]


def partial_spearman(x: np.ndarray, y: np.ndarray, confounder: np.ndarray) -> float:
    """Rank-residualized partial Spearman correlation controlling for confounder."""
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rz = np.argsort(np.argsort(confounder)).astype(np.float64)
    var_z = np.var(rz)
    if var_z < 1e-12:
        return float(spearmanr(x, y).statistic)
    bx = np.cov(rx, rz)[0, 1] / var_z
    by = np.cov(ry, rz)[0, 1] / var_z
    return float(np.corrcoef(rx - bx * rz, ry - by * rz)[0, 1])


def pad_or_slice_embeddings(embs: List[np.ndarray]) -> np.ndarray:
    """Ensure embeddings concatenate cleanly on axis 0 (both v2 & v3 are (N, 64, 64))."""
    return np.concatenate(embs, axis=0)


def load_bench_with_meta(data_dir: Path) -> Dict[str, Any]:
    """Load dev_bench.npz + dev_bench_meta.json so string PDB IDs are preserved."""
    bench = dict(base.load_dev_bench(str(data_dir)))
    meta = json.loads((data_dir / "dev_bench_meta.json").read_text(encoding="utf-8"))
    bench["candidate_pdb_ids"] = list(meta["candidate_pdb_ids"])
    return bench


def build_pooled_unique11(
    v2: Dict[str, Any], v3: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Pool v3_clean (6 strictly clean PDBs: 11VF, 13FC, 21LG, 9TRQ, 9WYY, 9YMS; N=96)
    with non-overlapping unique v2 PDBs (29MX, 47ZI, 9WY9, 9XP8, 9ZZ9; N=60),
    dropping UniProt duplicate 11VM and overlapping v2 copies of 11VF/13FC/9WYY/9YMS.
    """
    v3_pdbs = np.asarray(v3["candidate_pdb_ids"])
    v2_pdbs = np.asarray(v2["candidate_pdb_ids"])
    keep_v2_bids = {"29MX", "47ZI", "9WY9", "9XP8", "9ZZ9"}
    v2_mask = np.isin(v2_pdbs, list(keep_v2_bids))
    assert int(np.sum(v2_mask)) == 60, f"Expected 60 non-overlapping v2 rows, got {int(np.sum(v2_mask))}"
    assert not (set(v3_pdbs.tolist()) & keep_v2_bids), "Overlap detected between pooled splits!"

    pooled: Dict[str, Any] = {}
    for key in ["lengths", "s_struct", "s_seq", "ortho_sc_tm", "ortho_sc_rmsd", "ortho_plddt"]:
        pooled[key] = np.concatenate([v3[key], v2[key][v2_mask]], axis=0)
    pooled["embeddings"] = pad_or_slice_embeddings([v3["embeddings"], v2["embeddings"][v2_mask]])
    pooled_pdbs = np.concatenate([v3_pdbs, v2_pdbs[v2_mask]])
    unique_pdbs = sorted(set(pooled_pdbs.tolist()))
    pdb_to_idx = {p: i for i, p in enumerate(unique_pdbs)}
    pooled["candidate_pdb_ids"] = pooled_pdbs.tolist()
    pooled["backbone_ids"] = np.asarray([pdb_to_idx[p] for p in pooled_pdbs], dtype=np.int64)
    v2_seqs = [s for s, keep in zip(v2["seqs"], v2_mask) if keep]
    pooled["seqs"] = list(v3["seqs"]) + v2_seqs
    return pooled


def compute_method_scores(
    bench: Dict[str, Any], phys: Dict[str, np.ndarray], cfg: base.He1Config
) -> List[Tuple[str, Optional[np.ndarray]]]:
    """Compute selection scores for all 7 ablation methods on a given view."""
    spec_ent, aniso = base.compute_spectral_geometric_features(bench["embeddings"], "numpy_cpu", None)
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

    return [
        ("All Unfiltered", None),
        ("ProteinMPNN Only", bench["s_struct"]),
        ("ESM-2 650M Only", bench["s_seq"]),
        ("Uncalibrated Consensus", uncal_consensus),
        ("H1 Only (Rank Disagr.)", h1_only),
        ("H6 Only (Spectral Geom.)", h6_only),
        ("He1 Evolved (Ours)", he1_evolved),
    ]


def paired_bootstrap_binary(
    scores: Optional[np.ndarray],
    baseline_scores: np.ndarray,
    values: np.ndarray,
    top_k: int,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """10,000-resample paired bootstrap for Top-K mean, 95% CI, and two-sided p-value."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if scores is None:
        obs = float(np.mean(values))
        boot = np.array([np.mean(values[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {"mean": obs, "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": 1.0, "p_one_sided": 1.0}

    sel_m = np.argsort(-scores, kind="mergesort")[:top_k]
    sel_b = np.argsort(-baseline_scores, kind="mergesort")[:top_k]
    obs_m = float(np.mean(values[sel_m]))
    obs_b = float(np.mean(values[sel_b]))

    boot_m = np.empty(n_boot, dtype=np.float64)
    boot_delta = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v_sub = values[idx]
        tm_idx = np.argsort(-scores[idx], kind="mergesort")[:top_k]
        tb_idx = np.argsort(-baseline_scores[idx], kind="mergesort")[:top_k]
        pm = float(np.mean(v_sub[tm_idx]))
        pb = float(np.mean(v_sub[tb_idx]))
        boot_m[b] = pm
        boot_delta[b] = pm - pb

    lo, hi = np.percentile(boot_m, [2.5, 97.5])
    # Exact two-sided bootstrap confidence inversion centered around observed diff
    p_ge0 = float(np.mean(boot_delta >= 0.0))
    p_le0 = float(np.mean(boot_delta <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_ge0, p_le0)))
    p_one = float(p_le0 if obs_m >= obs_b else p_ge0)
    return {
        "mean": obs_m,
        "delta_vs_mpnn": obs_m - obs_b,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_two_sided": p_two,
        "p_one_sided": p_one,
    }


def evaluate_view(
    name: str, bench: Dict[str, Any], top_k: int, cfg: base.He1Config
) -> Dict[str, Any]:
    """Compute complete multi-threshold, continuous, sanity-gate, and partial-corr metrics."""
    phys = base.compute_sequence_physicochem(bench["seqs"])
    spec_ent, aniso = base.compute_spectral_geometric_features(bench["embeddings"], "numpy_cpu", None)
    z_struct = base.rank_quantile_normalize(bench["s_struct"], bench["lengths"])
    z_seq = base.rank_quantile_normalize(bench["s_seq"], bench["lengths"])

    tm = np.asarray(bench["ortho_sc_tm"], dtype=np.float64)
    rmsd = np.asarray(bench["ortho_sc_rmsd"], dtype=np.float64)
    plddt = np.asarray(bench["ortho_plddt"], dtype=np.float64)
    geom_pass = ((tm > 0.80) & (rmsd < 2.0)).astype(np.float64)
    strict_geom_pass = ((tm > 0.80) & (rmsd < 1.5)).astype(np.float64)

    methods = compute_method_scores(bench, phys, cfg)
    mpnn_scores = bench["s_struct"]

    method_rows: List[Dict[str, Any]] = []
    for m_name, sc in methods:
        if sc is None:
            sel = np.arange(len(tm))
        else:
            sel = np.argsort(-sc, kind="mergesort")[:top_k]

        # Sanity gate check at default config
        r_default = base.evaluate_orthogonal_candidates(
            sel, bench["seqs"], bench["s_struct"], tm, rmsd, plddt, phys, cfg
        )
        # Threshold sweep
        sweep: Dict[str, float] = {}
        for tau in PLDDT_THRESHOLDS:
            pass_tau = ((tm > 0.80) & (rmsd < 2.0) & (plddt > tau)).astype(np.float64)
            sweep[f"plddt_{tau:.1f}"] = round(float(np.mean(pass_tau[sel])), 4)

        key_stats: Dict[str, Any] = {}
        for tau in KEY_THRESHOLDS:
            pass_tau = ((tm > 0.80) & (rmsd < 2.0) & (plddt > tau)).astype(np.float64)
            key_stats[f"plddt_{tau:.1f}"] = paired_bootstrap_binary(
                sc, mpnn_scores, pass_tau, top_k=top_k, seed=42
            )
            # Goodhart gap at threshold tau
            proxy_pass = float(np.mean(bench["s_struct"][sel] >= np.percentile(bench["s_struct"], 75)))
            key_stats[f"plddt_{tau:.1f}"]["goodhart_gap"] = round(
                proxy_pass - key_stats[f"plddt_{tau:.1f}"]["mean"], 4
            )

        cont_plddt = paired_bootstrap_binary(sc, mpnn_scores, plddt, top_k=top_k, seed=43)
        cont_sctm = paired_bootstrap_binary(sc, mpnn_scores, tm, top_k=top_k, seed=44)
        cont_rmsd = paired_bootstrap_binary(sc, mpnn_scores, rmsd, top_k=top_k, seed=45)

        method_rows.append({
            "method": m_name,
            "n_selected": int(len(sel)),
            "geom_pass_2A": round(float(np.mean(geom_pass[sel])), 4),
            "geom_pass_1_5A": round(float(np.mean(strict_geom_pass[sel])), 4),
            "mean_scTM": round(float(np.mean(tm[sel])), 4),
            "mean_scRMSD": round(float(np.mean(rmsd[sel])), 4),
            "mean_pLDDT": round(float(np.mean(plddt[sel])), 2),
            "diversity": round(float(r_default["diversity"]), 4),
            "sanity_gate_pass": bool(r_default["sanity_gate_pass"]),
            "threshold_sweep": sweep,
            "key_thresholds": key_stats,
            "continuous_bootstrap": {
                "pLDDT": cont_plddt,
                "scTM": cont_sctm,
                "scRMSD": cont_rmsd,
            },
        })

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
            "partial_neg_scRMSD": round(partial_spearman(vals, -rmsd, bench["lengths"]), 4),
        })

    # Diagnostic summary of ESMFold fp16 pLDDT distribution
    plddt_q = np.percentile(plddt, [10, 25, 50, 75, 90])
    return {
        "view": name,
        "num_backbones": int(len(set(bench["candidate_pdb_ids"]))),
        "backbones": sorted(set(bench["candidate_pdb_ids"])),
        "num_candidates": int(len(tm)),
        "top_k": int(top_k),
        "esmfold_distribution": {
            "geom_pass_2A": round(float(np.mean(geom_pass)), 4),
            "plddt_percentiles_10_25_50_75_90": [round(float(x), 2) for x in plddt_q],
            "frac_plddt_75_to_80": round(float(np.mean((plddt >= 75.0) & (plddt <= 80.0))), 4),
            "frac_plddt_gt_80": round(float(np.mean(plddt > 80.0)), 4),
            "frac_plddt_gt_77_5": round(float(np.mean(plddt > 77.5)), 4),
            "frac_plddt_gt_75": round(float(np.mean(plddt > 75.0)), 4),
        },
        "methods": method_rows,
        "partial_correlations": partial_corrs,
    }


def main() -> int:
    v2 = load_bench_with_meta(ROOT_AUTORESEARCH / "dev_bench_npu_real_v2")
    v3 = load_bench_with_meta(ROOT_AUTORESEARCH / "dev_bench_npu_v3_clean")
    pooled = build_pooled_unique11(v2, v3)
    cfg = base.He1Config()

    views = [
        ("v2_120", v2, 30),
        ("v3_clean_96", v3, 24),
        ("pooled_unique11_156", pooled, 39),
    ]

    results = {name: evaluate_view(name, data, top_k, cfg) for name, data, top_k in views}
    out_json = EXP_DIR / "pooled_sensitivity_audit.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write concise human-readable markdown audit
    md: List[str] = [
        "# Paper 1 (`He1`) 真实昇腾 910B3 合并去重与阈值敏感性审计报告",
        "",
        "- `v2_120`: 10 条 2026 PDB, N=120, Global Top-30",
        "- `v3_clean_96`: 6 条严格去重 `dev_clean_20pct` PDB (`11VF, 13FC, 21LG, 9TRQ, 9WYY, 9YMS`), N=96, Global Top-24",
        "- `pooled_unique11_156`: 11 条严格独立 UniProt 骨架 (`v3_clean` 6 条 + `v2` 非重叠 5 条), N=156, Global Top-39",
        "",
    ]

    for vname in ["pooled_unique11_156", "v3_clean_96", "v2_120"]:
        v = results[vname]
        dist = v["esmfold_distribution"]
        md.extend([
            f"## 视图：`{vname}` ({v['num_backbones']} 骨架, N={v['num_candidates']}, Top-{v['top_k']})",
            "",
            f"- 几何折叠通过率 (`scTM>0.8 & scRMSD<2.0Å`): `{dist['geom_pass_2A']:.1%}` | "
            f"`pLDDT ∈ [75, 80]` 占比: `{dist['frac_plddt_75_to_80']:.1%}` | "
            f"`pLDDT > 80` 占比: `{dist['frac_plddt_gt_80']:.1%}` | "
            f"`pLDDT` 分位数 (10/25/50/75/90): `{dist['plddt_percentiles_10_25_50_75_90']}`",
            "",
            "| 方法 | GeomPass | scTM | scRMSD | pLDDT | Pass@75 | Pass@77.5 | Pass@80 | Gate |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in v["methods"]:
            k75 = r["key_thresholds"]["plddt_75.0"]
            k77 = r["key_thresholds"]["plddt_77.5"]
            k80 = r["key_thresholds"]["plddt_80.0"]
            md.append(
                f"| {r['method']} | {r['geom_pass_2A']:.3f} | {r['mean_scTM']:.4f} | {r['mean_scRMSD']:.2f} Å | "
                f"{r['mean_pLDDT']:.2f} | {k75['mean']:.3f} (p2={k75['p_two_sided']:.4f}) | "
                f"{k77['mean']:.3f} (p2={k77['p_two_sided']:.4f}) | {k80['mean']:.3f} (p2={k80['p_two_sided']:.4f}) | "
                f"{'PASS' if r['sanity_gate_pass'] else 'FAIL'} |"
            )
        md.append("")
        md.append("### 长度受控偏 Spearman 相关 (`controlling for length L`)")
        md.append("")
        md.append("| 信号 | raw scTM ρ | partial scTM ρ | partial pLDDT ρ | partial -scRMSD ρ |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        for c in v["partial_correlations"]:
            md.append(
                f"| {c['signal']} | {c['raw_scTM']:+.4f} | {c['partial_scTM']:+.4f} | "
                f"{c['partial_pLDDT']:+.4f} | {c['partial_neg_scRMSD']:+.4f} |"
            )
        md.append("")

    out_md = EXP_DIR / "pooled_sensitivity_audit.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
