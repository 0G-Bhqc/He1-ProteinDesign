#!/usr/bin/env python3
"""
Cluster-level paired bootstrap, Holm-Bonferroni multi-arm adjustment, exact N=205
Boltz-1 p-values, and full 8-method Unseen-20 evaluation for Paper 1 (Comms Bio).

Read-only with respect to all locked benchmark files.
Outputs: `paper1_comms_bio/.research_integrity/cluster_bootstrap_audit.json`.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
RI_DIR = REPO_ROOT / "results"

sys.path.insert(0, str(REPO_ROOT / "autoresearch"))
sys.path.insert(0, str(REPO_ROOT / "autoresearch" / "real_npu_experiment"))

import train_or_eval as base  # noqa: E402
import train_or_eval_real as evolved  # noqa: E402
import pareto_hybrid_analysis as pha  # noqa: E402


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_vals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_vals[idx]))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 4)
    return adj


def cluster_ratio_bootstrap(
    clusters: List[str],
    cand_clusters: np.ndarray,
    sel_a: np.ndarray,
    val_a: np.ndarray,
    sel_b: np.ndarray,
    val_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Cluster-level paired bootstrap (ratio estimator over clusters c in {1..M}):
      rate_a = sum_{c in S*} wins_a[c] / sum_{c in S*} n_a[c]
    Preserves intra-cluster correlation and true N_pool selectivity.
    """
    M = len(clusters)
    c_to_i = {c: i for i, c in enumerate(clusters)}
    na = np.zeros(M, dtype=np.float64)
    wa = np.zeros(M, dtype=np.float64)
    nb = np.zeros(M, dtype=np.float64)
    wb = np.zeros(M, dtype=np.float64)
    for idx in sel_a:
        ci = c_to_i[str(cand_clusters[int(idx)])]
        na[ci] += 1.0
        wa[ci] += float(val_a[int(idx)])
    for idx in sel_b:
        ci = c_to_i[str(cand_clusters[int(idx)])]
        nb[ci] += 1.0
        wb[ci] += float(val_b[int(idx)])

    obs_a = float(np.sum(wa) / max(np.sum(na), 1.0))
    obs_b = float(np.sum(wb) / max(np.sum(nb), 1.0))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx_boot = rng.integers(0, M, size=(n_boot, M))
    sum_wa = wa[idx_boot].sum(axis=1)
    sum_na = np.maximum(na[idx_boot].sum(axis=1), 1.0)
    sum_wb = wb[idx_boot].sum(axis=1)
    sum_nb = np.maximum(nb[idx_boot].sum(axis=1), 1.0)
    rates_a = sum_wa / sum_na
    rates_b = sum_wb / sum_nb
    diffs = rates_a - rates_b
    ci_a = np.percentile(rates_a, [2.5, 97.5])
    ci_diff = np.percentile(diffs, [2.5, 97.5])
    # Center-shifted two-sided bootstrap p-value
    p_two = float(np.mean(np.abs(diffs - obs_diff) >= abs(obs_diff)))
    return {
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta": round(obs_diff, 4),
        "ci95_a": [round(float(ci_a[0]), 4), round(float(ci_a[1]), 4)],
        "ci95_delta": [round(float(ci_diff[0]), 4), round(float(ci_diff[1]), 4)],
        "p_two_sided_cluster": round(p_two, 4),
    }


def compute_unseen20_all8(dev_resid_params: Dict[str, float]) -> List[Dict[str, Any]]:
    excl = {"29MX", "47ZI", "9XP8", "9ZZ9"}
    meta = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "test24_blind_npu" / "dev_bench_meta.json").read_text(encoding="utf-8"))
    arr = np.load(REPO_ROOT / "autoresearch" / "blind_test24" / "test24_blind_npu" / "dev_bench.npz")
    c_bids = np.asarray(meta["candidate_pdb_ids"])
    keep = np.asarray([b not in excl for b in c_bids], dtype=bool)

    seqs = [s for s, k in zip(meta["seqs"], keep) if k]
    bids = c_bids[keep]
    bids_list = [str(b) for b in bids]
    lengths = np.asarray(arr["lengths"], dtype=np.int64)[keep]
    ss = np.asarray(arr["s_struct"], dtype=np.float64)[keep]
    sq = np.asarray(arr["s_seq"], dtype=np.float64)[keep]
    emb = np.asarray(arr["embeddings"], dtype=np.float32)[keep]
    tm = np.asarray(arr["ortho_sc_tm"], dtype=np.float64)[keep]
    rmsd = np.asarray(arr["ortho_sc_rmsd"], dtype=np.float64)[keep]
    plddt = np.asarray(arr["ortho_plddt"], dtype=np.float64)[keep]
    assert len(seqs) == 320 and len(set(bids_list)) == 20

    cfg = base.He1Config()
    phys = base.compute_sequence_physicochem(seqs)
    valid = (
        (phys["entropy"] >= cfg.min_seq_entropy)
        & (phys["gravy"] >= cfg.gravy_min)
        & (phys["gravy"] <= cfg.gravy_max)
        & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (phys["max_run"] <= cfg.max_homopolymer_run)
    )
    spec_ent, aniso = base.compute_spectral_geometric_features(emb, backend="cpu", device="cpu")
    zs = base.rank_quantile_normalize(ss, lengths)
    zq = base.rank_quantile_normalize(sq, lengths)
    mu = 0.5 * (zs + zq)
    dis = np.abs(zs - zq)
    zspec_v1 = evolved.zscore(spec_ent)
    zaniso_v1 = evolved.zscore(aniso)
    zspec_v2 = base.rank_quantile_normalize(spec_ent, lengths)
    zaniso_v2 = base.rank_quantile_normalize(aniso, lengths)
    zspec_hyb = 0.9 * zspec_v1 + 0.1 * zspec_v2
    zaniso_hyb = 0.9 * zaniso_v1 + 0.1 * zaniso_v2

    zspec_res, zaniso_res = pha.apply_length_residualizer(spec_ent, aniso, lengths, dev_resid_params)
    zspec_res_mix = 0.75 * zspec_v1 + 0.25 * zspec_res
    zaniso_res_mix = 0.75 * zaniso_v1 + 0.25 * zaniso_res

    def sc(zs_arr: np.ndarray, za_arr: np.ndarray) -> np.ndarray:
        return np.where(valid, 0.20 * mu - 0.55 * dis + 0.75 * zs_arr - 0.55 * za_arr, -1e9)

    specs = [
        ("ProteinMPNN Only", ss, None, None),
        ("ESM-2 650M Only", sq, None, None),
        ("He1 v1 (Global Z)", sc(zspec_v1, zaniso_v1), zspec_v1, None),
        ("He1-Pareto-Hybrid (alpha=0.1)", sc(zspec_hyb, zaniso_hyb), zspec_hyb, None),
        ("He1-Pareto-Cap (m=6)", sc(zspec_v1, zaniso_v1), zspec_v1, 6),
        ("He1-Pareto-Resid (alpha=0.25)", sc(zspec_res_mix, zaniso_res_mix), zspec_res_mix, None),
        ("He1-Pareto-ResidCap (m=8)", sc(zspec_res_mix, zaniso_res_mix), zspec_res_mix, 8),
        ("He1 v2 (Length-Stratified)", sc(zspec_v2, zaniso_v2), zspec_v2, None),
    ]
    p80 = ((tm > 0.80) & (rmsd < 2.0) & (plddt > 80.0)).astype(np.float64)
    q75 = float(np.quantile(ss, 0.75))
    clusters = sorted(set(bids_list))

    rows: List[Dict[str, Any]] = []
    sel_mpnn = pha.select_indices_capped(ss, bids_list, 80, None)
    for name, s_arr, zs_used, m_cap in specs:
        sel = pha.select_indices_capped(s_arr, bids_list, 80, m_cap)
        cov = len(set(bids[sel].tolist()))
        cov_frac = cov / 20.0
        pass80 = float(np.mean(p80[sel]))
        ggap = float(np.mean(ss[sel] >= q75) - pass80)
        pf1 = 2.0 * pass80 * cov_frac / (pass80 + cov_frac)
        gate = bool(np.all(valid[sel]))
        counts = {}
        for idx in sel:
            b = str(bids[idx])
            counts[b] = counts.get(b, 0) + 1
        max_share = max(counts.values()) / 80.0
        cb = cluster_ratio_bootstrap(clusters, bids, sel, p80, sel_mpnn, p80)
        len_rho = round(float(spearmanr(zs_used, lengths).statistic), 4) if zs_used is not None else None
        rows.append({
            "method": name,
            "targets_covered": cov,
            "max_share": round(max_share, 4),
            "pass_80": round(pass80, 4),
            "ci95_cluster_pass80": cb["ci95_a"],
            "p_vs_mpnn_cluster": cb["p_two_sided_cluster"],
            "pareto_f1_80": round(pf1, 4),
            "goodhart_gap_80": round(ggap, 4),
            "rho_zspec_len": len_rho,
            "gate": gate,
        })
    return rows


def main() -> int:
    pareto = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "pareto_hybrid_audit.json").read_text(encoding="utf-8"))
    unseen20_rows = compute_unseen20_all8(pareto["dev_resid_params"])

    # 1. Exact N=205 Blind-24 Boltz-1 pLDDT & 3-Oracle Cons@80 cluster bootstrap
    b205 = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "boltz_msa_test24_expanded205_metrics.json").read_text(encoding="utf-8"))
    c205 = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "chai1_test24_metrics.json").read_text(encoding="utf-8"))
    b_by_idx = {int(r["index"]): r for r in b205["records"]}
    c_by_idx = {int(r["index"]): r for r in c205["records"]}
    common_idxs = sorted(set(b_by_idx) & set(c_by_idx))
    assert len(common_idxs) == 205

    meta24 = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "test24_blind_npu" / "dev_bench_meta.json").read_text(encoding="utf-8"))
    bids24 = np.asarray(meta24["candidate_pdb_ids"])
    clusters24 = sorted(set(bids24.tolist()))

    cons3_384 = np.zeros(384, dtype=np.float64)
    blz_plddt_384 = np.full(384, np.nan, dtype=np.float64)
    for idx in common_idxs:
        br = b_by_idx[idx]
        cr = c_by_idx[idx]
        e_ok = (float(br["esmfold_sc_tm"]) > 0.80) and (float(br["esmfold_sc_rmsd"]) < 2.0) and (float(br["esmfold_plddt"]) > 80.0)
        b_ok = (float(br["boltz_msa_sc_tm"]) > 0.80) and (float(br["boltz_msa_sc_rmsd"]) < 2.0) and (float(br["boltz_msa_plddt"]) > 80.0)
        c_ok = (float(cr["chai1_sc_tm"]) > 0.80) and (float(cr["chai1_sc_rmsd"]) < 2.0) and (float(cr["chai1_plddt"]) > 80.0)
        cons3_384[idx] = float(e_ok and b_ok and c_ok)
        blz_plddt_384[idx] = float(br["boltz_msa_plddt"])

    blind_by_m = {r["method"]: r for r in pareto["blind_results"]}
    sel_mpnn_24 = np.asarray(blind_by_m["ProteinMPNN Only"]["selected_indices"], dtype=np.int64)
    blind_cluster_stats: Dict[str, Any] = {}
    for m_name in ("He1 v1 (Global Z)", "He1-Pareto-Hybrid (Dev Frozen)", "He1 v2 (Length-Stratified)"):
        sel_m = np.asarray(blind_by_m[m_name]["selected_indices"], dtype=np.int64)
        cb_cons = cluster_ratio_bootstrap(clusters24, bids24, sel_m, cons3_384, sel_mpnn_24, cons3_384)
        valid_b_m = sel_m[np.isfinite(blz_plddt_384[sel_m])]
        valid_b_0 = sel_mpnn_24[np.isfinite(blz_plddt_384[sel_mpnn_24])]
        cb_plddt = cluster_ratio_bootstrap(clusters24, bids24, valid_b_m, blz_plddt_384, valid_b_0, blz_plddt_384)
        # Also standard 10k row-level paired bootstrap on all 96/96 evaluated on N=205
        rng = np.random.default_rng(42)
        a_arr = blz_plddt_384[valid_b_m]
        b_arr = blz_plddt_384[valid_b_0]
        obs_d = float(np.mean(a_arr) - np.mean(b_arr))
        boot_idx_a = rng.integers(0, len(a_arr), size=(10000, len(a_arr)))
        boot_idx_b = rng.integers(0, len(b_arr), size=(10000, len(b_arr)))
        diffs = a_arr[boot_idx_a].mean(axis=1) - b_arr[boot_idx_b].mean(axis=1)
        p_row_plddt = float(np.mean(np.abs(diffs - obs_d) >= abs(obs_d)))
        blind_cluster_stats[m_name] = {
            "cons3_cluster_boot": cb_cons,
            "boltz_plddt_cluster_boot": cb_plddt,
            "boltz_plddt_n205_row_p": round(p_row_plddt, 4),
        }

    # 2. RFdiffusion K=60 full N=960 cluster bootstrap (exact 240/960 selections looked up in N=698 union)
    rfd_meta = json.loads((REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "dev_bench_meta.json").read_text(encoding="utf-8"))
    rfd_bids = np.asarray(rfd_meta["candidate_pdb_ids"])
    rfd_clusters = sorted(set(rfd_bids.tolist()))
    rfd_blz_raw = json.loads((REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "boltz_rfd_k60_metrics.json").read_text(encoding="utf-8"))
    rfd_blz_by_idx = {int(r["idx"]): r for r in rfd_blz_raw["records"]}
    rfd_esm_full = json.loads((REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "rfdiffusion_ablation_audit_full.json").read_text(encoding="utf-8"))
    rfd_npz = np.load(REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60" / "dev_bench.npz")
    cfg = base.He1Config()
    rfd_phys = base.compute_sequence_physicochem(rfd_meta["seqs"])
    rfd_valid = (
        (rfd_phys["entropy"] >= cfg.min_seq_entropy)
        & (rfd_phys["gravy"] >= cfg.gravy_min)
        & (rfd_phys["gravy"] <= cfg.gravy_max)
        & (rfd_phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (rfd_phys["max_run"] <= cfg.max_homopolymer_run)
    )
    blz_vgeom_960 = np.zeros(960, dtype=np.float64)
    for idx, br in rfd_blz_by_idx.items():
        g = (float(br["boltz_sc_tm"]) > 0.80) and (float(br["boltz_sc_rmsd"]) < 2.0)
        blz_vgeom_960[idx] = float(g and bool(rfd_valid[idx]))

    # Reconstruct exact Top-240 indices matching analyze_rfdiffusion_k60.py
    ss960 = np.asarray(rfd_npz["s_struct"], dtype=np.float64)
    sq960 = np.asarray(rfd_npz["s_seq"], dtype=np.float64)
    len960 = np.asarray(rfd_npz["lengths"], dtype=np.int64)
    emb960 = np.asarray(rfd_npz["embeddings"], dtype=np.float32)
    se960, an960 = base.compute_spectral_geometric_features(emb960, backend="cpu", device="cpu")
    zs960 = base.rank_quantile_normalize(ss960, len960)
    zq960 = base.rank_quantile_normalize(sq960, len960)
    mu960 = 0.5 * (zs960 + zq960)
    dis960 = np.abs(zs960 - zq960)
    zsv1, zav1 = evolved.zscore(se960), evolved.zscore(an960)
    zsv2, zav2 = base.rank_quantile_normalize(se960, len960), base.rank_quantile_normalize(an960, len960)
    zsh, zah = 0.9 * zsv1 + 0.1 * zsv2, 0.9 * zav1 + 0.1 * zav2
    rfd_scores = {
        "ProteinMPNN Only": ss960,
        "ESM-2 650M Only": sq960,
        "MPNN + Sanity Gate": np.where(rfd_valid, ss960, -1e9),
        "ESM-2 + Sanity Gate": np.where(rfd_valid, sq960, -1e9),
        "He1 v1 (Global Z)": np.where(rfd_valid, 0.20 * mu960 - 0.55 * dis960 + 0.75 * zsv1 - 0.55 * zav1, -1e9),
        "He1-Pareto-Hybrid (alpha=0.1)": np.where(rfd_valid, 0.20 * mu960 - 0.55 * dis960 + 0.75 * zsh - 0.55 * zah, -1e9),
        "He1 v2 (Length-Stratified)": np.where(rfd_valid, 0.20 * mu960 - 0.55 * dis960 + 0.75 * zsv2 - 0.55 * zav2, -1e9),
    }
    rfd_sel = {k: np.argsort(-v, kind="mergesort")[:240] for k, v in rfd_scores.items()}
    rfd_cluster_results: Dict[str, Any] = {}
    rfd_p_list: List[float] = []
    rfd_non_mpnn = [k for k in rfd_scores if k != "ProteinMPNN Only"]
    for k in rfd_non_mpnn:
        cb = cluster_ratio_bootstrap(rfd_clusters, rfd_bids, rfd_sel[k], blz_vgeom_960, rfd_sel["ProteinMPNN Only"], blz_vgeom_960)
        cb_esmg = cluster_ratio_bootstrap(rfd_clusters, rfd_bids, rfd_sel[k], blz_vgeom_960, rfd_sel["ESM-2 + Sanity Gate"], blz_vgeom_960)
        rfd_cluster_results[k] = {"vs_mpnn": cb, "vs_esm2gate_p": cb_esmg["p_two_sided_cluster"]}
        rfd_p_list.append(cb["p_two_sided_cluster"])
    for k, padj in zip(rfd_non_mpnn, holm_bonferroni(rfd_p_list)):
        rfd_cluster_results[k]["p_holm_vs_mpnn"] = padj

    # 3. MegaScale Cohort 1 (60 domains, Top-360 of 1440) cluster bootstrap + Holm-Bonferroni
    ms_meta = json.loads((REPO_ROOT / "autoresearch" / "megascale_wetlab_audit" / "megascale_cohort1_meta.json").read_text(encoding="utf-8"))
    ms_npz = np.load(REPO_ROOT / "autoresearch" / "megascale_wetlab_audit" / "megascale_cohort1_scores.npz")
    ms_domains = np.asarray(ms_meta["wt_names"])
    ms_clusters = sorted(set(ms_domains.tolist()))
    assert len(ms_clusters) == 60
    ms_phys = base.compute_sequence_physicochem(ms_meta["seqs"])
    ms_valid = (
        (ms_phys["entropy"] >= cfg.min_seq_entropy)
        & (ms_phys["gravy"] >= cfg.gravy_min)
        & (ms_phys["gravy"] <= cfg.gravy_max)
        & (ms_phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (ms_phys["max_run"] <= cfg.max_homopolymer_run)
    )
    ms_ss, ms_sq, ms_len = np.asarray(ms_npz["s_struct"]), np.asarray(ms_npz["s_seq"]), np.asarray(ms_npz["lengths"])
    ms_se, ms_an = np.asarray(ms_npz["spec_ent"]), np.asarray(ms_npz["aniso"])
    ms_dg = np.asarray(ms_npz["dG_ML"])
    ms_f1 = (ms_dg > 1.0).astype(np.float64)
    mzs, mzq = base.rank_quantile_normalize(ms_ss, ms_len), base.rank_quantile_normalize(ms_sq, ms_len)
    mmu, mdis = 0.5 * (mzs + mzq), np.abs(mzs - mzq)
    mzsv1, mzav1 = evolved.zscore(ms_se), evolved.zscore(ms_an)
    mzsv2, mzav2 = base.rank_quantile_normalize(ms_se, ms_len), base.rank_quantile_normalize(ms_an, ms_len)
    mzsh, mzah = 0.9 * mzsv1 + 0.1 * mzsv2, 0.9 * mzav1 + 0.1 * mzav2
    ms_scores = {
        "ProteinMPNN Only": ms_ss,
        "ESM-2 650M Only": ms_sq,
        "MPNN + Sanity Gate": np.where(ms_valid, ms_ss, -1e9),
        "ESM-2 + Sanity Gate": np.where(ms_valid, ms_sq, -1e9),
        "H1 Only (Rank Disagr.)": np.where(ms_valid, mmu - 0.65 * mdis, -1e9),
        "H6 v1 (Spectral Geom.)": np.where(ms_valid, 0.75 * mzsv1 - 0.55 * mzav1, -1e9),
        "He1 v1 (Global Z)": np.where(ms_valid, 0.20 * mmu - 0.55 * mdis + 0.75 * mzsv1 - 0.55 * mzav1, -1e9),
        "He1-Pareto-Hybrid (alpha=0.1)": np.where(ms_valid, 0.20 * mmu - 0.55 * mdis + 0.75 * mzsh - 0.55 * mzah, -1e9),
        "He1 v2 (Length-Stratified)": np.where(ms_valid, 0.20 * mmu - 0.55 * mdis + 0.75 * mzsv2 - 0.55 * mzav2, -1e9),
    }
    ms_sel = {k: np.argsort(-v, kind="mergesort")[:360] for k, v in ms_scores.items()}
    ms_cluster_results: Dict[str, Any] = {}
    ms_audit = json.loads((REPO_ROOT / "autoresearch" / "megascale_wetlab_audit" / "megascale_wetlab_audit.json").read_text(encoding="utf-8"))
    ms_non_mpnn = [k for k in ms_scores if k != "ProteinMPNN Only"]
    ms_p_dg_orig = [next(r["p_vs_mpnn_dG"] for r in ms_audit["cohort1_within_domain"]["rows"] if r["method"] == k) for k in ms_non_mpnn]
    ms_p_f1_cluster: List[float] = []
    for k, padj_dg in zip(ms_non_mpnn, holm_bonferroni(ms_p_dg_orig)):
        cb_f1 = cluster_ratio_bootstrap(ms_clusters, ms_domains, ms_sel[k], ms_f1, ms_sel["ProteinMPNN Only"], ms_f1)
        cb_dg = cluster_ratio_bootstrap(ms_clusters, ms_domains, ms_sel[k], ms_dg, ms_sel["ProteinMPNN Only"], ms_dg)
        ms_cluster_results[k] = {
            "folded_gt1_cluster": cb_f1,
            "mean_dG_cluster": cb_dg,
            "p_holm_row_dG": padj_dg,
        }
        ms_p_f1_cluster.append(cb_f1["p_two_sided_cluster"])
    for k, padj_f1 in zip(ms_non_mpnn, holm_bonferroni(ms_p_f1_cluster)):
        ms_cluster_results[k]["p_holm_cluster_f1"] = padj_f1

    # 4. Table 1 Holm-Bonferroni adjustment over exact two-sided p-values
    psa = json.loads((REPO_ROOT / "autoresearch" / "real_npu_experiment" / "pooled_sensitivity_audit.json").read_text(encoding="utf-8"))
    t1_p2 = []
    t1_names = []
    for r in psa["v2_120"]["methods"]:
        if r["method"] in ("All Unfiltered", "ProteinMPNN Only"):
            continue
        t1_names.append(r["method"])
        t1_p2.append(float(r["key_thresholds"]["plddt_80.0"]["p_two_sided"]))
    t1_holm = {nm: {"p_two_sided": p, "p_holm": pa} for nm, p, pa in zip(t1_names, t1_p2, holm_bonferroni(t1_p2))}

    out = {
        "unseen20_all8": unseen20_rows,
        "table1_v2_120_two_sided_and_holm": t1_holm,
        "blind24_cluster_bootstrap": blind_cluster_stats,
        "rfdiffusion_k60_cluster_bootstrap": rfd_cluster_results,
        "megascale_c1_cluster_bootstrap": ms_cluster_results,
    }
    out_path = RI_DIR / "cluster_bootstrap_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved cluster_bootstrap_audit.json")
    print("Unseen-20 rows:", len(unseen20_rows))
    print("Blind-24 He1 v1 pLDDT n205 row p:", blind_cluster_stats["He1 v1 (Global Z)"]["boltz_plddt_n205_row_p"], "| cluster p:", blind_cluster_stats["He1 v1 (Global Z)"]["boltz_plddt_cluster_boot"]["p_two_sided_cluster"])
    print("Blind-24 Cons@80 cluster p:", {k: v["cons3_cluster_boot"]["p_two_sided_cluster"] for k, v in blind_cluster_stats.items()})
    print("RFD K=60 He1 v2 Boltz Valid Geom vs MPNN cluster p:", rfd_cluster_results["He1 v2 (Length-Stratified)"]["vs_mpnn"]["p_two_sided_cluster"], "Holm:", rfd_cluster_results["He1 v2 (Length-Stratified)"]["p_holm_vs_mpnn"])
    print("MegaScale H1 Only vs MPNN Folded>1 cluster p:", ms_cluster_results["H1 Only (Rank Disagr.)"]["folded_gt1_cluster"]["p_two_sided_cluster"])
    print("MegaScale H6 v1 vs MPNN dG cluster p:", ms_cluster_results["H6 v1 (Spectral Geom.)"]["mean_dG_cluster"]["p_two_sided_cluster"], "Holm:", ms_cluster_results["H6 v1 (Spectral Geom.)"]["p_holm_row_dG"])
    print("Table 1 Holm:", t1_holm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
