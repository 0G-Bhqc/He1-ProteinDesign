#!/usr/bin/env python3
"""
Real-Data Karpathy Autoresearch Runner for Paper 1 (He1) on Ascend 910B3 Data.
Evaluates both Within-Backbone Top-4 Selection and Global Top-30 Library Triage
on 120 real ProteinMPNN + ESM-2 650M + ESMFold candidates (`dev_bench_npu_real_v2`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ROOT_AUTORESEARCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_AUTORESEARCH))
import train_or_eval as base  # noqa: E402


def zscore(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    return (arr - float(np.mean(arr))) / max(std, 1e-8)


def compute_he1_real_score(
    s_struct: np.ndarray,
    s_seq: np.ndarray,
    lengths: np.ndarray,
    embeddings: np.ndarray,
    phys: Dict[str, np.ndarray],
    cfg: base.He1Config,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    exp_002: Spectral-Dominant + Symmetric Epistemic Disagreement Rebalancing.
    """
    spec_ent, aniso = base.compute_spectral_geometric_features(embeddings, "numpy_cpu", None)
    z_struct = base.rank_quantile_normalize(s_struct, lengths)
    z_seq = base.rank_quantile_normalize(s_seq, lengths)

    z_spec = zscore(spec_ent)
    z_aniso = zscore(aniso)

    consensus_mean = 0.5 * (z_struct + z_seq)
    disagreement = np.abs(z_struct - z_seq)
    score = 0.20 * consensus_mean - 0.55 * disagreement + 0.75 * z_spec - 0.55 * z_aniso

    valid_seq_mask = (
        (phys["entropy"] >= cfg.min_seq_entropy)
        & (phys["gravy"] >= cfg.gravy_min)
        & (phys["gravy"] <= cfg.gravy_max)
        & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (phys["max_run"] <= cfg.max_homopolymer_run)
    )
    score = np.where(valid_seq_mask, score, -1e9)
    return score, valid_seq_mask


def evaluate_real_bench() -> int:
    data_dir = ROOT_AUTORESEARCH / "dev_bench_npu_real_v2"
    bench = base.load_dev_bench(str(data_dir))
    cfg = base.He1Config()
    phys = base.compute_sequence_physicochem(bench["seqs"])

    scores, valid_mask = compute_he1_real_score(
        s_struct=bench["s_struct"],
        s_seq=bench["s_seq"],
        lengths=bench["lengths"],
        embeddings=bench["embeddings"],
        phys=phys,
        cfg=cfg,
    )

    # 1. Within-Backbone Top-4 Selection (40/120 candidates)
    sel_top4 = base.select_top_k_per_backbone(bench["backbone_ids"], scores, k=4)
    res_top4 = base.evaluate_orthogonal_candidates(
        selected_indices=sel_top4,
        seqs=bench["seqs"],
        s_struct_proxy=bench["s_struct"],
        ortho_sc_tm=bench["ortho_sc_tm"],
        ortho_sc_rmsd=bench["ortho_sc_rmsd"],
        ortho_plddt=bench["ortho_plddt"],
        phys=phys,
        cfg=cfg,
    )

    # 2. Global Top-30 Library Triage (30/120 candidates)
    sel_top30 = np.argsort(-scores, kind="mergesort")[:30]
    res_top30 = base.evaluate_orthogonal_candidates(
        selected_indices=sel_top30,
        seqs=bench["seqs"],
        s_struct_proxy=bench["s_struct"],
        ortho_sc_tm=bench["ortho_sc_tm"],
        ortho_sc_rmsd=bench["ortho_sc_rmsd"],
        ortho_plddt=bench["ortho_plddt"],
        phys=phys,
        cfg=cfg,
    )

    gate_ok = bool(res_top4["sanity_gate_pass"] and res_top30["sanity_gate_pass"])
    composite = (
        0.50 * float(res_top4["ortho_design_div_score"])
        + 0.50 * float(res_top30["ortho_pass_rate"])
    ) if gate_ok else 0.0

    print(
        f"[Real-120] Valid={int(np.sum(valid_mask))}/{len(valid_mask)} | "
        f"Top4_Pass={res_top4['ortho_pass_rate']:.4f} Div={res_top4['diversity']:.4f} GGap={res_top4['goodhart_gap']:+.4f} | "
        f"Top30_Pass={res_top30['ortho_pass_rate']:.4f} GGap30={res_top30['goodhart_gap']:+.4f} | "
        f"Gate={gate_ok}"
    )
    print(f"he1_real_composite_score: {composite:.6f}")
    print(f"METRIC: {composite:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(evaluate_real_bench())
