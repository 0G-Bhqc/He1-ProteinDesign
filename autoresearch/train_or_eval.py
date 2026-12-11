#!/usr/bin/env python3
"""
He1 Starter Evaluation & Search Loop Script for Karpathy Autoresearch.

Implements:
  Rank-Calibrated Epistemic Consensus & Spectral-Geometric Guardrail
  for Anti-Goodhart Test-Time Protein Design (Co-Scientist #1 Winner).

Device Support:
  Auto-detects Huawei Ascend NPU (`torch_npu`) -> NVIDIA CUDA -> PyTorch CPU,
  with a deterministic NumPy fallback for local Mac `--dry-run` sanity checks
  when `torch` is not installed in `~/.venv-shared`.

Strict Anti-Oracle-Hacking Design:
  1. Search stage uses ONLY heterogeneous lightweight proxies (`s_struct` from
     ProteinMPNN, `s_seq` from ESM-C) + H6 spectral-geometric & physicochemical
     guardrails.
  2. Evaluation stage (`evaluate_orthogonal_candidates`) reads ONLY frozen
     disjoint orthogonal evaluator metrics (`ortho_scTM`, `ortho_scRMSD`,
     `ortho_pLDDT`) and sequence diversity, never reusing search proxies.
  3. Any Sanity Gate violation (mode collapse, low Shannon entropy, extreme
     GRAVY, homopolymer repetition, or diversity < 0.65) clamps METRIC to 0.0
     so `autoresearch_ctl.py` automatically reverts regressions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import torch_npu  # noqa: F401

    HAS_TORCH_NPU = True
except ImportError:
    HAS_TORCH_NPU = False


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# Kyte-Doolittle hydropathy scale for GRAVY calculation
KD_HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}


@dataclass(frozen=True)
class He1Config:
    """Hyperparameters & anti-collapse gates for He1 test-time selection."""

    lambda_dis: float = 0.65       # Asymmetric LCB inter-proxy disagreement weight
    lambda_spec: float = 0.35      # H6 singular-value spectral entropy penalty weight
    lambda_aniso: float = 0.15     # H6 embedding anisotropy penalty weight
    top_k_per_backbone: int = 4    # Candidates selected per backbone
    min_seq_entropy: float = 3.10  # Shannon entropy floor (bits, max ~4.32)
    gravy_min: float = -1.20       # Lower GRAVY bound
    gravy_max: float = 0.80        # Upper GRAVY bound (blocks hydrophobic collapse)
    max_homopolymer_frac: float = 0.32  # Allows natural Cys/Ala-rich proteins (e.g. 13FC=0.258)
    max_homopolymer_run: int = 6        # Blocks contiguous Poly-A/Poly-L runs (>= 7 aa)
    min_diversity: float = 0.65    # Minimum non-redundant cluster diversity
    sc_tm_thresh: float = 0.80     # Orthogonal refolding scTM threshold
    sc_rmsd_thresh: float = 2.00   # Orthogonal refolding scRMSD threshold (Angstrom)
    plddt_thresh: float = 80.0     # Orthogonal refolding pLDDT threshold
    seed: int = 42


def detect_device() -> tuple[str, Any]:
    """Auto-detect compute backend in priority: Ascend NPU -> CUDA -> CPU -> NumPy."""
    if HAS_TORCH:
        if HAS_TORCH_NPU and hasattr(torch, "npu") and torch.npu.is_available():
            dev = torch.device("npu:0")
            return "npu", dev
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            return "cuda", dev
        return "cpu", torch.device("cpu")
    return "numpy_cpu", None


def set_deterministic(seed: int) -> np.random.Generator:
    """Fix seeds across NumPy and PyTorch (NPU/CUDA/CPU) for deterministic evaluation."""
    rng = np.random.default_rng(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if HAS_TORCH_NPU and hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.manual_seed_all(seed)
    return rng


def compute_sequence_physicochem(seqs: list[str]) -> dict[str, np.ndarray]:
    """Compute Shannon entropy, GRAVY hydropathy, dominant-AA fraction, and max contiguous run."""
    entropies = np.zeros(len(seqs), dtype=np.float64)
    gravys = np.zeros(len(seqs), dtype=np.float64)
    homo_fracs = np.zeros(len(seqs), dtype=np.float64)
    max_runs = np.zeros(len(seqs), dtype=np.int64)

    for idx, seq in enumerate(seqs):
        n = max(len(seq), 1)
        counts: dict[str, int] = {}
        hydro_sum = 0.0
        longest_run = 0
        cur_run = 0
        prev_ch = ""
        for ch in seq:
            counts[ch] = counts.get(ch, 0) + 1
            hydro_sum += KD_HYDROPATHY.get(ch, 0.0)
            if ch == prev_ch:
                cur_run += 1
            else:
                cur_run = 1
                prev_ch = ch
            if cur_run > longest_run:
                longest_run = cur_run
        ent = 0.0
        max_cnt = 0
        for cnt in counts.values():
            p = cnt / n
            ent -= p * math.log2(p)
            if cnt > max_cnt:
                max_cnt = cnt
        entropies[idx] = ent
        gravys[idx] = hydro_sum / n
        homo_fracs[idx] = max_cnt / n
        max_runs[idx] = longest_run

    return {
        "entropy": entropies,
        "gravy": gravys,
        "homo_frac": homo_fracs,
        "max_run": max_runs,
    }


def compute_spectral_geometric_features(
    embeddings: np.ndarray, backend: str, device: Any
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute H6 Spectral-Geometric Guardrail features in float32 on NPU/CUDA/CPU:
      1. Normalized Singular-Value Spectral Entropy (higher = richer non-collapsed geometry)
      2. Representation Anisotropy (max singular value squared / total energy; lower = healthier)

    Args:
        embeddings: shape (N_candidates, L_residues, D_dim)
    Returns:
        spec_entropy: shape (N_candidates,), normalized to [0, 1]
        anisotropy: shape (N_candidates,), in [0, 1]
    """
    n_cand, seq_len, dim = embeddings.shape
    max_rank = max(min(seq_len, dim), 2)

    if HAS_TORCH and backend in ("npu", "cuda", "cpu"):
        # Use float32 for numerically stable SVD on Ascend NPU / CUDA
        emb_t = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
        emb_centered = emb_t - emb_t.mean(dim=1, keepdim=True)
        # Note: compute SVD on CPU if NPU driver lacks batched thin SVD; fast for small B*L*D
        svd_tensor = emb_centered.cpu() if backend == "npu" else emb_centered
        svals = torch.linalg.svdvals(svd_tensor)
        energy = (svals ** 2).clamp(min=1e-12)
        probs = energy / energy.sum(dim=-1, keepdim=True)
        spec_ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1) / math.log(max_rank)
        aniso = probs[:, 0]
        return spec_ent.cpu().numpy(), aniso.cpu().numpy()

    spec_ent_out = np.zeros(n_cand, dtype=np.float64)
    aniso_out = np.zeros(n_cand, dtype=np.float64)
    for i in range(n_cand):
        centered = embeddings[i] - embeddings[i].mean(axis=0, keepdims=True)
        svals = np.linalg.svd(centered, compute_uv=False)
        energy = np.clip(svals ** 2, 1e-12, None)
        probs = energy / np.sum(energy)
        spec_ent_out[i] = -np.sum(probs * np.log(np.clip(probs, 1e-12, None))) / math.log(max_rank)
        aniso_out[i] = probs[0]
    return spec_ent_out, aniso_out


def rank_quantile_normalize(scores: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """
    Length-matched empirical quantile / Z-score rank calibration.
    Fixes uncalibrated raw log-likelihood scale & length-variance mismatch
    between ProteinMPNN and ESM-C.
    """
    calibrated = np.zeros_like(scores, dtype=np.float64)
    unique_lengths = np.unique(lengths)
    for length_val in unique_lengths:
        mask = lengths == length_val
        sub = scores[mask]
        n = len(sub)
        if n <= 1:
            calibrated[mask] = 0.0
            continue
        order = np.argsort(sub, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = (np.arange(n, dtype=np.float64) + 0.5) / n
        # Smooth logit-probit proxy for clean symmetric scale
        clipped = np.clip(ranks, 1e-4, 1.0 - 1e-4)
        z_like = np.log(clipped / (1.0 - clipped)) / 1.702
        calibrated[mask] = z_like
    return calibrated


def compute_he1_search_score(
    s_struct: np.ndarray,
    s_seq: np.ndarray,
    lengths: np.ndarray,
    spec_entropy: np.ndarray,
    anisotropy: np.ndarray,
    phys: dict[str, np.ndarray],
    cfg: He1Config,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute He1 Rank-Calibrated Epistemic Consensus + Spectral-Geometric Guardrail:
      J_search(x) = mean(z_struct, z_seq) - lambda_dis * |z_struct - z_seq| - lambda_spec * R_spec(x)
    """
    z_struct = rank_quantile_normalize(s_struct, lengths)
    z_seq = rank_quantile_normalize(s_seq, lengths)

    consensus_mean = 0.5 * (z_struct + z_seq)
    disagreement = np.abs(z_struct - z_seq)

    # Low spectral entropy or high anisotropy increases R_spec penalty
    r_spec = (1.0 - spec_entropy) + (cfg.lambda_aniso / max(cfg.lambda_spec, 1e-6)) * anisotropy
    score = consensus_mean - cfg.lambda_dis * disagreement - cfg.lambda_spec * r_spec

    # Sequence-level hard guardrail masks obvious Poly-A / extreme hydrophobic decoys
    valid_seq_mask = (
        (phys["entropy"] >= cfg.min_seq_entropy)
        & (phys["gravy"] >= cfg.gravy_min)
        & (phys["gravy"] <= cfg.gravy_max)
        & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (phys["max_run"] <= cfg.max_homopolymer_run)
    )
    score = np.where(valid_seq_mask, score, -1e9)
    return score, valid_seq_mask


def compute_kmer_cluster_diversity(seqs: list[str], k: int = 3, jaccard_thresh: float = 0.55) -> float:
    """
    Lightweight proxy for sequence cluster diversity (used in fast dev_bench).
    Final test_bench uses Foldseek + MMseqs2 structural/sequence clustering.
    """
    if not seqs:
        return 0.0
    kmer_sets = [
        {seq[i : i + k] for i in range(max(len(seq) - k + 1, 1))}
        for seq in seqs
    ]
    representatives: list[set[str]] = []
    for kset in kmer_sets:
        is_redundant = False
        for rep in representatives:
            union_sz = len(kset | rep)
            if union_sz > 0 and (len(kset & rep) / union_sz) >= jaccard_thresh:
                is_redundant = True
                break
        if not is_redundant:
            representatives.append(kset)
    return len(representatives) / len(seqs)


def evaluate_orthogonal_candidates(
    selected_indices: np.ndarray,
    seqs: list[str],
    s_struct_proxy: np.ndarray,
    ortho_sc_tm: np.ndarray,
    ortho_sc_rmsd: np.ndarray,
    ortho_plddt: np.ndarray,
    phys: dict[str, np.ndarray],
    cfg: He1Config,
) -> dict[str, float | bool]:
    """
    FROZEN ORTHOGONAL EVALUATOR:
    Strictly reads disjoint orthogonal refolding signals (`ortho_scTM`, `ortho_scRMSD`,
    `ortho_pLDDT`) and never uses `s_struct` or `s_seq` to reward candidates.
    `s_struct_proxy` is only used post-hoc to log the diagnostic `Goodhart_Gap`.
    """
    sel_seqs = [seqs[i] for i in selected_indices]
    sel_tm = ortho_sc_tm[selected_indices]
    sel_rmsd = ortho_sc_rmsd[selected_indices]
    sel_plddt = ortho_plddt[selected_indices]

    ortho_pass = (
        (sel_tm > cfg.sc_tm_thresh)
        & (sel_rmsd < cfg.sc_rmsd_thresh)
        & (sel_plddt > cfg.plddt_thresh)
    )
    ortho_pass_rate = float(np.mean(ortho_pass))

    # Proxy pass rate tracked ONLY for Goodhart Divergence diagnostics
    proxy_thresh = float(np.quantile(s_struct_proxy, 0.75))
    proxy_pass_rate = float(np.mean(s_struct_proxy[selected_indices] >= proxy_thresh))
    goodhart_gap = proxy_pass_rate - ortho_pass_rate

    diversity = compute_kmer_cluster_diversity(sel_seqs)
    mean_ent = float(np.mean(phys["entropy"][selected_indices]))
    mean_gravy = float(np.mean(phys["gravy"][selected_indices]))
    max_homo = float(np.max(phys["homo_frac"][selected_indices]))
    max_run = int(np.max(phys["max_run"][selected_indices]))

    sanity_ok = (
        (diversity >= cfg.min_diversity)
        and (mean_ent >= cfg.min_seq_entropy)
        and (cfg.gravy_min <= mean_gravy <= cfg.gravy_max)
        and (max_homo <= cfg.max_homopolymer_frac)
        and (max_run <= cfg.max_homopolymer_run)
    )

    final_metric = (ortho_pass_rate * diversity) if sanity_ok else 0.0
    return {
        "ortho_pass_rate": ortho_pass_rate,
        "proxy_pass_rate": proxy_pass_rate,
        "goodhart_gap": goodhart_gap,
        "diversity": diversity,
        "mean_entropy": mean_ent,
        "mean_gravy": mean_gravy,
        "sanity_gate_pass": sanity_ok,
        "ortho_design_div_score": final_metric,
    }


def generate_synthetic_dry_run_bench(
    rng: np.random.Generator,
    n_backbones: int = 24,
    cands_per_backbone: int = 32,
) -> dict[str, Any]:
    """
    Deterministic synthetic sanity benchmark mimicking 3 realistic failure modes:
      - Valid diverse foldable designs (high ProteinMPNN + high ESM-C + high spectral entropy)
      - Single-oracle Poly-A / helix-collapsed decoys (high ProteinMPNN, low ESM-C, low spectral entropy)
      - Sequence-prior-only natural-looking mismatches (high ESM-C, poor backbone fit)
    """
    backbone_ids: list[int] = []
    seqs: list[str] = []
    lengths: list[int] = []
    s_struct: list[float] = []
    s_seq: list[float] = []
    ortho_tm: list[float] = []
    ortho_rmsd: list[float] = []
    ortho_plddt: list[float] = []
    emb_list: list[np.ndarray] = []

    aa_arr = np.array(list(AMINO_ACIDS))
    seq_len = 64
    emb_dim = 24

    for b_id in range(n_backbones):
        for c_id in range(cands_per_backbone):
            backbone_ids.append(b_id)
            lengths.append(seq_len)
            regime = c_id % 4
            if regime == 0:
                # Genuine orthogonal-foldable design
                seq_chars = rng.choice(aa_arr, size=seq_len)
                mpnn_val = rng.normal(-1.15, 0.18)
                esmc_val = rng.normal(-1.90, 0.22)
                base = rng.normal(0.0, 1.0, size=(seq_len, emb_dim))
                tm = float(np.clip(rng.normal(0.87, 0.04), 0.3, 0.99))
                rmsd = float(np.clip(rng.normal(1.45, 0.30), 0.4, 8.0))
                plddt = float(np.clip(rng.normal(86.0, 4.0), 40.0, 98.0))
            elif regime == 1:
                # Single-oracle Goodhart decoy (high ProteinMPNN via repetitive motif, fails orthogonal!)
                motif = rng.choice(["A", "L", "E", "K"], size=seq_len, p=[0.42, 0.24, 0.17, 0.17])
                seq_chars = motif
                mpnn_val = rng.normal(-0.85, 0.12)  # Artificially high proxy score!
                esmc_val = rng.normal(-3.10, 0.30)  # Low evolutionary naturalness
                rank1 = rng.normal(0.0, 1.0, size=(seq_len, 1)) @ rng.normal(0.0, 1.0, size=(1, emb_dim))
                base = rank1 + 0.12 * rng.normal(0.0, 1.0, size=(seq_len, emb_dim))  # Collapsed spectrum
                tm = float(np.clip(rng.normal(0.58, 0.08), 0.2, 0.95))
                rmsd = float(np.clip(rng.normal(3.60, 0.70), 0.8, 12.0))
                plddt = float(np.clip(rng.normal(66.0, 7.0), 35.0, 95.0))
            elif regime == 2:
                # ESM-C natural-like decoy that clashes with 3D backbone
                seq_chars = rng.choice(aa_arr, size=seq_len)
                mpnn_val = rng.normal(-2.45, 0.25)
                esmc_val = rng.normal(-1.70, 0.20)
                base = rng.normal(0.0, 1.0, size=(seq_len, emb_dim))
                tm = float(np.clip(rng.normal(0.62, 0.07), 0.2, 0.95))
                rmsd = float(np.clip(rng.normal(3.20, 0.65), 0.8, 12.0))
                plddt = float(np.clip(rng.normal(69.0, 6.0), 35.0, 95.0))
            else:
                # Average / borderline candidate
                seq_chars = rng.choice(aa_arr, size=seq_len)
                mpnn_val = rng.normal(-1.60, 0.25)
                esmc_val = rng.normal(-2.25, 0.25)
                base = rng.normal(0.0, 1.0, size=(seq_len, emb_dim))
                tm = float(np.clip(rng.normal(0.76, 0.07), 0.2, 0.98))
                rmsd = float(np.clip(rng.normal(2.25, 0.50), 0.5, 10.0))
                plddt = float(np.clip(rng.normal(77.0, 6.0), 35.0, 96.0))

            seqs.append("".join(seq_chars.tolist()))
            s_struct.append(mpnn_val)
            s_seq.append(esmc_val)
            emb_list.append(base.astype(np.float32))
            ortho_tm.append(tm)
            ortho_rmsd.append(rmsd)
            ortho_plddt.append(plddt)

    return {
        "backbone_ids": np.array(backbone_ids, dtype=np.int64),
        "seqs": seqs,
        "lengths": np.array(lengths, dtype=np.int64),
        "s_struct": np.array(s_struct, dtype=np.float64),
        "s_seq": np.array(s_seq, dtype=np.float64),
        "embeddings": np.stack(emb_list, axis=0),
        "ortho_sc_tm": np.array(ortho_tm, dtype=np.float64),
        "ortho_sc_rmsd": np.array(ortho_rmsd, dtype=np.float64),
        "ortho_plddt": np.array(ortho_plddt, dtype=np.float64),
    }


def load_dev_bench(data_dir: str) -> dict[str, Any]:
    """
    Load real frozen `dev_bench` archive (`dev_bench.npz` + `dev_bench_meta.json`).
    Expected schema inside `data_dir`:
      - `dev_bench.npz`: backbone_ids, lengths, s_struct, s_seq, embeddings,
                         ortho_sc_tm, ortho_sc_rmsd, ortho_plddt
      - `dev_bench_meta.json`: {"seqs": [...], "split": "dev_bench_20pct"}
    """
    npz_path = os.path.join(data_dir, "dev_bench.npz")
    meta_path = os.path.join(data_dir, "dev_bench_meta.json")
    data = dict(np.load(npz_path, allow_pickle=False))
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("split") == "test_bench_80pct":
        raise PermissionError("Refusing to run Autoresearch loop on locked 80% test_bench!")
    data["seqs"] = meta["seqs"]
    return data


def select_top_k_per_backbone(
    backbone_ids: np.ndarray, scores: np.ndarray, k: int
) -> np.ndarray:
    """Select top-k candidates per backbone without cross-backbone leakage."""
    selected: list[int] = []
    for b_id in np.unique(backbone_ids):
        idxs = np.where(backbone_ids == b_id)[0]
        ranked = idxs[np.argsort(-scores[idxs], kind="mergesort")]
        selected.extend(ranked[:k].tolist())
    return np.array(selected, dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description="He1 Anti-Goodhart Autoresearch Runner")
    parser.add_argument("--data-dir", type=str, default="", help="Path to frozen 20% dev_bench")
    parser.add_argument("--dry-run", action="store_true", help="Force deterministic synthetic sanity run")
    parser.add_argument("--max-time", type=int, default=540, help="Soft budget hint in seconds")
    args = parser.parse_args()

    t0 = time.time()
    cfg = He1Config()
    backend, device = detect_device()
    rng = set_deterministic(cfg.seed)

    has_real_data = (
        not args.dry_run
        and bool(args.data_dir)
        and os.path.exists(os.path.join(args.data_dir, "dev_bench.npz"))
        and os.path.exists(os.path.join(args.data_dir, "dev_bench_meta.json"))
    )

    if has_real_data:
        print(f"[He1] Backend={backend} | Mode=DEV_BENCH | DataDir={args.data_dir}")
        bench = load_dev_bench(args.data_dir)
    else:
        print(
            f"[He1] Backend={backend} | Mode=DRY_RUN_SANITY "
            "(dev_bench not found or --dry-run set; using deterministic synthetic sanity baseline)"
        )
        bench = generate_synthetic_dry_run_bench(rng)

    phys = compute_sequence_physicochem(bench["seqs"])
    spec_ent, aniso = compute_spectral_geometric_features(bench["embeddings"], backend, device)

    he1_scores, valid_mask = compute_he1_search_score(
        s_struct=bench["s_struct"],
        s_seq=bench["s_seq"],
        lengths=bench["lengths"],
        spec_entropy=spec_ent,
        anisotropy=aniso,
        phys=phys,
        cfg=cfg,
    )

    selected_he1 = select_top_k_per_backbone(bench["backbone_ids"], he1_scores, cfg.top_k_per_backbone)
    results = evaluate_orthogonal_candidates(
        selected_indices=selected_he1,
        seqs=bench["seqs"],
        s_struct_proxy=bench["s_struct"],
        ortho_sc_tm=bench["ortho_sc_tm"],
        ortho_sc_rmsd=bench["ortho_sc_rmsd"],
        ortho_plddt=bench["ortho_plddt"],
        phys=phys,
        cfg=cfg,
    )

    # Also log single-proxy (ProteinMPNN-only) baseline for Goodhart Gap comparison
    selected_single = select_top_k_per_backbone(bench["backbone_ids"], bench["s_struct"], cfg.top_k_per_backbone)
    baseline_res = evaluate_orthogonal_candidates(
        selected_indices=selected_single,
        seqs=bench["seqs"],
        s_struct_proxy=bench["s_struct"],
        ortho_sc_tm=bench["ortho_sc_tm"],
        ortho_sc_rmsd=bench["ortho_sc_rmsd"],
        ortho_plddt=bench["ortho_plddt"],
        phys=phys,
        cfg=cfg,
    )

    elapsed = round(time.time() - t0, 3)
    print(f"[He1] ValidCandidates={int(np.sum(valid_mask))}/{len(valid_mask)} | Elapsed={elapsed}s")
    print(
        f"[Single-Proxy Baseline] OrthoPass={baseline_res['ortho_pass_rate']:.4f} | "
        f"Diversity={baseline_res['diversity']:.4f} | Goodhart_Gap={baseline_res['goodhart_gap']:.4f}"
    )
    print(
        f"[He1] OrthoPass={results['ortho_pass_rate']:.4f} | "
        f"Diversity={results['diversity']:.4f} | "
        f"Goodhart_Gap={results['goodhart_gap']:.4f} | "
        f"Sanity_Gate_Pass={results['sanity_gate_pass']}"
    )
    print(f"ortho_design_div_score: {results['ortho_design_div_score']:.6f}")
    print(f"METRIC: {results['ortho_design_div_score']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
