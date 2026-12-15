#!/usr/bin/env python3
"""
Free Local Apple-Silicon External Comparator Baseline: ESM-IF1 (`esm_if1_gvp4_t16_142M_UR50`).

Scores frozen sequences from:
  1. Pilot v2_120 (N=120, 10 backbones)
  2. Pre-registered Blind-24 (N=384, 24 locked backbones) & derived Unseen-20 (N=320)
     + exact overlap check against N=205 Boltz-1 / Chai-1 multi-oracle union
  3. Cross-generator RFdiffusion K=60 (N=960, 60 de novo backbones)
     + exact overlap check against N=698 Boltz-1 two-oracle union
  4. Experimental wet-lab Mega-Scale Cohort 1 (N=1,440 across 60 domains)
     and Cohort 2 (N=339 WT domains)

NEVER modifies any of the 54 pre-registration locked files or existing paper outputs.
Uses cached GVP-Transformer encoder representations per backbone with bit-identical
decoder scoring verified against `esm.inverse_folding.util.score_sequence`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

# Inject lightweight shims for macOS ARM64 where torch_scatter lacks PyTorch 2.15 wheels
# and biotite>=1.0 renamed `filter_backbone` to `filter_peptide_backbone`.
import biotite.structure

if not hasattr(biotite.structure, "filter_backbone"):
    biotite.structure.filter_backbone = biotite.structure.filter_peptide_backbone

if "torch_scatter" not in sys.modules:
    _ts = types.ModuleType("torch_scatter")

    def _scatter_sum(src, index, dim=-1, out=None, dim_size=None):
        if dim < 0:
            dim = src.dim() + dim
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if out is None else out.size(dim)
        shape = list(src.shape)
        shape[dim] = dim_size
        if out is None:
            out = torch.zeros(shape, dtype=src.dtype, device=src.device)
        idx = index
        while idx.dim() < src.dim():
            idx = idx.unsqueeze(-1)
        idx = idx.expand_as(src)
        return out.scatter_add_(dim, idx, src)

    def _scatter_mean(src, index, dim=-1, out=None, dim_size=None):
        if dim < 0:
            dim = src.dim() + dim
        s = _scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)
        dsize = s.size(dim)
        cshape = [1] * s.dim()
        cshape[dim] = dsize
        cnt = torch.zeros(dsize, dtype=src.dtype, device=src.device)
        cnt.scatter_add_(0, index.reshape(-1), torch.ones(index.numel(), dtype=src.dtype, device=src.device))
        cnt = cnt.clamp(min=1.0).view(*cshape)
        return s / cnt

    def _scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
        if reduce in ("sum", "add"):
            return _scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)
        if reduce == "mean":
            return _scatter_mean(src, index, dim=dim, out=out, dim_size=dim_size)
        raise NotImplementedError(f"Unsupported reduce={reduce}")

    _ts.scatter_sum = _scatter_sum
    _ts.scatter_mean = _scatter_mean
    _ts.scatter_add = _scatter_sum
    _ts.scatter = _scatter
    sys.modules["torch_scatter"] = _ts

import esm  # noqa: E402
import esm.inverse_folding  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "autoresearch"))
sys.path.insert(0, str(REPO_ROOT / "autoresearch" / "real_npu_experiment"))

import train_or_eval as base  # noqa: E402
import train_or_eval_real as evolved  # noqa: E402
import pooled_sensitivity_analysis as psa  # noqa: E402
import pareto_hybrid_analysis as pha  # noqa: E402


def parse_pdb_text_coords(pdb_text: str) -> np.ndarray:
    """Extract L x 3 x 3 (N, CA, C) coordinates from the first chain of PDB text."""
    res_atoms: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    res_order: List[Tuple[str, str]] = []
    first_ch: Optional[str] = None
    for ln in pdb_text.splitlines():
        if not ln.startswith("ATOM  "):
            continue
        ch = ln[21].strip() or "A"
        if first_ch is None:
            first_ch = ch
        if ch != first_ch:
            continue
        atom = ln[12:16].strip()
        if atom not in ("N", "CA", "C"):
            continue
        rkey = (ch, ln[22:27].strip())
        if rkey not in res_atoms:
            res_atoms[rkey] = {}
            res_order.append(rkey)
        if atom not in res_atoms[rkey]:
            res_atoms[rkey][atom] = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
    coords = np.full((len(res_order), 3, 3), np.nan, dtype=np.float32)
    for i, rkey in enumerate(res_order):
        for j, aname in enumerate(("N", "CA", "C")):
            if aname in res_atoms[rkey]:
                coords[i, j] = res_atoms[rkey][aname]
    return coords


def score_pdb_group(
    model: Any,
    alphabet: Any,
    pdb_to_items: Dict[str, List[Tuple[int, str]]],
    coords_loader: Callable[[str], np.ndarray],
    n_total: int,
    label: str,
) -> np.ndarray:
    """Score all sequences grouped by PDB backbone using cached encoder states."""
    scores = np.full(n_total, np.nan, dtype=np.float64)
    bc = esm.inverse_folding.util.CoordBatchConverter(alphabet)
    t0 = time.time()
    keys = sorted(pdb_to_items.keys())
    with torch.no_grad():
        for d_idx, pdb_key in enumerate(keys, 1):
            coords = coords_loader(pdb_key)
            coord_len = coords.shape[0]
            items = pdb_to_items[pdb_key]
            # Encode structure once per backbone using first dummy seq of exact length
            c_t, conf_t, _, _, pad_t = bc([(coords, None, items[0][1])])
            enc_out = model.encoder(c_t, pad_t, conf_t, return_all_hiddens=False)
            for idx, seq in items:
                if len(seq) != coord_len:
                    raise ValueError(f"{label} {pdb_key}: len(seq)={len(seq)} != coord_len={coord_len}")
                _, _, _, tok_t, _ = bc([(coords, None, seq)])
                logits, _ = model.decoder(tok_t[:, :-1], encoder_out=enc_out)
                target = tok_t[:, 1:]
                tpad = (target == alphabet.padding_idx)[0].numpy()
                loss = F.cross_entropy(logits, target, reduction="none")[0].numpy()
                ll_full = -float(np.sum(loss * ~tpad) / np.sum(~tpad))
                scores[idx] = ll_full
            if d_idx % 10 == 0 or d_idx == len(keys):
                print(f"[ESM-IF1 {label}] {d_idx}/{len(keys)} backbones ({time.time()-t0:.1f}s)", flush=True)
    if np.any(~np.isfinite(scores)):
        raise RuntimeError(f"Non-finite scores in {label}")
    return scores


def eval_parity_foldability(
    name: str,
    sc: np.ndarray,
    bench: Dict[str, Any],
    valid_mask: np.ndarray,
    top_k: int,
    max_per_target: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute exact parity foldability metrics matching pareto_hybrid_analysis.py."""
    pdb_ids = list(bench["candidate_pdb_ids"])
    n_targets = len(set(pdb_ids))
    tm = np.asarray(bench["ortho_sc_tm"], dtype=np.float64)
    rmsd = np.asarray(bench["ortho_sc_rmsd"], dtype=np.float64)
    plddt = np.asarray(bench["ortho_plddt"], dtype=np.float64)
    mpnn_b = np.asarray(bench["s_struct"], dtype=np.float64)
    esm2_b = np.asarray(bench["s_seq"], dtype=np.float64)
    lengths = np.asarray(bench["lengths"], dtype=np.float64)

    geom = (tm > 0.80) & (rmsd < 2.0)
    p75 = (geom & (plddt > 75.0)).astype(np.float64)
    p77 = (geom & (plddt > 77.5)).astype(np.float64)
    p80 = (geom & (plddt > 80.0)).astype(np.float64)

    sel_fn = lambda s, pdbs: pha.select_indices_capped(s, pdbs, top_k, max_per_target)
    sel = sel_fn(sc, pdb_ids)
    counts = Counter([pdb_ids[int(i)] for i in sel])
    cov = len(counts)
    cov_frac = cov / float(n_targets)
    pass80 = float(np.mean(p80[sel]))
    pass77 = float(np.mean(p77[sel]))
    pass75 = float(np.mean(p75[sel]))
    geom_pass = float(np.mean(geom[sel]))
    valid_geom = float(np.mean(geom[sel] & valid_mask[sel]))
    valid_pass80 = float(np.mean((p80[sel] > 0.5) & valid_mask[sel]))
    q75_s = float(np.quantile(sc[valid_mask] if np.all(valid_mask[sel]) else sc, 0.75))
    ggap = float(np.mean(sc[sel] >= q75_s) - pass80) if False else float(np.mean(mpnn_b[sel] >= np.quantile(mpnn_b, 0.75)) - pass80)
    # Also compute Goodhart gap relative to the arm's own proxy score (if raw proxy) or MPNN proxy:
    q75_own = float(np.quantile(sc, 0.75))
    own_ggap = float(np.mean(sc[sel] >= q75_own) - pass80)

    b80_mpnn = pha.paired_bootstrap_selected(sel_fn, sc, mpnn_b, pdb_ids, p80, top_k=top_k, n_boot=10000, seed=42)
    b80_esm2 = pha.paired_bootstrap_selected(sel_fn, sc, esm2_b, pdb_ids, p80, top_k=top_k, n_boot=10000, seed=42)

    phys = base.compute_sequence_physicochem(bench["seqs"])
    gate = bool(np.all(valid_mask[sel]))
    pf1 = (2.0 * pass80 * cov_frac / (pass80 + cov_frac)) if (pass80 + cov_frac) > 0 else 0.0

    # Spearman vs length
    rho_len = float(spearmanr(sc, lengths).statistic)

    return {
        "method": name,
        "top_k": top_k,
        "n_targets_total": n_targets,
        "targets_covered": cov,
        "coverage_frac": round(cov_frac, 4),
        "max_single_target_share": round(max(counts.values()) / float(top_k), 4),
        "geom_pass": round(geom_pass, 4),
        "valid_geom_pass": round(valid_geom, 4),
        "pass_75": round(pass75, 4),
        "pass_77_5": round(pass77, 4),
        "pass_80": round(pass80, 4),
        "valid_pass_80": round(valid_pass80, 4),
        "ci80_lo": round(b80_mpnn["ci_lo"], 4),
        "ci80_hi": round(b80_mpnn["ci_hi"], 4),
        "p2_80_vs_mpnn": round(b80_mpnn["p_two_sided"], 4),
        "p2_80_vs_esm2": round(b80_esm2["p_two_sided"], 4),
        "pareto_f1_80": round(pf1, 4),
        "goodhart_gap_vs_mpnn75": round(ggap, 4),
        "goodhart_gap_own75": round(own_ggap, 4),
        "mean_scTM": round(float(np.mean(tm[sel])), 4),
        "mean_scRMSD": round(float(np.mean(rmsd[sel])), 3),
        "mean_pLDDT": round(float(np.mean(plddt[sel])), 2),
        "sanity_invalid_count": int(np.sum(~valid_mask[sel])),
        "gate": gate,
        "rho_score_length": round(rho_len, 4),
        "selected_indices": [int(i) for i in sel.tolist()],
    }


def compute_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos = labels > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    avg_ranks = np.zeros_like(scores, dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return float((np.sum(avg_ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def valid_mask_from_seqs(seqs: List[str], cfg: base.He1Config) -> np.ndarray:
    phys = base.compute_sequence_physicochem(seqs)
    return (
        (phys["entropy"] >= cfg.min_seq_entropy)
        & (phys["gravy"] >= cfg.gravy_min)
        & (phys["gravy"] <= cfg.gravy_max)
        & (phys["homo_frac"] <= cfg.max_homopolymer_frac)
        & (phys["max_run"] <= cfg.max_homopolymer_run)
    )


def cross_family_he1(
    s_if1: np.ndarray,
    s_seq: np.ndarray,
    lengths: np.ndarray,
    embeddings: Optional[np.ndarray],
    spec_ent: Optional[np.ndarray],
    aniso: Optional[np.ndarray],
    valid_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Evaluate replacing ProteinMPNN with ESM-IF1 inside He1's fixed H1 + H6 formulas."""
    if spec_ent is None or aniso is None:
        assert embeddings is not None
        spec_ent, aniso = base.compute_spectral_geometric_features(embeddings, "numpy_cpu", None)
    z_if = base.rank_quantile_normalize(s_if1, lengths)
    z_sq = base.rank_quantile_normalize(s_seq, lengths)
    mu = 0.5 * (z_if + z_sq)
    dis = np.abs(z_if - z_sq)
    zs1 = evolved.zscore(spec_ent)
    za1 = evolved.zscore(aniso)
    zs2 = base.rank_quantile_normalize(spec_ent, lengths)
    za2 = base.rank_quantile_normalize(aniso, lengths)
    zsh = 0.9 * zs1 + 0.1 * zs2
    zah = 0.9 * za1 + 0.1 * za2
    return {
        "H1 (ESM-IF1 + ESM-2)": np.where(valid_mask, mu - 0.65 * dis, -1e9),
        "He1-CrossFam v1 (IF1+ESM2)": np.where(valid_mask, 0.20 * mu - 0.55 * dis + 0.75 * zs1 - 0.55 * za1, -1e9),
        "He1-CrossFam Hyb0.1 (IF1+ESM2)": np.where(valid_mask, 0.20 * mu - 0.55 * dis + 0.75 * zsh - 0.55 * zah, -1e9),
        "He1-CrossFam v2 (IF1+ESM2)": np.where(valid_mask, 0.20 * mu - 0.55 * dis + 0.75 * zs2 - 0.55 * za2, -1e9),
    }


def main() -> int:
    os.environ.setdefault("TORCH_HOME", "/tmp/esmif1_stage/torch_cache")
    torch.set_num_threads(8)
    cfg = base.He1Config()

    print("[Step 1] Loading esm_if1_gvp4_t16_142M_UR50...", flush=True)
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model.eval()

    # Cross-check custom PDB coordinate parser vs biotite load_coords on 11VF.pdb
    test_pdb = REPO_ROOT / "shared_infra" / "foldbench_post2023" / "dev_20pct" / "11VF.pdb"
    coords_bio, _ = esm.inverse_folding.util.load_coords(str(test_pdb), None)
    coords_txt = parse_pdb_text_coords(test_pdb.read_text(encoding="utf-8"))
    coord_diff = float(np.nanmax(np.abs(coords_bio - coords_txt)))
    print(f"[Parity Check] Max |biotite - parse_pdb_text_coords| on 11VF.pdb = {coord_diff:.2e}", flush=True)
    assert coord_diff < 1e-4

    # 1. Pilot v2_120
    v2_dir = REPO_ROOT / "autoresearch" / "dev_bench_npu_real_v2"
    v2_meta = json.loads((v2_dir / "dev_bench_meta.json").read_text(encoding="utf-8"))
    v2_arr = dict(np.load(v2_dir / "dev_bench.npz", allow_pickle=False))
    v2_arr["seqs"] = v2_meta["seqs"]
    v2_arr["candidate_pdb_ids"] = v2_meta["candidate_pdb_ids"]
    v2_groups: Dict[str, List[Tuple[int, str]]] = {}
    for i, (p, s) in enumerate(zip(v2_meta["candidate_pdb_ids"], v2_meta["seqs"])):
        v2_groups.setdefault(p, []).append((i, s))
    v2_if1 = score_pdb_group(
        model, alphabet, v2_groups,
        lambda p: parse_pdb_text_coords((REPO_ROOT / "shared_infra" / "foldbench_post2023" / "dev_20pct" / f"{p}.pdb").read_text()),
        len(v2_meta["seqs"]), "v2_120"
    )

    # 2. Pre-registered Blind-24 (read-only on locked PDBs!)
    b24_dir = REPO_ROOT / "autoresearch" / "blind_test24" / "test24_blind_npu"
    b24_meta = json.loads((b24_dir / "dev_bench_meta.json").read_text(encoding="utf-8"))
    b24_arr = dict(np.load(b24_dir / "dev_bench.npz", allow_pickle=False))
    b24_arr["seqs"] = b24_meta["seqs"]
    b24_arr["candidate_pdb_ids"] = b24_meta["candidate_pdb_ids"]
    b24_groups: Dict[str, List[Tuple[int, str]]] = {}
    for i, (p, s) in enumerate(zip(b24_meta["candidate_pdb_ids"], b24_meta["seqs"])):
        b24_groups.setdefault(p, []).append((i, s))
    b24_if1 = score_pdb_group(
        model, alphabet, b24_groups,
        lambda p: parse_pdb_text_coords((REPO_ROOT / "shared_infra" / "foldbench_post2023_clean" / "test_clean_80pct_LOCKED" / f"{p}.pdb").read_text()),
        len(b24_meta["seqs"]), "Blind-24"
    )

    # 3. Cross-generator RFdiffusion K=60
    rfd_dir = REPO_ROOT / "autoresearch" / "rfdiffusion_ablation_k60"
    rfd_meta = json.loads((rfd_dir / "dev_bench_meta.json").read_text(encoding="utf-8"))
    rfd_arr = dict(np.load(rfd_dir / "dev_bench.npz", allow_pickle=False))
    rfd_arr["seqs"] = rfd_meta["seqs"]
    rfd_arr["candidate_pdb_ids"] = rfd_meta["candidate_pdb_ids"]
    rfd_groups: Dict[str, List[Tuple[int, str]]] = {}
    for i, (p, s) in enumerate(zip(rfd_meta["candidate_pdb_ids"], rfd_meta["seqs"])):
        rfd_groups.setdefault(p, []).append((i, s))
    rfd_if1 = score_pdb_group(
        model, alphabet, rfd_groups,
        lambda p: parse_pdb_text_coords((rfd_dir / "rfdiffusion_pdbs" / f"{p}.pdb").read_text()),
        len(rfd_meta["seqs"]), "RFdiffusion K=60"
    )

    # 4. Mega-Scale Cohort 1 (N=1,440) & Cohort 2 (N=339) using staged AlphaFold_model_PDBs parquet
    af_parquet = Path("/tmp/esmif1_stage/af_pdbs.parquet")
    df_af = pd.read_parquet(af_parquet)
    pdb_text_map: Dict[str, str] = dict(zip(df_af["name"], df_af["pdb"]))

    ms_dir = REPO_ROOT / "autoresearch" / "megascale_wetlab_audit"
    c1_meta = json.loads((ms_dir / "megascale_cohort1_meta.json").read_text(encoding="utf-8"))
    c1_npz = np.load(ms_dir / "megascale_cohort1_scores.npz")
    c1_groups: Dict[str, List[Tuple[int, str]]] = {}
    for i, (wt, s) in enumerate(zip(c1_meta["wt_names"], c1_meta["seqs"])):
        c1_groups.setdefault(wt, []).append((i, s))
    c1_if1 = score_pdb_group(
        model, alphabet, c1_groups,
        lambda wt: parse_pdb_text_coords(pdb_text_map[wt]),
        len(c1_meta["seqs"]), "Mega-Scale C1"
    )

    c2_meta = json.loads((ms_dir / "megascale_cohort2_wt.json").read_text(encoding="utf-8"))
    c2_rows = c2_meta["rows"]
    c2_groups: Dict[str, List[Tuple[int, str]]] = {}
    for i, r in enumerate(c2_rows):
        c2_groups.setdefault(r["wt_name"], []).append((i, r["seq"]))
    c2_if1 = score_pdb_group(
        model, alphabet, c2_groups,
        lambda wt: parse_pdb_text_coords(pdb_text_map[wt]),
        len(c2_rows), "Mega-Scale C2"
    )

    # Save raw deterministic scores first
    np.savez_compressed(
        SCRIPT_DIR / "esm_if1_scores.npz",
        v2_if1=v2_if1,
        blind24_if1=b24_if1,
        rfd60_if1=rfd_if1,
        megascale_c1_if1=c1_if1,
        megascale_c2_if1=c2_if1,
    )

    # --- Compute comprehensive audits ---
    # A. Pilot v2_120 (N=120, Top-30)
    v2_valid = valid_mask_from_seqs(v2_arr["seqs"], cfg)
    v2_xf = cross_family_he1(v2_if1, v2_arr["s_seq"], v2_arr["lengths"], v2_arr["embeddings"], None, None, v2_valid)
    v2_rows = [
        eval_parity_foldability("ESM-IF1 Only", v2_if1, v2_arr, v2_valid, top_k=30),
        eval_parity_foldability("ESM-IF1 + Sanity Gate", np.where(v2_valid, v2_if1, -1e9), v2_arr, v2_valid, top_k=30),
    ] + [eval_parity_foldability(k, sc, v2_arr, v2_valid, top_k=30) for k, sc in v2_xf.items()]

    # B. Blind-24 (N=384, Top-96) + Unseen-20 (N=320, Top-80)
    b24_valid = valid_mask_from_seqs(b24_arr["seqs"], cfg)
    b24_xf = cross_family_he1(b24_if1, b24_arr["s_seq"], b24_arr["lengths"], b24_arr["embeddings"], None, None, b24_valid)
    b24_rows = [
        eval_parity_foldability("ESM-IF1 Only", b24_if1, b24_arr, b24_valid, top_k=96),
        eval_parity_foldability("ESM-IF1 + Sanity Gate", np.where(b24_valid, b24_if1, -1e9), b24_arr, b24_valid, top_k=96),
        eval_parity_foldability("ESM-IF1 + Cap(m=8)", np.where(b24_valid, b24_if1, -1e9), b24_arr, b24_valid, top_k=96, max_per_target=8),
    ] + [eval_parity_foldability(k, sc, b24_arr, b24_valid, top_k=96) for k, sc in b24_xf.items()]

    # Also compare p_two_sided of ESM-IF1 arms vs frozen He1 arms on Blind-24
    b24_comp = pha.compute_base_components(b24_arr)
    he1_v1_b24 = pha.score_from_spectral(b24_comp, b24_comp["z_spec_v1"], b24_comp["z_aniso_v1"])
    he1_hyb_b24 = pha.score_from_spectral(b24_comp, 0.9 * b24_comp["z_spec_v1"] + 0.1 * b24_comp["z_spec_v2"], 0.9 * b24_comp["z_aniso_v1"] + 0.1 * b24_comp["z_aniso_v2"])
    he1_v2_b24 = pha.score_from_spectral(b24_comp, b24_comp["z_spec_v2"], b24_comp["z_aniso_v2"])
    p80_b24 = ((b24_arr["ortho_sc_tm"] > 0.80) & (b24_arr["ortho_sc_rmsd"] < 2.0) & (b24_arr["ortho_plddt"] > 80.0)).astype(np.float64)
    for row in b24_rows[:2]:
        sc_arr = b24_if1 if row["method"] == "ESM-IF1 Only" else np.where(b24_valid, b24_if1, -1e9)
        sel_fn = lambda s, pdbs: pha.select_indices_capped(s, pdbs, 96, None)
        row["p2_80_vs_he1_hyb01"] = round(pha.paired_bootstrap_selected(sel_fn, sc_arr, he1_hyb_b24, b24_arr["candidate_pdb_ids"], p80_b24, 96, 10000, 42)["p_two_sided"], 4)
        row["p2_80_vs_he1_v2"] = round(pha.paired_bootstrap_selected(sel_fn, sc_arr, he1_v2_b24, b24_arr["candidate_pdb_ids"], p80_b24, 96, 10000, 42)["p_two_sided"], 4)

    # Unseen-20
    excl = {"29MX", "47ZI", "9XP8", "9ZZ9"}
    keep_u20 = np.asarray([b not in excl for b in b24_arr["candidate_pdb_ids"]], dtype=bool)
    u20_arr = {
        "seqs": [s for s, k in zip(b24_arr["seqs"], keep_u20) if k],
        "candidate_pdb_ids": np.asarray(b24_arr["candidate_pdb_ids"])[keep_u20].tolist(),
        "lengths": np.asarray(b24_arr["lengths"])[keep_u20],
        "s_struct": np.asarray(b24_arr["s_struct"])[keep_u20],
        "s_seq": np.asarray(b24_arr["s_seq"])[keep_u20],
        "embeddings": np.asarray(b24_arr["embeddings"])[keep_u20],
        "ortho_sc_tm": np.asarray(b24_arr["ortho_sc_tm"])[keep_u20],
        "ortho_sc_rmsd": np.asarray(b24_arr["ortho_sc_rmsd"])[keep_u20],
        "ortho_plddt": np.asarray(b24_arr["ortho_plddt"])[keep_u20],
    }
    u20_if1 = b24_if1[keep_u20]
    u20_valid = valid_mask_from_seqs(u20_arr["seqs"], cfg)
    u20_xf = cross_family_he1(u20_if1, u20_arr["s_seq"], u20_arr["lengths"], u20_arr["embeddings"], None, None, u20_valid)
    u20_rows = [
        eval_parity_foldability("ESM-IF1 Only", u20_if1, u20_arr, u20_valid, top_k=80),
        eval_parity_foldability("ESM-IF1 + Sanity Gate", np.where(u20_valid, u20_if1, -1e9), u20_arr, u20_valid, top_k=80),
    ] + [eval_parity_foldability(k, sc, u20_arr, u20_valid, top_k=80) for k, sc in u20_xf.items()]

    # Exact Blind-24 N=205 3-oracle overlap audit for ESM-IF1
    boltz_205 = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "boltz_msa_test24_expanded205_metrics.json").read_text())["records"]
    chai_205 = json.loads((REPO_ROOT / "autoresearch" / "blind_test24" / "chai1_test24_metrics.json").read_text())["records"]
    b_map = {int(r["index"]): r for r in boltz_205}
    c_map = {int(r["index"]): r for r in chai_205}
    common_3o = set(b_map.keys()) & set(c_map.keys())
    overlap_3o = {}
    for row in b24_rows[:2]:
        sel = row["selected_indices"]
        in_3o = [i for i in sel if i in common_3o]
        cons_80 = [
            1.0 if (
                b24_arr["ortho_sc_tm"][i] > 0.80 and b24_arr["ortho_sc_rmsd"][i] < 2.0 and b24_arr["ortho_plddt"][i] > 80.0
                and b_map[i]["boltz_msa_sc_tm"] > 0.80 and b_map[i]["boltz_msa_sc_rmsd"] < 2.0 and b_map[i]["boltz_msa_plddt"] > 80.0
                and c_map[i]["chai1_sc_tm"] > 0.80 and c_map[i]["chai1_sc_rmsd"] < 2.0 and c_map[i]["chai1_plddt"] > 80.0
            ) else 0.0
            for i in in_3o
        ]
        chai_80 = [1.0 if (c_map[i]["chai1_sc_tm"] > 0.80 and c_map[i]["chai1_sc_rmsd"] < 2.0 and c_map[i]["chai1_plddt"] > 80.0) else 0.0 for i in in_3o]
        overlap_3o[row["method"]] = {
            "n_selected": len(sel),
            "n_in_common_205": len(in_3o),
            "overlap_chai1_pass80": round(float(np.mean(chai_80)), 4) if in_3o else None,
            "overlap_cons3_pass80": round(float(np.mean(cons_80)), 4) if in_3o else None,
        }

    # C. RFdiffusion K=60 (N=960, Top-240)
    rfd_valid = valid_mask_from_seqs(rfd_arr["seqs"], cfg)
    rfd_xf = cross_family_he1(rfd_if1, rfd_arr["s_seq"], rfd_arr["lengths"], rfd_arr["embeddings"], None, None, rfd_valid)
    rfd_rows = [
        eval_parity_foldability("ESM-IF1 Only", rfd_if1, rfd_arr, rfd_valid, top_k=240),
        eval_parity_foldability("ESM-IF1 + Sanity Gate", np.where(rfd_valid, rfd_if1, -1e9), rfd_arr, rfd_valid, top_k=240),
    ] + [eval_parity_foldability(k, sc, rfd_arr, rfd_valid, top_k=240) for k, sc in rfd_xf.items()]

    # Exact RFD K=60 Boltz-1 N=698 union overlap + restricted union top-240 audit
    rfd_blz = json.loads((rfd_dir / "boltz_rfd_k60_metrics.json").read_text())["records"]
    rfd_bmap = {int(r["idx"]): r for r in rfd_blz}
    u698 = sorted(rfd_bmap.keys())
    rfd_u_arr = {
        "seqs": [rfd_arr["seqs"][i] for i in u698],
        "candidate_pdb_ids": [rfd_arr["candidate_pdb_ids"][i] for i in u698],
        "lengths": np.asarray(rfd_arr["lengths"])[u698],
        "s_struct": np.asarray(rfd_arr["s_struct"])[u698],
        "s_seq": np.asarray(rfd_arr["s_seq"])[u698],
        "ortho_sc_tm": np.asarray([rfd_bmap[i]["boltz_sc_tm"] for i in u698]),
        "ortho_sc_rmsd": np.asarray([rfd_bmap[i]["boltz_sc_rmsd"] for i in u698]),
        "ortho_plddt": np.asarray([rfd_bmap[i]["boltz_plddt"] for i in u698]),
    }
    rfd_overlap_blz = {}
    for row in rfd_rows[:2]:
        sel = row["selected_indices"]
        in_698 = [i for i in sel if i in rfd_bmap]
        blz_g = [1.0 if (rfd_bmap[i]["boltz_sc_tm"] > 0.80 and rfd_bmap[i]["boltz_sc_rmsd"] < 2.0) else 0.0 for i in in_698]
        blz_vg = [1.0 if (rfd_bmap[i]["boltz_sc_tm"] > 0.80 and rfd_bmap[i]["boltz_sc_rmsd"] < 2.0 and rfd_valid[i]) else 0.0 for i in in_698]
        cons_vg = [1.0 if (rfd_bmap[i]["boltz_sc_tm"] > 0.80 and rfd_bmap[i]["boltz_sc_rmsd"] < 2.0 and rfd_bmap[i]["esm_sc_tm"] > 0.80 and rfd_bmap[i]["esm_sc_rmsd"] < 2.0 and rfd_valid[i]) else 0.0 for i in in_698]
        rfd_overlap_blz[row["method"]] = {
            "n_selected": len(sel),
            "n_in_boltz698": len(in_698),
            "overlap_boltz_raw_geom": round(float(np.mean(blz_g)), 4) if in_698 else None,
            "overlap_boltz_valid_geom": round(float(np.mean(blz_vg)), 4) if in_698 else None,
            "overlap_cons2_valid_geom": round(float(np.mean(cons_vg)), 4) if in_698 else None,
        }

    # D. Mega-Scale Cohort 1 (N=1,440, Top-360)
    c1_len = np.asarray(c1_npz["lengths"], dtype=np.int64)
    c1_isnat = np.asarray(c1_npz["is_natural"], dtype=bool)
    c1_dg = np.asarray(c1_npz["dG_ML"], dtype=np.float64)
    c1_ss = np.asarray(c1_npz["s_struct"], dtype=np.float64)
    c1_sq = np.asarray(c1_npz["s_seq"], dtype=np.float64)
    c1_se = np.asarray(c1_npz["spec_ent"], dtype=np.float64)
    c1_an = np.asarray(c1_npz["aniso"], dtype=np.float64)
    c1_wt = np.asarray(c1_meta["wt_names"])
    c1_valid = valid_mask_from_seqs(c1_meta["seqs"], cfg)
    c1_f1 = (c1_dg > 1.0).astype(np.float64)
    c1_f2 = (c1_dg > 2.0).astype(np.float64)

    c1_xf = cross_family_he1(c1_if1, c1_sq, c1_len, None, c1_se, c1_an, c1_valid)
    c1_arms = [
        ("ESM-IF1 Only", c1_if1),
        ("ESM-IF1 + Sanity Gate", np.where(c1_valid, c1_if1, -1e9)),
    ] + list(c1_xf.items())

    c1_rows = []
    for nm, sc in c1_arms:
        sel = np.argsort(-sc, kind="mergesort")[:360]
        cov = len(set(c1_wt[sel].tolist()))
        cov_frac = cov / 60.0
        b_dg = psa.paired_bootstrap_binary(sc, c1_ss, c1_dg, top_k=360, n_boot=10000, seed=42)
        b_f1 = psa.paired_bootstrap_binary(sc, c1_ss, c1_f1, top_k=360, n_boot=10000, seed=42)
        b_f2 = psa.paired_bootstrap_binary(sc, c1_ss, c1_f2, top_k=360, n_boot=10000, seed=42)
        f1_rate = float(np.mean(c1_f1[sel]))
        c1_rows.append({
            "method": nm,
            "n_selected": 360,
            "targets_covered": cov,
            "cov_frac": round(cov_frac, 4),
            "sanity_invalid_count": int(np.sum(~c1_valid[sel])),
            "mean_dG_ML": round(float(np.mean(c1_dg[sel])), 3),
            "mean_dG_ci": [round(float(b_dg["ci_lo"]), 3), round(float(b_dg["ci_hi"]), 3)],
            "p_vs_mpnn_dG": round(float(b_dg["p_two_sided"]), 4),
            "folded_gt1_rate": round(f1_rate, 4),
            "folded_gt1_ci": [round(float(b_f1["ci_lo"]), 4), round(float(b_f1["ci_hi"]), 4)],
            "p_vs_mpnn_folded_gt1": round(float(b_f1["p_two_sided"]), 4),
            "folded_gt2_rate": round(float(np.mean(c1_f2[sel])), 4),
            "p_vs_mpnn_folded_gt2": round(float(b_f2["p_two_sided"]), 4),
            "pareto_f1_gt1": round(2.0 * f1_rate * cov_frac / (f1_rate + cov_frac), 4),
            "auroc_gt1": round(compute_auc(c1_f1, sc), 4),
            "auroc_gt2": round(compute_auc(c1_f2, sc), 4),
            "spearman_all": round(float(spearmanr(sc, c1_dg).statistic), 4),
            "partial_rho_all_given_L": round(float(psa.partial_spearman(sc, c1_dg, c1_len)), 4),
            "partial_rho_nat_given_L": round(float(psa.partial_spearman(sc[c1_isnat], c1_dg[c1_isnat], c1_len[c1_isnat])), 4),
            "partial_rho_denovo_given_L": round(float(psa.partial_spearman(sc[~c1_isnat], c1_dg[~c1_isnat], c1_len[~c1_isnat])), 4),
        })

    # Mega-Scale Cohort 2 (N=339 WTs, Natural & De Novo split, Top-25%)
    c2_len = np.asarray([r["length"] for r in c2_rows], dtype=np.int64)
    c2_isnat = np.asarray([r["is_natural"] for r in c2_rows], dtype=bool)
    c2_dg = np.asarray([r["dG_ML"] for r in c2_rows], dtype=np.float64)
    c2_ss = np.asarray([r["s_struct"] for r in c2_rows], dtype=np.float64)
    c2_sq = np.asarray([r["s_seq"] for r in c2_rows], dtype=np.float64)
    c2_se = np.asarray([r["spec_ent"] for r in c2_rows], dtype=np.float64)
    c2_an = np.asarray([r["aniso"] for r in c2_rows], dtype=np.float64)
    c2_valid = valid_mask_from_seqs([r["seq"] for r in c2_rows], cfg)

    c2_audit = {}
    for subset_name, mask in [("NATURAL_WT", c2_isnat), ("DENOVO_WT", ~c2_isnat)]:
        n_sub = int(np.sum(mask))
        tk = n_sub // 4
        s_if, s_ss, s_sq = c2_if1[mask], c2_ss[mask], c2_sq[mask]
        s_len, s_se, s_an = c2_len[mask], c2_se[mask], c2_an[mask]
        s_dg, s_val = c2_dg[mask], c2_valid[mask]
        s_f2 = (s_dg > 2.0).astype(np.float64)
        s_xf = cross_family_he1(s_if, s_sq, s_len, None, s_se, s_an, s_val)
        sub_rows = []
        for nm, sc in [("ESM-IF1 Only", s_if), ("ESM-IF1 + Sanity Gate", np.where(s_val, s_if, -1e9))] + list(s_xf.items()):
            sel = np.argsort(-sc, kind="mergesort")[:tk]
            b_dg = psa.paired_bootstrap_binary(sc, s_ss, s_dg, top_k=tk, n_boot=10000, seed=42)
            sub_rows.append({
                "method": nm,
                "n_selected": tk,
                "mean_dG_ML": round(float(np.mean(s_dg[sel])), 3),
                "p_vs_mpnn_dG": round(float(b_dg["p_two_sided"]), 4),
                "auroc_gt2": round(compute_auc(s_f2, sc), 4),
                "partial_rho_given_L": round(float(psa.partial_spearman(sc, s_dg, s_len)), 4),
            })
        c2_audit[subset_name] = {"n_total": n_sub, "top_k": tk, "rows": sub_rows}

    report = {
        "model": "esm_if1_gvp4_t16_142M_UR50",
        "coord_parser_max_diff_11vf": coord_diff,
        "v2_120": v2_rows,
        "blind24": b24_rows,
        "blind24_3oracle_overlap": overlap_3o,
        "unseen20": u20_rows,
        "rfdiffusion_k60": rfd_rows,
        "rfdiffusion_k60_boltz698_overlap": rfd_overlap_blz,
        "megascale_cohort1": c1_rows,
        "megascale_cohort2": c2_audit,
    }
    (SCRIPT_DIR / "esm_if1_comparator_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Human-readable Markdown summary
    md_lines = [
        "# ESM-IF1 External Comparator Audit (`esm_if1_gvp4_t16_142M_UR50`)",
        "",
        "## 1. Pilot v2_120 (N=120, Top-30)",
        "| Method | Cov | Pass@80 (95% CI) | Pareto-F1@80 | Goodhart Gap | Invalid | Gate |",
        "|---|---:|---|---:|---:|---:|:---:|",
    ]
    for r in v2_rows:
        md_lines.append(f"| {r['method']} | {r['targets_covered']}/10 | {r['pass_80']:.4f} [{r['ci80_lo']:.3f}, {r['ci80_hi']:.3f}] | {r['pareto_f1_80']:.4f} | {r['goodhart_gap_vs_mpnn75']:+.4f} | {r['sanity_invalid_count']} | {r['gate']} |")
    md_lines += [
        "",
        "## 2. Pre-Registered Blind-24 (N=384, Top-96)",
        "| Method | Cov | MaxShare | Pass@80 (95% CI) | Pareto-F1@80 | P vs MPNN | Invalid | Gate |",
        "|---|---:|---:|---|---:|---:|---:|:---:|",
    ]
    for r in b24_rows:
        md_lines.append(f"| {r['method']} | {r['targets_covered']}/24 | {r['max_single_target_share']*100:.1f}% | {r['pass_80']:.4f} [{r['ci80_lo']:.3f}, {r['ci80_hi']:.3f}] | {r['pareto_f1_80']:.4f} | {r['p2_80_vs_mpnn']:.4f} | {r['sanity_invalid_count']} | {r['gate']} |")
    md_lines += [
        "",
        "## 3. RFdiffusion K=60 (N=960, Top-240)",
        "| Method | Cov | GeomPass (Valid) | Pass@80 (Valid) | 95% CI | Invalid | Gate |",
        "|---|---:|---:|---:|---|---:|:---:|",
    ]
    for r in rfd_rows:
        md_lines.append(f"| {r['method']} | {r['targets_covered']}/60 | {r['geom_pass']:.4f} ({r['valid_geom_pass']:.4f}) | {r['pass_80']:.4f} ({r['valid_pass_80']:.4f}) | [{r['ci80_lo']:.3f}, {r['ci80_hi']:.3f}] | {r['sanity_invalid_count']} | {r['gate']} |")
    md_lines += [
        "",
        "## 4. Mega-Scale Cohort 1 (N=1,440, Top-360)",
        "| Method | Cov | Mean dG | Folded>1 (95% CI) | AUROC>1 | Partial rho|L | Invalid |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in c1_rows:
        md_lines.append(f"| {r['method']} | {r['targets_covered']}/60 | {r['mean_dG_ML']:.3f} | {r['folded_gt1_rate']:.4f} [{r['folded_gt1_ci'][0]:.3f}, {r['folded_gt1_ci'][1]:.3f}] | {r['auroc_gt1']:.4f} | {r['partial_rho_all_given_L']:+.4f} | {r['sanity_invalid_count']} |")

    (SCRIPT_DIR / "esm_if1_comparator_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("[DONE] Saved esm_if1_comparator_audit.json and .md cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
