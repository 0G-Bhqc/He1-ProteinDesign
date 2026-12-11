#!/usr/bin/env python3
"""
Experiment A (Communications Biology): Zero-Shot Retrospective Validation on
Tsuboyama et al. (Nature 2023) Mega-Scale cDNA Display Proteolysis Folding Stability
(`RosettaCommons/MegaScale`, dataset2 + AlphaFold_model_PDBs, post-cutoff).

Builds and scores two strictly deduplicated zero-shot cohorts on Colab GPU:
  1. Cohort 1 (Within-Domain Stability Triage, N=1,440 across M=60 domains):
     - 30 Natural domains from 30 distinct WT_clusters (L >= 40, 24 variants/domain)
     - 30 De Novo domains spanning all 17 de novo topology clusters (L >= 40, 24 variants/domain)
  2. Cohort 2 (Cross-Domain Wild-Type Design Triage, N=339 WT domains, L >= 40):
     - All 157 matched De Novo WT designs + 182 matched Natural WT domains
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HOME", "/content/hf_cache")
os.environ.setdefault("TORCH_HOME", "/content/torch_cache")

CANONICAL_AAS = set("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def _release_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def extract_pdb_seq(pdb_txt: str) -> str:
    seq: List[str] = []
    seen = set()
    first_ch: Optional[str] = None
    for ln in pdb_txt.splitlines():
        if not ln.startswith("ATOM  ") or ln[12:16].strip() != "CA":
            continue
        ch = ln[21].strip() or "A"
        if first_ch is None:
            first_ch = ch
        if ch != first_ch:
            continue
        resseq = ln[22:27].strip()
        if resseq in seen:
            continue
        seen.add(resseq)
        seq.append(AA3_TO_1.get(ln[17:20].strip(), "X"))
    return "".join(seq)


def ensure_parquets(work_dir: Path) -> Tuple[Path, Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("af_pdbs.parquet", "https://huggingface.co/datasets/RosettaCommons/MegaScale/resolve/main/AlphaFold_model_PDBs/data/train-00000-of-00001.parquet"),
        ("ds2_0.parquet", "https://huggingface.co/datasets/RosettaCommons/MegaScale/resolve/main/dataset2/data/train-00000-of-00002.parquet"),
        ("ds2_1.parquet", "https://huggingface.co/datasets/RosettaCommons/MegaScale/resolve/main/dataset2/data/train-00001-of-00002.parquet"),
    ]
    paths: List[Path] = []
    for fn, url in specs:
        p = work_dir / fn
        if not p.exists() or p.stat().st_size < 1_000_000:
            print(f"[MegaScale] Downloading {fn}...", flush=True)
            subprocess.check_call(["curl", "-sL", "-o", str(p), url])
        paths.append(p)
    return paths[0], paths[1], paths[2]


def select_cohorts(work_dir: Path, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    af_path, ds0_path, ds1_path = ensure_parquets(work_dir)
    df_pdb = pd.read_parquet(af_path)
    pdb_txt_map: Dict[str, str] = dict(zip(df_pdb["name"], df_pdb["pdb"]))
    pdb_seqs: Dict[str, str] = {k: extract_pdb_seq(v) for k, v in pdb_txt_map.items()}

    cols = ["name", "aa_seq", "mut_type", "WT_name", "WT_cluster", "dG_ML", "ddG_ML"]
    df2 = pd.concat(
        [pd.read_parquet(ds0_path, columns=cols), pd.read_parquet(ds1_path, columns=cols)],
        ignore_index=True,
    )
    df2["dG_ML"] = pd.to_numeric(df2["dG_ML"], errors="coerce")
    df2["ddG_ML"] = pd.to_numeric(df2["ddG_ML"], errors="coerce")
    df2 = df2[df2["dG_ML"].notna() & df2["aa_seq"].notna() & df2["WT_name"].isin(pdb_seqs)].copy()
    df2["L"] = df2["aa_seq"].str.len()
    df2["pdb_L"] = df2["WT_name"].map(lambda x: len(pdb_seqs[x]))
    df2 = df2[df2["L"] == df2["pdb_L"]].copy()
    df2 = df2[df2["aa_seq"].map(lambda s: set(s) <= CANONICAL_AAS)].copy()

    # Aggregate replicates per unique (WT_name, aa_seq)
    wt_all = (
        df2[df2["mut_type"] == "wt"]
        .groupby(["WT_name", "WT_cluster", "aa_seq"], as_index=False)["dG_ML"]
        .median()
    )
    wt_all["L"] = wt_all["aa_seq"].str.len()
    wt_all = wt_all[wt_all.apply(lambda r: r["aa_seq"] == pdb_seqs[r["WT_name"]], axis=1)].copy()
    wt_all["is_natural"] = wt_all["WT_name"].map(lambda w: bool(re.match(r"^[0-9][A-Za-z0-9]{3}\.pdb", w)))
    wt_all = wt_all[wt_all["L"] >= 40].sort_values(["is_natural", "WT_cluster", "WT_name"]).reset_index(drop=True)

    valid_wt_set = set(wt_all["WT_name"].tolist())
    df2 = df2[df2["WT_name"].isin(valid_wt_set)].copy()

    # Deduplicate variants per (WT_name, aa_seq)
    df_var = (
        df2.groupby(["WT_name", "WT_cluster", "aa_seq", "L"], as_index=False)
        .agg({"dG_ML": "median", "mut_type": "first"})
    )
    wt_dg_map = dict(zip(wt_all["WT_name"], wt_all["dG_ML"]))
    nat_map = dict(zip(wt_all["WT_name"], wt_all["is_natural"]))
    df_var["is_natural"] = df_var["WT_name"].map(nat_map)
    df_var["wt_dG_ML"] = df_var["WT_name"].map(wt_dg_map)

    # Domain stats for selecting Cohort 1 (30 Natural from 30 distinct WT_clusters + 30 De Novo)
    dom_stats = (
        df_var.groupby(["WT_name", "WT_cluster", "is_natural", "L"], as_index=False)
        .agg(
            n_vars=("aa_seq", "count"),
            dg_min=("dG_ML", "min"),
            dg_p10=("dG_ML", lambda s: float(np.quantile(s, 0.10))),
            dg_p90=("dG_ML", lambda s: float(np.quantile(s, 0.90))),
            dg_max=("dG_ML", "max"),
        )
    )
    dom_stats["iqr80"] = dom_stats["dg_p90"] - dom_stats["dg_p10"]
    elig = dom_stats[dom_stats["n_vars"] >= 24].copy()

    rng = np.random.default_rng(seed)

    # Natural: 30 distinct WT_clusters, pick deterministic cluster representative with >= 24 variants & largest L/spread
    nat_elig = elig[elig["is_natural"]].sort_values(["WT_cluster", "n_vars", "WT_name"], ascending=[True, False, True])
    nat_clusters = sorted(nat_elig["WT_cluster"].unique().tolist())
    if len(nat_clusters) < 30:
        raise RuntimeError(f"Expected >=30 Natural WT_clusters with >=24 variants, got {len(nat_clusters)}")
    chosen_nat_clusters = sorted(rng.choice(nat_clusters, size=30, replace=False).tolist())
    chosen_nat_domains: List[str] = []
    for cl in chosen_nat_clusters:
        sub = nat_elig[nat_elig["WT_cluster"] == cl].sort_values(["iqr80", "WT_name"], ascending=[False, True])
        chosen_nat_domains.append(str(sub.iloc[0]["WT_name"]))

    # De Novo: 30 distinct WT_names stratified across all available de novo WT_clusters (17 clusters)
    dn_elig = elig[~elig["is_natural"]].sort_values(["WT_cluster", "WT_name"])
    dn_clusters = sorted(dn_elig["WT_cluster"].unique().tolist())
    chosen_dn_domains: List[str] = []
    # First pick 1 per cluster deterministically, then round-robin fill to 30
    pool_by_cl = {
        cl: dn_elig[dn_elig["WT_cluster"] == cl].sort_values(["iqr80", "WT_name"], ascending=[False, True])["WT_name"].tolist()
        for cl in dn_clusters
    }
    ptr = {cl: 0 for cl in dn_clusters}
    # Deterministic cluster permutation
    cl_order = rng.permutation(dn_clusters).tolist()
    while len(chosen_dn_domains) < 30:
        progressed = False
        for cl in cl_order:
            if ptr[cl] < len(pool_by_cl[cl]):
                chosen_dn_domains.append(str(pool_by_cl[cl][ptr[cl]]))
                ptr[cl] += 1
                progressed = True
                if len(chosen_dn_domains) == 30:
                    break
        if not progressed:
            break
    assert len(chosen_dn_domains) == 30, len(chosen_dn_domains)

    # Sample 24 sequences per chosen domain: WT + 23 quantile-stratified variants
    cohort1_rows: List[pd.DataFrame] = []
    for dom in sorted(chosen_nat_domains) + sorted(chosen_dn_domains):
        sub = df_var[df_var["WT_name"] == dom].copy()
        wt_row = sub[sub["aa_seq"] == pdb_seqs[dom]].iloc[:1]
        non_wt = sub[sub["aa_seq"] != pdb_seqs[dom]].sort_values(["dG_ML", "aa_seq"]).reset_index(drop=True)
        # Stratified 23 quantile indices so full thermodynamic range is covered
        q_idxs = np.unique(np.round(np.linspace(0, len(non_wt) - 1, 23)).astype(int))
        while len(q_idxs) < 23:
            avail = [i for i in range(len(non_wt)) if i not in set(q_idxs.tolist())]
            q_idxs = np.sort(np.append(q_idxs, avail[0]))
        picked = pd.concat([wt_row, non_wt.iloc[q_idxs]], ignore_index=True)
        assert len(picked) == 24
        cohort1_rows.append(picked)

    df_cohort1 = pd.concat(cohort1_rows, ignore_index=True)
    needed_pdbs = set(df_cohort1["WT_name"].tolist()) | set(wt_all["WT_name"].tolist())
    subset_pdb_map = {k: pdb_txt_map[k] for k in sorted(needed_pdbs)}

    print(
        f"[MegaScale] Cohort 1: {len(df_cohort1)} variants across {df_cohort1['WT_name'].nunique()} domains "
        f"(Nat={df_cohort1[df_cohort1['is_natural']]['WT_name'].nunique()}, DeNovo={df_cohort1[~df_cohort1['is_natural']]['WT_name'].nunique()})",
        flush=True,
    )
    print(
        f"[MegaScale] Cohort 2 WT: {len(wt_all)} domains "
        f"(Nat={int(wt_all['is_natural'].sum())}, DeNovo={int((~wt_all['is_natural']).sum())})",
        flush=True,
    )
    return df_cohort1, wt_all, subset_pdb_map


def score_proteinmpnn_domains(
    wt_to_seqs: Dict[str, List[str]],
    pdb_txt_map: Dict[str, str],
    pdb_dir: Path,
    mpnn_dir: Path,
    device: Any,
    n_orders: int = 4,
) -> Dict[Tuple[str, str], float]:
    import torch

    sys.path.insert(0, str(mpnn_dir))
    import protein_mpnn_utils as mpnn  # type: ignore

    pdb_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(mpnn_dir / "v_48_020.pt", map_location=device, weights_only=False)
    model = mpnn.ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=int(ckpt.get("num_edges", 48)),
        augment_eps=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    aa_to_idx = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWYX")}
    torch.manual_seed(42)

    scores: Dict[Tuple[str, str], float] = {}
    wt_list = sorted(wt_to_seqs.keys())
    with torch.no_grad():
        for d_idx, wt_name in enumerate(wt_list):
            safe_fn = wt_name.replace("|", "_").replace("/", "_")
            if not safe_fn.endswith(".pdb"):
                safe_fn += ".pdb"
            pdb_path = pdb_dir / safe_fn
            pdb_path.write_text(pdb_txt_map[wt_name], encoding="utf-8")

            pdb_dicts = mpnn.parse_PDB(str(pdb_path))
            dataset = mpnn.StructureDatasetPDB(pdb_dicts, truncate=None, max_length=1000)
            batch = [dataset[0]]
            (
                X, _S_true, mask, _lengths, chain_M, chain_encoding_all,
                _l1, _v1, _m1, _mcl, chain_M_pos, _omit, residue_idx,
                _dm, _tp, _pc, _pb, _plo, _bbr, _tb,
            ) = mpnn.tied_featurize(batch, device, chain_dict=None)

            L = int(X.shape[1])
            decode_mask = mask * chain_M * chain_M_pos
            # Pre-generate deterministic decoding orders per backbone
            randns = [torch.randn(chain_M.shape, device=device) for _ in range(n_orders)]

            seqs = wt_to_seqs[wt_name]
            for seq in seqs:
                if len(seq) != L:
                    raise ValueError(f"Length mismatch {wt_name}: seq={len(seq)} pdb={L}")
                S_idx = torch.tensor([[aa_to_idx[c] for c in seq]], dtype=torch.long, device=device)
                nll_sum = 0.0
                for rnd in randns:
                    log_probs = model(X, S_idx, mask, decode_mask, residue_idx, chain_encoding_all, rnd)
                    nll = mpnn._scores(S_idx, log_probs, decode_mask)
                    nll_sum += float(nll[0].item())
                scores[(wt_name, seq)] = -(nll_sum / float(n_orders))

            if (d_idx + 1) % 40 == 0 or (d_idx + 1) == len(wt_list):
                print(f"[ProteinMPNN] Scored domains {d_idx + 1}/{len(wt_list)}", flush=True)

    del model
    _release_host_ram()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores


def score_esm2_sequences(
    unique_seqs: List[str],
    device: Any,
) -> Tuple[str, Dict[str, Tuple[float, float, float]]]:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    mid = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(mid)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(mid, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
    model.eval()

    results: Dict[str, Tuple[float, float, float]] = {}
    t0 = time.time()
    with torch.no_grad():
        for idx, seq in enumerate(unique_seqs):
            inputs = tokenizer(seq, return_tensors="pt").to(device)
            outputs = model(**inputs, output_hidden_states=True)
            logits = outputs.logits[0, 1:-1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            tok_ids = inputs["input_ids"][0, 1:-1]
            s_seq = float(log_probs[torch.arange(len(tok_ids), device=device), tok_ids].mean().item())

            hidden = outputs.hidden_states[-1][0, 1:-1, :].float()  # (L, D)
            if hidden.shape[0] > 64:
                sel = torch.linspace(0, hidden.shape[0] - 1, 64, device=device).long()
                h_win = hidden[sel, :64]
            else:
                h_win = hidden[:, :64]
            h_centered = h_win - h_win.mean(dim=0, keepdim=True)
            max_rank = max(min(h_centered.shape[0], h_centered.shape[1]), 2)
            svals = torch.linalg.svdvals(h_centered)
            energy = (svals ** 2).clamp(min=1e-12)
            probs = energy / energy.sum()
            spec_ent = float((-(probs * torch.log(probs.clamp(min=1e-12))).sum() / math.log(max_rank)).item())
            aniso = float(probs[0].item())

            results[seq] = (s_seq, spec_ent, aniso)
            if (idx + 1) % 200 == 0 or (idx + 1) == len(unique_seqs):
                dt = time.time() - t0
                print(f"[ESM-2 650M] Scored {idx + 1}/{len(unique_seqs)} ({dt:.1f}s)", flush=True)

    del model
    _release_host_ram()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return mid, results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/megascale_work")
    parser.add_argument("--mpnn-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MegaScale] Device={device}, GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)

    work_dir = Path(args.work_dir)
    mpnn_dir = Path(args.mpnn_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_c1, df_c2, pdb_txt_map = select_cohorts(work_dir, seed=42)

    # Collect unique (WT_name, seq) pairs per domain for ProteinMPNN & unique seqs for ESM-2
    wt_to_seqs: Dict[str, set] = {}
    for row in df_c1.itertuples(index=False):
        wt_to_seqs.setdefault(str(row.WT_name), set()).add(str(row.aa_seq))
    for row in df_c2.itertuples(index=False):
        wt_to_seqs.setdefault(str(row.WT_name), set()).add(str(row.aa_seq))
    wt_to_seqs_sorted = {k: sorted(v) for k, v in wt_to_seqs.items()}

    mpnn_scores = score_proteinmpnn_domains(
        wt_to_seqs=wt_to_seqs_sorted,
        pdb_txt_map=pdb_txt_map,
        pdb_dir=work_dir / "pdbs_tmp",
        mpnn_dir=mpnn_dir,
        device=device,
        n_orders=4,
    )

    unique_seqs = sorted(set(df_c1["aa_seq"].tolist()) | set(df_c2["aa_seq"].tolist()))
    esm_model_id, esm_res = score_esm2_sequences(unique_seqs, device)

    # Persist Cohort 1 compact arrays + metadata
    c1_wt = df_c1["WT_name"].astype(str).tolist()
    c1_cl = df_c1["WT_cluster"].astype(str).tolist()
    c1_seqs = df_c1["aa_seq"].astype(str).tolist()
    c1_mut = df_c1["mut_type"].astype(str).tolist()
    c1_nat = df_c1["is_natural"].to_numpy(dtype=np.int8)
    c1_len = df_c1["L"].to_numpy(dtype=np.int64)
    c1_dg = df_c1["dG_ML"].to_numpy(dtype=np.float64)
    c1_wt_dg = df_c1["wt_dG_ML"].to_numpy(dtype=np.float64)
    c1_s_struct = np.asarray([mpnn_scores[(w, s)] for w, s in zip(c1_wt, c1_seqs)], dtype=np.float64)
    c1_s_seq = np.asarray([esm_res[s][0] for s in c1_seqs], dtype=np.float64)
    c1_spec = np.asarray([esm_res[s][1] for s in c1_seqs], dtype=np.float64)
    c1_aniso = np.asarray([esm_res[s][2] for s in c1_seqs], dtype=np.float64)

    np.savez_compressed(
        out_dir / "megascale_cohort1_scores.npz",
        lengths=c1_len,
        is_natural=c1_nat,
        dG_ML=c1_dg,
        wt_dG_ML=c1_wt_dg,
        s_struct=c1_s_struct,
        s_seq=c1_s_seq,
        spec_ent=c1_spec,
        aniso=c1_aniso,
    )
    (out_dir / "megascale_cohort1_meta.json").write_text(
        json.dumps({
            "source": "RosettaCommons/MegaScale dataset2 + AlphaFold_model_PDBs (Tsuboyama et al., Nature 2023)",
            "esm_model_id": esm_model_id,
            "n_rows": len(c1_seqs),
            "n_domains": int(df_c1["WT_name"].nunique()),
            "wt_names": c1_wt,
            "wt_clusters": c1_cl,
            "mut_types": c1_mut,
            "seqs": c1_seqs,
        }),
        encoding="utf-8",
    )

    # Persist Cohort 2 WT designs JSON
    c2_rows = []
    for row in df_c2.itertuples(index=False):
        w = str(row.WT_name)
        s = str(row.aa_seq)
        sq, se, an = esm_res[s]
        c2_rows.append({
            "wt_name": w,
            "wt_cluster": str(row.WT_cluster),
            "is_natural": bool(row.is_natural),
            "length": int(row.L),
            "dG_ML": float(row.dG_ML),
            "seq": s,
            "s_struct": float(mpnn_scores[(w, s)]),
            "s_seq": float(sq),
            "spec_ent": float(se),
            "aniso": float(an),
        })
    (out_dir / "megascale_cohort2_wt.json").write_text(
        json.dumps({
            "source": "RosettaCommons/MegaScale dataset2 + AlphaFold_model_PDBs (Tsuboyama et al., Nature 2023)",
            "esm_model_id": esm_model_id,
            "n_domains": len(c2_rows),
            "rows": c2_rows,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"[MegaScale] Complete! Saved compact outputs to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
