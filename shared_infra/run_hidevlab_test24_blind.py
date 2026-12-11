#!/usr/bin/env python3
"""
Paper 1 (He1 v2) 24-Cluster Locked Blind Test Runner on Huawei HiDevLab Ascend 910B3.

Runs the frozen He1 v2 pipeline across all 24 strictly deduplicated post-2023 clusters in
`shared_infra/foldbench_post2023_clean/test_clean_80pct_LOCKED/` (16 ProteinMPNN samples/target
across T=(0.05, 0.10, 0.15, 0.30) -> 384 real designs):
  1. ProteinMPNN (v_48_020.pt) sampling + strict sequence-length & canonical-AA guard (9XPB gap-safe)
  2. ESM-2 650M (BF16) pseudo-log-likelihood & hidden-state extraction
  3. ESMFold orthogonal refolding with incremental per-backbone checkpointing (`esmfold_checkpoint.json`)
  4. Frozen He1 v2 (length-stratified rank-quantile consensus + spectral-geometric guardrail) evaluation
  5. Packaging into `hidevlab_test24_blind_results.tar.gz` (zero macOS `._*` entries)

Supports `--dry-run-local` for deterministic local Mac verification without torch/NPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "shared_infra"))
sys.path.insert(0, str(ROOT / "autoresearch"))
sys.path.insert(0, str(ROOT / "autoresearch" / "real_npu_experiment"))

import run_hidevlab_v2_real_pipeline as v2  # noqa: E402
import train_or_eval as base  # noqa: E402
import train_or_eval_real as evolved  # noqa: E402
import eval_he1_v2_length_stratified as v2mod  # noqa: E402

CANONICAL_AAS = set("ACDEFGHIKLMNPQRSTVWY")


def validate_records_integrity(records: List[Dict[str, Any]], expected_targets: int, per_target: int = 16) -> None:
    """Assert exact sequence lengths, canonical amino acids, and target coverage (guards 9XPB gaps)."""
    expected_total = expected_targets * per_target
    assert len(records) == expected_total, f"Expected {expected_total} records, got {len(records)}"
    counts = Counter(r["pdb_id"] for r in records)
    assert len(counts) == expected_targets, f"Expected {expected_targets} targets, got {len(counts)}"
    for pid, cnt in counts.items():
        assert cnt == per_target, f"Target {pid} has {cnt} samples, expected {per_target}"
    for idx, r in enumerate(records):
        seq = r["seq"]
        L = int(r["length"])
        assert len(seq) == L, f"Record {idx} ({r['pdb_id']}): len(seq)={len(seq)} != length={L}"
        bad_chars = set(seq) - CANONICAL_AAS
        assert not bad_chars, f"Record {idx} ({r['pdb_id']}): non-canonical AA {bad_chars}"


def try_esmfold_refolding_checkpointed(
    records: List[Dict[str, Any]],
    device: Any,
    ckpt_path: Path,
    ckpt_every: int = 16,
) -> Dict[str, Any]:
    """
    Run ESMFold orthogonal refolding with incremental per-backbone checkpointing so HiDevLab
    session disconnects can resume cleanly without recomputing completed structures.
    """
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    n_total = len(records)
    completed: Dict[int, Dict[str, float]] = {}
    if ckpt_path.exists():
        try:
            saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if saved.get("num_candidates") == n_total:
                for k, val in saved.get("completed", {}).items():
                    completed[int(k)] = val
                print(
                    f"[ESMFold-CKPT] Resuming from {ckpt_path}: {len(completed)}/{n_total} already folded.",
                    flush=True,
                )
        except Exception as exc:
            print(f"[ESMFold-CKPT] Ignoring unreadable checkpoint ({exc}); starting fresh.", flush=True)

    t0 = time.time()
    if len(completed) < n_total:
        print("[ESMFold] Loading facebook/esmfold_v1 on", device, "...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
            fold_model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
            if hasattr(fold_model, "trunk") and hasattr(fold_model.trunk, "set_chunk_size"):
                fold_model.trunk.set_chunk_size(64)
        except Exception as exc:
            return {"ok": False, "error": f"ESMFold load failed: {exc}"}

        def _cast_esm_precision(model_obj: Any, prec: str) -> Any:
            if prec == "half":
                model_obj.esm = model_obj.esm.half()
            elif prec == "bfloat16":
                model_obj.esm = model_obj.esm.bfloat16()
            else:
                model_obj.esm = model_obj.esm.float()
            return model_obj.to(device)

        def _forward_one(model_obj: Any, seq: str, ref_ca: np.ndarray) -> Dict[str, Any]:
            tokenized = tok([seq], return_tensors="pt", add_special_tokens=False)
            tokenized = {k: v.to(device) for k, v in tokenized.items()}
            out = model_obj(**tokenized)
            pred_ca = out.positions[-1, 0, :, 1, :].float().cpu().numpy()
            L = min(len(ref_ca), len(pred_ca))
            rmsd, aligned = v2.kabsch_align_rmsd(pred_ca[:L], ref_ca[:L])
            tm = v2.tm_score(aligned, ref_ca[:L])
            plddt_raw = out.plddt[0, :L].float().cpu().numpy()
            mean_plddt = float(np.mean(plddt_raw))
            if mean_plddt <= 1.5:
                mean_plddt *= 100.0
            return {"sc_tm": float(tm), "sc_rmsd": float(rmsd), "plddt": float(mean_plddt)}

        # Auto-select ESM precision (half -> bfloat16 -> float32) on first uncompleted candidate
        first_idx = next(i for i in range(n_total) if i not in completed)
        chosen_prec = None
        last_err = None
        for prec in ("half", "bfloat16", "float32"):
            try:
                fold_model = _cast_esm_precision(fold_model, prec)
                fold_model.eval()
                with torch.no_grad():
                    res0 = _forward_one(fold_model, records[first_idx]["seq"], records[first_idx]["ref_ca"])
                chosen_prec = prec
                completed[first_idx] = {**res0, "pdb_id": records[first_idx]["pdb_id"]}
                print(f"[ESMFold] Precision selected: {chosen_prec}", flush=True)
                break
            except Exception as exc:
                last_err = exc
                print(f"[ESMFold] Precision {prec} failed on first probe ({exc}); trying fallback...", flush=True)
        if chosen_prec is None:
            return {"ok": False, "error": f"ESMFold failed across all precisions: {last_err}"}

        try:
            with torch.no_grad():
                for idx, rec in enumerate(records):
                    if idx in completed:
                        continue
                    res_i = _forward_one(fold_model, rec["seq"], rec["ref_ca"])
                    completed[idx] = {**res_i, "pdb_id": rec["pdb_id"]}
                    done_cnt = len(completed)
                    if done_cnt % ckpt_every == 0 or done_cnt == n_total:
                        ckpt_payload = {
                            "num_candidates": n_total,
                            "completed": {str(k): val for k, val in sorted(completed.items())},
                        }
                        tmp_ckpt = ckpt_path.with_suffix(".tmp")
                        tmp_ckpt.write_text(json.dumps(ckpt_payload), encoding="utf-8")
                        tmp_ckpt.replace(ckpt_path)
                        elapsed = time.time() - t0
                        print(
                            f"[ESMFold] Folded {done_cnt}/{n_total} ({elapsed:.1f}s) | "
                            f"last {rec['pdb_id']} T={rec['temp']}: "
                            f"scTM={res_i['sc_tm']:.3f}, scRMSD={res_i['sc_rmsd']:.2f}A, pLDDT={res_i['plddt']:.1f}",
                            flush=True,
                        )
        except Exception as exc:
            return {"ok": False, "error": f"ESMFold forward failed: {exc}"}

    sc_tm = [completed[i]["sc_tm"] for i in range(n_total)]
    sc_rmsd = [completed[i]["sc_rmsd"] for i in range(n_total)]
    plddt = [completed[i]["plddt"] for i in range(n_total)]
    return {
        "ok": True,
        "mode": "real_esmfold_v1",
        "sc_tm": sc_tm,
        "sc_rmsd": sc_rmsd,
        "plddt": plddt,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def evaluate_frozen_he1_v2(out_dir: Path, top_k_global: int = 96) -> Dict[str, Any]:
    """Evaluate frozen He1 v2 and baselines on the blind test bench (zero hyperparameter tuning)."""
    bench = dict(base.load_dev_bench(str(out_dir)))
    meta = json.loads((out_dir / "dev_bench_meta.json").read_text(encoding="utf-8"))
    bench["candidate_pdb_ids"] = list(meta["candidate_pdb_ids"])
    cfg = base.He1Config()
    phys = base.compute_sequence_physicochem(bench["seqs"])

    spec_ent, aniso = base.compute_spectral_geometric_features(bench["embeddings"], "numpy_cpu", None)
    z_spec_v1 = evolved.zscore(spec_ent)
    z_aniso_v1 = evolved.zscore(aniso)

    he1_v1, valid_mask = evolved.compute_he1_real_score(
        bench["s_struct"], bench["s_seq"], bench["lengths"], bench["embeddings"], phys, cfg
    )
    h6_v1 = np.where(valid_mask, 0.75 * z_spec_v1 - 0.55 * z_aniso_v1, -1e9)
    he1_v2, h6_v2, z_spec_v2, _ = v2mod.compute_he1_v2_scores(bench, phys, cfg)

    methods = [
        ("ProteinMPNN Only", bench["s_struct"]),
        ("ESM-2 650M Only", bench["s_seq"]),
        ("H6 v1 (Global Z)", h6_v1),
        ("H6 v2 (Length-Stratified)", h6_v2),
        ("He1 v1 (Global Z)", he1_v1),
        ("He1 v2 (Length-Stratified)", he1_v2),
    ]

    tm = np.asarray(bench["ortho_sc_tm"], dtype=np.float64)
    rmsd = np.asarray(bench["ortho_sc_rmsd"], dtype=np.float64)
    plddt = np.asarray(bench["ortho_plddt"], dtype=np.float64)
    pdb_arr = np.asarray(bench["candidate_pdb_ids"])
    bids = bench["backbone_ids"]

    global_rows = []
    top4_rows = []
    for m_name, sc in methods:
        sel_g = np.argsort(-sc, kind="mergesort")[:top_k_global]
        rg = base.evaluate_orthogonal_candidates(sel_g, bench["seqs"], bench["s_struct"], tm, rmsd, plddt, phys, cfg)
        counts_g = dict(sorted(Counter(pdb_arr[sel_g].tolist()).items()))
        global_rows.append({
            "method": m_name,
            "top_k": int(top_k_global),
            "targets_covered": len(counts_g),
            "max_target_share": round(max(counts_g.values()) / float(top_k_global), 4),
            "geom_pass": round(float(np.mean((tm[sel_g] > 0.80) & (rmsd[sel_g] < 2.0))), 4),
            "pass_75": round(float(np.mean((tm[sel_g] > 0.80) & (rmsd[sel_g] < 2.0) & (plddt[sel_g] > 75.0))), 4),
            "pass_80": round(float(rg["ortho_pass_rate"]), 4),
            "goodhart_gap_80": round(float(rg["goodhart_gap"]), 4),
            "mean_scTM": round(float(np.mean(tm[sel_g])), 4),
            "mean_scRMSD": round(float(np.mean(rmsd[sel_g])), 3),
            "mean_pLDDT": round(float(np.mean(plddt[sel_g])), 2),
            "sanity_gate_pass": bool(rg["sanity_gate_pass"]),
        })

        sel_4 = base.select_top_k_per_backbone(bids, sc, k=4)
        r4 = base.evaluate_orthogonal_candidates(sel_4, bench["seqs"], bench["s_struct"], tm, rmsd, plddt, phys, cfg)
        top4_rows.append({
            "method": m_name,
            "n": int(len(sel_4)),
            "pass_80": round(float(r4["ortho_pass_rate"]), 4),
            "diversity": round(float(r4["diversity"]), 4),
            "goodhart_gap_80": round(float(r4["goodhart_gap"]), 4),
            "sanity_gate_pass": bool(r4["sanity_gate_pass"]),
        })

    return {
        "num_backbones": int(meta["num_backbones"]),
        "num_candidates": int(meta["num_candidates"]),
        "valid_sanity_count": int(np.sum(valid_mask)),
        "global_top96": global_rows,
        "within_backbone_top4": top4_rows,
        "he1_v2_lobo": v2mod.run_lobo_v2(bench, phys, cfg, top_k=top_k_global),
        "spec_ent_len_corr": round(float(np.corrcoef(spec_ent, bench["lengths"])[0, 1]), 4),
        "z_spec_v2_len_corr": round(float(np.corrcoef(z_spec_v2, bench["lengths"])[0, 1]), 4),
    }


def make_dry_run_records(pdb_files: List[Path], temps=(0.05, 0.10, 0.15, 0.30), samples_per_temp: int = 4):
    """Build synthetic 384-design records using REAL 24 PDB lengths & CA coordinates for local verification."""
    rng = np.random.default_rng(42)
    aa_list = list("ACDEFGHIKLMNPQRSTVWY")
    records: List[Dict[str, Any]] = []
    for b_idx, pdb_path in enumerate(pdb_files):
        pid = pdb_path.stem
        ref_ca = np.load(pdb_path.parent / f"{pid}_backbone.npz")["backbone_n_ca_c"][:, 1, :].astype(np.float64)
        L_ref = int(ref_ca.shape[0])
        for temp in temps:
            for s_i in range(samples_per_temp):
                seq = "".join(rng.choice(aa_list, size=L_ref).tolist())
                records.append({
                    "backbone_id": b_idx,
                    "pdb_id": pid,
                    "temp": float(temp),
                    "sample_idx": s_i,
                    "seq": seq,
                    "length": L_ref,
                    "s_struct": float(-1.1 - 0.15 * temp + rng.normal(0.0, 0.08)),
                    "ref_ca": ref_ca,
                })
    n = len(records)
    s_seq = (-0.8 + rng.normal(0.0, 0.15, size=n)).tolist()
    embeddings = rng.normal(0.0, 1.0, size=(n, 64, 64)).astype(np.float32)
    fold_res = {
        "ok": True,
        "mode": "dry_run_synthetic",
        "sc_tm": np.clip(0.86 + rng.normal(0.0, 0.08, size=n), 0.3, 0.99).tolist(),
        "sc_rmsd": np.clip(1.4 + rng.normal(0.0, 0.6, size=n), 0.5, 6.0).tolist(),
        "plddt": np.clip(81.0 + rng.normal(0.0, 4.5, size=n), 55.0, 96.0).tolist(),
    }
    return records, "dry_run_esm2", s_seq, embeddings, fold_res


def package_results(out_dir: Path, cand_dir: Path, out_tar: Path) -> None:
    """Package blind-test results cleanly without any macOS `._*` AppleDouble entries."""
    with tarfile.open(out_tar, "w:gz") as tf:
        for base_dir, arc_root in [(out_dir, "test24_blind_npu"), (cand_dir, "candidates_test24_blind")]:
            for p in sorted(base_dir.rglob("*")):
                if p.name.startswith("._") or "__pycache__" in p.parts:
                    continue
                if p.is_file():
                    tf.add(p, arcname=str(Path(arc_root) / p.relative_to(base_dir)))
    with tarfile.open(out_tar, "r:gz") as tf:
        bad = [n for n in tf.getnames() if "/._" in n or n.startswith("._")]
    assert not bad, f"Found AppleDouble entries in {out_tar}: {bad}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper 1 24-cluster locked blind test runner (Ascend 910B3)")
    p.add_argument(
        "--test-dir",
        type=Path,
        default=ROOT / "shared_infra" / "foldbench_post2023_clean" / "test_clean_80pct_LOCKED",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "autoresearch" / "blind_test24" / "test24_blind_npu",
    )
    p.add_argument(
        "--cand-dir",
        type=Path,
        default=ROOT / "autoresearch" / "blind_test24" / "candidates_test24_blind",
    )
    p.add_argument(
        "--out-tar",
        type=Path,
        default=ROOT.parent / "hidevlab_test24_blind_results.tar.gz",
    )
    p.add_argument("--hf-home", type=str, default="", help="Optional HF_HOME override")
    p.add_argument("--dry-run-local", action="store_true", help="Run synthetic dry-run locally without torch/NPU")
    return p.parse_args()


def main() -> int:
    import os
    args = parse_args()
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
        os.makedirs(args.hf_home, exist_ok=True)
    if not args.dry_run_local:
        v2.setup_env()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cand_dir.mkdir(parents=True, exist_ok=True)

    pdb_files = sorted(p for p in args.test_dir.glob("*.pdb") if not p.name.startswith("._"))
    assert len(pdb_files) == 24, f"Expected 24 locked test PDBs in {args.test_dir}, got {len(pdb_files)}"

    if args.dry_run_local:
        device, backend = "cpu_dryrun", "dryrun"
        records, esm2_id, s_seq_list, embeddings, fold_res = make_dry_run_records(pdb_files)
    else:
        device, backend = v2.detect_torch_device()
        print(f"[test24-blind] Device={device} (backend={backend}) | LockedTargets={len(pdb_files)}", flush=True)
        records = v2.run_proteinmpnn_sampling(
            ROOT, pdb_files, device, temps=(0.05, 0.10, 0.15, 0.30), samples_per_temp=4
        )
        validate_records_integrity(records, expected_targets=24, per_target=16)
        esm2_id, s_seq_list, embeddings = v2.run_esm2_scoring(records, device)
        fold_res = try_esmfold_refolding_checkpointed(
            records, device, ckpt_path=args.out_dir / "esmfold_checkpoint.json", ckpt_every=16
        )
        assert fold_res["ok"], f"ESMFold failed: {fold_res.get('error')}"

    validate_records_integrity(records, expected_targets=24, per_target=16)

    for b_idx, pdb_path in enumerate(pdb_files):
        pid = pdb_path.stem
        sub = [r for r in records if r["backbone_id"] == b_idx]
        lines = []
        for r in sub:
            lines.append(f">{pid}_T{r['temp']:.2f}_s{r['sample_idx']} | mpnn={r['s_struct']:.4f}")
            lines.append(r["seq"])
        (args.cand_dir / f"{pid}_mpnn16.fasta").write_text("\n".join(lines) + "\n", encoding="utf-8")

    np.savez_compressed(
        args.out_dir / "dev_bench.npz",
        backbone_ids=np.array([r["backbone_id"] for r in records], dtype=np.int64),
        lengths=np.array([r["length"] for r in records], dtype=np.int64),
        s_struct=np.array([r["s_struct"] for r in records], dtype=np.float64),
        s_seq=np.array(s_seq_list, dtype=np.float64),
        embeddings=embeddings,
        ortho_sc_tm=np.asarray(fold_res["sc_tm"], dtype=np.float64),
        ortho_sc_rmsd=np.asarray(fold_res["sc_rmsd"], dtype=np.float64),
        ortho_plddt=np.asarray(fold_res["plddt"], dtype=np.float64),
    )

    meta = {
        "split": "test_clean_80pct_LOCKED",
        "mode": f"real_{backend}_test24_blind",
        "mpnn_weights": "v_48_020.pt",
        "plm_model_id": esm2_id,
        "oracle_mode": fold_res["mode"],
        "num_backbones": len(pdb_files),
        "num_candidates": len(records),
        "pdb_ids": [p.stem for p in pdb_files],
        "candidate_pdb_ids": [r["pdb_id"] for r in records],
        "candidate_temps": [r["temp"] for r in records],
        "seqs": [r["seq"] for r in records],
    }
    (args.out_dir / "dev_bench_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    eval_summary = evaluate_frozen_he1_v2(args.out_dir, top_k_global=96)
    summary = {
        "device": str(device),
        "backend": backend,
        "mpnn_weights": "v_48_020.pt",
        "esm2_model": esm2_id,
        "oracle_mode": fold_res["mode"],
        "oracle_elapsed_sec": fold_res.get("elapsed_sec", 0.0),
        **eval_summary,
    }
    (args.out_dir / "test24_blind_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== Test-24 Blind Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    package_results(args.out_dir, args.cand_dir, args.out_tar)
    print(f"[test24-blind] Packaged {args.out_tar} ({args.out_tar.stat().st_size / 1024:.1f} KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
