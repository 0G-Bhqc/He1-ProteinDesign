#!/usr/bin/env python3
"""
HiDevLab 昇腾 Ascend 910B3 全真实模型闭环流水线 (v2)：
  ProteinMPNN (采样 120 条候选序列 + s_struct)
  + ESM-2 650M (BF16 NPU 提取 s_seq 与隐状态谱几何特征)
  + ESMFold (尝试在 NPU 上执行真实正交重折叠计算 Kabsch scRMSD / scTM / pLDDT)
  + Paper 1 He1 抗作弊评价与结果打包

用法：
  python3 -u shared_infra/run_hidevlab_v2_real_pipeline.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def setup_env() -> None:
    cache_root = "/home/ma-user/work/cache" if os.path.isdir("/home/ma-user/work") else "/workspace/cache"
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", os.path.join(cache_root, "hf_cache"))
    os.environ.setdefault("TORCH_HOME", os.path.join(cache_root, "torch_cache"))
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    os.makedirs(os.environ["TORCH_HOME"], exist_ok=True)


def kabsch_align_rmsd(P: np.ndarray, Q: np.ndarray) -> Tuple[float, np.ndarray]:
    p_mean = P.mean(axis=0, keepdims=True)
    q_mean = Q.mean(axis=0, keepdims=True)
    Pc = P - p_mean
    Qc = Q - q_mean
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    P_aligned = Pc @ R.T + q_mean
    rmsd = float(np.sqrt(np.mean(np.sum((P_aligned - Q) ** 2, axis=-1))))
    return rmsd, P_aligned


def tm_score(P_aligned: np.ndarray, Q: np.ndarray) -> float:
    L = Q.shape[0]
    d0 = 0.5 if L <= 15 else max(0.5, 1.24 * ((L - 15) ** (1.0 / 3.0)) - 1.8)
    d2 = np.sum((P_aligned - Q) ** 2, axis=-1)
    return float(np.mean(1.0 / (1.0 + d2 / (d0 * d0))))


def detect_torch_device():
    import torch

    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0"), "npu"
    if torch.cuda.is_available():
        return torch.device("cuda:0"), "cuda"
    return torch.device("cpu"), "cpu"


def run_proteinmpnn_sampling(
    root: Path,
    pdb_files: List[Path],
    device,
    temps: Tuple[float, ...] = (0.05, 0.15, 0.30),
    samples_per_temp: int = 4,
) -> List[Dict[str, Any]]:
    import torch

    mpnn_dir = root / "shared_infra" / "proteinmpnn_lite"
    sys.path.insert(0, str(mpnn_dir))
    import protein_mpnn_utils as mpnn  # type: ignore

    ckpt_path = mpnn_dir / "v_48_020.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    k_neighbors = int(ckpt.get("num_edges", 48))
    model = mpnn.ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=k_neighbors,
        augment_eps=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    omit_AAs_np = np.zeros(21, dtype=np.float32)
    omit_AAs_np[20] = 1.0  # omit X
    bias_AAs_np = np.zeros(21, dtype=np.float32)

    records: List[Dict[str, Any]] = []
    torch.manual_seed(42)

    with torch.no_grad():
        for b_idx, pdb_path in enumerate(pdb_files):
            pid = pdb_path.stem
            pdb_dicts = mpnn.parse_PDB(str(pdb_path))
            dataset = mpnn.StructureDatasetPDB(pdb_dicts, truncate=None, max_length=1000)
            batch = [dataset[0]]
            (
                X,
                S_true,
                mask,
                lengths,
                chain_M,
                chain_encoding_all,
                _letter_list_list,
                _visible_list_list,
                _masked_list_list,
                _masked_chain_len,
                chain_M_pos,
                omit_AA_mask,
                residue_idx,
                _dihedral_mask,
                _tied_pos,
                pssm_coef_all,
                pssm_bias_all,
                pssm_log_odds_all,
                bias_by_res_all,
                _tied_beta,
            ) = mpnn.tied_featurize(batch, device, chain_dict=None)

            ref_npz = pdb_path.parent / f"{pid}_backbone.npz"
            ref_ca = np.load(ref_npz)["backbone_n_ca_c"][:, 1, :].astype(np.float64)
            L_ref = int(ref_ca.shape[0])

            for temp in temps:
                for s_i in range(samples_per_temp):
                    randn = torch.randn(chain_M.shape, device=device)
                    out = model.sample(
                        X,
                        randn,
                        S_true,
                        chain_M,
                        chain_encoding_all,
                        residue_idx,
                        mask=mask,
                        temperature=float(temp),
                        omit_AAs_np=omit_AAs_np,
                        bias_AAs_np=bias_AAs_np,
                        chain_M_pos=chain_M_pos,
                        omit_AA_mask=omit_AA_mask,
                        pssm_coef=pssm_coef_all,
                        pssm_bias=pssm_bias_all,
                        pssm_multi=0.0,
                        pssm_log_odds_flag=False,
                        pssm_log_odds_mask=pssm_log_odds_all,
                        pssm_bias_flag=False,
                        bias_by_res=bias_by_res_all,
                    )
                    S_sample = out["S"]
                    seq_str = mpnn._S_to_seq(S_sample[0], mask[0])
                    # Score sampled sequence with deterministic forward pass
                    randn_score = torch.randn(chain_M.shape, device=device)
                    log_probs = model(
                        X, S_sample, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn_score
                    )
                    nll = mpnn._scores(S_sample, log_probs, mask * chain_M * chain_M_pos)
                    s_struct = -float(nll[0].item())
                    records.append({
                        "backbone_id": b_idx,
                        "pdb_id": pid,
                        "temp": float(temp),
                        "sample_idx": s_i,
                        "seq": seq_str[:L_ref],
                        "length": L_ref,
                        "s_struct": s_struct,
                        "ref_ca": ref_ca,
                    })

            print(f"[ProteinMPNN] {pid} (L={L_ref}): sampled {len(temps) * samples_per_temp} sequences", flush=True)

    return records


def run_esm2_scoring(records: List[Dict[str, Any]], device) -> Tuple[str, List[float], np.ndarray]:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    model_candidates = ["facebook/esm2_t33_650M_UR50D", "facebook/esm2_t12_35M_UR50D"]
    loaded_id = ""
    tokenizer = None
    model = None
    for mid in model_candidates:
        try:
            print(f"[ESM-2] Loading {mid} on {device} (BF16)...", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForMaskedLM.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device)
            model.eval()
            loaded_id = mid
            break
        except Exception as exc:
            print(f"[ESM-2] Failed loading {mid}: {exc}", flush=True)

    if model is None or tokenizer is None:
        raise RuntimeError("Unable to load any ESM-2 model.")

    s_seq_list: List[float] = []
    emb_list: List[np.ndarray] = []

    with torch.no_grad():
        for idx, rec in enumerate(records):
            seq = rec["seq"]
            inputs = tokenizer(seq, return_tensors="pt").to(device)
            outputs = model(**inputs, output_hidden_states=True)
            logits = outputs.logits[0, 1:-1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            tok_ids = inputs["input_ids"][0, 1:-1]
            token_ll = log_probs[torch.arange(len(tok_ids), device=device), tok_ids]
            s_seq_list.append(float(token_ll.mean().item()))

            hidden = outputs.hidden_states[-1][0, 1:-1, :].float().cpu().numpy()
            if hidden.shape[0] >= 64:
                sel = np.linspace(0, hidden.shape[0] - 1, 64, dtype=int)
                win = hidden[sel, :64]
            else:
                pad = np.zeros((64 - hidden.shape[0], min(64, hidden.shape[1])), dtype=np.float32)
                win = np.vstack([hidden[:, :64], pad])
            emb_list.append(win.astype(np.float32))
            if (idx + 1) % 30 == 0 or (idx + 1) == len(records):
                print(f"[ESM-2] Scored {idx + 1}/{len(records)} candidates", flush=True)

    return loaded_id, s_seq_list, np.stack(emb_list, axis=0)


def try_esmfold_refolding(
    records: List[Dict[str, Any]],
    device,
) -> Dict[str, Any]:
    """Attempt real orthogonal refolding using transformers EsmForProteinFolding on NPU/GPU."""
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    t0 = time.time()
    print("[ESMFold] Attempting to load facebook/esmfold_v1 for orthogonal folding...", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        fold_model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
        fold_model.esm = fold_model.esm.half()
        fold_model = fold_model.to(device)
        fold_model.eval()
        # Reduce trunk chunk size to keep Ascend 910B3 memory comfortable
        if hasattr(fold_model, "trunk") and hasattr(fold_model.trunk, "set_chunk_size"):
            fold_model.trunk.set_chunk_size(64)
    except Exception as exc:
        return {"ok": False, "error": f"ESMFold load failed: {exc}"}

    sc_tm_list: List[float] = []
    sc_rmsd_list: List[float] = []
    plddt_list: List[float] = []

    try:
        with torch.no_grad():
            for idx, rec in enumerate(records):
                seq = rec["seq"]
                ref_ca = rec["ref_ca"]
                tokenized = tok([seq], return_tensors="pt", add_special_tokens=False)
                tokenized = {k: v.to(device) for k, v in tokenized.items()}
                out = fold_model(**tokenized)
                # positions: (num_recycles, B, L, 14, 3); CA is atom index 1
                pred_ca = out.positions[-1, 0, :, 1, :].float().cpu().numpy()
                L = min(len(ref_ca), len(pred_ca))
                rmsd, aligned = kabsch_align_rmsd(pred_ca[:L], ref_ca[:L])
                tm = tm_score(aligned, ref_ca[:L])
                plddt_raw = out.plddt[0, :L].float().cpu().numpy()
                mean_plddt = float(np.mean(plddt_raw))
                if mean_plddt <= 1.5:
                    mean_plddt *= 100.0
                sc_rmsd_list.append(rmsd)
                sc_tm_list.append(tm)
                plddt_list.append(mean_plddt)
                if (idx + 1) % 10 == 0 or (idx + 1) == len(records):
                    elapsed = time.time() - t0
                    print(
                        f"[ESMFold] Folded {idx + 1}/{len(records)} ({elapsed:.1f}s) | "
                        f"last {rec['pdb_id']} T={rec['temp']}: scTM={tm:.3f}, scRMSD={rmsd:.2f}A, pLDDT={mean_plddt:.1f}",
                        flush=True,
                    )
        return {
            "ok": True,
            "mode": "real_esmfold_v1",
            "sc_tm": sc_tm_list,
            "sc_rmsd": sc_rmsd_list,
            "plddt": plddt_list,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except Exception as exc:
        return {"ok": False, "error": f"ESMFold forward failed: {exc}"}


def main() -> int:
    setup_env()
    root = Path(__file__).resolve().parent.parent
    dev_dir = root / "shared_infra" / "foldbench_post2023" / "dev_20pct"
    out_dir = root / "dev_bench_npu_real_v2"
    cand_dir = root / "candidates_for_refold"
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)

    pdb_files = sorted(p for p in dev_dir.glob("*.pdb") if not p.name.startswith("._"))
    assert pdb_files, f"No .pdb files found in {dev_dir}"

    device, backend = detect_torch_device()
    print(f"[v2] Device={device} (backend={backend}) | Targets={len(pdb_files)}", flush=True)

    # 1. Real ProteinMPNN sampling (12 candidates/backbone = 120 real sequences)
    records = run_proteinmpnn_sampling(root, pdb_files, device)

    # Save FASTAs for Boltz-1 / Chai-1 GPU refolding
    for b_idx in range(len(pdb_files)):
        pid = pdb_files[b_idx].stem
        sub = [r for r in records if r["backbone_id"] == b_idx]
        fasta_lines = []
        for r in sub:
            fasta_lines.append(f">{pid}_T{r['temp']:.2f}_s{r['sample_idx']} | mpnn={r['s_struct']:.4f}")
            fasta_lines.append(r["seq"])
        (cand_dir / f"{pid}_mpnn12.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    # 2. Real ESM-2 650M scoring & spectral embeddings
    esm2_id, s_seq_list, embeddings = run_esm2_scoring(records, device)

    # 3. Attempt real ESMFold orthogonal folding on NPU
    fold_res = try_esmfold_refolding(records, device)
    if fold_res["ok"]:
        ortho_tm = np.asarray(fold_res["sc_tm"], dtype=np.float64)
        ortho_rmsd = np.asarray(fold_res["sc_rmsd"], dtype=np.float64)
        ortho_plddt = np.asarray(fold_res["plddt"], dtype=np.float64)
        oracle_mode = fold_res["mode"]
    else:
        print(f"[WARN] {fold_res['error']}", flush=True)
        print("[WARN] Exporting 120 FASTAs to candidates_for_refold/ for SCNet/Colab GPU Boltz-1.", flush=True)
        oracle_mode = "esmfold_failed_needs_gpu_refold"
        ortho_tm = np.full(len(records), np.nan, dtype=np.float64)
        ortho_rmsd = np.full(len(records), np.nan, dtype=np.float64)
        ortho_plddt = np.full(len(records), np.nan, dtype=np.float64)

    np.savez_compressed(
        out_dir / "dev_bench.npz",
        backbone_ids=np.array([r["backbone_id"] for r in records], dtype=np.int64),
        lengths=np.array([r["length"] for r in records], dtype=np.int64),
        s_struct=np.array([r["s_struct"] for r in records], dtype=np.float64),
        s_seq=np.array(s_seq_list, dtype=np.float64),
        embeddings=embeddings,
        ortho_sc_tm=ortho_tm,
        ortho_sc_rmsd=ortho_rmsd,
        ortho_plddt=ortho_plddt,
    )

    meta = {
        "split": "dev_bench_20pct",
        "mode": f"real_{backend}_v2",
        "mpnn_weights": "v_48_020.pt",
        "plm_model_id": esm2_id,
        "oracle_mode": oracle_mode,
        "oracle_error": fold_res.get("error") if not fold_res["ok"] else None,
        "num_backbones": len(pdb_files),
        "num_candidates": len(records),
        "pdb_ids": [p.stem for p in pdb_files],
        "candidate_pdb_ids": [r["pdb_id"] for r in records],
        "candidate_temps": [r["temp"] for r in records],
        "seqs": [r["seq"] for r in records],
    }
    (out_dir / "dev_bench_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 4. Run Paper 1 He1 evaluation if orthogonal folding succeeded
    eval_stdout = ""
    if fold_res["ok"]:
        proc = subprocess.run(
            [sys.executable, str(root / "autoresearch" / "train_or_eval.py"), "--data-dir", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        eval_stdout = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
        print("=== Paper 1 He1 Real Evaluation Output ===", flush=True)
        print(eval_stdout, flush=True)

    # 5. Package results cleanly
    summary = {
        "device": str(device),
        "backend": backend,
        "mpnn_weights": "v_48_020.pt",
        "esm2_model": esm2_id,
        "oracle_mode": oracle_mode,
        "oracle_error": fold_res.get("error") if not fold_res["ok"] else None,
        "num_candidates": len(records),
        "eval_stdout": eval_stdout,
    }
    (out_dir / "v2_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_tar = root.parent / "hidevlab_v2_results.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(out_dir, arcname="dev_bench_npu_real_v2")
        tf.add(cand_dir, arcname="candidates_for_refold")
    print(f"[v2] Packaged {out_tar} ({out_tar.stat().st_size / 1024:.1f} KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
