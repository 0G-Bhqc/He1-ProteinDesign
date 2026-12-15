# He1: Mitigating Goodhart's Law in Test-Time Protein Design

Official open-source benchmark artifacts, scoring code, ESM-IF1 comparator pipeline, cryptographic SHA-256 pre-registration lock, statistical sensitivity audits, and figure generation scripts for **"Decoupling Goodhart collapse and thermodynamic stability in training-free computational protein design"**.

> **Archival Status**: Local release `v1.1.0` (MIT License). Permanent Zenodo archival DOI snapshot will be minted from GitHub release `v1.1.0` upon publication.  
> **Author**: Jihui Guo (School of Mathematics and Statistics, Nanjing University of Information Science and Technology, Nanjing 210044, China; `202563420028@nuist.edu.cn`; ORCID: [`0009-0008-7414-7044`](https://orcid.org/0009-0008-7414-7044)). No external funding; no competing interests.

---

## Key Components & Method Summary

1. **Length-Matched Epistemic Consensus (`H1`)**: Midpoint empirical rank-quantile logit-probit normalization ($z_L(s)$) pairing structural inverse-folding log-likelihoods (`ProteinMPNN v_48_020.pt`) and evolutionary sequence log-likelihoods (`ESM-2 650M`, single-pass `log_softmax`).
   - Generative composite objective: $\mathcal{J}_{\text{He1}} = 0.20\,\mu_i - 0.55\,\Delta_i + 0.75\,\tilde{z}_{\text{spec},i} - 0.55\,\tilde{z}_{\text{aniso},i}$
   - Variant-triage objective (`H1 Only`, without `H6`): $\mathcal{J}_{\text{H1}} = 1.00\,\mu_i - 0.65\,\Delta_i$ ($\lambda_{\text{dis}} = 0.65$)
2. **Spectral-Geometric Regularization (`H6`)**: Thin SVD in `float32` on the leading $D_{\text{sub}}=64$ channels of `ESM-2` (650M) final hidden states ($64 \times 64$ in generative pools; unpadded $L_i \times 64$ for $L_i \le 64$ in Mega-Scale proteolysis domains), computing normalized spectral entropy $S_{\text{spec}}$ and representation anisotropy $A$.
3. **Physicochemical Sanity Gate**: Deterministic sequence filters ($H_{\text{seq}} \ge 3.1\text{ bits}$, GRAVY $\in [-1.2, +0.8]$, $f_{\max} \le 0.32$, $\text{run}_{\max} \le 6$, plus set-level $3$-mer diversity $\ge 0.65$ and Jaccard threshold $0.55$).

---

## Repository Structure

```text
.
├── autoresearch/
│   ├── train_or_eval.py                          # Base He1 scoring, logit-probit calibration, sanity gate
│   ├── dev_bench_npu_real_v2/                    # Real Ascend 910B3 pilot v2_120 (N=120) npz & meta
│   ├── dev_bench_npu_v3_clean/                   # Real Ascend 910B3 dev v3_clean (N=96) npz & meta
│   ├── real_npu_experiment/                      # Pilot v2_120 (N=120), Pareto dev freeze, wet-lab triage
│   │   ├── train_or_eval_real.py
│   │   ├── eval_he1_v2_length_stratified.py      # Length-stratified He1 v2 calibration audit
│   │   ├── pooled_sensitivity_analysis.py        # Pooled-11 LOBO & sensitivity audit
│   │   ├── pareto_hybrid_analysis.py             # Pooled Unique-11 dev sweep + Blind-24 zero-shot audit
│   │   ├── statistical_ablation_audit.py         # Paired bootstrap & LOBO CV audit
│   │   ├── analyze_megascale_wetlab.py           # Tsuboyama et al. (2023) Cohort 1 & Cohort 2 evaluation
│   │   └── *.json, autoresearch_log.tsv          # Pilot ablation, sensitivity & keep/revert trajectory
│   ├── blind_test24/
│   │   ├── preregistration_lock.json             # 54-entry cryptographic SHA-256 pre-registration lock
│   │   ├── test24_blind_npu/                     # Locked Blind-24 inputs & cached ESMFold metrics
│   │   └── *metrics.json, *audit.json            # Boltz-1 MSA (N=187 & N=205), Chai-1 (N=205), 3-oracle audits
│   ├── rfdiffusion_ablation_k60/                 # Unconditional RFdiffusion (K=60, N=960, N_union=698)
│   ├── tts_scaling_ablation/                     # Test-time compute scaling B=8..128 (N=2,304, N_union=433)
│   ├── megascale_wetlab_audit/                   # Mega-Scale proteolysis Cohort 1 (N=1,440) & Cohort 2 (N=339)
│   └── esm_if1_baseline/                         # Cross-family ESM-IF1 (gvp4_t16_142M_UR50) comparator & audits
├── shared_infra/
│   ├── foldbench_post2023_clean/                 # Locked Blind-24 monomer structures (24 backbones)
│   ├── run_hidevlab_test24_blind.py              # Locked Blind-24 ProteinMPNN + ESM-2 + ESMFold pipeline
│   ├── run_hidevlab_v2_real_pipeline.py          # ProteinMPNN + ESM-2 (64x64) + ESMFold scoring pipeline
│   └── colab_run_megascale_wetlab.py             # Mega-Scale ProteinMPNN + ESM-2 (L_i x 64) GPU pipeline
├── figures/
│   └── fig1..fig7, figS1 (*.png, *.pdf)          # Deterministically regenerated manuscript figures (8 pairs)
├── scripts/
│   ├── verify_reproducibility.py                 # One-command lock + math + bootstrap + figure check
│   ├── cluster_bootstrap_sensitivity.py          # Cluster bootstrap, Holm-Bonferroni, & Unseen-20 sensitivity
│   └── build_figures.py                          # Publication figure generator (PNG + PDF)
├── results/
│   ├── cluster_bootstrap_audit.json              # Verified cluster bootstrap & multiplicity outputs
│   └── math_invariant_audit.json                 # SymPy/NumPy mathematical invariant verification
├── requirements.txt
└── LICENSE                                       # MIT License
```

---

## Quick Verification & Reproduction (CPU, ~30 seconds)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify all 54/54 SHA-256 pre-registration locks, math invariants,
#    cluster bootstrap sensitivity audit, and figure regeneration:
python scripts/verify_reproducibility.py
```

Running `scripts/verify_reproducibility.py` checks:
- **54/54 SHA-256 match** against `autoresearch/blind_test24/preregistration_lock.json`
- **Symbolic & numerical invariants** (SymPy derivative/odd symmetry of Eq. 1, `1.00*mu - 0.65*Delta`, 64-channel SVD `[0, 1]` bounds, and $\log L_i$ OLS residual orthogonality)
- **Full cluster-bootstrap & Holm–Bonferroni sensitivity regeneration** (`results/cluster_bootstrap_audit.json`, `seed=42`)
- **Publication figure regeneration** (all 8 main & supplementary figures: `figures/fig1_goodhart_inversion.{png,pdf}`, `fig2_component_ablation.{png,pdf}`, `fig3_pareto_frontier.{png,pdf}`, `fig4_three_oracle_blind24.{png,pdf}`, `fig5_rfdiffusion_two_oracle.{png,pdf}`, `fig6_tts_scaling.{png,pdf}`, `fig7_megascale_wetlab.{png,pdf}`, `figS1_threshold_sensitivity.{png,pdf}`; in *Nature Computational Science*, `fig2_component_ablation` and `figS1_threshold_sensitivity` correspond to `ext_fig1_component_ablation` and `ext_fig2_threshold_sensitivity`, while `fig3`–`fig7` correspond to `fig2`–`fig6`)
- **Cross-family ESM-IF1 comparator artifacts** (`autoresearch/esm_if1_baseline/esm_if1_comparator_audit.json`, `esm_if1_scores.npz`)

---

## Hardware & Determinism Provenance

| Benchmark / Stage | Models & Versions | Compute Backend | Deterministic Seed |
| :--- | :--- | :--- | :---: |
| Pilot (`v2_120`), Dev (`v3_clean`) | `ProteinMPNN v_48_020.pt`, `ESM-2 650M`, `ESMFold v1` (`fp16`) | Huawei Ascend 910B3 NPU | `42` |
| `Blind-24` (`N=384` / `N=205` union) | `ESMFold v1` (`T4-safe`), `Boltz-1 2.2.1` (`--use_msa_server`), `Chai-1 0.6.1` | NVIDIA L4 / T4 GPU | `42` |
| `RFdiffusion` (`K=60`) & TTS (`B=8..128`) | `RFdiffusion Base_ckpt.pt`, `ESMFold v1`, `Boltz-1 2.2.1` (`msa=empty`) | NVIDIA L4 GPU | `42` |
| Mega-Scale Wet-Lab (`N=1,440` + `339`) | `ProteinMPNN v_48_020.pt` (4 orders), `ESM-2 650M` (`float32`), `RosettaCommons/MegaScale` `dataset2` | NVIDIA L4 GPU | `42` |
| Cross-Family Comparator | `ESM-IF1` (`esm_if1_gvp4_t16_142M_UR50`, cached encoder states) | NVIDIA L4 GPU | `42` |

---

## License

Released under the [MIT License](LICENSE).
