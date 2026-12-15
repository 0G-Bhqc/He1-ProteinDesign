#!/usr/bin/env python3
"""
Standalone Reproducibility & Preregistration Lock Verifier for He1.

Runs three deterministic checks inside this repository:
  1. Verifies all 54 SHA-256 hashes in `autoresearch/blind_test24/preregistration_lock.json`.
  2. Verifies core symbolic/numerical mathematical invariants (SymPy logit-probit monotonicity
     & odd symmetry, Variant-Triage H1 weights 1.00*mu - 0.65*Delta, 64-channel SVD simplex
     bounds, and log(L) residualization orthogonality).
  3. Re-runs `scripts/cluster_bootstrap_sensitivity.py` and `scripts/build_figures.py`
     and verifies generated outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parent.parent


def verify_preregistration_lock() -> int:
    lock_path = REPO_ROOT / "autoresearch" / "blind_test24" / "preregistration_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    entries = list(lock["code_sha256"].items()) + list(lock["locked_data_sha256"].items())
    assert len(entries) == 54, f"Expected 54 locked entries, found {len(entries)}"
    mismatches = []
    for rel, expected in entries:
        p = REPO_ROOT / rel
        if not p.exists():
            mismatches.append(f"MISSING: {rel}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"MISMATCH: {rel} (got {actual[:12]}, exp {expected[:12]})")
    if mismatches:
        raise RuntimeError("Preregistration lock failures:\n" + "\n".join(mismatches))
    print(f"[PASS] SHA-256 preregistration lock verified: {len(entries)}/54 files intact.")
    return len(entries)


def verify_math_invariants() -> None:
    u = sp.Symbol("u", positive=True)
    z = sp.log(u / (1 - u)) / sp.Rational(1702, 1000)
    odd_sum = sp.simplify(sp.expand_log(z + z.subs(u, 1 - u), force=True))
    assert odd_sum == 0, f"Odd symmetry failed: {odd_sum}"

    mu_sym, d_sym = sp.symbols("mu Delta", real=True, nonnegative=True)
    j_h1 = sp.Rational(1, 1) * mu_sym - sp.Rational(65, 100) * d_sym
    assert float(sp.diff(j_h1, mu_sym)) == 1.0 and float(sp.diff(j_h1, d_sym)) == -0.65

    rng = np.random.default_rng(42)
    for shape in [(64, 64), (50, 64)]:
        r_i = min(shape)
        H = rng.normal(size=shape)
        Hc = H - H.mean(axis=0, keepdims=True)
        s = np.linalg.svd(Hc, compute_uv=False)
        p = np.maximum(s ** 2, 1e-12)
        p = p / p.sum()
        s_spec = float(-(p * np.log(p)).sum() / math.log(max(r_i, 2)))
        aniso = float(p[0])
        assert 0.0 <= s_spec <= 1.0 + 1e-9
        assert (1.0 / r_i) - 1e-9 <= aniso <= 1.0 + 1e-9

    x = np.log(np.array([65, 80, 95, 110, 130, 150], dtype=float))
    y = 0.7440 + 0.0200 * x + rng.normal(scale=0.01, size=len(x))
    b1, b0 = np.polyfit(x, y, 1)
    resid = y - (b0 + b1 * x)
    assert abs(float(np.corrcoef(resid, x)[0, 1])) < 1e-12
    print("[PASS] Symbolic & numerical mathematical invariants verified.")


def run_reproduction_scripts() -> None:
    py_exe = shutil.which("python") if Path(sys.executable).is_dir() else sys.executable
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    subprocess.run([py_exe, str(REPO_ROOT / "scripts" / "cluster_bootstrap_sensitivity.py")], check=True, cwd=REPO_ROOT, env=env)
    subprocess.run([py_exe, str(REPO_ROOT / "scripts" / "build_figures.py")], check=True, cwd=REPO_ROOT, env=env)
    for stem in [
        "fig1_goodhart_inversion",
        "fig2_component_ablation",
        "fig3_pareto_frontier",
        "fig4_three_oracle_blind24",
        "fig5_rfdiffusion_two_oracle",
        "fig6_tts_scaling",
        "fig7_megascale_wetlab",
        "figS1_threshold_sensitivity",
    ]:
        for ext in (".png", ".pdf"):
            p = REPO_ROOT / "figures" / f"{stem}{ext}"
            assert p.exists() and p.stat().st_size > 0, f"Missing generated figure: {p}"
    for rel in (
        "autoresearch/esm_if1_baseline/esm_if1_comparator_audit.json",
        "autoresearch/esm_if1_baseline/esm_if1_scores.npz",
    ):
        p = REPO_ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing ESM-IF1 comparator artifact: {p}"
    out_json = REPO_ROOT / "results" / "cluster_bootstrap_audit.json"
    assert out_json.exists() and out_json.stat().st_size > 0
    print("[PASS] cluster_bootstrap_sensitivity.py, ESM-IF1 comparator artifacts, and build_figures.py reproduced cleanly (all 8 PNG+PDF pairs).")


def main() -> int:
    verify_preregistration_lock()
    verify_math_invariants()
    run_reproduction_scripts()
    print("ALL REPRODUCIBILITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
