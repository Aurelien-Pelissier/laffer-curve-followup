#!/usr/bin/env python3
"""Master reproducible runner for all pillars and validation suites of ``fiscal_nonmarkov``.

Uses lazy module imports so JAX (imported only by Pillar 2) never triggers
multithreaded fork deadlocks in ProcessPoolExecutor benchmarks.
Every output JSON is finite-audited and SHA-256 locked in ``results/run_manifest.json``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fiscal_nonmarkov.paths import RESULTS_DIR  # noqa: E402


def _check_finite(obj: object, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite(v, f"{path}[{i}]"))
    return bad


def main() -> None:
    t0 = time.time()
    timings: dict[str, float] = {}
    runner_specs = [
        ("1", "pillar1_ppi_design.json", "fiscal_nonmarkov.ppi_design", "run_pillar1_ppi_and_design"),
        ("2", "pillar2_memdyn_fiscal.json", "fiscal_nonmarkov.memdyn_fiscal", "run_pillar2_memdyn_fiscal"),
        ("3", "pillar3_micro_renewal.json", "fiscal_nonmarkov.micro_renewal", "run_pillar3_micro_renewal"),
        ("4", "pillar4_joint_ucd.json", "fiscal_nonmarkov.joint_ucd", "run_pillar4_joint_ucd"),
        ("5", "pillar5_sovereign_meanfield.json", "fiscal_nonmarkov.sovereign_meanfield", "run_pillar5_sovereign_meanfield"),
        ("6", "pillar6_political_economy.json", "fiscal_nonmarkov.political_economy", "run_pillar6_political_economy"),
        ("7", "pillar7_welfare_and_monetary.json", "fiscal_nonmarkov.welfare_and_monetary", "run_pillar7_welfare_and_monetary"),
        ("theory", "theory_multi_witness.json", "fiscal_nonmarkov.multi_witness_acquisition", "run_theory_verifications"),
        ("renewal", "renewal_acquisition.json", "fiscal_nonmarkov.renewal_acquisition", "run_renewal_acquisition"),
        ("replay", "archival_replay.json", "fiscal_nonmarkov.archival_replay", "run_archival_replay"),
        ("bench", "closed_loop_benchmark.json", "fiscal_nonmarkov.closed_loop_benchmark", "run_closed_loop_benchmark"),
        ("scale", "scalability_benchmark.json", "fiscal_nonmarkov.scalability_benchmark", "run_scalability_benchmark"),
        ("adaptive", "adaptive_certification.json", "fiscal_nonmarkov.adaptive_certification", "run_adaptive_certification_validation"),
        ("blind_replay", "blind_archival_replay.json", "fiscal_nonmarkov.blind_archival_replay", "run_blind_archival_replay"),
        ("geometry", "geometry_phase_diagram.json", "fiscal_nonmarkov.geometry_phase_diagram", "run_geometry_and_phase_diagram"),
        ("global_solver", "global_mw_solver.json", "fiscal_nonmarkov.global_mw_solver", "run_global_solver_benchmark"),
        ("emp108d", "empirical_108d_acquisition.json", "fiscal_nonmarkov.empirical_108d_acquisition", "run_empirical_108d_acquisition"),
        ("external", "external_baselines.json", "fiscal_nonmarkov.external_baselines", "run_external_baselines_benchmark"),
        ("ablation", "factorial_ablation.json", "fiscal_nonmarkov.factorial_ablation", "run_factorial_ablation"),
        ("freq", "frequentist_closed_loop.json", "fiscal_nonmarkov.frequentist_closed_loop", "run_frequentist_closed_loop_benchmark"),
        ("rigorous_replay", "rigorous_archival_replay.json", "fiscal_nonmarkov.rigorous_archival_replay", "run_rigorous_archival_replay"),
        ("archival_sens", "archival_sensitivity.json", "fiscal_nonmarkov.archival_sensitivity", "run_archival_sensitivity_suite"),
        ("valid_108d", "valid_108d_stopping.json", "fiscal_nonmarkov.valid_108d_stopping", "run_valid_108d_stopping_benchmark"),
        ("solver_verif", "solver_verification.json", "fiscal_nonmarkov.solver_verification", "run_solver_verification_suite"),
        ("geom_adapt", "geometry_adaptive.json", "fiscal_nonmarkov.geometry_adaptive", "run_geometry_adaptive_suite"),
        ("misspec", "measurement_misspecification.json", "fiscal_nonmarkov.measurement_misspecification", "run_measurement_misspecification_suite"),
    ]
    all_keys = {spec[0] for spec in runner_specs}
    selected = set(sys.argv[1:]) if len(sys.argv) > 1 else all_keys

    # Run non-JAX multiprocessing suites BEFORE Pillar 2 (which initializes JAX threads)
    ordered_specs = [s for s in runner_specs if s[0] != "2"] + [s for s in runner_specs if s[0] == "2"]

    bad_all: dict[str, list[str]] = {}
    for key, fname, mod_name, fn_name in ordered_specs:
        if key not in selected:
            continue
        ts = time.time()
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name)
        payload = fn()
        bad = _check_finite(payload)
        bad_all[fname] = bad
        timings[fname] = round(time.time() - ts, 2)
        if bad:
            raise RuntimeError(f"Non-finite values in {fname}: {bad[:10]}")

    files_meta: dict[str, dict[str, object]] = {}
    for _, fname, _, _ in runner_specs:
        p = RESULTS_DIR / fname
        if p.exists():
            raw = p.read_bytes()
            files_meta[fname] = {
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_run_seconds": round(time.time() - t0, 2),
        "last_run_timings_seconds": timings,
        "status": "all_finite_verified" if all(len(v) == 0 for v in bad_all.values()) else "error",
        "files": files_meta,
    }
    (RESULTS_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nALL SELECTED SUITES FINISHED CLEANLY in {manifest['last_run_seconds']:.1f}s: {timings}")


if __name__ == "__main__":
    main()
