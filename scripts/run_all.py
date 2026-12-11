#!/usr/bin/env python3
"""Master reproducible runner for all seven pillars of ``fiscal_nonmarkov``.

Outputs (each finite-audited & SHA-256 locked in ``results/run_manifest.json``):
  1. results/pillar1_ppi_design.json
  2. results/pillar2_memdyn_fiscal.json
  3. results/pillar3_micro_renewal.json
  4. results/pillar4_joint_ucd.json
  5. results/pillar5_sovereign_meanfield.json
  6. results/pillar6_political_economy.json
  7. results/pillar7_welfare_and_monetary.json
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fiscal_nonmarkov.archival_replay import run_archival_replay  # noqa: E402
from fiscal_nonmarkov.closed_loop_benchmark import run_closed_loop_benchmark  # noqa: E402
from fiscal_nonmarkov.joint_ucd import run_pillar4_joint_ucd  # noqa: E402
from fiscal_nonmarkov.memdyn_fiscal import run_pillar2_memdyn_fiscal  # noqa: E402
from fiscal_nonmarkov.micro_renewal import run_pillar3_micro_renewal  # noqa: E402
from fiscal_nonmarkov.multi_witness_acquisition import run_theory_verifications  # noqa: E402
from fiscal_nonmarkov.paths import RESULTS_DIR  # noqa: E402
from fiscal_nonmarkov.political_economy import run_pillar6_political_economy  # noqa: E402
from fiscal_nonmarkov.ppi_design import run_pillar1_ppi_and_design  # noqa: E402
from fiscal_nonmarkov.renewal_acquisition import run_renewal_acquisition  # noqa: E402
from fiscal_nonmarkov.scalability_benchmark import run_scalability_benchmark  # noqa: E402
from fiscal_nonmarkov.sovereign_meanfield import run_pillar5_sovereign_meanfield  # noqa: E402
from fiscal_nonmarkov.welfare_and_monetary import run_pillar7_welfare_and_monetary  # noqa: E402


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
    all_keys = {"1", "2", "3", "4", "5", "6", "7", "theory", "renewal", "replay", "bench", "scale"}
    selected = set(sys.argv[1:]) if len(sys.argv) > 1 else all_keys

    runners = [
        ("1", "pillar1_ppi_design.json", run_pillar1_ppi_and_design),
        ("2", "pillar2_memdyn_fiscal.json", run_pillar2_memdyn_fiscal),
        ("3", "pillar3_micro_renewal.json", run_pillar3_micro_renewal),
        ("4", "pillar4_joint_ucd.json", run_pillar4_joint_ucd),
        ("5", "pillar5_sovereign_meanfield.json", run_pillar5_sovereign_meanfield),
        ("6", "pillar6_political_economy.json", run_pillar6_political_economy),
        ("7", "pillar7_welfare_and_monetary.json", run_pillar7_welfare_and_monetary),
        ("theory", "theory_multi_witness.json", run_theory_verifications),
        ("renewal", "renewal_acquisition.json", run_renewal_acquisition),
        ("replay", "archival_replay.json", run_archival_replay),
        ("bench", "closed_loop_benchmark.json", run_closed_loop_benchmark),
        ("scale", "scalability_benchmark.json", run_scalability_benchmark),
    ]
    bad_all: dict[str, list[str]] = {}
    for key, fname, fn in runners:
        if key not in selected:
            continue
        ts = time.time()
        payload = fn()
        bad = _check_finite(payload)
        bad_all[fname] = bad
        timings[fname] = round(time.time() - ts, 2)
        if bad:
            raise RuntimeError(f"Non-finite values in {fname}: {bad[:10]}")

    # Record cryptographic SHA-256 digests of ALL present pillar result JSONs
    files_meta: dict[str, dict[str, object]] = {}
    for _, fname, _ in runners:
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
    print(f"\nALL SELECTED PILLARS FINISHED CLEANLY in {manifest['last_run_seconds']:.1f}s: {timings}")


if __name__ == "__main__":
    main()
