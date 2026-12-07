#!/usr/bin/env python3
"""Master reproducible runner for all four pillars of ``fiscal_nonmarkov``.

Outputs:
  results/pillar1_ppi_design.json
  results/pillar2_memdyn_fiscal.json
  results/pillar3_micro_renewal.json
  results/pillar4_joint_ucd.json
  results/run_manifest.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fiscal_nonmarkov.joint_ucd import run_pillar4_joint_ucd  # noqa: E402
from fiscal_nonmarkov.memdyn_fiscal import run_pillar2_memdyn_fiscal  # noqa: E402
from fiscal_nonmarkov.micro_renewal import run_pillar3_micro_renewal  # noqa: E402
from fiscal_nonmarkov.paths import RESULTS_DIR  # noqa: E402
from fiscal_nonmarkov.ppi_design import run_pillar1_ppi_and_design  # noqa: E402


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
    timings = {}
    selected = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4"}

    runners = [
        ("1", "pillar1_ppi_design.json", run_pillar1_ppi_and_design),
        ("2", "pillar2_memdyn_fiscal.json", run_pillar2_memdyn_fiscal),
        ("3", "pillar3_micro_renewal.json", run_pillar3_micro_renewal),
        ("4", "pillar4_joint_ucd.json", run_pillar4_joint_ucd),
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

    manifest = {
        "total_seconds": round(time.time() - t0, 2),
        "timings_seconds": timings,
        "all_finite": all(len(v) == 0 for v in bad_all.values()),
    }
    (RESULTS_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nALL SELECTED PILLARS FINISHED CLEANLY in {manifest['total_seconds']:.1f}s: {timings}")


if __name__ == "__main__":
    main()
