"""Path resolution for companion repositories, public datasets, and results."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FINANCE_DATA_DIR = REPO_ROOT / "data" / "raw"

_DEFAULT_HOME = REPO_ROOT.parent
LAFFER_REPO = Path(os.environ.get("LAFFER_CURVE_REPO", str(_DEFAULT_HOME / "laffer-curve")))
RAW_DATA_DIR = LAFFER_REPO / "data" / "raw"
PROC_DATA_DIR = LAFFER_REPO / "data" / "processed"
LAFFER_RESULTS_DIR = LAFFER_REPO / "results"

COMPANION_SRC_DIRS = [
    Path(os.environ.get("BAYESIANCALIB_SRC", str(_DEFAULT_HOME / "bayesian-calibration" / "src"))),
    Path(os.environ.get("MEMDYN_SRC", str(_DEFAULT_HOME / "ai-mathphys-memdyn" / "src"))),
    Path(os.environ.get("DIFF_RENEWAL_SRC", str(_DEFAULT_HOME / "diff-renewal-network" / "src"))),
    Path(os.environ.get("DAGCERT_SRC", str(_DEFAULT_HOME / "joint-root-cert"))),
    Path(os.environ.get("MARKET_WAVES_SRC", str(_DEFAULT_HOME / "decentralized-market-waves"))),
    Path(os.environ.get("COLLECTIVE_BOUNDS_SRC", str(_DEFAULT_HOME / "collective-rollout-bounds"))),
    Path(os.environ.get("CLOCKCERT_SRC", str(_DEFAULT_HOME / "clock-cert" / "src"))),
    Path(os.environ.get("RENEWAL_QEC_SRC", str(_DEFAULT_HOME / "renewal-quantum-error" / "src"))),
    Path(os.environ.get("MATCHING_PROT_SRC", str(_DEFAULT_HOME / "temporal-matching-protection" / "src"))),
    Path(os.environ.get("LAFFER_CURVE_SRC", str(LAFFER_REPO / "src"))),
    Path(os.environ.get("NOMASS_SRC", str(_DEFAULT_HOME / "NoMaSS"))),
]

NUTS_DRAWS_DIR = Path(os.environ.get(
    "LAFFER_NUTS_DRAWS_DIR",
    str(LAFFER_RESULTS_DIR / "draws"),
))


def register_companion_paths() -> list[str]:
    """Prepend available sibling companion library source roots to ``sys.path``."""
    added: list[str] = []
    for d in COMPANION_SRC_DIRS:
        if d.is_dir():
            s = str(d)
            if s not in sys.path:
                sys.path.insert(0, s)
            added.append(s)
    return added
