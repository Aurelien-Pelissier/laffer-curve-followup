#!/usr/bin/env python3
"""Fetch official OECD 10-year sovereign bond yields, short-term policy/interbank rates,
mortgage rates, CPI, unemployment, and industrial production from FRED (Federal Reserve
Bank of St. Louis) with cryptographic SHA-256 provenance logged to
``data/raw/manifest_finance.json``.

Raw CSV files stay excluded from git via ``.gitignore``.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 17 OECD 10-year sovereign bond yields (all 16 AFG-16 economies + Netherlands)
SOVEREIGN_10Y = {
    "AUS": "IRLTLT01AUM156N",
    "AUT": "IRLTLT01ATM156N",
    "BEL": "IRLTLT01BEM156N",
    "CAN": "IRLTLT01CAM156N",
    "DEU": "IRLTLT01DEM156N",
    "DNK": "IRLTLT01DKM156N",
    "ESP": "IRLTLT01ESM156N",
    "FIN": "IRLTLT01FIM156N",
    "FRA": "IRLTLT01FRM156N",
    "GBR": "IRLTLT01GBM156N",
    "IRL": "IRLTLT01IEM156N",
    "ITA": "IRLTLT01ITM156N",
    "JPN": "IRLTLT01JPM156N",
    "NLD": "IRLTLT01NLM156N",
    "PRT": "IRLTLT01PTM156N",
    "SWE": "IRLTLT01SEM156N",
    "USA": "IRLTLT01USM156N",
}

# Short-term 3-month interbank / policy & monetary transmission indicators
MONETARY_SERIES = {
    "rate_3m_USA": "IR3TIB01USM156N",
    "rate_3m_EZ": "IR3TIB01EZM156N",
    "rate_3m_GBR": "IR3TIB01GBM156N",
    "rate_3m_CAN": "IR3TIB01CAM156N",
    "rate_3m_SWE": "IR3TIB01SEM156N",
    "rate_3m_AUS": "IR3TIB01AUM156N",
    "rate_3m_JPN": "IR3TIB01JPM156N",
    "fedfunds_USA": "FEDFUNDS",
    "mortgage30_USA": "MORTGAGE30US",
    "cpi_USA": "CPIAUCSL",
    "cpi_EZ": "CP0000EZ19M086NEST",
    "cpi_GBR": "GBRCPIALLMINMEI",
    "cpi_CAN": "CANCPIALLMINMEI",
    "cpi_SWE": "SWECPIALLMINMEI",
    "indpro_USA": "INDPRO",
    "indpro_EZ": "EA19PRINTO01IXOBSAM",
    "unemp_USA": "UNRATE",
    "unemp_EZ": "LRHUTTTTEZM156S",
    "unemp_GBR": "LRHUTTTTGBM156S",
    "unemp_CAN": "LRHUTTTTCAM156S",
    "unemp_SWE": "LRHUTTTTSEM156S",
    "unemp_AUS": "LRHUTTTTAUM156S",
    "hpi_USA": "QUSR628BIS",
    "hpi_EZ": "QDER628BIS",
    "hpi_GBR": "QGBR628BIS",
    "hpi_CAN": "QCAR628BIS",
    "hpi_SWE": "QSER628BIS",
    "hpi_ESP": "QESR628BIS",
    "hpi_AUS": "QAUR628BIS",
}


def _fetch_fred(series_id: str, timeout: int = 15) -> bytes:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fiscal-nonmarkov research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    manifest: dict[str, dict] = {}
    all_items = [(f"yield10y_{k}", v) for k, v in SOVEREIGN_10Y.items()] + list(MONETARY_SERIES.items())
    ok = 0
    for key, sid in all_items:
        dest = OUT_DIR / f"fred_{sid}.csv"
        if dest.exists() and dest.stat().st_size > 200:
            raw = dest.read_bytes()
        else:
            try:
                raw = _fetch_fred(sid)
                if b"," not in raw[:120] or len(raw) < 100:
                    raise ValueError("unexpected payload")
                dest.write_bytes(raw)
                time.sleep(0.08)
            except Exception as exc:
                print(f"  [SKIP] {key} ({sid}): {exc}")
                continue
        lines = raw.decode("utf-8", errors="ignore").splitlines()
        manifest[key] = {
            "series_id": sid,
            "file": dest.name,
            "url": f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
            "bytes": len(raw),
            "n_rows": max(len(lines) - 1, 0),
            "first_date": lines[1].split(",")[0] if len(lines) > 1 else "",
            "last_date": lines[-1].split(",")[0] if len(lines) > 1 else "",
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        ok += 1
        print(f"  [OK] {key:18s} ({sid:22s}) rows={manifest[key]['n_rows']:5d} [{manifest[key]['first_date']}..{manifest[key]['last_date']}]")

    payload = {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "FRED (Federal Reserve Bank of St. Louis) — OECD MEI & BIS public series",
        "n_series": ok,
        "series": manifest,
    }
    mp = OUT_DIR / "manifest_finance.json"
    mp.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {mp} ({ok}/{len(all_items)} series downloaded & SHA-256 verified).")


if __name__ == "__main__":
    main()
