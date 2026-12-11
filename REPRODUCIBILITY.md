# Reproducibility & Claim-to-Artifact Map (`v0.3.0`)

Every figure, table, theorem verification, and numerical claim in:

> **Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy**  
> Aurélien Pélissier (2026)

is reproduced directly from 12 verified JSON archives under `results/`, cryptographically SHA-256 locked in `results/run_manifest.json`.

## 1. End-to-End Reproduction Commands

```bash
# 1. Install package dependencies
pip install -r requirements.txt
pip install -e . --no-build-isolation

# 2. Fetch official FRED/OECD/BIS sovereign bond & monetary series (writes data/raw/manifest_finance.json)
python scripts/fetch_macro_finance_data.py

# 3. Run all 12 modules (or subset keys: 1..7, theory, renewal, replay, bench, scale)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run_all.py

# 4. Run full 26-test unit, theorem-identity, bug-regression, and JSON finiteness suite
PYTHONPATH=src pytest -q

# 5. Regenerate 6 NCS main + 4 supplementary figures and compile the LaTeX manuscript
cd ../laffer-curve-followup-latex
python generate_figures.py
make
```

## 2. Claim-to-Script-to-Archive Map

| Manuscript Component | Module / Script | Verified JSON Archive | Key Companion Library |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (Closed-loop 4-stage computational architecture) | `generate_figures.py` | All 12 archives | Full ecosystem |
| **Fig. 2** (Equilibrium inspection paradox, cohort echoes, electoral ambiguity `F1`/`F2`, 80-world renewal-aware acquisition) | `micro_renewal.py`, `renewal_acquisition.py` | `pillar3_micro_renewal.json`, `renewal_acquisition.json` | `diff_renewal`, `renewal_qec`, `NoMaSS` |
| **Fig. 3 / Tabs. S1–S2** (49-field + TF-IDF bridge, `PPI++`, homogeneous & transport-shift audits, exact discrete GFA-142 spells & IPWRA) | `ppi_design.py`, `micro_renewal.py` | `pillar1_ppi_design.json`, `pillar3_micro_renewal.json` | `bayesiancalib`, `diff_renewal` |
| **Fig. 4 / Tab. 3 / Tabs. S3–S4** (2,000-boot 108D covariance, rank-9 multi-horizon DAG, `dagcert` parity, Propositions 5–7 verification, scalability $|\mathcal{Z}|=30\to 1{,}000$) | `joint_ucd.py`, `multi_witness_acquisition.py`, `scalability_benchmark.py` | `pillar4_joint_ucd.json`, `theory_multi_witness.json`, `scalability_benchmark.json` | `dagcert`, `laffer-curve`, `cvxpy` |
| **Fig. 5 / Tab. 4 / Tab. S5** (Strictly separated 240-dev + 480-eval 8-axis closed-loop benchmark; real hidden-label `AFG-16` & `Adler-31` OECD$\to$LAC archival replays) | `closed_loop_benchmark.py`, `archival_replay.py` | `closed_loop_benchmark.json`, `archival_replay.json` | `laffer-curve` |
| **Fig. 6 / Tab. S8** (`MeanFieldDRN` sovereign debt tipping & hysteresis; 17-OECD 10Y bond waves Boros–Prékopa + `NEX-CP`; 7-country BIS housing monetary clocks) | `sovereign_meanfield.py`, `welfare_and_monetary.py` | `pillar5_sovereign_meanfield.json`, `pillar7_welfare_and_monetary.json` | `diff_renewal.mean_field`, `decentralized-market-waves` |
| **Fig. S1 / Tab. S6** (Exp-Euler `MemDyn` 6-panel OOS forecasts, cumulative GDP winners, VAT asymmetry, `AFG-16 + DebtRate` $\Gamma$) | `memdyn_fiscal.py` | `pillar2_memdyn_fiscal.json` | `memdyn` |
| **Fig. S2 / Tab. S8B** (GFA-142 legislative competing risks, 3-clock Erlang race, weighted Max-$K$-Cut chromatic austerity) | `political_economy.py` | `pillar6_political_economy.json` | `diff_renewal.race`, `clock-cert` |
| **Fig. S3 / Tab. S8C** (Coupling-LP distributional protection, prefix Q1–Q2 rebates, backlash envelopes, sovereign maturity walls) | `welfare_and_monetary.py`, `sovereign_meanfield.py` | `pillar7_welfare_and_monetary.json`, `pillar5_sovereign_meanfield.json` | `collective_bounds`, `temporal-matching-protection` |
| **Fig. S4 / Tab. S7** (Simultaneous OECD-16 certification chain, 2,000-rep FWER audit, PCA-4 regional-bloc SOCP, convex hull, residualized vs. raw betting) | `joint_ucd.py`, `ppi_design.py` | `pillar4_joint_ucd.json`, `pillar1_ppi_design.json` | `dagcert`, `bayesiancalib` |

## 3. Data Provenance & License Hygiene

- Raw third-party macroeconomic and fiscal files (`.csv`, `.dta`, `.xlsx`, `.zip`) are excluded from version control via `.gitignore`.
- Official FRED/OECD/BIS financial series (`46/46` downloaded via `scripts/fetch_macro_finance_data.py`) are SHA-256 logged in `data/raw/manifest_finance.json`.
- Fiscal narrative archives (PWT 11.0, AFG-16, Adler-31, Gunter-53, IMF GFA WP/26/221, IMF DataMapper, World Bank WDI) are SHA-256 logged in the companion `laffer-curve/data/raw/manifest.json`.
- Cryptographic SHA-256 hashes of all 12 verified JSON outputs are locked in `results/run_manifest.json`.
