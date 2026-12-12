# Reproducibility & Claim-to-Artifact Map (`v0.5.0`)

Every figure, table, theorem verification, and numerical claim in:

> **Decision-directed computational policy evaluation under memory and uncertainty**  
> Aurélien Pélissier (2026)

is reproduced directly from **25 verified JSON archives** under `results/`, cryptographically SHA-256 locked in `results/run_manifest.json`.

## 1. End-to-End Reproduction Commands

```bash
# 1. Install package dependencies
pip install -r requirements.txt
pip install -e . --no-build-isolation

# 2. Fetch official FRED/OECD/BIS sovereign bond & monetary series (writes data/raw/manifest_finance.json)
python scripts/fetch_macro_finance_data.py

# 3. Run all 25 modules (or subset keys: 1..7, theory, renewal, replay, bench, scale,
#    adaptive, blind_replay, geometry, global_solver, emp108d, external, ablation,
#    freq, rigorous_replay, valid_108d, solver_verif, geom_adapt, misspec)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run_all.py

# 4. Run full 47-test unit, theorem-identity, bug-regression, and JSON finiteness suite
PYTHONPATH=src pytest -q

# 5. Regenerate 6 NCS main + 6 supplementary figure PDFs and compile the LaTeX manuscript
cd ../laffer-curve-followup-latex
python generate_figures.py
make
```

## 2. Claim-to-Script-to-Archive Map

| Manuscript Component | Module / Script | Verified JSON Archive | Key Companion / Solver |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (Closed-loop 4-stage computational architecture) | Custom vector illustration | All 19 archives | Full ecosystem |
| **Fig. 2** (Equilibrium inspection paradox, cohort echoes, `Law F1/F2`, 80-world renewal-aware acquisition) | `micro_renewal.py`, `renewal_acquisition.py` | `pillar3_micro_renewal.json`, `renewal_acquisition.json` | `diff_renewal`, `renewal_qec`, `NoMaSS` |
| **Fig. 3 / Tabs. S1–S3** (49-field + TF-IDF bridge, `PPI++`, transport-shift audits, exact discrete GFA-142 spells) | `ppi_design.py`, `micro_renewal.py` | `pillar1_ppi_design.json`, `pillar3_micro_renewal.json` | `bayesiancalib`, `diff_renewal` |
| **Fig. 4 / Tab. 2 / Tabs. S4–S6** (2,000-boot 108D cov, rank-9 DAG, Props. 5–7, global Fenchel cutting-plane solver, adversarial optional-stopping coverage, `anytime_sn` certification, Kelley exact-Alt lower bound, scalability to $|\mathcal{Z}|=1{,}000$, 5×5 phase diagram) | `joint_ucd.py`, `multi_witness_acquisition.py`, `global_mw_solver.py`, `adaptive_certification.py`, `scalability_benchmark.py`, `geometry_phase_diagram.py` | `pillar4_joint_ucd.json`, `theory_multi_witness.json`, `global_mw_solver.json`, `adaptive_certification.json`, `scalability_benchmark.json`, `geometry_phase_diagram.json` | `dagcert`, `clarabel`, `cvxpy`, `scipy.optimize` |
| **Fig. 5 / Tab. 3 / Tabs. S7–S11** (External literature baselines under `anytime_sn`, 6 independent geometry families, integrated 4-layer factorial ablation, genuinely blind raw-label archival replays across temporal / unseen-OECD / OECD$\to$LAC transfers, full 108D empirical acquisition) | `external_baselines.py`, `geometry_phase_diagram.py`, `factorial_ablation.py`, `blind_archival_replay.py`, `empirical_108d_acquisition.py`, `closed_loop_benchmark.py` | `external_baselines.json`, `geometry_phase_diagram.json`, `factorial_ablation.json`, `blind_archival_replay.json`, `empirical_108d_acquisition.json`, `closed_loop_benchmark.json` | `laffer-curve`, `clarabel` |
| **Fig. 6 / Tab. S14** (`MeanFieldDRN` sovereign tipping, 17-OECD bond waves Boros–Prékopa + `NEX-CP`, 7-economy BIS monetary clocks) | `sovereign_meanfield.py`, `welfare_and_monetary.py` | `pillar5_sovereign_meanfield.json`, `pillar7_welfare_and_monetary.json` | `diff_renewal.mean_field`, `decentralized-market-waves` |
| **Figs. S1–S6 / Tabs. S12–S14** (`MemDyn`, legislative races & chromatic austerity, coupling-LP rebates, maturity walls, OECD-16 FWER, retained 240-world baseline, adaptive-cert deep dive) | `memdyn_fiscal.py`, `political_economy.py`, `welfare_and_monetary.py`, `joint_ucd.py`, `adaptive_certification.py`, `blind_archival_replay.py` | `pillar2`, `pillar6`, `pillar7`, `pillar4`, `adaptive_certification`, `blind_archival_replay`, `archival_replay` | Full companion stack |
| **Fig. S7 / Tabs. S15–S20** (1,000-world frequentist & misspecified-prior suites, rigorous finite-archive sufficient-statistic CS & Neumann enclosures, 600-world 108D four-rule & $p/d/E$ sweeps, directed solver certification & 6 stress tests, 360-world geometry-adaptive & disentangled sweeps, 17-scenario measurement-misspecification suite) | `frequentist_closed_loop.py`, `rigorous_archival_replay.py`, `valid_108d_stopping.py`, `solver_verification.py`, `geometry_adaptive.py`, `measurement_misspecification.py` | `frequentist_closed_loop.json`, `rigorous_archival_replay.json`, `valid_108d_stopping.json`, `solver_verification.json`, `geometry_adaptive.json`, `measurement_misspecification.json` | `clarabel`, `scipy`, `sklearn` |

## 3. Data Provenance & License Hygiene

- Raw third-party macroeconomic and fiscal files (`.csv`, `.dta`, `.xlsx`, `.zip`) are excluded from version control via `.gitignore`.
- Official FRED/OECD/BIS financial series (`46/46` downloaded via `scripts/fetch_macro_finance_data.py`) are SHA-256 logged in `data/raw/manifest_finance.json`.
- Fiscal narrative archives (PWT 11.0, AFG-16, Adler-31, Gunter-53, IMF GFA WP/26/221, IMF DataMapper, World Bank WDI) are SHA-256 logged in `laffer-curve/data/raw/manifest.json`.
- Cryptographic SHA-256 hashes of all 25 verified JSON outputs are locked in `results/run_manifest.json`.
