# Reproducibility & Claim-to-Artifact Map (`v0.6.0`)

Every figure, table, theorem verification, and numerical claim in:

> **Decision-directed computational policy evaluation under memory and uncertainty**  
> Aurélien Pélissier (2026)

is reproduced directly from **26 verified JSON archives** under `results/`, cryptographically SHA-256 locked in `results/run_manifest.json`.

## 1. End-to-End Reproduction Commands

```bash
# 1. Install package dependencies
pip install -r requirements.txt
pip install -e . --no-build-isolation

# 2. Fetch official FRED/OECD/BIS sovereign bond & monetary series (writes data/raw/manifest_finance.json)
python scripts/fetch_macro_finance_data.py

# 3. Run all 26 modules (or subset keys: 1..7, theory, renewal, replay, bench, scale,
#    adaptive, blind_replay, geometry, global_solver, emp108d, external, ablation,
#    freq, rigorous_replay, archival_sens, valid_108d, solver_verif, geom_adapt, misspec)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run_all.py

# 4. Run full 51-test unit, theorem-identity, bug-regression, and JSON finiteness suite
PYTHONPATH=src pytest -q

# 5. Regenerate 6 redesigned NCS main + supplementary figure PDFs and compile the LaTeX manuscript
cd ../laffer-curve-followup-latex
python generate_figures.py
make
```

## 2. Claim-to-Script-to-Archive Map

| Manuscript Component | Module / Script | Verified JSON Archive | Key Companion / Solver |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (Decision-directed computational framework) | Custom vector illustration | All 26 archives | Full ecosystem |
| **Fig. 2** (Predictive agreement can conceal decision ambiguity: inspection paradox, cohort echoes, `Law F1/F2`, 80-world renewal acquisition) | `micro_renewal.py`, `renewal_acquisition.py` | `pillar3_micro_renewal.json`, `renewal_acquisition.json` | `diff_renewal`, `renewal_qec`, `NoMaSS` |
| **Fig. 3** (Measurement reliability determines information value: 49-field bridge, `PPI++`, transport shift, exact discrete spells, IPWRA) | `ppi_design.py`, `micro_renewal.py` | `pillar1_ppi_design.json`, `pillar3_micro_renewal.json` | `bayesiancalib`, `diff_renewal` |
| **Fig. 4** (The geometry of decision-critical information: 2,000-boot 108D cov & rank-9 cancellation, Hadamard $\Omega(k)$ separation & bias floor, residual-aware verified minimax solver, lossless screening & scalability to $|\mathcal{Z}|=1{,}000$) | `joint_ucd.py`, `multi_witness_acquisition.py`, `global_mw_solver.py`, `solver_verification.py`, `scalability_benchmark.py` | `pillar4_joint_ucd.json`, `theory_multi_witness.json`, `global_mw_solver.json`, `solver_verification.json`, `scalability_benchmark.json` | `dagcert`, `clarabel`, `cvxpy`, `scipy.optimize` |
| **Fig. 5** (Geometry governs acquisition efficiency: 5×5 phase diagram, external literature baselines, 360-world paired geometry-adaptive expenditure–completion curves & matched-cert budgets, disentangled cost sensitivity & 4-layer ablation) | `geometry_phase_diagram.py`, `external_baselines.py`, `geometry_adaptive.py`, `factorial_ablation.py` | `geometry_phase_diagram.json`, `external_baselines.json`, `geometry_adaptive.json`, `factorial_ablation.json` | `clarabel`, `scipy` |
| **Fig. 6** (Reliable decisions under adaptive acquisition: optional stopping & 2,900-world frequentist/misspecified-prior audit, 600-world 108D rank-9 time-spending & dimension scaling, corrected 100%-valid finite-archive certification across 3 archives, measurement misspecification & abstention) | `adaptive_certification.py`, `frequentist_closed_loop.py`, `valid_108d_stopping.py`, `rigorous_archival_replay.py`, `blind_archival_replay.py`, `measurement_misspecification.py` | `adaptive_certification.json`, `frequentist_closed_loop.json`, `valid_108d_stopping.json`, `rigorous_archival_replay.json`, `blind_archival_replay.json`, `measurement_misspecification.json` | `clarabel`, `scipy`, `sklearn` |
| **Supp. Figs. S1–S7 & Archival Sensitivity** (`MemDyn`, political economy, welfare/rollover, OECD-16 FWER, sovereign/monetary, validation deep dive, tolerance/ridge/valid-envelope archival sensitivity) | `memdyn_fiscal.py`, `political_economy.py`, `sovereign_meanfield.py`, `welfare_and_monetary.py`, `archival_sensitivity.py` | `pillar2`, `pillar5`, `pillar6`, `pillar7`, `closed_loop_benchmark`, `archival_replay`, `archival_sensitivity` | Full companion stack |

## 3. Data Provenance & License Hygiene

- Raw third-party macroeconomic and fiscal files (`.csv`, `.dta`, `.xlsx`, `.zip`) are excluded from version control via `.gitignore`.
- Official FRED/OECD/BIS financial series (`46/46` downloaded via `scripts/fetch_macro_finance_data.py`) are SHA-256 logged in `data/raw/manifest_finance.json`.
- Fiscal narrative archives (PWT 11.0, AFG-16, Adler-31, Gunter-53, IMF GFA WP/26/221, IMF DataMapper, World Bank WDI) are SHA-256 logged in `laffer-curve/data/raw/manifest.json`.
- Cryptographic SHA-256 hashes of all 26 verified JSON outputs are locked in `results/run_manifest.json`.
