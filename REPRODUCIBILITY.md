# Reproducibility & Claim-to-Artifact Map

Every figure, table, and numerical claim in:

> **Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy**  
> Aurélien Pélissier (2026)

is reproduced from verified JSON archives under `results/`, cryptographically SHA-256 locked in `results/run_manifest.json`.

## 1. End-to-End Reproduction Commands

```bash
# 1. Install package dependencies
pip install -r requirements.txt
pip install -e . --no-build-isolation

# 2. Fetch official FRED/OECD/BIS sovereign bond & monetary series (writes data/raw/manifest_finance.json)
python scripts/fetch_macro_finance_data.py

# 3. Run all seven methodological pillars (or subset indices, e.g. `1 3 5`)
python scripts/run_all.py

# 4. Run full unit, bug-regression, theorem-identity, and JSON schema verification suite
pytest -q

# 5. Regenerate vector PDF & 300-DPI PNG figures and compile the LaTeX manuscript
cd ../laffer-curve-followup-latex
python generate_figures.py
make
```

## 2. Claim-to-Script-to-Archive Map

| Manuscript Component | Module / Script | Verified JSON Archive | Key Companion Library |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (Closed-loop 7-pillar overview) | `generate_figures.py` | All 7 archives | Full ecosystem |
| **Fig. 2 / Tabs. 2–3 / Tab. S1** (49-field + TF-IDF GFA bridge, PPI++, homogeneous & transport-shift audits, Elfving LP, `Robust-TaS`) | `src/fiscal_nonmarkov/ppi_design.py` | `results/pillar1_ppi_design.json` | `bayesiancalib` |
| **Fig. 3 / Tab. 4** (Fixed 5- & 6-source `AFG-16`, `Gunter-53q`, `GFA-138`, exp-Euler stability, multi-step cumulative IRFs, `MemDynOrtho`, `ClosedLoopMemDyn`) | `src/fiscal_nonmarkov/memdyn_fiscal.py` | `results/pillar2_memdyn_fiscal.json` | `memdyn` |
| **Fig. 4 / Tab. 5** (DelaySSA/MOSAIC parity, equilibrium residual-life inspection paradox, cohort-age echo multipliers, electoral ambiguity witness, OECD-16 IRF fits) | `src/fiscal_nonmarkov/micro_renewal.py` | `results/pillar3_micro_renewal.json` | `diff_renewal`, `renewal_qec`, `NoMaSS` |
| **Fig. 5 / Tab. 6** (GFA-142 continuous vs. exact discrete interval-censored spell hazards, $t=1$ hurdle, 2-state crisis HMM, real causal IPWRA local projections) | `src/fiscal_nonmarkov/micro_renewal.py` | `results/pillar3_micro_renewal.json` | `diff_renewal` |
| **Fig. 6 / Tabs. 7–8 / Tabs. S2–S3** (108×108 AFG SOCP DAG, challenger-switching audit, multi-objective SOCP, sequential `CD-Joint`, OECD-16 simultaneous $\mathcal{M}_{\mathrm{core}}\times\mathcal{K}$, FWER audit) | `src/fiscal_nonmarkov/joint_ucd.py` | `results/pillar4_joint_ucd.json` | `dagcert`, `laffer-curve` |
| **Fig. 7 / Tab. 9** (Nonlinear `MeanFieldDRN` sovereign debt tipping & bistable hysteresis; 17-OECD 10Y bond sell-off Boros–Prékopa sandwich & `NEX-CP`) | `src/fiscal_nonmarkov/sovereign_meanfield.py` | `results/pillar5_sovereign_meanfield.json` | `diff_renewal.mean_field`, `decentralized-market-waves` |
| **Fig. 8 / Tab. 10** (142-country GFA legislative pipeline, announcement-to-enactment lags, 3-way competing risks, chromatic Max-$K$-Cut staggered austerity) | `src/fiscal_nonmarkov/political_economy.py` | `results/pillar6_political_economy.json` | `diff_renewal.race`, `clock-cert` |
| **Fig. 9 / Tab. 11** (Coupling-LP distributional protection, `collective_bounds` two-moment backlash envelopes, FRED/BIS monetary transmission `Talbot-DRN`, maturity-wall rollover echoes) | `src/fiscal_nonmarkov/welfare_and_monetary.py` | `results/pillar7_welfare_and_monetary.json` | `collective_bounds`, `temporal-matching-protection`, `diff_renewal` |
| **Figs. S1–S3** (Bias floors, fixed residualized vs. raw betting e-processes, hysteresis loops, regional-bloc rank-consistent SOCP, zero-sample hull) | `generate_figures.py` | `pillar1`, `pillar2`, `pillar4`, `pillar6` | `bayesiancalib`, `memdyn`, `dagcert` |

## 3. Data Provenance & License Hygiene

- Raw third-party macroeconomic and fiscal files (`.csv`, `.dta`, `.xlsx`, `.zip`) are excluded from version control via `.gitignore`.
- Official FRED/OECD/BIS financial series (`46/46` downloaded via `scripts/fetch_macro_finance_data.py`) are SHA-256 logged in `data/raw/manifest_finance.json`.
- Fiscal narrative archives (PWT 11.0, AFG-16, Adler-31, Gunter-53, IMF GFA WP/26/221, IMF DataMapper, World Bank WDI) are SHA-256 logged in the companion `laffer-curve/data/raw/manifest.json`.
- Cryptographic SHA-256 hashes of all verified JSON outputs are logged in `results/run_manifest.json`.
