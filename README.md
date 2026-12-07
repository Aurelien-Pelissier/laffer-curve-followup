# Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy (`fiscal_nonmarkov`)

Reproducible Python package, public FRED/OECD/BIS data fetcher, seven-pillar experimental pipeline, unit/regression test suite, and SHA-256-locked JSON result archives accompanying the manuscript:

> **Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy**  
> Aurélien Pélissier (2026)

Companion LaTeX manuscript repository: [Aurelien-Pelissier/laffer-curve-followup-latex](https://github.com/Aurelien-Pelissier/laffer-curve-followup-latex)  
Full claim-to-script-to-archive map: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

## Seven Methodological Pillars

1. **Prediction-Powered Causal Identification, Transport Shift & Closed-Loop Archival Design** (`src/fiscal_nonmarkov/ppi_design.py`):
   - Full 49-field + regex quote-mined (`2,350` country-years with extracted `% GDP` fiscal action size) + strictly inside-fold TF-IDF text bridge (`r = 0.365` text-only on `AFG-16`) mapping IMF Global Fiscal Actions (`60,504` rows, `142` countries) onto gold-standard narrative archives (`AFG-16`, `Adler-31`).
   - Exact cluster-robust **PPI++** local projections (cutting GDP SE by up to `10.3%` on `Adler-31` $h=3$ and `8.2%` on `AFG-16` $h=1$), plus an empirical **cross-domain transport-shift Wald diagnostic** and positive-part **transport-robust shrunk PPI++** (`88.3%–92.7%` 90% coverage under severe $\Delta \in [0.5, 1.5]$ slope shift vs. `3.7%–40.0%` for standard PPI++).
   - **TWFE+control-residualized** anytime-valid betting e-processes (`PP-EB`, Csillag active e-values, and `AsymptoticMixturePPICertificate` via `bayesiancalib`), explicitly contrasting residualized causal scores (`0%` false certification at $T=5, 10$) against un-residualized secular trend growth (`100%`).
   - Bias-extended **Elfving LP**, Fenchel-dual robust information-theoretic lower bound (`12.54` cost units), multi-contrast design, and sequential **`RobustTrackAndStopPolicy` + `ObservableMeanGLRTCertificate`** closed-loop archival coding fed by Pillar 4's SOCP contrasts (`0%` error, `-11.2%` cost vs. uniform unbiased).

2. **Source-Isolated Adaptive Fiscal Memory & Closed-Loop Reactions** (`src/fiscal_nonmarkov/memdyn_fiscal.py`):
   - Evaluates five nested dynamical architectures (`markov_r0`, `mem1_linear`, `mem2_erlang_sym`, `memdyn_asym`, `memdyn_neural`) with **unconditionally stable 2-substep exponential-Euler integration** on both 1-step and **multi-step cumulative GDP horizons** across clean 5-instrument `AFG-16` (`PIT, CIT, Goods/VAT, Property, PubInv`, consistent percentage-point scaling), 6-source `AFG-16 + DebtRate`, quarterly `Gunter-53` VAT (`9,540` obs.), and global `IMF GFA-138` (`All`, `AE`, `EM`).
   - Integrates upstream **`MemDynOrtho`** (`0.0%` exact Stage-1 attribution drift under partial observability) and **`ClosedLoopMemDyn`** autonomous macro-fiscal reaction dynamics.

3. **Equilibrium Renewal Economies, Cohort-Age Echoes, Electoral Ambiguity & Discrete Spell Hazards** (`src/fiscal_nonmarkov/micro_renewal.py`):
   - Exact Weideman (2006) Laplace–Schur–Talbot **equilibrium residual-life** solver verifying zero-shock stationarity to `< 2e-15` across all $\CV \in [0.354, 1.45]$, uncovering the **macroeconomic inspection paradox** (in steady state, bursty $\CV=1.45$ has longer residual life $\E[R] = \frac{\E[W]}{2}(1+\CV^2)$ and slower initial erosion than Erlang-8!).
   - Analytical **cohort-age echo multipliers** via `diff_renewal.neural_clock.survivor_phases`: fresh post-boom cohort ($a=0$: $K(2)=0.63\%$, $\tau^*_{10}=76\%$) vs. late-cycle aged cohort ($a=8$ yr: $K(2)=2.31\%$, **3.7× larger**, $\tau^*_{10}=33\%$).
   - Exact **electoral-horizon renewal ambiguity witness** (linked to `renewal_qec.exact`): two renewal laws with identical $t=0\dots 4$ CDF and identical mean lag `9.0 yr` ($\tau^*_{\mathrm{ann},\infty}=29.41\%$) that **flip $\mathrm{sign}(\SFR_{20})$** (`-0.048` vs. `+0.045`, Laffer peak gap `+11.2 pp`).
   - **Exact discrete interval-censored spell hazards** on 142-country quarterly GFA (`1,580` completed spells) + $t=1$ hurdle ablation + **2-state Markov-modulated crisis-clustering HMM** ($\Delta\ell = +88.0$ nats; calm `3.4%/q` vs. crisis `22.0%/q`, 6.5× jump), propagating learned renewal clocks directly into **doubly robust IPWRA local projections**.

4. **Correlation-Aware Simultaneous, Multi-Objective & Sequential DAG Certification** (`src/fiscal_nonmarkov/joint_ucd.py`):
   - Exact second-order cone dual solver + upstream **`dagcert`** integration (`CD-Joint` witness-mixture sequential acquisition saving **`82.5%` of queries vs. uniform** and `12.7%` vs. max-variance at `100%` certification, `0%` error).
   - Full `108×108` AFG simultaneous covariance DAG: explicit challenger-switching audit, **multi-objective SOCP** over `(Revenue, GDP, 3rd macro outcome)` tightening regret by **`2.56×–11.89×`** over box bounds, simultaneous OECD-16 certification across $\mathcal{M}_{\mathrm{core}}\times\mathcal{K}$ (rank-consistent regional-bloc radii), and 2,000-rep FWER calibration audit.

5. **Endogenous `MeanFieldDRN` Sovereign Debt Tipping & 17-OECD Bond Selling Waves** (`src/fiscal_nonmarkov/sovereign_meanfield.py`):
   - Nonlinear McKean–Vlasov `MeanFieldDRN` (`diff_renewal.mean_field.solve_mean_field_renewal`) coupling firm renewal dynamics to endogenous sovereign yield spreads: reveals a **`20.05` pp-of-GDP safe-debt-limit gap** driven purely by $\CV$ (at identical stationary fixed points!) and **subcritical bistable hysteresis** across $\tau \in [36\%, 48\%]$.
   - Real **17-OECD monthly 10-year sovereign bond yields** (FRED, `1993–2026`, `397` months): `7/7` empirical wave probabilities fall inside the compiled $O(m)$ **Boros–Prékopa primal–dual sandwich** (`decentralized-market-waves`; e.g., $k\ge 8$ observed `10.83%` vs. independent `0.04%`, **270× underestimate!**), paired with **Barber et al. (2023) `NEX-CP`** ($\rho=0.96$) recovering `87.5%` coverage in the 2022–2023 global rate shock (vs. `62.5%` independent, `66.7%` exchangeable CP).

6. **Political Economy: 142-Country Legislative Competing Risks & Chromatic Austerity** (`src/fiscal_nonmarkov/political_economy.py`):
   - Real 142-country GFA legislative pipeline (`34,787` status-coded records): announcement-to-enactment lags (`38.0%` implemented, `16.9%` halted, median `5q` AE/EM vs. `7q` LIC, $\hat{k}=0.473$, **$\Delta\ell = +296.2$ nats** vs. exponential), 3-way post-hike competing risks (`1,709` spells: `45.3%` repeat hike, `25.8%` tax-cut reversal [`30.9%` in AE], `26.9%` spending handoff), compiled with `diff_renewal.race.mixed_erlang_race` (`6.4×` state reduction: `64 → 10`).
   - **Chromatic / weighted Max-$K$-Cut staggered austerity** (inspired by `clock-cert`) on Euro Area-10 and OECD-17 sovereign correlation networks: beats the i.i.d. random $1/K$ collision floor at every $K \in \{2,3,4\}$ and cuts peak Eurozone GDP contraction by **`25.2%–33.4%`** at identical cumulative fiscal effort.

7. **Pareto-Safe Distributional Protection & Cross-Domain Monetary / Rollover Validation** (`src/fiscal_nonmarkov/welfare_and_monetary.py`):
   - Exact primal–dual coupling LP + upstream **`collective_bounds.extremizers_two_moment`** on real OECD-16 distributional incidence (`prosperity_welfare.json`): a **prefix-preserving Q1–Q2 targeted rebate** eliminates coupling-certified severe VAT harm (`0.340 → 0.000`), cuts rebate cost by **`50.7%`** vs. uniform lump-sum, preserves positive net revenue (`+0.139%` GDP), and drops two-moment backlash probability from `[0.735, 0.759]` to `[0.414, 0.442]`.
   - Real **FRED/BIS quarterly monetary transmission** (`1975–2025`, 7 economies): `Talbot-DRN` cuts pooled weighted $\chi^2$ by **`27.1%`** (`-54.0%` USA, `-45.6%` GBR, `-26.1%` AUS) and recovers exact mortgage-fixation lag ordering (**USA 30y fixed: `7.09q`, `CV=0.67` vs. AUS `3.21q`, ESP floating `2.60q`, `CV=1.22`**).
   - **Sovereign bond maturity-wall rollover echoes** (`+300 bp` shock, fixed `6.0 yr` mean maturity): synchronized crisis wall (`k=12`) spikes rollover to **`23.9%` GDP/yr** (`+46%` above exponential `16.3%`).

## Quickstart

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation

# Fetch 46 official FRED/OECD/BIS series (SHA-256 logged to data/raw/manifest_finance.json)
python scripts/fetch_macro_finance_data.py

# Run all seven pillars (or pass subset indices, e.g. `1 3 5`)
python scripts/run_all.py

# Run unit, bug-regression, and schema verification tests
pytest -q
```

## Companion Repositories & License

Resolved via environment variables in `src/fiscal_nonmarkov/paths.py` (defaulting to sibling clones under `$HOME`): `laffer-curve`, `bayesian-calibration` (`bayesiancalib`), `MemDyn` (`memdyn`, DOI `10.5281/zenodo.24874726`), `diff-renewal-network` (`diff_renewal`, DOI `10.5281/zenodo.24872996`), `dag-cert` (`dagcert`, DOI `10.5281/zenodo.24672265`), `renewal-qec`, `decentralized-market-waves`, `collective-rollout-bounds`, `clock-cert`, `temporal-matching-protection`, and `NoMaSS` (optional; exact Gamma-SSA fallback included).

MIT License (see [LICENSE](LICENSE)). Raw third-party data archives remain excluded from version control.
