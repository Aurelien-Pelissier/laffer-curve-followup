# Non-Markovian and Decision-Directed Identification of Fiscal Capacity (`fiscal_nonmarkov`)

Reproducible Python package, experimental pipeline, unit tests, and verified JSON result archives accompanying the manuscript:

> **Non-Markovian and Decision-Directed Identification of Fiscal Capacity**  
> Aurélien Pélissier (2026)

Companion LaTeX manuscript repository: [Aurelien-Pelissier/laffer-curve-followup-latex](https://github.com/Aurelien-Pelissier/laffer-curve-followup-latex)

## Four Methodological Pillars

1. **Prediction-Powered Causal Fiscal Identification & Archival Design** (`src/fiscal_nonmarkov/ppi_design.py`):
   - 5-fold country-grouped cross-fitted bridge mapping 49-field LLM-extracted IMF Global Fiscal Actions (`60,504` raw rows, `142` countries) onto human-coded gold-standard narrative tax reforms (`AFG-16` and `Adler-31`).
   - Exact cluster-robust **PPI++** local projections (Angelopoulos, Duchi & Zrnic, 2026) with adaptive influence-function tuning, 400-replication semi-synthetic LLM-fidelity/shift sweep with small-cluster Student-$t$ calibration, anytime-valid betting e-processes (`PP-EB` and Csillag active e-values), and **bias-extended Elfving LP** archival coding allocation (via `bayesiancalib`).
2. **Source-Isolated Adaptive Fiscal Memory** (`src/fiscal_nonmarkov/memdyn_fiscal.py`):
   - Evaluates five nested dynamical architectures (`markov_r0`, `mem1_linear`, `mem2_erlang_sym`, `memdyn_asym`, and unconditionally stable exponential-Euler `memdyn_neural`) strictly out of sample on sparse annual `AFG-16`, quarterly `Gunter-53` VAT (`9,540` country-quarters), and global annual `IMF GFA-138` (`All`, `AE`, `EM`), with upstream `memdyn` unit-gain parity checks and sparse pairwise cross-instrument interactions $\Gamma_{ikj}$.
3. **Micro-Founded Renewal Economies, Differentiable Calibration & Discrete Spell Hazards** (`src/fiscal_nonmarkov/micro_renewal.py`):
   - Verifies exact stochastic `NoMaSS` (`DelaySSA` and `MOSAIC`) Monte Carlo against `Talbot-DRN` analytical Laplace-resolvent transitions (`12,000` firm realizations per regime).
   - Derives micro-founded dynamic Laffer curves $\tau^*_T(\mathrm{CV})$ across five waiting-time dispersion regimes ($\mathrm{CV} \in [0.35, 1.45]$) sharing the exact same stationary distribution, and illustrates predictive-minimality failure under a short-run Markov surrogate.
   - Fits JAX-differentiable `Talbot-DRN` and `Frailty-DRN` models to empirical OECD-16 four-factor causal IRFs $(K, A, H, L)$ and decomposes `142`-country quarterly IMF GFA tax-hike spells (`1990Q1–2019Q4`) into persistent country frailty versus within-country duration dependence, feeding held-out `2011–2019` IPWRA propensity models.
4. **Correlation-Aware Simultaneous Certification over Overlapping Fiscal Supports** (`src/fiscal_nonmarkov/joint_ucd.py`):
   - Exact second-order cone dual solver ($D(z, S) = \min_{p\in\Delta(S)} [g_z(p)^\top\mu + r\|L^\top g_z(p)\|_2]$) with LP pre-check for interior convex-hull dominance, Carathéodory witness sparsity verification ($|\mathrm{supp}(p^*)| \le d+1$), primal boundary strong-duality witness, and exact $+2\xi$ bounded-misspecification shift.
   - Applied to the empirical $108\times 108$ AFG cross-instrument simultaneous covariance portfolio DAG (`33` no-CIT terminals, `5` overlapping root commitments), simultaneous multi-country OECD-16 certification across $\mathcal{M}_{\mathrm{core}} \times \mathcal{K}$ (with exact Dinkelbach continuation bounds), overlapping regional coalition supports, and a `2,000`-replication misspecification calibration audit.

## Companion Dependencies & Environment Variables

External companion packages are resolved cleanly via `src/fiscal_nonmarkov/paths.py` using environment variables (defaults point to sibling repositories under `$HOME`):

- `LAFFER_CURVE_REPO` / `LAFFER_CURVE_SRC`: clone (and `src/` root) of [Aurelien-Pelissier/laffer-curve](https://github.com/Aurelien-Pelissier/laffer-curve) (provides raw/processed fiscal archives and econometric helpers).
- `LAFFER_NUTS_DRAWS_DIR`: optional path containing cached NUTS posterior draw `.npz` files (`causal_adler_exact.npz`, `causal_aug_markov.npz`, `causal_base_afg.npz`, `causal_unantic.npz`).
- `BAYESIANCALIB_SRC`: clone of [AI-MathPhys/bayesian-calibration](https://github.com/AI-MathPhys/bayesian-calibration).
- `MEMDYN_SRC`: clone of [AI-MathPhys/MemDyn](https://github.com/AI-MathPhys/MemDyn) (DOI `10.5281/zenodo.24874726`).
- `DIFF_RENEWAL_SRC`: clone of [Aurelien-Pelissier/diff-renewal-network](https://github.com/Aurelien-Pelissier/diff-renewal-network).
- `NOMASS_SRC`: clone of [AI-SysBio/NoMaSS](https://github.com/AI-SysBio/NoMaSS).

Raw third-party macro/fiscal data archives (`.csv`, `.dta`, `.xlsx`, `.zip`) are intentionally excluded from version control; verified JSON outputs live under `results/`.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation

# Run all four pillars (or pass subset indices, e.g. `1 3`)
python scripts/run_all.py

# Run unit and schema verification tests
pytest -q
```

## License

MIT License (see [LICENSE](LICENSE)).
