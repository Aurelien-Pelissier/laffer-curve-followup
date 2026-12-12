# Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy (`fiscal_nonmarkov`)

Reproducible Python package, public FRED/OECD/BIS data fetcher, end-to-end closed-loop experimental & validation suite (26 serialized modules), 51 unit/theorem/regression tests, and SHA-256-locked JSON result archives accompanying the manuscript:

> **Decision-directed computational policy evaluation under memory and uncertainty**  
> Aurélien Pélissier (2026)

Companion LaTeX manuscript repository: [Aurelien-Pelissier/laffer-curve-followup-latex](https://github.com/Aurelien-Pelissier/laffer-curve-followup-latex)  
Full claim-to-script-to-archive map: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

## Rigorous Statistical & Numerical Validation (`v0.6.0`)

1. **Valid Frequentist & Prior-Independent Closed-Loop Benchmark** (`src/fiscal_nonmarkov/frequentist_closed_loop.py` → `results/frequentist_closed_loop.json`):
   - **Suite 1 (1,000 exact Gaussian-prior worlds, $U, \Phi$ fixed strictly prior to drawing $\vartheta^*$):** `0.00%` false certification, `1.0%–2.1%` trajectory miscoverage ($\le \delta=10\%$). `geometry_adaptive` (`24.9%` cert) and `joint_multi_witness` (`24.4%` cert) save `+5.6%` to `+6.6%` over `max_var`/`equal` with `+11.1–12.7 pp` higher completion.
   - **Suite 2 (1,000 prior-independent bounded-domain worlds, prespecified $\|\vartheta^*\|_2 \le 2.4$):** genuinely frequentist `anytime_sn` achieves `0.00%` false cert and `1.1%–3.2%` miscoverage across non-Gaussian draws; `joint_multi_witness` achieves the highest completion (`19.3%`) and statistically significant savings over **every** non-joint rule including `single_witness` (`+1.34%`, 95% CI `[+0.54, +2.19]`, `+3.0 pp` cert) and `max_var` (`+3.48%`, `+8.6 pp` cert).
   - **Suite 3 (Misspecified working priors, 300 worlds × 3 misspecifications):** Under `underdispersed_4x`, Bayesian `anytime_sn` breaks coverage (`18.0%–21.7%` miscoverage $> \delta=10\%$), whereas frequentist `anytime_sn` maintains `1.7%–2.7%` miscoverage and `0.00%` false cert while preserving statistically significant multi-witness cost savings.

2. **Corrected Statistically Valid Finite-Archive Certification & Sensitivity Analysis** (`src/fiscal_nonmarkov/rigorous_archival_replay.py`, `src/fiscal_nonmarkov/archival_sensitivity.py` → `results/rigorous_archival_replay.json`, `results/archival_sensitivity.json`):
   - Implements all five formal requirements of Proposition `prop:finite_archive_enclosure`: (i) provably valid diagonal Loewner upper bounds ($(\sum_j s_j)I_k$ and $k\operatorname{diag}(s)$ evaluated separately, never an invalid coordinatewise minimum); (ii) abstention / conservative deterministic fallback on empty intersections (never a singleton midpoint); (iii) strictly unclipped Horvitz–Thompson increments with proved Pinelis–Hoeffding Hilbert-space vector bounds; (iv) independently justified statutory hard shock caps (`2.5%` GDP for AFG-16 disaggregated tax categories, `4.5%` GDP for Adler-31 aggregate consolidations → `100.0%` archive containment, $\gamma = 0$); and (v) consistent fixed-Gram linear full-revelation target $A_{\mathrm{tr,scaled}}^{-1} X^\top M Y$.
   - Under 100%-valid statutory hard bounds (`0.0%` false cert, `0.0%` Loewner failure, `0.0%` sufficient-statistic miscoverage, `100.0%` exact full-archive agreement), full nonlinear TWFE saves `0.0% / 0.52% / 0.0%` dossiers across the three transfer regimes, whereas the distinct fixed-Gram linear target saves `3.8% / 8.5% / 6.1%` dossiers (`4.4% / 9.8% / 6.7%` cost). Unclipped diagnostics on training-quantile envelopes expose out-of-envelope reforms in `100%` of temporal and cross-region runs (`95.7%` / `98.4%` row coverage).
   - **Archival Sensitivity Analysis** independently varies tolerance ($\{0.5, 0.75, 1, 1.5, 2\}\times\varepsilon_0$), ridge ($\lambda \in \{0.01, 0.1, 1, 10\}$ with explicit estimand shift $\beta_{\mathrm{full}}(\lambda)$), and valid hard envelope width ($\{1, 1.5, 2, 4\}\times B_{\mathrm{valid}}$), showing that nonlinear TWFE savings remain flat under doubled tolerance (`0.0% / 0.52% / 0.0%`) and are bottlenecked by unobserved-reform quadratic Gram perturbations and Gram conditioning (unlocking `1.9%–3.7%` nonlinear savings at $\lambda=10$).

3. **Valid Rank-Nine Stopping in 108 Dimensions & $p/d/E$ Scaling** (`src/fiscal_nonmarkov/valid_108d_stopping.py` → `results/valid_108d_stopping.json`):
   - Audits all four stopping rules across 600 native 108D worlds ($\Sigma_{108}$, 45-trajectory rank-9 DAG, $\delta=0.10$): the legacy heuristic projected log-det rule suffers **`85.2%` 9D trajectory miscoverage**; `full_108d_sn` and `projected_from_full_108d` achieve `0.00%` miscoverage & `0.00%` false cert (`projected_from_full_108d` matches exact cost `24.93` at `2.5×` faster certification, with `joint_multi_witness` saving `+70.8%` vs. `max_var` and `+41.1%` vs. `single_witness`); and the new provably valid `rank9_gaussian_timespending` posterior certificate maintains **`5.83%` ($\le 10\%$) anytime 9D miscoverage** and `0.00%` false cert while cutting cost **`2.55×`** (`9.76` vs. `24.93`, saving `+68.5%` vs. `max_var` and `+39.9%` vs. `g_optimal_design`).
   - Independent scaling sweeps over ambient $p \in \{18,54,108,216\}$, decision rank $d \in \{3,6,9,15\}$, and probe-menu size $E \in \{20,40,80\}$ confirm expenditure and runtime are governed by decision rank $d$ rather than ambient dimension $p$.

4. **Residual-Aware Directed Numerical Solver Certification & Hard Stress Suite** (`src/fiscal_nonmarkov/solver_verification.py` → `results/solver_verification.json`):
   - Uses exact closed-perspective zero counts (charging any explicit count floor to the budget), active-support right-inverse contrast feasibility repair with conservative floating-point upper-bound padding (`max_eq_err = 3.33e-16`, `max_fp_pad = 1.37e-12`), and conservative LP weak-duality bounds across all 50 biased design instances (`50/50 certified_optimal`, `0.0801%` cutting-plane & `conic_mm` gap, `2.83%` waterfill, `8.34%` online-FW, `15.20%` top-$k$), plus 6/6 independent `scipy`-only checks.
   - Implements the exact **unregularized** Kelley inner dual lower bound (zero primal regularization, `max_unreg_dual_eq_err = 2.22e-16`), verified strict primal cuts (`min_margin >= 1.5e-9`), Farkas empty-region checks, and constructive observational-equivalence LP proofs across 30 worlds (`29/30 certified_bracket`, median gap `1.76%`, `1/30` constructively verified `uncertifiable_obs_equiv`), alongside 6 hard numerical stress tests (with $\kappa(\Phi)=10^6$ safely reporting `unresolved` under strict residual tolerances and `n_existing=0` bias floor certifying to `0.080%`).

5. **Geometry-Adaptive Acquisition, Paired Inference & Matched-Certification Curves** (`src/fiscal_nonmarkov/geometry_adaptive.py` → `results/geometry_adaptive.json`):
   - Across 360 fresh held-out worlds spanning 6 independent probe-geometry families, `geometry_adaptive` achieves `61.4%` pooled completion (`0.00%` false cert), beating `single_witness` in paired completion (`+6.39 pp`, 95% CI `[+1.94, +10.84]`) and realized regret (`-0.0134 [-0.0253, -0.0022]`) with `+2.30% [-0.21, +4.87]%` capped cost saving, while matching `joint_multi_witness` in completion (`+2.50 pp [-1.67, +6.94]`) and cost (`-0.41% [-2.97, +2.33]%`) and winning decisively on sparse archival menus (`+20.0 pp [+8.3, +33.3]` vs. MW, `+6.0% [+1.8, +9.9]%` cost). At matched 30% completion, `geometry_adaptive` cuts required budget by `50.8% [39.5, 53.0]%` vs. `max_var` and `41.9% [30.3, 49.9]%` vs. `g_optimal_design`.
   - Three disentangled factor sweeps (separately varying alignment $m$, cost ratio $c_{\mathrm{sh}}/c_{\mathrm{ded}}$, and noise ratio $\sigma_{\mathrm{sh}}/\sigma_{\mathrm{ded}}$) isolate how shared cost/noise must offset $1/m$ directional dilution, with `geometry_adaptive` turning `-7.5%` average MW downside at $c_{\mathrm{sh}}/c_{\mathrm{ded}}=0.85$ into `+1.0%` net gain over SW.

6. **Measurement-Model Misspecification Stress Suite & Diagnostic Abstention** (`src/fiscal_nonmarkov/measurement_misspecification.py` → `results/measurement_misspecification.json`):
   - Evaluates 17 scenarios (160 paired worlds each) across heavy tails ($t_5, t_3$, 5% $8\sigma$ outliers), $2\times$–$4\times$ variance inflation, $1.5\times$–$4.0\times$ bias exceedance, AR(1) correlation ($\rho \in \{0.30, 0.60, 0.85\}$), drifting bias, and unknown heterogeneous variance.
   - Contrasts standard `anytime_sn` against `robust_guarded_cert` (Huber M-estimation + sequential $\chi^2$-UCB & Newey–West HAC LRV inflation + cross-probe inconsistency QP & drift abstention): eliminates false certification across all stochastic stress regimes (`0.00%` FC; cuts outlier miscoverage `24.4% → 7.5%` and AR(1) $\rho=0.85$ miscoverage `3.7% → 0.6%`), and cuts $4\times$ bias-exceedance false certification `9.4% → 3.7%` via `35.0%` abstention while candidly delineating undetectable bias limits.

## Earlier Core Contributions (`v0.1.0`–`v0.4.0`)

1. **Rigorous Anytime-Valid Adaptive Certification & Exact-Alternative Lower Bounds** (`src/fiscal_nonmarkov/adaptive_certification.py` → `results/adaptive_certification.json`):
   - Solves the exact bias-augmented rival minimax $\min_{p \in \Delta(S(a))} [g_z(p)^\top \mu + r\|L^\top g_z(p)\|_2 + \|\operatorname{diag}(\zeta) H^\top g_z(p)\|_1] + 2\xi$ over EVERY outside rival via lossless bias-aware screening + direct Rust `CLARABEL` SOCP (`0.0` max error vs. brute-force).
   - Adversarial optional-stopping audit (800 trials × 40 peeking steps): fixed `posterior_approx` suffers `24.1% / 42.5% / 64.4%` anytime miscoverage at $\delta \in \{0.05, 0.10, 0.20\}$, whereas 4-scale stitched Laplace `anytime_sn` (`0.5%–5.8%`) and `simultaneous_union` (`0.0%–0.4%`) strictly respect $\le \delta$.
   - Across $\delta \in \{0.05, 0.10, 0.20\}$ under rigorous `anytime_sn` stopping, `joint_multi_witness` keeps **`0.000` false certification rate** while beating `max_var` (**`+20.9%` to `+22.4%`**), `equal` (**`+39.9%` to `+45.6%`**), and `single_witness` (**`+4.9%` to `+15.1%`**).
   - **Corrected Information-Theoretic Lower Bound (Kelley's Cutting-Plane Duality):** Solves exact convex QPs over the true overlapping alternative set $\operatorname{Alt}_\varepsilon(a^*) = \bigcup_{z \notin S(a^*)} \{(\theta', b') : (U_z - U_y)^\top \theta' \ge \varepsilon\;\forall y \in S(a^*),\; |b'| \le \zeta\}$, proving that the legacy single-continuation approximation overstated the lower bound in `87.1%` of worlds (median `+7.1%`).

2. **Globally Certified Multi-Witness Optimal Design Solver & Theory** (`src/fiscal_nonmarkov/global_mw_solver.py`, `src/fiscal_nonmarkov/multi_witness_acquisition.py` → `results/global_mw_solver.json`, `results/theory_multi_witness.json`):
   - Exploits exact Fenchel-dual half-space quasiconvexity via outer bisection + Chebyshev-center cutting planes with exact convex separation QPs, bracketing the global optimum to **`0.080%` max relative gap** across all 50 biased instances ($\zeta \in \{0, 0.05, 0.15, 0.35, 0.60\}$; `4.5–5.3` cuts).
   - Proves alternating rotated-SOCP MM (`conic_mm`) achieves the exact global optimum (`0.080%` max gap), `fast_waterfill` achieves `2.83%` median gap in `41 ms`, `online_fw_mw` achieves `8.34%` in `5.2 ms`, and `topk_witness` suffers `15.20%` median (`33.75%` max) suboptimality.
   - Verifies Propositions 5–7: half-space quasiconvexity (`80/80`), Hadamard $\Omega(k)$ single-witness suboptimality (`1.74×–13.91×`, `0.0` error), and irreducible decision bias floor ($\rho^*_{\mathrm{bias}} = 3.125 > 1$).

3. **Genuinely Blind Raw-Label Archival Acquisition Replay** (`src/fiscal_nonmarkov/blind_archival_replay.py` → `results/blind_archival_replay.json`):
   - Eliminates all full-archive leakage: hides 100% of evaluation labels, fits all GFA-142 bridges and uncapped bias envelopes strictly on the disjoint training fold, sets a priori substantive stopping tolerances without touching evaluation labels, and **re-runs Frisch–Waugh–Lovell TWFE OLS + cluster-sandwich estimation directly from revealed raw labels** under adaptive without-replacement inference.
   - **Temporal Transfer (`AFG-16 1990–2001 → 2002–2014`, $\varepsilon = 3.50$ pp):** `joint_multi_witness` saves **`24.1%`** of full human coding at `100%` certification, `100.0%` exact full-archive agreement, and `0.0%` false cert — beating `equal` (`+23.3%`), `max_var` (`+17.6%`), `outcome_directed` (`+17.0%`), and `g_optimal_design` (`+11.7%`).
   - **Unseen-OECD Spatial Transfer (both disjoint 8→8 halves, $\varepsilon = 1.60$ pp):** saves **`33.3%`** pooled (`42.9%` / `23.7%`) with `100.0%` exact agreement and `0.0%` false cert.
   - **Cross-Region Transfer (`Adler-31 OECD-17 → LAC-14`, $\varepsilon = 1.50$ pp):** saves **`26.1%`** at `90.6%` agreement and `0.0%` false cert (`+20.3%` vs. `equal`, `+7.9%` vs. `topk_witness`).

4. **Independent Measurement Geometry, 5×5 Phase Diagram & External Literature Baselines** (`src/fiscal_nonmarkov/geometry_phase_diagram.py`, `src/fiscal_nonmarkov/external_baselines.py` → `results/geometry_phase_diagram.json`, `results/external_baselines.json`):
   - Six independent geometry families (240 worlds) + 5×5 phase diagram (400 worlds, `0.000` false cert) under `anytime_sn`: `joint_multi_witness` beats `g_optimal_design` (`+8.0%` to `+31.2%`) and `max_var` (`+9.9%` to `+30.7%`) across all 6/6 families, wins on shared & redundant menus (`+10.3%` / `+5.0%` vs. `single_witness`), and cleanly delineates the boundary/adverse regime (`-4.5%` on overpriced biased shared probes).
   - Adds 4 external literature baselines (`g_optimal_design`, `xy_transductive_bai`, `track_and_stop`, `robust_pe_lin`) under identical `anytime_sn` stopping: on 140 structured worlds, `joint_multi_witness` beats `track_and_stop` (`+36.2%`), `g_optimal_design` (`+31.5%`), `xy_transductive_bai` (`+21.9%`), and `single_witness` (`+12.4%`); on 120 independent-geometry worlds, it significantly beats **all four external baselines** including `robust_pe_lin` (`+4.9%`, `+8.3 pp` cert).

5. **Full 108D Empirical Acquisition, Integrated 4-Layer Factorial Ablation & Renewal Selection** (`empirical_108d_acquisition.py`, `factorial_ablation.py`, `renewal_acquisition.py`, `scalability_benchmark.py`):
   - **Full 108D Empirical Acquisition ($\vartheta \in \mathbb{R}^{108}, \Sigma_{108}$, 45-trajectory rank-9 DAG):** `joint_multi_witness` runs in **`41.5 ms/step`** (scaling with $d=9$, not $p=108$), achieves `90.0%` cert (`0.0%` false cert), beats `max_var` (`+43.4%`), `g_optimal_design` (`+38.6%`), and `equal` (`+38.0%`), and demonstrates that diagonal self-certification falsely certifies `5.0%` of worlds at zero cost by ignoring positive cross-horizon correlations.
   - **Integrated 4-Layer Factorial Ablation (120 unified worlds, `anytime_sn`):** Removing renewal memory causes **`12.5%` false certifications** (`6.6×` regret); removing transport calibration wastes `16.5%` of budget on shifted proxies (`15.4×` vs. `full_framework`); removing joint covariance drops cert (`91.7%→86.7%`) and raises cost (`+6.0%`); removing overlapping SOCP collapses certification to **`0.0%`** (`+136.7%` cost); removing multi-witness acquisition raises cost **`+19.0%`** (`[4.8%–34.1%]`).
   - **Renewal-Aware Selection & Scalability:** 80-world `Law F1/F2` study (`0.0%` vs. `50.0%` Markov false cert; `-31.7%` to `-43.2%` cost); lossless screening to $|\mathcal{Z}|=1{,}000$ (`273×–368×` speedup, `0.0` error, $O(1)$ design runtime).

## Quickstart

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation

# Fetch 46 official FRED/OECD/BIS series (SHA-256 logged to data/raw/manifest_finance.json)
python scripts/fetch_macro_finance_data.py

# Run all 26 modules (or pass subset keys, e.g. `freq rigorous_replay archival_sens valid_108d solver_verif geom_adapt misspec`)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run_all.py

# Run all 51 unit, theorem, bug-regression, and JSON verification tests
PYTHONPATH=src pytest -q
```

## Companion Repositories & License

Resolved via environment variables in `src/fiscal_nonmarkov/paths.py` (defaulting to sibling checkouts under `$HOME`): `laffer-curve`, `bayesian-calibration`, `ai-mathphys-memdyn`, `diff-renewal-network`, `joint-root-cert`, `renewal-quantum-error`, `decentralized-market-waves`, `collective-rollout-bounds`, `clock-cert`, `temporal-matching-protection`, and `NoMaSS`.

MIT License (see [LICENSE](LICENSE)). Raw third-party data archives remain excluded from version control.
