# Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy (`fiscal_nonmarkov`)

Reproducible Python package, public FRED/OECD/BIS data fetcher, end-to-end closed-loop experimental & validation suite (19 serialized modules), 36 unit/theorem/regression tests, and SHA-256-locked JSON result archives accompanying the manuscript:

> **Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy**  
> Aurélien Pélissier (2026)

Companion LaTeX manuscript repository: [Aurelien-Pelissier/laffer-curve-followup-latex](https://github.com/Aurelien-Pelissier/laffer-curve-followup-latex)  
Full claim-to-script-to-archive map: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

## Core Computational Contributions (`v0.4.0`)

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

# Run all 19 modules (or pass subset keys, e.g. `adaptive blind_replay global_solver geometry emp108d external ablation`)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run_all.py

# Run all 36 unit, theorem, bug-regression, and JSON verification tests
PYTHONPATH=src pytest -q
```

## Companion Repositories & License

Resolved via environment variables in `src/fiscal_nonmarkov/paths.py` (defaulting to sibling checkouts under `$HOME`): `laffer-curve`, `bayesian-calibration`, `ai-mathphys-memdyn`, `diff-renewal-network`, `joint-root-cert`, `renewal-quantum-error`, `decentralized-market-waves`, `collective-rollout-bounds`, `clock-cert`, `temporal-matching-protection`, and `NoMaSS`.

MIT License (see [LICENSE](LICENSE)). Raw third-party data archives remain excluded from version control.
