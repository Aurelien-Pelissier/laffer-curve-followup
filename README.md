# Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy (`fiscal_nonmarkov`)

Reproducible Python package, public FRED/OECD/BIS data fetcher, end-to-end closed-loop experimental suite (12 serialized modules), 26 unit/theorem/regression tests, and SHA-256-locked JSON result archives accompanying the manuscript:

> **Non-Markovian and Decision-Directed Dynamics for Macroeconomic and Financial Policy**  
> Aurélien Pélissier (2026)

Companion LaTeX manuscript repository: [Aurelien-Pelissier/laffer-curve-followup-latex](https://github.com/Aurelien-Pelissier/laffer-curve-followup-latex)  
Full claim-to-script-to-archive map: [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

## Core Computational Contributions (`v0.3.0`)

1. **Principled Joint Bias-Aware Multi-Witness Optimal Acquisition & Theory** (`src/fiscal_nonmarkov/multi_witness_acquisition.py` → `results/theory_multi_witness.json`):
   - Formulates joint bias-aware multi-witness experimental design over active \textsc{SOCP} certification witnesses $\mathcal{G}_t = \{g_{1,t},\dots,g_{k,t}\}$, heterogeneous probe costs $c_e$, systematic bias envelopes $|b_e| \le \zeta_e$, and existing counts $n_{0,e}$, paired with an online proximity-weighted Cesàro KKT dual rule.
   - **Proposition A (Quasiconvexity & Rotated-SOCP Strong Duality):** Proves exact half-space quasiconvexity of $R_j(n)$ via Fenchel duality (`80/80` random biased trials verified) and variational rotated-SOCP strong duality (`CLARABEL`, median KKT gap `4.08e-6`; pure-NumPy water-filling within `1.7%`).
   - **Proposition B (Hadamard Single-Witness Inefficiency):** Explicit $k$-orthogonal-witness + Hadamard shared-probe construction proving $\Omega(k)$ cost suboptimality (`0.0%` shared spend for single-witness vs. `100.0%` for joint; exact ratios `1.74×, 3.48×, 6.96×, 13.91×` for $k=2,4,8,16$, max error `0.0`).
   - **Proposition C (Decision Bias Floor & Fenchel Lower Bound):** Characterizes uncertifiable bias regimes ($\rho^*_{\mathrm{bias}}(a^*) \ge 1$; verified `3.125 > 1` on biased proxies alone) alongside the instance-dependent acquisition cost lower bound $\mathrm{LB}_{\mathrm{inst}}(\delta)$.

2. **Renewal-Aware Temporal Evidence Selection** (`src/fiscal_nonmarkov/renewal_acquisition.py` → `results/renewal_acquisition.json`):
   - Embeds the exact `Law F1` vs. `Law F2` electoral-horizon ambiguity witness (identical on $t = 0\dots 4$, shared $\E[W]=9.0$ yr, opposite $\SFR_{20}$ signs) into an 80-world sequential evidence-selection benchmark.
   - Misspecified Markovian acquisition spends `100.0%` of budget on uninformative early probes ($h \le 4$) and commits **`100.0%` false certification on `Law F1` (`50.0%` overall, regret `0.366`)**; non-Markovian `joint_multi_witness` slashes early waste to **`4.6%`**, achieves **`100.0%` cert with `0.0%` false cert**, and saves **`43.2%` [30.2%–52.4%] vs. `equal`** and **`31.7%` [20.6%–41.5%] vs. `max_var`**.

3. **2,000-Bootstrap 108D Covariance Reconstruction, Rank-9 DAG & Scalability to $|\mathcal{Z}|=1{,}000$** (`src/fiscal_nonmarkov/joint_ucd.py`, `src/fiscal_nonmarkov/scalability_benchmark.py` → `results/pillar4_joint_ucd.json`, `results/scalability_benchmark.json`):
   - Replaces 10-draw covariance bootstrapping with **2,000 country-cluster Webb wild + 2,000 4-year moving-block bootstraps** (`eff_rank = 20.07`, `cond = 39.60`); `Rev_Neutral_Swap` wins `8/8` shrinkage variants (`Box/SOCP = 2.14×–3.49×`).
   - Builds a genuinely **rank-9 multi-horizon, multi-objective DAG** (45 trajectories × 6 roots; `Long_Capacity_Direct` `6.22×` tighter than box), verifies exact upstream `dagcert` parity (`4.9e-6`), and cuts `CD-Joint` queries by `83.0%` vs. uniform.
   - Lossless pairwise-upper-bound screening prunes `95.8%–98.6%` of rivals at $|\mathcal{Z}|=1{,}000$ with **`0.0` regret error** (`273×–368×` speedup at $d \in \{4,12\}$), while shared multi-witness design scales strictly as **$O(1)$ in $|\mathcal{Z}|$** (`34.9 ms` at $M=30$ → `34.1 ms` at $M=1{,}000$).

4. **Strictly Separated 720-World Benchmark & Retrospective Hidden-Label Archival Replay** (`src/fiscal_nonmarkov/closed_loop_benchmark.py`, `src/fiscal_nonmarkov/archival_replay.py` → `results/closed_loop_benchmark.json`, `results/archival_replay.json`):
   - Hyperparameters frozen strictly on 240 development worlds (`seeds 1000..1239`) and evaluated untouched on **480 unseen held-out worlds across 8 stress axes** (`seeds 50000..50479`) across 6 identical-menu strategies.
   - Across the 420 unseen well-specified worlds, `joint_multi_witness` achieves the highest certification rate (**`92.4%`**, **`0.00%` false cert**), beating `equal` (`+21.1%` cost / `+20.0 pp` cert), `outcome_directed` (`+18.7%` / `+9.1 pp`), `max_var` (`+16.6%` / `+11.7 pp`), and `single_witness` (`+13.3%` / `+8.1 pp`, winning 8/8 axes), while on Axis 8 misspecified Markovian acquisition commits `26.7%` false certifications (`0.0%` for non-Markovian).
   - **Real Hidden-Label Archival Replay:** On 24 hidden `AFG-16` dossiers (zero-leakage 4-fold OOF bridges), `joint_multi_witness` achieves `100%` cert, `0%` false cert, `97.5%` full-archive agreement, saving **`39.2%`** of full human coding (`+17.6%` `[11.2%–22.5%]` vs. `max_var`, `+12.7%` `[8.8%–16.0%]` vs. `equal`). On `Adler-31` (`OECD-17 → LAC-14`), replay uncovers a real **`+1.52 / +1.36 pp` cross-region transport shift** and cuts 75%-budget L2 error from `1.86` to `1.28`.

5. **Empirical Calibration, Cross-Domain Generalization & Supporting Pillars** (`ppi_design.py`, `memdyn_fiscal.py`, `micro_renewal.py`, `sovereign_meanfield.py`, `political_economy.py`, `welfare_and_monetary.py`):
   - 49-field + TF-IDF `PPI++` bridges (`-10.3%` GDP SE at $h=3$), positive-part transport-robust shrinkage $\hat{\gamma}^*_{\mathrm{rob}}$, exact discrete GFA-142 spell hazards (`+106.6` nats Gamma frailty, `+88.0` nats 2-state HMM) & IPWRA.
   - `MeanFieldDRN` sovereign tipping (`+20.05 pp` GDP safe-debt dispersion gap & hysteresis), 17-OECD 10Y bond waves (`7/7` inside $O(m)$ Boros–Prékopa sandwich, `NEX-CP` `87.5%` in 2022–23 shock), and 7-country BIS housing monetary clocks (`-27.1%` $\chi^2$).
   - Supporting modules (Supplementary Information): unconditionally stable exp-Euler `MemDyn`, 142-country legislative competing risks & chromatic Max-$K$-Cut austerity (`-33.4%` peak GDP contraction), OECD-16 coupling-LP prefix rebates (`-50.7%` cost, `0%` harm), maturity-wall echoes, and simultaneous OECD-16 FWER audits.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation

# Fetch 46 official FRED/OECD/BIS series (SHA-256 logged to data/raw/manifest_finance.json)
python scripts/fetch_macro_finance_data.py

# Run all 12 modules (or pass subset keys, e.g. `4 theory renewal replay bench scale`)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run_all.py

# Run all 26 unit, theorem, bug-regression, and JSON verification tests
PYTHONPATH=src pytest -q
```

## Companion Repositories & License

Resolved via environment variables in `src/fiscal_nonmarkov/paths.py` (defaulting to sibling checkouts under `$HOME`): `laffer-curve`, `bayesian-calibration` (`bayesiancalib`), `MemDyn` (`memdyn`), `diff-renewal-network` (`diff_renewal`), `dag-cert` (`dagcert`), `renewal-qec`, `decentralized-market-waves`, `collective-rollout-bounds`, `clock-cert`, `temporal-matching-protection`, and `NoMaSS`.

MIT License (see [LICENSE](LICENSE)). Raw third-party data archives remain excluded from version control.
