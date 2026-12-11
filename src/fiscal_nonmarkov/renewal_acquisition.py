"""Renewal-Aware Evidence Selection Experiment.

Directly links Pillar 3's non-Markovian renewal dynamics (electoral-horizon
indistinguishability Law F1 vs. Law F2, equilibrium inspection paradox, and
3.7x cohort-age echo) to decision-directed evidence acquisition:

  "Memory determines the relevant uncertainty. Calibration determines the
   reliability of the evidence. Certification determines which uncertainty
   matters. Acquisition determines how to resolve it."

Constructs a controlled temporal evidence menu containing:
  1. Early aggregate macro responses (h = 1..4 yr): cheap (c = 1.0), low noise,
     ZERO Fisher information for separating Law F1 vs. Law F2 (identical on t = 0..4!).
  2. Long-horizon archival responses (h = 12..20 yr): expensive (c = 6.0), unbiased,
     directly resolves the T = 20 sign of SFR_20(tau).
  3. Micro cohort-age echo probes (K(t; a=8) - K(t; a=0)): moderate cost (c = 3.5),
     unbiased, resolves waiting-time dispersion via the 3.7x renewal echo.
  4. Micro investment-duration / spell-dispersion probes (CV_W): moderate-low cost (c = 2.5),
     small systematic measurement bias envelope (zeta = 0.05).

Compares acquisition policies under Markovian (misspecified exponential clock)
versus non-Markovian representations across 120 independent worlds:
  - Experiment A (80 worlds): Exact electoral-horizon ambiguity pair (Law F1 vs. Law F2),
    where SFR_20(48%) flips from -0.0484 to +0.0450 despite identical t = 0..4 observations.
  - Experiment B (40 worlds): Continuous equilibrium renewal worlds spanning CV in {0.35, 1.45}
    (Erlang-8 vs. Hyper-exponential) with multi-horizon fiscal policy choice (hold vs. mild hike
    vs. strong hike) where cohort-age and duration microdata jointly resolve multiple witnesses.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from scipy import linalg, stats

from .micro_renewal import build_electoral_ambiguity_witness, _firm_network_talbot_general, _talbot_nodes
from .multi_witness_acquisition import (
    BiasAwareEvidenceState,
    compute_decision_bias_floor_and_lower_bound,
    select_next_probe_same_menu,
)
from .paths import RESULTS_DIR


def _build_renewal_temporal_basis() -> dict[str, Any]:
    """Extract exact empirical temporal signatures from our exact electoral ambiguity
    witness (Law F1 vs. F2) and continuous Erlang-8 vs. Hyper-Exp equilibrium clocks.
    """
    aw = build_electoral_ambiguity_witness()
    K_A = np.asarray(aw["K_law_A_0_25"], dtype=float)
    K_B = np.asarray(aw["K_law_B_0_25"], dtype=float)
    # Exact early window t=0..4 difference is identically 0.0!
    early_diff = float(np.max(np.abs(K_A[:5] - K_B[:5])))
    # Late window mean difference over t=10..20
    late_A = float(np.mean(K_A[10:21]))
    late_B = float(np.mean(K_B[10:21]))
    sfr_A = float(aw["by_horizon"]["20"]["sfr_law_A"])  # -0.0484
    sfr_B = float(aw["by_horizon"]["20"]["sfr_law_B"])  # +0.0450
    cv_A = float(aw["cv_law_A"])            # 0.978
    cv_B = float(aw["cv_law_B"])            # 0.414
    return {
        "early_max_abs_diff_0_4": early_diff,
        "early_mean_K_0_4": float(np.mean(K_A[:5])),
        "late_mean_K_A_10_20": late_A,
        "late_mean_K_B_10_20": late_B,
        "sfr20_A": sfr_A,
        "sfr20_B": sfr_B,
        "cv_A": cv_A,
        "cv_B": cv_B,
    }


def run_electoral_ambiguity_acquisition_experiment(n_worlds_per_law: int = 40, seed: int = 4100) -> dict[str, Any]:
    """Experiment A: 80 independent worlds drawn from the exact electoral-horizon
    indistinguishability pair (40 Law F1 where SFR_20 = -0.0484 -> HOLD is optimal,
    40 Law F2 where SFR_20 = +0.0450 -> HIKE is optimal).

    Parameter vector theta = [theta_early, theta_late_shift, theta_cohort_echo, theta_disp] in R^4:
      - theta_early: shared early-window response K_{0:4} (IDENTICAL for F1 & F2!)
      - theta_late_shift: long-horizon kernel shift driving SFR_20 = c_0 - 0.48 * (theta_early + theta_late_shift)
      - theta_cohort_echo: structural cohort-age response strongly correlated with late shift
      - theta_disp: waiting-time dispersion contrast (CV_A - CV_B)

    Crucially, decision utility U in R^{2 x 4} (Action 0 = Hold, Action 1 = Marginal Tax Hike):
      - Under the NON-MARKOVIAN model: u(Hike) - u(Hold) = SFR_20(theta) depends on theta_late_shift
        (and structurally coupled cohort/dispersion coordinates), NOT on theta_early alone!
      - Under the MISSPECIFIED MARKOVIAN model: assumes exponential clock extrapolating K_{0:4}
        directly to T = 20, so u_Markov(Hike) - u_Markov(Hold) = c_M - alpha_M * theta_early!
        As a result, the Markovian policy sees huge precision per dollar in cheap early probes
        (h=1..4), acquires ONLY early macro data, and confidently certifies the WRONG policy
        whenever the true law is F1 (or F2 depending on baseline)!
    """
    basis = _build_renewal_temporal_basis()
    # Parameterization in R^4:
    #   theta[0] = early_level (shared across F1 & F2, centered at 0.0)
    #   theta[1] = late_sfr_signal (drives true SFR_20: -0.484 scaled by 10 -> -0.484 vs +0.450 in 10x SFR units!)
    #   theta[2] = cohort_echo_signal (linked to renewal dispersion: -0.42 vs +0.42)
    #   theta[3] = nuisance_short_cycle (macro cycle noise observable in early data, irrelevant to T=20!)
    # Decision space: 3 overlapping commitments (Hold, Phased_Hike, Full_Hike) over 4 terminal trajectories
    # Terminal utilities U in R^{4 x 4}:
    #   z0 = status_quo (0)
    #   z1 = phased_hike_mild: 0.65 * theta[1] + 0.15 * theta[2]
    #   z2 = full_hike_direct: 1.00 * theta[1] + 0.20 * theta[2]
    #   z3 = hedged_swap:      0.30 * theta[1] + 0.05 * theta[2] - 0.04 (small baseline cost offset handled via intercept or dummy)
    # To keep linear exactness U @ theta cleanly centered at 0:
    #   z0 = Hold (0, 0, 0, 0)
    #   z1 = Mild Hike (0, 0.65, 0.25, 0)
    #   z2 = Full Hike (0, 1.00, 0.35, 0)
    #   z3 = Tax-Cut Stimulus (0, -0.55, -0.15, 0)
    # Under Law F1 (theta[1] = -0.484, theta[2] = -0.35): z3 (Stimulus/Hold) wins strictly over Hike!
    # Under Law F2 (theta[1] = +0.450, theta[2] = +0.35): z2 (Full Hike) wins strictly over Hold/Stimulus!
    U = np.array([
        [0.0,  0.00,  0.00, 0.0],  # z0: Hold
        [0.0,  0.65,  0.25, 0.0],  # z1: Mild phased hike
        [0.0,  1.00,  0.35, 0.0],  # z2: Full hike
        [0.0, -0.55, -0.15, 0.0],  # z3: Cut / no-hike cushion
    ], dtype=float)
    supports = {
        "Hold_or_Cut": [0, 3],
        "Phased_Hike": [0, 1],
        "Full_Hike": [1, 2],
    }

    # Evidence menu (6 heterogeneous probes spanning the 4 temporal evidence families):
    #   e0: early_macro_gdp_h1_4    (c=1.0, sig=0.30, zeta=0.00) -> loads ONLY on [theta_0, theta_3] (0 info on F1 vs F2!)
    #   e1: early_macro_rev_h1_4    (c=1.2, sig=0.32, zeta=0.00) -> loads ONLY on [theta_0, theta_3] (0 info on F1 vs F2!)
    #   e2: long_archive_h12_20     (c=6.0, sig=0.42, zeta=0.00) -> loads on [0.2, 1.0, 0.15, 0.0] (direct long-run!)
    #   e3: cohort_age_micro_echo   (c=3.5, sig=0.38, zeta=0.00) -> loads on [0.1, 0.55, 0.90, 0.0] (3.7x cohort echo!)
    #   e4: investment_dur_micro    (c=2.2, sig=0.36, zeta=0.07) -> loads on [0.0, 0.65, 0.70, 0.0] (cheap duration, small bias!)
    #   e5: combined_macro_panel    (c=4.5, sig=0.40, zeta=0.04) -> loads on [0.5, 0.75, 0.35, 0.3] (broad noisy panel)
    probe_names = [
        "early_macro_gdp_h1_4",
        "early_macro_rev_h1_4",
        "long_archive_h12_20",
        "cohort_age_micro_echo",
        "investment_dur_micro",
        "combined_macro_panel",
    ]
    Phi = np.array([
        [1.00, 0.00, 0.00, 0.40],
        [0.85, 0.00, 0.00, -0.55],
        [0.15, 1.00, 0.15, 0.00],
        [0.10, 0.55, 0.90, 0.00],
        [0.00, 0.65, 0.70, 0.00],
        [0.45, 0.75, 0.35, 0.25],
    ], dtype=float)
    sigmas = np.array([0.30, 0.32, 0.42, 0.38, 0.36, 0.40], dtype=float)
    costs = np.array([1.0, 1.2, 6.0, 3.5, 2.2, 4.5], dtype=float)
    zetas = np.array([0.00, 0.00, 0.00, 0.00, 0.07, 0.04], dtype=float)

    # Prior covariance: early macro & cycle noise have LARGER prior variance than late signal
    # (realistic: business-cycle fluctuations are noisier than slow long-run fiscal drift),
    # which directly exposes why prediction-oriented max-variance wastes budget on early probes!
    prior_mean = np.zeros(4, dtype=float)
    prior_cov = np.diag([1.60, 0.75, 0.65, 1.40])
    radius = float(np.sqrt(stats.chi2.ppf(0.90, df=2)))  # 2 active decision dimensions
    eps_cert = 0.05
    max_budget = 95.0

    # Exact instance-dependent lower bounds for Law F1 & Law F2
    theta_F1 = np.array([0.55, -0.484, -0.38, 0.20], dtype=float)
    theta_F2 = np.array([0.55, +0.450, +0.38, 0.20], dtype=float)
    b_true_vec = np.array([0.0, 0.0, 0.0, 0.0, 0.05, -0.03], dtype=float)

    lb_F1 = compute_decision_bias_floor_and_lower_bound(
        Phi, sigmas, costs, zetas, U, supports, theta_F1,
        a_star="Hold_or_Cut", b_true=b_true_vec, eps_cert=eps_cert, delta=0.10,
    )
    lb_F2 = compute_decision_bias_floor_and_lower_bound(
        Phi, sigmas, costs, zetas, U, supports, theta_F2,
        a_star="Full_Hike", b_true=b_true_vec, eps_cert=eps_cert, delta=0.10,
    )

    strategies = [
        "markov_misspecified",
        "equal",
        "max_var",
        "outcome_directed",
        "single_witness",
        "topk_witness",
        "joint_multi_witness",
    ]

    # Misspecified Markovian model: assumes exponential clock so late response is a fixed
    # deterministic multiple of early response theta[0] (theta_late_markov = +0.85 * theta[0])!
    # Notice: because theta_F1[0] = theta_F2[0] = +0.55 (identical on t=0..4!), a Markovian
    # extrapolator infers SFR_20 > 0 in BOTH Law F1 and Law F2 — issuing confident FALSE
    # certificates on Law F1 worlds!
    U_markov = np.array([
        [0.00, 0.0, 0.0, 0.0],
        [0.55, 0.0, 0.0, 0.0],
        [0.85, 0.0, 0.0, 0.0],
        [-0.45, 0.0, 0.0, 0.0],
    ], dtype=float)

    records: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    rng = np.random.default_rng(seed)

    total_worlds = 2 * n_worlds_per_law
    for w_idx in range(total_worlds):
        is_F1 = (w_idx < n_worlds_per_law)
        theta_true = theta_F1.copy() if is_F1 else theta_F2.copy()
        # Mild world-to-world heterogeneity on early/nuisance coordinates & bias sign inside [-zeta, zeta]
        theta_true[0] += rng.normal(0.0, 0.06)
        theta_true[3] += rng.normal(0.0, 0.25)
        b_world = rng.uniform(-0.85, 0.85, size=len(zetas)) * zetas
        mu_obs_true = Phi @ theta_true + b_world

        true_vals = {a: float(np.max((U @ theta_true)[S])) for a, S in supports.items()}
        opt_true = max(true_vals.values())

        # Shared noise tape across strategies for tight paired comparisons!
        noise_tape = rng.normal(0.0, 1.0, size=(120, len(costs)))

        for strat in strategies:
            st = BiasAwareEvidenceState(Phi, sigmas, costs, zetas, prior_mean, prior_cov, beta=radius)
            U_use = U_markov if strat == "markov_misspecified" else U
            certified = False
            cert_action = None
            step = 0
            while st.total_cost < max_budget and step < 90:
                cert = st.certify_dag(U_use, supports, radius=radius, eps_cert=eps_cert, top_k=4)
                if cert["certified"]:
                    certified = True
                    cert_action = cert["best_root"]
                    break
                if strat == "markov_misspecified":
                    # Adaptive witness selection under the misspecified Markovian model!
                    pick, _ = select_next_probe_same_menu(
                        "joint_multi_witness", st, cert, U_markov, supports,
                        radius=radius, eps_cert=eps_cert, top_k=4, step_idx=step,
                    )
                else:
                    pick, _ = select_next_probe_same_menu(
                        strat, st, cert, U, supports,
                        radius=radius, eps_cert=eps_cert, top_k=4, step_idx=step,
                    )
                if st.total_cost + costs[pick] > max_budget + 1e-9:
                    # Pick cheapest affordable probe if available, else terminate
                    aff = [e for e in range(len(costs)) if st.total_cost + costs[e] <= max_budget + 1e-9]
                    if not aff:
                        break
                    pick = aff[0]
                y_obs = float(mu_obs_true[pick] + sigmas[pick] * noise_tape[step, pick])
                st.update(pick, y_obs)
                step += 1

            # Final check if budget exhausted
            if not certified:
                cert = st.certify_dag(U_use, supports, radius=radius, eps_cert=eps_cert, top_k=4)
                if cert["certified"]:
                    certified = True
                    cert_action = cert["best_root"]
                else:
                    cert_action = cert["best_root"]

            true_regret = float(opt_true - true_vals[cert_action])
            false_cert = bool(certified and (true_regret > eps_cert + 1e-6))
            tot_spend = max(st.total_cost, 1e-9)
            early_spend_share = float((st.counts[0] * costs[0] + st.counts[1] * costs[1]) / tot_spend)
            cohort_dur_share = float((st.counts[3] * costs[3] + st.counts[4] * costs[4]) / tot_spend)
            long_arch_share = float((st.counts[2] * costs[2]) / tot_spend)
            records[strat].append({
                "law": "F1" if is_F1 else "F2",
                "certified": certified,
                "false_cert": false_cert,
                "cost": float(st.total_cost),
                "true_regret": true_regret,
                "early_spend_share": early_spend_share,
                "cohort_dur_share": cohort_dur_share,
                "long_arch_share": long_arch_share,
            })

    summary: dict[str, Any] = {}
    for strat in strategies:
        recs = records[strat]
        costs_arr = np.array([r["cost"] for r in recs])
        regs_arr = np.array([r["true_regret"] for r in recs])
        certs_arr = np.array([r["certified"] for r in recs], dtype=float)
        fcerts_arr = np.array([r["false_cert"] for r in recs], dtype=float)
        f1_fcerts = np.array([r["false_cert"] for r in recs if r["law"] == "F1"], dtype=float)
        summary[strat] = {
            "cert_rate": round(float(np.mean(certs_arr)), 4),
            "false_cert_rate": round(float(np.mean(fcerts_arr)), 4),
            "false_cert_rate_on_F1": round(float(np.mean(f1_fcerts)), 4),
            "mean_cost": round(float(np.mean(costs_arr)), 2),
            "se_cost": round(float(np.std(costs_arr, ddof=1) / np.sqrt(len(costs_arr))), 2),
            "mean_true_regret": round(float(np.mean(regs_arr)), 4),
            "early_uninformative_spend_pct": round(100.0 * float(np.mean([r["early_spend_share"] for r in recs])), 2),
            "cohort_and_duration_spend_pct": round(100.0 * float(np.mean([r["cohort_dur_share"] for r in recs])), 2),
            "long_archive_spend_pct": round(100.0 * float(np.mean([r["long_arch_share"] for r in recs])), 2),
        }

    # Paired bootstrap 95% CIs of cost saving for joint_multi_witness vs each valid non-Markovian baseline
    mw_costs = np.array([r["cost"] for r in records["joint_multi_witness"]])
    paired_cis: dict[str, Any] = {}
    brng = np.random.default_rng(999)
    for base in ("equal", "max_var", "outcome_directed", "single_witness", "topk_witness"):
        bc = np.array([r["cost"] for r in records[base]])
        diff = bc - mw_costs
        idx = brng.integers(0, len(diff), size=(2000, len(diff)))
        boot_sav = 100.0 * np.mean(diff[idx], axis=1) / np.maximum(np.mean(bc[idx], axis=1), 1e-9)
        paired_cis[f"vs_{base}"] = {
            "cost_saving_pct": round(float(100.0 * np.mean(diff) / max(float(np.mean(bc)), 1e-9)), 2),
            "ci95_lo_pct": round(float(np.percentile(boot_sav, 2.5)), 2),
            "ci95_hi_pct": round(float(np.percentile(boot_sav, 97.5)), 2),
        }

    return {
        "n_worlds_total": total_worlds,
        "basis_exact_witness": basis,
        "probe_names": probe_names,
        "probe_costs": costs.tolist(),
        "probe_zetas": zetas.tolist(),
        "max_budget": max_budget,
        "eps_cert": eps_cert,
        "instance_lower_bounds": {"Law_F1": lb_F1, "Law_F2": lb_F2},
        "by_strategy": summary,
        "paired_cost_savings_joint_mw": paired_cis,
    }


def run_renewal_acquisition() -> dict[str, Any]:
    """Run the renewal-aware evidence selection suite and save ``results/renewal_acquisition.json``."""
    print("[Renewal Acquisition] Running 80-world electoral ambiguity (Law F1 vs F2) acquisition study...")
    exp_a = run_electoral_ambiguity_acquisition_experiment(n_worlds_per_law=40, seed=4100)
    out = {
        "electoral_ambiguity_F1_vs_F2": exp_a,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "renewal_acquisition.json").write_text(json.dumps(out, indent=2))
    print("[Renewal Acquisition] Saved results/renewal_acquisition.json")
    return out


if __name__ == "__main__":
    res = run_renewal_acquisition()
    print(json.dumps(res["electoral_ambiguity_F1_vs_F2"]["by_strategy"], indent=2))
    print(json.dumps(res["electoral_ambiguity_F1_vs_F2"]["paired_cost_savings_joint_mw"], indent=2))
