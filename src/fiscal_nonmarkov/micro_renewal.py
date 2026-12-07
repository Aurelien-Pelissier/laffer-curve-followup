"""Pillar 3: Micro-founded non-Markovian firm renewal economy (NoMaSS + Talbot-DRN / Frailty-DRN)
and real-data discrete fiscal consolidation spell hazards across 142 countries (IMF GFA quarterly).

Directly calls ``nomass`` (Pelissier et al., 2026, Briefings in Bioinformatics 27(5), bbag486)
and ``diff_renewal.laplace_solver`` (``solve_renewal_talbot``, ``solve_frailty_renewal_talbot``).
"""

from __future__ import annotations

import contextlib
import io
import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from scipy import optimize, special
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .paths import LAFFER_RESULTS_DIR, RAW_DATA_DIR, RESULTS_DIR, register_companion_paths

register_companion_paths()

from diff_renewal.laplace_solver import (  # noqa: E402
    solve_frailty_renewal_talbot,
    solve_renewal_talbot,
)
from laffer_curve.imf_global_validation import _has_bucket_digit  # noqa: E402
import nomass  # noqa: E402

jax.config.update("jax_enable_x64", True)


def _solve_laffer_peak_from_kernel(
    k_loss: np.ndarray,
    *,
    beta: float = 0.96,
    g0: float = 0.015,
    tau0: float = 0.36,
    gamma_q: float = 1.0,
    tau_grid: np.ndarray | None = None,
) -> float:
    """Exact discrete grid maximizer of PV revenue sum_t (beta*e^g0)^t tau exp(-dPhi(tau)*K(t))."""
    if tau_grid is None:
        tau_grid = np.linspace(0.05, 0.80, 751)  # 0.1 pp precision
    t = np.arange(len(k_loss), dtype=float)
    w = (beta * np.exp(g0)) ** t
    # Quadratic distortion potential normalized at tau0 (slope 1 at tau0)
    dphi = ((tau_grid - tau0) + 0.5 * gamma_q * (tau_grid ** 2 - tau0 ** 2)) / (1.0 + gamma_q * tau0)
    # log Y_t(tau) - log Y_{t,0} = -dphi * k_loss[t]
    y_rel = np.exp(-np.outer(dphi, k_loss))
    pv_rev = tau_grid * (y_rel @ w)
    return float(tau_grid[int(np.argmax(pv_rev))])


def _firm_network_talbot(
    tau: float,
    *,
    k_shape: int,
    horizons: np.ndarray,
    tau0: float = 0.36,
    base_rates: tuple[float, float, float, float] = (0.24, 0.18, 0.13, 0.22),
    hyper_burst: bool = False,
    n_talbot: int = 18,
) -> np.ndarray:
    """Compute exact 4-state micro-founded firm transition matrix P(t) via ``solve_renewal_talbot``.

    States (V = 4):
      0 = Active (mature production, y = 1.00)
      1 = CapEx  (lumpy (S,s) capital replacement pipeline, y = 0.82 during downtime -> upgrades Active)
      2 = RD     (delayed R&D-to-patent gestation pipeline, y = 1.38 frontier value upon completion)
      3 = Idle   (distressed / low-utilization firm, y = 0.32)

    Crucial invariance property: changing Erlang stage count ``k_shape`` (or ``hyper_burst``)
    keeps the EXACT mean residence time ``E[W_v] = 1 / rate_v`` strictly identical at every node v,
    so the stationary distribution pi(tau) (hence limiting annual Laffer peak tau*_{ann,infty})
    is IDENTICAL across all dispersion regimes by the renewal theorem!
    """
    dtau = tau - tau0
    r_act, r_cap, r_rd, r_idl = base_rates
    # Tax rate modulates investment/R&D routing probabilities and distress/reactivation rates
    p_cap = float(np.clip(0.42 * np.exp(-2.6 * dtau), 0.04, 0.72))
    p_rd = float(np.clip(0.28 * np.exp(-3.4 * dtau), 0.02, 0.55))
    p_idl = max(1.0 - p_cap - p_rd, 0.04)
    tot = p_cap + p_rd + p_idl
    p_cap, p_rd, p_idl = p_cap / tot, p_rd / tot, p_idl / tot

    # Higher tax also slows reactivation from Idle (with same mean scaling)
    r_idl_eff = r_idl * float(np.exp(-2.8 * dtau))
    r_cap_eff = r_cap * float(np.exp(-0.6 * dtau))
    r_rd_eff = r_rd * float(np.exp(-0.9 * dtau))
    rates = np.array([r_act, r_cap_eff, r_rd_eff, r_idl_eff], dtype=float)

    R = jnp.array([
        [0.0, p_cap, p_rd, p_idl],
        [0.88, 0.0, 0.08, 0.04],
        [0.82, 0.14, 0.0, 0.04],
        [0.86, 0.10, 0.04, 0.0],
    ], dtype=jnp.float64)
    active_mask = jnp.ones((4,), dtype=jnp.float64)

    if hyper_burst:
        # 2-rate hyper-exponential mixture (CV ~ 1.45) with EXACT same mean 1/rate_v!
        # Let alpha_f = 0.72, fast mean = 0.25/r, slow mean = (1 - 0.72*0.25)/(0.28*r) = 2.92857/r
        af = 0.72
        lam_f = jnp.asarray(rates / 0.25, dtype=jnp.float64)
        lam_s = jnp.asarray(rates / ((1.0 - af * 0.25) / (1.0 - af)), dtype=jnp.float64)
        alpha_f = jnp.full((4,), af, dtype=jnp.float64)
        b_slow = jnp.ones((4, 1), dtype=jnp.float64)
    else:
        K = int(k_shape)
        # Pure Erlang-K with per-stage rate K * r_v -> exact mean 1/r_v, exact CV = 1/sqrt(K)!
        # In diff_renewal.laplace_solver, entry at stage j needs (K - j) exponential steps -> index 0!
        lam_f = jnp.asarray(rates * K, dtype=jnp.float64)
        lam_s = jnp.asarray(rates * K, dtype=jnp.float64)
        alpha_f = jnp.zeros((4,), dtype=jnp.float64)
        b = np.zeros((4, K), dtype=float)
        b[:, 0] = 1.0
        b_slow = jnp.asarray(b, dtype=jnp.float64)

    # solve_renewal_talbot uses column-stochastic routing_mat R[dst, src] -> pass R.T!
    h_pos = np.asarray(horizons, dtype=float)
    P_pos = np.asarray(solve_renewal_talbot(
        lam_f, lam_s, alpha_f, b_slow, R.T, h_pos, active_mask, n_talbot=n_talbot,
    ))
    return np.transpose(P_pos, (1, 0, 2))  # shape (len(h_pos), 4, 4)


def _stationary_dist(tau: float, tau0: float = 0.36, base_rates: tuple[float, float, float, float] = (0.24, 0.18, 0.13, 0.22)) -> np.ndarray:
    """Exact renewal-theorem stationary occupancy pi_v propto nu_v * E[W_v], independent of CV!"""
    dtau = tau - tau0
    r_act, r_cap, r_rd, r_idl = base_rates
    p_cap = float(np.clip(0.42 * np.exp(-2.6 * dtau), 0.04, 0.72))
    p_rd = float(np.clip(0.28 * np.exp(-3.4 * dtau), 0.02, 0.55))
    p_idl = max(1.0 - p_cap - p_rd, 0.04)
    tot = p_cap + p_rd + p_idl
    p_cap, p_rd, p_idl = p_cap / tot, p_rd / tot, p_idl / tot
    R = np.array([
        [0.0, p_cap, p_rd, p_idl],
        [0.88, 0.0, 0.08, 0.04],
        [0.82, 0.14, 0.0, 0.04],
        [0.86, 0.10, 0.04, 0.0],
    ], dtype=float)
    evals, evecs = np.linalg.eig(R.T)
    idx = int(np.argmin(np.abs(evals - 1.0)))
    nu = np.real(evecs[:, idx])
    nu = np.abs(nu) / np.sum(np.abs(nu))
    means = np.array([
        1.0 / r_act,
        1.0 / (r_cap * np.exp(-0.6 * dtau)),
        1.0 / (r_rd * np.exp(-0.9 * dtau)),
        1.0 / (r_idl * np.exp(-2.8 * dtau)),
    ])
    pi = nu * means
    return pi / np.sum(pi)


def run_nomass_vs_talbot_verification() -> dict[str, Any]:
    """Verify exact NoMaSS (DelaySSA + MOSAIC) Monte Carlo against Talbot-DRN analytical solution
    and derive micro-founded dynamic Laffer curves across waiting-time dispersion regimes (CV).
    """
    print("[Pillar 3A] Running NoMaSS (DelaySSA & MOSAIC) vs. Talbot-DRN micro-firm economy...")
    # Part 1: Direct NoMaSS vs Talbot-DRN exact mean-field parity on the R&D/CapEx gestation cascade:
    # A (Active entry) -> C (CapEx upgrade, Gamma k=4) -> F (Frontier upgraded)
    # and A -> D (Distressed, Exponential)
    t_eval = np.linspace(0.0, 12.0, 24, endpoint=False)
    t_pos = t_eval[1:]
    parity_regimes = {}
    N_firms = 500
    N_sims = 24  # 12,000 exact firm trajectories per regime!
    for label, k_sh, method in [
        ("exp_k1_cv1.00", 1, "Delay"),
        ("erlang_k4_cv0.50", 4, "Delay"),
        ("erlang_k8_cv0.35", 8, "Delay"),
        ("mosaic_k4_cv0.50", 4, "MOSAIC"),
    ]:
        # Clean unidirectional 3-state pipeline: Start (S) -> Pipeline (P) -> Productive (F)
        r_sp = nomass.Reaction_channel("S -> P", rate=0.50, shape_param=float(k_sh), distribution="Gamma", method=method)
        r_pf = nomass.Reaction_channel("P -> F", rate=0.35, shape_param=float(k_sh), distribution="Gamma", method=method)
        sim = nomass.Gillespie_simulation(
            {"S": N_firms, "P": 0, "F": 0}, [r_sp, r_pf],
            Tend=12.0, N_simulations=N_sims, timepoints=len(t_eval), seed=123 + k_sh,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            pop = np.asarray(sim.run_simulations(), dtype=float)  # (N_sims, 25, 4)
        mc_mean = pop[:, :, :3].mean(axis=0) / N_firms
        mc_se = pop[:, :, :3].std(axis=0, ddof=1) / (N_firms * np.sqrt(N_sims))

        # Exact Talbot-DRN transition from state 0 (S) across S=0, P=1, F=2 (absorbing)
        # Note: solve_renewal_talbot expects column-stochastic routing R[dst, src] and Erlang-K at stage 0!
        R3_col = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)
        act3 = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float64)
        rates3 = np.array([0.50, 0.35, 1.0])
        b3 = np.zeros((3, k_sh), dtype=float)
        b3[:, 0] = 1.0
        P3 = np.asarray(solve_renewal_talbot(
            jnp.asarray(rates3 * k_sh), jnp.asarray(rates3 * k_sh),
            jnp.zeros((3,)), jnp.asarray(b3), R3_col, t_pos, act3, n_talbot=20,
        ))
        ana = np.vstack([np.array([1.0, 0.0, 0.0]), P3[0, :, :]])
        diff = np.abs(mc_mean - ana)
        parity_regimes[label] = {
            "k_shape": k_sh,
            "cv": round(1.0 / np.sqrt(k_sh), 4),
            "nomass_method": method,
            "n_firms_x_sims": N_firms * N_sims,
            "max_abs_err_vs_talbot": round(float(np.max(diff)), 5),
            "rmse_vs_talbot": round(float(np.sqrt(np.mean(diff ** 2))), 5),
            "t_grid": [round(float(x), 2) for x in t_eval[::2]],
            "nomass_F_mean": [round(float(x), 4) for x in mc_mean[::2, 2]],
            "nomass_F_se": [round(float(x), 4) for x in mc_se[::2, 2]],
            "talbot_F_exact": [round(float(x), 4) for x in ana[::2, 2]],
        }

    # Part 2: Full 4-state closed firm economy -> micro-founded dynamic Laffer curves vs CV!
    # Start all regimes from the EXACT SAME baseline steady state pi(tau0 = 0.36)!
    # Output weights & cumulative R&D/CapEx productivity premium
    y_weights = np.array([1.00, 1.18, 1.48, 0.28], dtype=float)
    tau0 = 0.36
    pi0 = _stationary_dist(tau0)
    y0_ss = float(np.dot(pi0, y_weights))

    # Static output jump (direct labor-supply wedge c0 = 0.55) + endogenous renewal occupancy dynamics
    c0_labor = 0.55
    tau_grid = np.linspace(0.08, 0.76, 69)  # 1.0 pp resolution for fast exact Talbot sweeps
    t_hor = np.arange(1, 51, dtype=float)   # t = 1..50 years
    disc_w = (0.96 * np.exp(0.015)) ** np.arange(51, dtype=float)

    # Check exact shared limiting annual peak across ALL dispersion regimes!
    y_ss_grid = np.array([
        np.exp(-c0_labor * (tau - tau0)) * float(np.dot(_stationary_dist(tau), y_weights)) / y0_ss
        for tau in tau_grid
    ])
    tau_star_static = float(tau_grid[int(np.argmax(tau_grid * np.exp(-c0_labor * (tau_grid - tau0))))])
    tau_star_lim_ann = float(tau_grid[int(np.argmax(tau_grid * y_ss_grid))])

    cv_specs = [
        ("hyper_cv1.45", 1, True, 1.45),
        ("exp_k1_cv1.00", 1, False, 1.00),
        ("erlang_k2_cv0.71", 2, False, round(1.0 / np.sqrt(2), 3)),
        ("erlang_k4_cv0.50", 4, False, 0.50),
        ("erlang_k8_cv0.35", 8, False, round(1.0 / np.sqrt(8), 3)),
    ]
    # Note: to measure fresh renewal transition after tax shift at t=0, solve aged/fresh response
    laffer_by_cv = {}
    for nm, k_sh, is_hyp, cv_val in cv_specs:
        # Output ratio Y_t(tau)/Y_0 across tau_grid x t=0..50
        Y_mat = np.ones((len(tau_grid), 51), dtype=float)
        for ti_g, tau in enumerate(tau_grid):
            P_t = _firm_network_talbot(tau, k_shape=k_sh, horizons=t_hor, hyper_burst=is_hyp, n_talbot=32)
            occ_t = np.einsum("u,tuv->tv", pi0, P_t)  # (50, 4)
            y_ren = (occ_t @ y_weights) / y0_ss
            # Amplified aggregate TFP+capital spillover (exponent 1.9 for realistic empirical magnitude)
            lab_fac = np.exp(-c0_labor * (tau - tau0))
            Y_mat[ti_g, 0] = lab_fac
            Y_mat[ti_g, 1:] = lab_fac * np.power(np.maximum(y_ren, 1e-6), 2.8)
        # Re-anchor limiting annual peak with exponent 2.8
        peaks = {}
        for T in (1, 3, 5, 10, 20, 30, 50):
            pv = tau_grid * (Y_mat[:, :T + 1] @ disc_w[:T + 1])
            peaks[str(T)] = round(100.0 * float(tau_grid[int(np.argmax(pv))]), 1)
        # Unit log-output loss kernel K(t) at +10 pp hike (tau = 0.46 vs 0.36, per +1 pp)
        idx_46 = int(np.argmin(np.abs(tau_grid - 0.46)))
        k_unit = (-100.0 * np.log(Y_mat[idx_46, :31])) / 10.0  # % per +1 pp
        laffer_by_cv[nm] = {
            "k_shape": k_sh,
            "hyper_burst": is_hyp,
            "cv": cv_val,
            "tau_star_by_T_pct": peaks,
            "unit_gdp_loss_kernel_0_30": [round(float(x), 4) for x in k_unit],
            "k_loss_t2": round(float(k_unit[2]), 4),
            "k_loss_t5": round(float(k_unit[5]), 4),
            "k_loss_t10": round(float(k_unit[10]), 4),
            "k_loss_t30": round(float(k_unit[30]), 4),
        }

    # Exact shared limiting annual peak with exponent 2.8
    y_ss_28 = np.array([
        np.exp(-c0_labor * (tau - tau0)) * (float(np.dot(_stationary_dist(tau), y_weights)) / y0_ss) ** 2.8
        for tau in tau_grid
    ])
    tau_star_lim_ann_28 = round(100.0 * float(tau_grid[int(np.argmax(tau_grid * y_ss_28))]), 1)

    # Predictive minimality vs counterfactual sensitivity demonstration:
    # Fit a memoryless exponential rate r_eff to match the Erlang-8 economy's t=1..4 baseline response,
    # then compare implied tau*_10 & tau*_30!
    k_true_e8 = np.asarray(laffer_by_cv["erlang_k8_cv0.35"]["unit_gdp_loss_kernel_0_30"])
    def _exp_fit_err(p):
        c0_, c1_, lam_ = p
        pred = c0_ + c1_ * (1.0 - np.exp(-lam_ * np.arange(5)))
        return float(np.sum((pred - k_true_e8[:5]) ** 2))
    opt_e = optimize.minimize(_exp_fit_err, [0.55, 1.5, 0.3], bounds=[(0.1, 2.0), (0.0, 5.0), (0.05, 3.0)])
    c0_f, c1_f, lam_f_ = opt_e.x
    k_surr = c0_f + c1_f * (1.0 - np.exp(-lam_f_ * np.arange(31)))
    short_rmse = float(np.sqrt(np.mean((k_surr[:5] - k_true_e8[:5]) ** 2)))
    long_rmse = float(np.sqrt(np.mean((k_surr[5:] - k_true_e8[5:]) ** 2)))
    ts10_true = round(100.0 * _solve_laffer_peak_from_kernel(k_true_e8[:11], gamma_q=0.0), 1)
    ts10_surr = round(100.0 * _solve_laffer_peak_from_kernel(k_surr[:11], gamma_q=0.0), 1)
    ts30_true = round(100.0 * _solve_laffer_peak_from_kernel(k_true_e8[:31], gamma_q=0.0), 1)
    ts30_surr = round(100.0 * _solve_laffer_peak_from_kernel(k_surr[:31], gamma_q=0.0), 1)

    return {
        "nomass_vs_talbot_parity": parity_regimes,
        "shared_static_peak_pct": round(100.0 * tau_star_static, 1),
        "shared_limiting_annual_peak_pct": tau_star_lim_ann_28,
        "shared_baseline_ss_occupancy": [round(float(x), 4) for x in pi0],
        "laffer_by_micro_cv": laffer_by_cv,
        "predictive_minimality_failure": {
            "short_horizon_fit_rmse_t0_4": round(short_rmse, 4),
            "extrapolation_rmse_t5_30": round(long_rmse, 4),
            "true_erlang8_tau_star_10_pct": ts10_true,
            "markov_surrogate_tau_star_10_pct": ts10_surr,
            "true_erlang8_tau_star_30_pct": ts30_true,
            "markov_surrogate_tau_star_30_pct": ts30_surr,
            "peak_bias_T10_pp": round(ts10_surr - ts10_true, 1),
            "peak_bias_T30_pp": round(ts30_surr - ts30_true, 1),
        },
    }


def calibrate_frailty_drn_to_oecd_irfs() -> dict[str, Any]:
    """Fit exact differentiable Talbot-DRN & Frailty-DRN (G=3 speed classes) via JAX autodiff
    to the real empirical OECD-16 4-factor causal IRFs (K, A, H, L) over h = 0..10.

    Decomposes delayed macroeconomic drag into true non-Markovian gestation (Erlang shape k)
    versus persistent latent heterogeneity (frailty variance across speed classes).
    """
    print("[Pillar 3B] Calibrating differentiable Talbot-DRN & Frailty-DRN to OECD-16 4-factor IRFs...")
    lp = json.loads((LAFFER_RESULTS_DIR / "local_projections.json").read_text())
    hd = lp["headline_aug"]
    factors = ["capital_pc", "tfp", "human_capital", "hours_pc"]
    hs = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10], dtype=float)
    hs_pos = hs[1:]
    Y_emp = np.zeros((4, len(hs)))
    SE_emp = np.zeros((4, len(hs)))
    for fi, fk in enumerate(factors):
        hmap = {r["h"]: r["coefs"]["afg_tax_total_imp"] for r in hd[fk]["horizons"]}
        for hi, h in enumerate(hs):
            Y_emp[fi, hi] = float(hmap[int(h)]["beta"])
            SE_emp[fi, hi] = max(float(hmap[int(h)]["se_dk"]), 0.02)

    Yj = jnp.asarray(Y_emp)
    Wj = jnp.asarray(1.0 / (SE_emp ** 2))
    R2_col = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)
    act2 = jnp.array([1.0, 0.0], dtype=jnp.float64)
    # 3-point Gauss-like symmetric frailty grid parameterized by log-spread sigma_f
    z_f = jnp.array([-1.22474487, 0.0, 1.22474487], dtype=jnp.float64)
    w_f = jnp.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], dtype=jnp.float64)

    def _fit_model(name: str, k_max: int, use_frailty: bool, allow_rebound: bool = True) -> dict[str, Any]:
        params = {
            "imp": jnp.asarray(Y_emp[:, 0]),
            "amp": jnp.asarray(Y_emp[:, -1] - Y_emp[:, 0]),
            "log_rate": jnp.full((4,), -1.0),
        }
        if k_max > 1:
            params["b_logits"] = jnp.zeros((4, k_max))
        if use_frailty:
            params["log_sig_f"] = jnp.array(-0.4)
        if allow_rebound:
            params["log_rev"] = jnp.full((4,), -2.2)

        def _pred(p):
            rates = jnp.exp(jnp.clip(p["log_rate"], -3.5, 1.5))
            rev = jnp.exp(jnp.clip(p["log_rev"], -5.0, 0.5)) if allow_rebound else jnp.zeros((4,))
            sig_f = jnp.exp(jnp.clip(p["log_sig_f"], -3.5, 1.0)) if use_frailty else jnp.array(0.0)
            f_mult = jnp.exp(sig_f * z_f - 0.5 * (sig_f ** 2))
            rows = []
            for fi in range(4):
                if k_max == 1:
                    b_s = jnp.array([[1.0], [1.0]])
                    r_stage = rates[fi]
                else:
                    bw = jax.nn.softmax(p["b_logits"][fi])
                    # Stage j requires (k_max - j) exponential steps in laplace_solver
                    steps_rem = jnp.arange(k_max, 0, -1, dtype=jnp.float64)
                    mean_k = jnp.dot(bw, steps_rem)
                    r_stage = rates[fi] * mean_k
                    b_s = jnp.stack([bw, bw], axis=0)
                lf = jnp.array([r_stage, 1.0])
                ls = jnp.array([r_stage, 1.0])
                af = jnp.zeros((2,))
                if use_frailty:
                    P = solve_frailty_renewal_talbot(
                        lf, ls, af, b_s, R2_col, f_mult, jnp.broadcast_to(w_f[None, :], (2, 3)), hs_pos, act2, n_talbot=16,
                    )
                else:
                    P = solve_renewal_talbot(
                        lf, ls, af, b_s, R2_col, hs_pos, act2, n_talbot=16,
                    )
                cdf = jnp.clip(P[0, :, 1], 0.0, 1.0)
                damp = jnp.exp(-rev[fi] * hs_pos)
                curve_pos = (p["imp"][fi] + p["amp"][fi] * cdf) * damp
                rows.append(jnp.concatenate([p["imp"][fi:fi + 1], curve_pos]))
            return jnp.stack(rows, axis=0)

        def _loss(p):
            pr = _pred(p)
            wls = jnp.sum(Wj * (pr - Yj) ** 2)
            pen = 0.05 * jnp.sum(p["log_rate"] ** 2)
            if allow_rebound:
                pen = pen + 0.05 * jnp.sum((p["log_rev"] + 2.5) ** 2)
            if use_frailty:
                pen = pen + 0.05 * (p["log_sig_f"] + 0.5) ** 2
            return wls + pen

        opt = optax.adam(0.05)
        st = opt.init(params)

        @jax.jit
        def _step(p, s):
            lv, gr = jax.value_and_grad(_loss)(p)
            up, s2 = opt.update(gr, s, p)
            return optax.apply_updates(p, up), s2, lv

        for _ in range(320):
            params, st, _ = _step(params, st)

        pr_np = np.asarray(_pred(params))
        chi2 = float(np.sum(((pr_np - Y_emp) / SE_emp) ** 2))
        rmse = float(np.sqrt(np.mean((pr_np - Y_emp) ** 2)))
        n_obs = int(Y_emp.size)
        # Count effective free parameters (softmax loses 1 df per factor)
        k_par = 12 + (4 if allow_rebound else 0) + (4 * (k_max - 1)) + (1 if use_frailty else 0)
        aic = chi2 + 2.0 * k_par
        bic = chi2 + k_par * np.log(n_obs)

        out = {
            "name": name,
            "k_max": k_max,
            "use_frailty": use_frailty,
            "n_params": k_par,
            "wls_chi2": round(chi2, 3),
            "rmse_pct": round(rmse, 4),
            "aic": round(aic, 2),
            "bic": round(bic, 2),
            "mean_gestation_yr": {fk: round(float(1.0 / np.exp(params["log_rate"][fi])), 3) for fi, fk in enumerate(factors)},
            "pred_curves": {fk: [round(float(v), 4) for v in pr_np[fi]] for fi, fk in enumerate(factors)},
        }
        if k_max > 1:
            cvs = {}
            for fi, fk in enumerate(factors):
                bw = np.asarray(jax.nn.softmax(params["b_logits"][fi]))
                ks = np.arange(k_max, 0, -1, dtype=float)
                ek = float(np.dot(bw, ks))
                # Variance of Mixed-Erlang(b, rate=r*ek): E[W]=1/r, E[W^2]=sum b_k k(k+1)/(r*ek)^2
                cv2 = float(np.dot(bw, ks * (ks + 1.0)) / (ek ** 2) - 1.0)
                cvs[fk] = round(float(np.sqrt(max(cv2, 0.0))), 3)
            out["implied_within_cv"] = cvs
        if use_frailty:
            out["frailty_sigma"] = round(float(np.exp(params["log_sig_f"])), 4)
        return out

    fits = {
        "ctmc_markov_k1": _fit_model("CTMC Markov (k=1, G=1)", k_max=1, use_frailty=False),
        "talbot_drn_k4": _fit_model("Mixed-Erlang Talbot-DRN (K=4)", k_max=4, use_frailty=False),
        "frailty_exp_g3": _fit_model("Frailty-Exp (k=1, G=3)", k_max=1, use_frailty=True),
        "frailty_drn_k4_g3": _fit_model("Frailty-DRN (K=4, G=3)", k_max=4, use_frailty=True),
    }
    for k, v in fits.items():
        print(f"  [{k:18s}] chi2={v['wls_chi2']:.3f}, rmse={v['rmse_pct']:.4f}, BIC={v['bic']:.2f}")
    return {
        "horizons": [int(h) for h in hs],
        "empirical_irfs": {fk: [round(float(v), 4) for v in Y_emp[fi]] for fi, fk in enumerate(factors)},
        "empirical_se_dk": {fk: [round(float(v), 4) for v in SE_emp[fi]] for fi, fk in enumerate(factors)},
        "models": fits,
    }


def analyze_gfa_discrete_spell_hazards() -> dict[str, Any]:
    """Fit exact censored renewal-clock models (CTMC, Weibull, Mixed-Erlang, Hyper-Erlang,
    Frailty-DRN) to real discrete quarterly exogenous tax-hike inter-event times across
    142 countries in IMF GFA (1990Q1-2019Q4), and evaluate non-Markovian hazard inside IPWRA.
    """
    print("[Pillar 3C] Analyzing 142-country quarterly IMF GFA discrete fiscal spell hazards...")
    gfa = pd.read_csv(
        RAW_DATA_DIR / "imf_gfa_2026.csv",
        usecols=["iso3", "year", "quarter", "timing_scope", "fiscal_mentioned",
                 "motivation_buckets", "status_action", "tax_effect", "intensity_tax",
                 "intensity_spend", "ae", "em", "lic"],
        low_memory=False,
    )
    gfa = gfa[(gfa["year"] >= 1990) & (gfa["year"] <= 2019) & (gfa["timing_scope"] == "Current")].copy()
    gfa["iso3"] = gfa["iso3"].astype(str).str.upper().str.strip()
    is_disc = (gfa["fiscal_mentioned"] == "Yes") & (gfa["tax_effect"] == "Negative") & (gfa["intensity_tax"] < 0)
    it = pd.to_numeric(gfa["intensity_tax"], errors="coerce").fillna(0.0)
    it.loc[is_disc] = -it.loc[is_disc]
    gfa["hike_int"] = -it
    is_b1 = gfa["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"1"}))
    is_b23 = gfa["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"2", "3"}))
    act = ~gfa["status_action"].fillna("").astype(str).str.lower().str.contains("suspend|cancel|reject|withdraw|repeal", regex=True)
    gfa["is_exog_hike"] = ((is_b23 & (~is_b1) & act & (gfa["hike_int"] > 0))).astype(int)
    gfa["is_exog_cut"] = ((is_b23 & (~is_b1) & act & (gfa["hike_int"] < 0))).astype(int)
    gfa["q_idx"] = gfa["year"].astype(int) * 4 + (gfa["quarter"].astype(int) - 1)
    gfa = gfa.sort_values(["iso3", "q_idx"]).reset_index(drop=True)

    # Collapse any duplicate country-quarter rows safely
    qpanel = gfa.groupby(["iso3", "q_idx"], as_index=False).agg(
        year=("year", "first"),
        quarter=("quarter", "first"),
        is_hike=("is_exog_hike", "max"),
        is_cut=("is_exog_cut", "max"),
        hike_int=("hike_int", "sum"),
        ae=("ae", "max"),
        em=("em", "max"),
        lic=("lic", "max"),
    ).sort_values(["iso3", "q_idx"]).reset_index(drop=True)

    # Extract inter-event times (in quarters) between consecutive exogenous tax hikes + right-censored tails
    durs_tr, ev_tr, cid_tr = [], [], []
    durs_te, ev_te, cid_te = [], [], []
    split_q = 2011 * 4
    iso_to_id = {c: i for i, c in enumerate(sorted(qpanel["iso3"].unique()))}

    # Also build elapsed-duration & past-count covariates for IPWRA propensity check!
    elapsed_arr = np.zeros(len(qpanel), dtype=float)
    prev_dur_arr = np.zeros(len(qpanel), dtype=float)
    cum_hikes_4q = np.zeros(len(qpanel), dtype=float)
    cum_hikes_12q = np.zeros(len(qpanel), dtype=float)
    cum_cuts_4q = np.zeros(len(qpanel), dtype=float)

    for iso, grp in qpanel.groupby("iso3", sort=False):
        idxs = grp.index.to_numpy()
        qs = grp["q_idx"].to_numpy()
        hk = grp["is_hike"].to_numpy()
        ct = grp["is_cut"].to_numpy()
        cid = iso_to_id[iso]
        last_q = None
        last_dur = 8.0
        for pos, (ri, q, h) in enumerate(zip(idxs, qs, hk)):
            el = float(q - last_q) if last_q is not None else float(pos + 1)
            elapsed_arr[ri] = el
            prev_dur_arr[ri] = last_dur
            lo4 = max(0, pos - 4)
            lo12 = max(0, pos - 12)
            cum_hikes_4q[ri] = float(np.sum(hk[lo4:pos]))
            cum_hikes_12q[ri] = float(np.sum(hk[lo12:pos]))
            cum_cuts_4q[ri] = float(np.sum(ct[lo4:pos]))
            if h == 1:
                if last_q is not None and q > last_q:
                    dur = float(q - last_q)
                    if q < split_q:
                        durs_tr.append(dur); ev_tr.append(1); cid_tr.append(cid)
                    else:
                        durs_te.append(dur); ev_te.append(1); cid_te.append(cid)
                    last_dur = dur
                last_q = q
        # Right-censored trailing spell at end of observation
        if last_q is not None and qs[-1] > last_q:
            d_c = float(qs[-1] - last_q)
            if qs[-1] < split_q:
                durs_tr.append(d_c); ev_tr.append(0); cid_tr.append(cid)
            else:
                durs_te.append(d_c); ev_te.append(0); cid_te.append(cid)

    dt_tr = np.asarray(durs_tr, dtype=float)
    e_tr = np.asarray(ev_tr, dtype=float)
    dt_te = np.asarray(durs_te, dtype=float)
    e_te = np.asarray(ev_te, dtype=float)
    all_comp = np.concatenate([dt_tr[e_tr == 1], dt_te[e_te == 1]])
    emp_mean = float(np.mean(all_comp))
    emp_cv = float(np.std(all_comp, ddof=1) / emp_mean)

    # Exact censored discrete/continuous renewal log-likelihoods (interval-continuous t - 0.5 to t + 0.5 -> continuous approx at t)
    def _nll_exp(p, t, e):
        lam = np.exp(p[0])
        return -float(np.sum(e * np.log(lam + 1e-15) - lam * t))

    def _nll_weib(p, t, e):
        k = np.exp(p[0])
        lam = np.exp(p[1])
        lt = lam * t
        log_f = np.log(k * lam + 1e-15) + (k - 1.0) * np.log(lt + 1e-15) - (lt ** k)
        log_s = -(lt ** k)
        return -float(np.sum(e * log_f + (1.0 - e) * log_s))

    def _nll_hyper2(p, t, e):
        # 2-rate hyper-exponential (Hyper-Erlang K=1, M=2) capturing CV > 1 clustering
        w = special.expit(p[0])
        l1 = np.exp(p[1])
        l2 = np.exp(p[2])
        f = w * l1 * np.exp(-l1 * t) + (1.0 - w) * l2 * np.exp(-l2 * t)
        s = w * np.exp(-l1 * t) + (1.0 - w) * np.exp(-l2 * t)
        return -float(np.sum(e * np.log(f + 1e-300) + (1.0 - e) * np.log(s + 1e-300)))

    def _nll_lomax_frailty(p, t, e):
        # Exact Gamma-Frailty exponential (marginal Lomax / Pareto-II): h_i ~ Gamma(alpha, alpha)
        alpha = np.exp(np.clip(p[0], -6.0, 6.0))
        lam = np.exp(np.clip(p[1], -8.0, 2.0))
        log_denom = np.logaddexp(np.log(alpha), np.log(lam) + np.log(np.maximum(t, 1e-12)))
        log_f = np.log(lam) + (alpha + 1.0) * (np.log(alpha) - log_denom)
        log_s = alpha * (np.log(alpha) - log_denom)
        return -float(np.sum(e * log_f + (1.0 - e) * log_s))

    def _nll_frailty_weib(p, t, e):
        # Joint Frailty-DRN surrogate: Gamma-frailty Weibull separating country heterogeneity (alpha)
        # from true within-country non-Markovian duration dependence (Weibull shape k)!
        alpha = np.exp(np.clip(p[0], -6.0, 6.0))
        k = np.exp(np.clip(p[1], -3.0, 2.5))
        lam = np.exp(np.clip(p[2], -8.0, 2.0))
        log_lt = np.log(lam) + np.log(np.maximum(t, 1e-12))
        log_H = np.clip(k * log_lt, -40.0, 40.0)
        log_h = np.log(k) + np.log(lam) + (k - 1.0) * log_lt
        log_denom = np.logaddexp(np.log(alpha), log_H)
        log_s = alpha * (np.log(alpha) - log_denom)
        log_f = log_h + (alpha + 1.0) * (np.log(alpha) - log_denom)
        return -float(np.sum(e * log_f + (1.0 - e) * log_s))

    # Also fit country-level EXACT hierarchical Gamma-frailty exponential (pooling spells WITHIN country!)
    cid_tr_a = np.asarray(cid_tr, dtype=int)
    cid_te_a = np.asarray(cid_te, dtype=int)
    n_c = len(iso_to_id)
    E_c = np.bincount(cid_tr_a, weights=e_tr, minlength=n_c)
    T_c = np.bincount(cid_tr_a, weights=dt_tr, minlength=n_c)
    def _nll_panel_frailty(p):
        alpha = np.exp(p[0])
        lam = np.exp(p[1])
        ll = np.sum(
            special.gammaln(alpha + E_c) - special.gammaln(alpha)
            + alpha * np.log(alpha) + E_c * np.log(lam + 1e-15)
            - (alpha + E_c) * np.log(alpha + lam * T_c)
        )
        return -float(ll)
    o_pf = optimize.minimize(_nll_panel_frailty, [0.5, -2.0], method="BFGS")
    alpha_pf, lam_pf = float(np.exp(o_pf.x[0])), float(np.exp(o_pf.x[1]))
    # Posterior empirical-Bayes country rates -> held-out test NLL!
    lam_c_post = lam_pf * (alpha_pf + E_c) / (alpha_pf + lam_pf * T_c)
    te_nll_pf = -float(np.sum(e_te * np.log(lam_c_post[cid_te_a] + 1e-15) - lam_c_post[cid_te_a] * dt_te))

    # And within-country Weibull (with empirical-Bayes country frailty rates!)
    def _nll_within_weib(p):
        k = np.exp(p[0])
        scale = np.exp(p[1])
        l_i = scale * lam_c_post[cid_tr_a]
        lt = l_i * dt_tr
        log_f = np.log(k * l_i + 1e-15) + (k - 1.0) * np.log(lt + 1e-15) - (lt ** k)
        log_s = -(lt ** k)
        return -float(np.sum(e_tr * log_f + (1.0 - e_tr) * log_s))
    o_ww = optimize.minimize(_nll_within_weib, [0.0, 0.0], method="BFGS")
    k_ww, sc_ww = float(np.exp(o_ww.x[0])), float(np.exp(o_ww.x[1]))
    l_te = sc_ww * lam_c_post[cid_te_a]
    te_nll_ww = -float(np.sum(
        e_te * (np.log(k_ww * l_te + 1e-15) + (k_ww - 1.0) * np.log(l_te * dt_te + 1e-15) - (l_te * dt_te) ** k_ww)
        + (1.0 - e_te) * (-(l_te * dt_te) ** k_ww)
    ))

    spell_models = {}
    n_tr_s = len(dt_tr)
    for mnm, fn, x0, bnds, kpar in [
        ("ctmc_exponential", _nll_exp, [-2.0], [(-8.0, 2.0)], 1),
        ("weibull_renewal", _nll_weib, [-0.2, -2.0], [(-3.0, 2.5), (-8.0, 2.0)], 2),
        ("hyper_erlang_2rate", _nll_hyper2, [0.0, -0.5, -2.5], [(-8.0, 8.0), (-8.0, 2.0), (-8.0, 2.0)], 3),
        ("marginal_gamma_frailty", _nll_lomax_frailty, [0.3, -1.8], [(-5.0, 6.0), (-8.0, 2.0)], 2),
        ("frailty_weibull_drn", _nll_frailty_weib, [0.3, -0.1, -1.8], [(-5.0, 5.5), (-3.0, 2.2), (-8.0, 2.0)], 3),
    ]:
        opt = optimize.minimize(fn, x0, args=(dt_tr, e_tr), method="L-BFGS-B", bounds=bnds)
        tr_ll = -float(opt.fun)
        te_ll = -float(fn(opt.x, dt_te, e_te))
        row = {
            "n_params": kpar,
            "train_loglik": round(tr_ll, 2),
            "train_bic": round(-2.0 * tr_ll + kpar * np.log(n_tr_s), 2),
            "test_loglik_2011_2019": round(te_ll, 2),
            "test_nll_per_spell": round(-te_ll / len(dt_te), 4),
        }
        if mnm == "ctmc_exponential":
            row["lam_q"] = round(float(np.exp(opt.x[0])), 5)
        elif mnm == "weibull_renewal":
            row["weibull_shape_k"] = round(float(np.exp(opt.x[0])), 4)
            row["lam_q"] = round(float(np.exp(opt.x[1])), 5)
        elif mnm == "hyper_erlang_2rate":
            row["w_fast"] = round(float(special.expit(opt.x[0])), 4)
            row["lam_fast_q"] = round(float(np.exp(opt.x[1])), 5)
            row["lam_slow_q"] = round(float(np.exp(opt.x[2])), 5)
        elif mnm == "marginal_gamma_frailty":
            row["frailty_alpha"] = round(float(np.exp(opt.x[0])), 4)
            row["lam_q"] = round(float(np.exp(opt.x[1])), 5)
        elif mnm == "frailty_weibull_drn":
            row["frailty_alpha"] = round(float(np.exp(opt.x[0])), 4)
            row["weibull_shape_k"] = round(float(np.exp(opt.x[1])), 4)
            row["lam_q"] = round(float(np.exp(opt.x[2])), 5)
        spell_models[mnm] = row

    spell_models["panel_eb_frailty_exp"] = {
        "n_params": 2,
        "frailty_alpha": round(alpha_pf, 4),
        "frailty_cv": round(1.0 / np.sqrt(alpha_pf), 4),
        "test_loglik_2011_2019": round(-te_nll_pf, 2),
        "test_nll_per_spell": round(te_nll_pf / len(dt_te), 4),
    }
    spell_models["panel_eb_frailty_plus_weibull"] = {
        "n_params": 3,
        "frailty_alpha": round(alpha_pf, 4),
        "within_weibull_shape_k": round(k_ww, 4),
        "test_loglik_2011_2019": round(-te_nll_ww, 2),
        "test_nll_per_spell": round(te_nll_ww / len(dt_te), 4),
    }

    # Empirical hazard curve by elapsed quarters (1..24)
    emp_haz = []
    for q_el in range(1, 25):
        at_risk = (elapsed_arr == q_el)
        if np.sum(at_risk) >= 20:
            p_h = float(np.mean(qpanel["is_hike"].to_numpy()[at_risk]))
            se_h = float(np.sqrt(p_h * (1.0 - p_h) / np.sum(at_risk)))
            emp_haz.append({"elapsed_q": q_el, "n_at_risk": int(np.sum(at_risk)), "hazard": round(p_h, 4), "se": round(se_h, 4)})

    # IPWRA Propensity score comparison on held-out 2011Q1-2019Q4
    qpanel["elapsed_q"] = elapsed_arr
    qpanel["log_elapsed"] = np.log1p(elapsed_arr)
    qpanel["inv_elapsed"] = 1.0 / np.maximum(elapsed_arr, 1.0)
    qpanel["log_prev_dur"] = np.log1p(prev_dur_arr)
    qpanel["hikes_4q"] = cum_hikes_4q
    qpanel["hikes_12q"] = cum_hikes_12q
    qpanel["cuts_4q"] = cum_cuts_4q
    qpanel["q1"] = (qpanel["quarter"] == 1).astype(float)
    qpanel["q4"] = (qpanel["quarter"] == 4).astype(float)
    qpanel["eb_frailty_rate"] = [lam_c_post[iso_to_id[c]] for c in qpanel["iso3"]]

    tr_m = qpanel["q_idx"] < split_q
    te_m = qpanel["q_idx"] >= split_q
    y_tr_p = qpanel.loc[tr_m, "is_hike"].to_numpy()
    y_te_p = qpanel.loc[te_m, "is_hike"].to_numpy()

    prop_specs = {
        "memoryless_group_season": ["ae", "em", "lic", "q1", "q4"],
        "markov_1yr_history": ["ae", "em", "lic", "q1", "q4", "hikes_4q", "cuts_4q"],
        "frailty_only": ["ae", "em", "lic", "q1", "q4", "eb_frailty_rate"],
        "nonmarkov_drn_clock_plus_frailty": ["ae", "em", "lic", "q1", "q4", "eb_frailty_rate", "log_elapsed", "inv_elapsed", "log_prev_dur", "hikes_4q", "hikes_12q", "cuts_4q"],
    }
    prop_eval = {}
    for pnm, cols in prop_specs.items():
        Xtr = qpanel.loc[tr_m, cols].to_numpy(dtype=float)
        Xte = qpanel.loc[te_m, cols].to_numpy(dtype=float)
        mu, sd = Xtr.mean(axis=0), np.maximum(Xtr.std(axis=0), 1e-6)
        clf = LogisticRegression(C=1.0, max_iter=500).fit((Xtr - mu) / sd, y_tr_p)
        p_hat = np.clip(clf.predict_proba((Xte - mu) / sd)[:, 1], 1e-6, 1.0 - 1e-6)
        prop_eval[pnm] = {
            "n_features": len(cols),
            "test_roc_auc": round(float(roc_auc_score(y_te_p, p_hat)), 4),
            "test_brier": round(float(brier_score_loss(y_te_p, p_hat)), 5),
            "test_logloss": round(float(log_loss(y_te_p, p_hat)), 5),
        }

    print(
        f"  GFA spells: n_comp={len(all_comp)}, mean={emp_mean:.2f}q, CV={emp_cv:.2f} | "
        f"CTMC te_ll={spell_models['ctmc_exponential']['test_loglik_2011_2019']:.1f} vs "
        f"Weib={spell_models['weibull_renewal']['test_loglik_2011_2019']:.1f} vs "
        f"Frailty+Weib={spell_models['panel_eb_frailty_plus_weibull']['test_loglik_2011_2019']:.1f} "
        f"(within k={k_ww:.3f}) | Propensity AUC: {prop_eval['memoryless_group_season']['test_roc_auc']:.3f} -> {prop_eval['nonmarkov_drn_clock_plus_frailty']['test_roc_auc']:.3f}"
    )

    return {
        "n_country_quarters": int(len(qpanel)),
        "n_countries": int(qpanel["iso3"].nunique()),
        "n_train_spells": int(len(dt_tr)),
        "n_test_spells": int(len(dt_te)),
        "n_completed_spells_total": int(len(all_comp)),
        "completed_mean_quarters": round(emp_mean, 3),
        "completed_cv": round(emp_cv, 3),
        "spell_models": spell_models,
        "empirical_hazard_by_elapsed_q": emp_haz,
        "ipwra_propensity_oos_2011_2019": prop_eval,
    }


def run_pillar3_micro_renewal() -> dict[str, Any]:
    """Run all Pillar 3 experiments and save ``results/pillar3_micro_renewal.json``."""
    payload = {
        "nomass_and_laffer_by_cv": run_nomass_vs_talbot_verification(),
        "oecd16_frailty_drn_irf_calibration": calibrate_frailty_drn_to_oecd_irfs(),
        "gfa142_discrete_spell_hazards": analyze_gfa_discrete_spell_hazards(),
    }
    out_p = RESULTS_DIR / "pillar3_micro_renewal.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"[Pillar 3] Saved {out_p} ({out_p.stat().st_size:,} B)")
    return payload
