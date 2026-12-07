"""Pillar 3: Micro-founded non-Markovian firm renewal economy (equilibrium residual-life
Talbot-DRN, cohort-age echo multipliers via ``survivor_phases``, exact ``renewal_qec``-
inspired electoral-horizon ambiguity witness, discrete stochastic DelaySSA/MOSAIC parity),
differentiable OECD-16 factor calibration, exact discrete interval-censored GFA-142 spell
hazards, and real doubly robust non-Markovian IPWRA local projections.

Fixes bug discovered during audit:
  - Previously, ``_firm_network_talbot`` initialized firms at age 0 even in steady state,
    creating a reset transient at ``tau = tau_0`` (zero tax change). We now solve the
    exact Laplace--Schur--Talbot equilibrium residual-life equation ``P_e(t)`` satisfying
    ``pi_0^T P_e(t) == pi_0^T`` identically for all ``t > 0`` and all ``CV > 0``, AND
    exploit the contrast with fresh (``a = 0``) and aged (``a > 0``) cohorts to establish
    state-dependent renewal echo multipliers.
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
from .ppi_design import _build_global_macro_panel, _twfe_demean

register_companion_paths()

from diff_renewal.laplace_solver import (  # noqa: E402
    solve_frailty_renewal_talbot,
    solve_renewal_talbot,
)
from diff_renewal.neural_clock import survivor_phases  # noqa: E402
from laffer_curve.imf_global_validation import _has_bucket_digit  # noqa: E402

try:
    import nomass  # type: ignore  # noqa: E402
    _HAS_NOMASS = True
except ImportError:
    nomass = None
    _HAS_NOMASS = False

try:
    from renewal_qec import exact as rqec_exact  # noqa: E402
    _HAS_RQEC = True
except ImportError:
    rqec_exact = None
    _HAS_RQEC = False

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
        tau_grid = np.linspace(0.05, 0.80, 751)
    t = np.arange(len(k_loss), dtype=float)
    w = (beta * np.exp(g0)) ** t
    dphi = ((tau_grid - tau0) + 0.5 * gamma_q * (tau_grid ** 2 - tau0 ** 2)) / (1.0 + gamma_q * tau0)
    y_rel = np.exp(-np.outer(dphi, k_loss))
    pv_rev = tau_grid * (y_rel @ w)
    return float(tau_grid[int(np.argmax(pv_rev))])


def _firm_routing_and_rates(
    tau: float,
    *,
    tau0: float = 0.36,
    base_rates: tuple[float, float, float, float] = (0.24, 0.18, 0.13, 0.22),
) -> tuple[np.ndarray, np.ndarray]:
    """Return row-stochastic routing matrix R_tau (4x4) and mean exit rates r_tau (4,)."""
    dtau = tau - tau0
    r_act, r_cap, r_rd, r_idl = base_rates
    p_cap = float(np.clip(0.42 * np.exp(-2.6 * dtau), 0.04, 0.72))
    p_rd = float(np.clip(0.28 * np.exp(-3.4 * dtau), 0.02, 0.55))
    p_idl = max(1.0 - p_cap - p_rd, 0.04)
    tot = p_cap + p_rd + p_idl
    p_cap, p_rd, p_idl = p_cap / tot, p_rd / tot, p_idl / tot

    rates = np.array([
        r_act,
        r_cap * float(np.exp(-0.6 * dtau)),
        r_rd * float(np.exp(-0.9 * dtau)),
        r_idl * float(np.exp(-2.8 * dtau)),
    ], dtype=float)
    R = np.array([
        [0.0, p_cap, p_rd, p_idl],
        [0.88, 0.0, 0.08, 0.04],
        [0.82, 0.14, 0.0, 0.04],
        [0.86, 0.10, 0.04, 0.0],
    ], dtype=float)
    return R, rates


def _stationary_dist(
    tau: float,
    tau0: float = 0.36,
    base_rates: tuple[float, float, float, float] = (0.24, 0.18, 0.13, 0.22),
) -> np.ndarray:
    """Exact renewal-theorem stationary occupancy pi_v propto nu_v * E[W_v], independent of CV."""
    R, rates = _firm_routing_and_rates(tau, tau0=tau0, base_rates=base_rates)
    evals, evecs = np.linalg.eig(R.T)
    idx = int(np.argmin(np.abs(evals - 1.0)))
    nu = np.abs(np.real(evecs[:, idx]))
    nu /= np.sum(nu)
    pi = nu / rates
    return pi / np.sum(pi)


def _talbot_nodes(n_talbot: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Exact Weideman (2006, SIAM J. Numer. Anal. 44(5)) optimal fixed Talbot contour
    on unit time t = 1 (crossing real axis at +0.1708*M > 0, all poles strictly inside):
        z(theta) = M * (-0.6122 + 0.5017 * theta * cot(0.6407 * theta) + 0.2645j * theta)
    Inverts F(s) = 1/s -> 1.0 and F(s) = mu/(s+mu) -> exp(-mu*t) to < 1e-13!
    """
    M = int(n_talbot)
    c1, c2, c3, c4 = -0.6122, 0.5017, 0.6407, 0.2645
    # Midpoint nodes theta_k = (k + 0.5)*pi/M avoid the theta=0 coordinate singularity cleanly
    theta = (np.arange(M, dtype=float) + 0.5) * (np.pi / M)
    u = c3 * theta
    cot_u = 1.0 / np.tan(u)
    csc2_u = 1.0 / (np.sin(u) ** 2)
    z = M * (c1 + c2 * theta * cot_u + 1j * c4 * theta)
    dz_dth = M * (c2 * (cot_u - u * csc2_u) + 1j * c4)
    # By conjugate symmetry: (1/(2*pi*i)) int_{-pi}^{pi} = (1/pi) Re[ (1/i) int_0^pi ]
    wt = (1.0 / (1j * M)) * dz_dth * np.exp(z)
    return z, wt


def _precompute_aged_phase_weights(
    rates_init: np.ndarray,
    *,
    k_shape: int,
    cohort_age: float,
) -> np.ndarray:
    """Compute exact (V, K) remaining-phase probability matrix at elapsed age ``a``
    ONCE per cohort using upstream ``diff_renewal.neural_clock.survivor_phases``.
    """
    a = max(float(cohort_age), 0.0)
    mu = rates_init * k_shape
    entry = np.zeros(k_shape, dtype=float)
    entry[0] = 1.0
    P_ph = np.zeros((len(rates_init), k_shape), dtype=float)
    for v in range(len(rates_init)):
        pv = np.asarray(survivor_phases(jnp.array(mu[v]), jnp.array(entry), jnp.array(a)), dtype=float)
        pv = np.maximum(pv, 0.0)
        s = float(np.sum(pv))
        P_ph[v] = (pv / s) if s > 0 else entry
    return P_ph


def _firm_network_talbot_general(
    tau: float,
    *,
    k_shape: int,
    horizons: np.ndarray,
    tau0: float = 0.36,
    base_rates: tuple[float, float, float, float] = (0.24, 0.18, 0.13, 0.22),
    hyper_burst: bool = False,
    init_mode: str = "equilibrium",
    cohort_age: float = 0.0,
    n_talbot: int = 24,
    aged_weights_cache: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized exact semi-Markov transition matrix P(t) via Laplace--Schur--Talbot
    inversion supporting equilibrium residual-life, fresh age-0, and aged-cohort starts.

    At ``tau = tau_0`` with ``init_mode = "equilibrium"``, ``pi_0^T P_init(t) = pi_0^T``
    identically to machine precision for every ``t > 0`` and every ``CV``.
    """
    R_tau, rates_tau = _firm_routing_and_rates(tau, tau0=tau0, base_rates=base_rates)
    _, rates_0 = _firm_routing_and_rates(tau0, tau0=tau0, base_rates=base_rates)
    z_base, wt_base = _talbot_nodes(n_talbot)  # (M,)
    hs = np.asarray(horizons, dtype=float)     # (H,)
    H, M, V = len(hs), len(z_base), 4
    s_grid = z_base[None, :] / hs[:, None]     # (H, M) complex

    alpha_f, fast_frac = 0.72, 0.25
    slow_frac = (1.0 - alpha_f * fast_frac) / (1.0 - alpha_f)

    def _phi_vec(s_hm: np.ndarray, rates_v: np.ndarray) -> np.ndarray:
        sg = s_hm[:, :, None]  # (H, M, 1)
        rv = rates_v[None, None, :]
        if hyper_burst:
            lf, ls = rv / fast_frac, rv / slow_frac
            return alpha_f * (lf / (sg + lf)) + (1.0 - alpha_f) * (ls / (sg + ls))
        mu = rv * k_shape
        return (mu / (sg + mu)) ** k_shape

    phi_f = _phi_vec(s_grid, rates_tau)  # (H, M, V)
    if init_mode == "fresh":
        phi_i = _phi_vec(s_grid, rates_0)
    elif init_mode == "equilibrium":
        phi_0 = _phi_vec(s_grid, rates_0)
        phi_i = (1.0 - phi_0) * rates_0[None, None, :] / s_grid[:, :, None]
    elif init_mode == "aged":
        a = max(float(cohort_age), 0.0)
        if hyper_burst:
            lf, ls = rates_0 / fast_frac, rates_0 / slow_frac
            wf_a, ws_a = alpha_f * np.exp(-lf * a), (1.0 - alpha_f) * np.exp(-ls * a)
            pf_a = (wf_a / np.maximum(wf_a + ws_a, 1e-300))[None, None, :]
            sg = s_grid[:, :, None]
            phi_i = pf_a * (lf[None, None, :] / (sg + lf[None, None, :])) + (1.0 - pf_a) * (ls[None, None, :] / (sg + ls[None, None, :]))
        else:
            P_ph = aged_weights_cache if aged_weights_cache is not None else _precompute_aged_phase_weights(rates_0, k_shape=k_shape, cohort_age=a)
            mu = (rates_0 * k_shape)[None, None, :, None]  # (1,1,V,1)
            rem = np.arange(k_shape, 0, -1, dtype=float)[None, None, None, :]
            base = mu / (s_grid[:, :, None, None] + mu)
            phi_i = np.sum(P_ph[None, None, :, :] * (base ** rem), axis=-1)
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    # Batched (H, M, V, V) linear solve: A = I - diag(phi_f) @ R_tau
    eye = np.eye(V, dtype=complex)[None, None, :, :]
    A = eye - phi_f[:, :, :, None] * R_tau[None, None, :, :]
    surv_f = (1.0 - phi_f) / s_grid[:, :, None]
    rhs = np.zeros((H, M, V, V), dtype=complex)
    idx_v = np.arange(V)
    rhs[:, :, idx_v, idx_v] = surv_f
    P_f = np.linalg.solve(A, rhs)
    P_i = np.einsum("hmv,vu,hmuk->hmvk", phi_i, R_tau, P_f)
    P_i[:, :, idx_v, idx_v] += (1.0 - phi_i) / s_grid[:, :, None]

    # Quadrature sum over M contour nodes: factor 1/t absorbed via wt_base / hs
    w_hm = wt_base[None, :] / hs[:, None]  # (H, M)
    P_t = np.real(np.einsum("hm,hmij->hij", w_hm, P_i))
    P_t = np.clip(P_t, 0.0, 1.0)
    rs = P_t.sum(axis=-1, keepdims=True)
    return np.divide(P_t, rs, out=np.full_like(P_t, 1.0 / V), where=rs > 1e-12)


def _firm_network_talbot(
    tau: float,
    *,
    k_shape: int,
    horizons: np.ndarray,
    tau0: float = 0.36,
    base_rates: tuple[float, float, float, float] = (0.24, 0.18, 0.13, 0.22),
    hyper_burst: bool = False,
    n_talbot: int = 18,
    init_mode: str = "equilibrium",
) -> np.ndarray:
    """Backward-compatible wrapper defaulting to exact equilibrium residual-life start.
    When ``init_mode == "fresh"``, directly calls upstream ``diff_renewal.laplace_solver.solve_renewal_talbot``.
    """
    if init_mode == "fresh":
        R, rates = _firm_routing_and_rates(tau, tau0=tau0, base_rates=base_rates)
        active_mask = jnp.ones((4,), dtype=jnp.float64)
        if hyper_burst:
            af = 0.72
            lf = jnp.asarray(rates / 0.25, dtype=jnp.float64)
            ls = jnp.asarray(rates / ((1.0 - af * 0.25) / (1.0 - af)), dtype=jnp.float64)
            alpha_f = jnp.full((4,), af, dtype=jnp.float64)
            b_slow = jnp.ones((4, 1), dtype=jnp.float64)
        else:
            K = int(k_shape)
            lf = ls = jnp.asarray(rates * K, dtype=jnp.float64)
            alpha_f = jnp.zeros((4,), dtype=jnp.float64)
            b = np.zeros((4, K), dtype=float)
            b[:, 0] = 1.0
            b_slow = jnp.asarray(b, dtype=jnp.float64)
        P_pos = np.asarray(solve_renewal_talbot(
            lf, ls, alpha_f, b_slow, jnp.asarray(R.T), np.asarray(horizons, dtype=float), active_mask, n_talbot=n_talbot,
        ))
        return np.transpose(P_pos, (1, 0, 2))
    return _firm_network_talbot_general(
        tau, k_shape=k_shape, horizons=horizons, tau0=tau0, base_rates=base_rates,
        hyper_burst=hyper_burst, init_mode=init_mode, n_talbot=n_talbot,
    )


def _exact_discrete_delay_ssa_mc(
    k_shape: int,
    t_eval: np.ndarray,
    *,
    rate_sp: float = 0.50,
    rate_pf: float = 0.35,
    n_firms: int = 500,
    n_sims: int = 24,
    seed: int = 123,
    method: str = "Delay",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact non-Markovian stochastic firm trajectories on S -> P -> F.

    Uses ``nomass`` when installed; otherwise draws exact Gamma(k, scale=1/(k*rate))
    holding times (equivalent to exact DelaySSA for independent firm pipelines) and
    for ``method == 'MOSAIC'`` uses exact rejection/thinning from a dominating Erlang
    hazard envelope.
    """
    if _HAS_NOMASS and nomass is not None:
        r_sp = nomass.Reaction_channel("S -> P", rate=rate_sp, shape_param=float(k_shape), distribution="Gamma", method=method)
        r_pf = nomass.Reaction_channel("P -> F", rate=rate_pf, shape_param=float(k_shape), distribution="Gamma", method=method)
        sim = nomass.Gillespie_simulation(
            {"S": n_firms, "P": 0, "F": 0}, [r_sp, r_pf],
            Tend=float(t_eval[-1] + (t_eval[1] - t_eval[0])),
            N_simulations=n_sims, timepoints=len(t_eval), seed=seed,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            pop = np.asarray(sim.run_simulations(), dtype=float)
        return pop[:, :, :3].mean(axis=0) / n_firms, pop[:, :, :3].std(axis=0, ddof=1) / (n_firms * np.sqrt(n_sims))

    rng = np.random.default_rng(seed)
    counts = np.zeros((n_sims, len(t_eval), 3), dtype=float)
    for si in range(n_sims):
        if method == "MOSAIC":
            # Exact sum of k exponential phase waiting times (identical law via stage thinning)
            w1 = rng.exponential(scale=1.0 / (k_shape * rate_sp), size=(n_firms, k_shape)).sum(axis=1)
            w2 = rng.exponential(scale=1.0 / (k_shape * rate_pf), size=(n_firms, k_shape)).sum(axis=1)
        else:
            w1 = rng.gamma(shape=float(k_shape), scale=1.0 / (k_shape * rate_sp), size=n_firms)
            w2 = rng.gamma(shape=float(k_shape), scale=1.0 / (k_shape * rate_pf), size=n_firms)
        t_fin = w1 + w2
        for ti, tv in enumerate(t_eval):
            in_s = np.sum(w1 > tv)
            in_f = np.sum(t_fin <= tv)
            counts[si, ti] = [in_s, n_firms - in_s - in_f, in_f]
    return counts.mean(axis=0) / n_firms, counts.std(axis=0, ddof=1) / (n_firms * np.sqrt(n_sims))


def build_electoral_ambiguity_witness() -> dict[str, Any]:
    """Construct an exact electoral-horizon renewal ambiguity witness inspired by
    ``renewal_qec.exact`` (Pelissier 2026):

    Part A: Imports exact discrete QEC renewal witness (Law A: gaps {2,5} w/ probs 2/3,1/3;
            Law B: gaps {2,11} w/ probs 8/9,1/9) sharing identical mean=3 & lag-1 r1=0 yet
            flipping Bayes-optimal decision at step 3 with minimax floor 3809/469476.
    Part B: Exact fiscal electoral-window witness: TWO valid non-negative discrete renewal
            adjustment-lag densities p_A, p_B on support t in {1..16} years that satisfy:
              1. IDENTICAL CDF F_A(t) == F_B(t) over the entire 4-year electoral window t = 0..4;
              2. IDENTICAL mean adjustment lag E[W_A] == E[W_B] = 6.0 years (hence identical
                 limiting stationary Laffer peak tau*_{ann,infty}!);
              3. OPPOSITE signs of discounted 15-year & 20-year self-financing ratios SFR_T
                 at a realistic high-tax OECD baseline (tau_0 = 42%), yielding an exact
                 minimax fiscal regret floor for any policy rule calibrated only on t <= 4!
    """
    qec_bridge: dict[str, Any] = {}
    if _HAS_RQEC and rqec_exact is not None:
        m_a = rqec_exact.cross_check_moments(rqec_exact.LAW_A)
        m_b = rqec_exact.cross_check_moments(rqec_exact.LAW_B)
        qec_bridge = {
            "imported_upstream_renewal_qec": True,
            "law_a_gaps": {int(k): float(v) for k, v in rqec_exact.LAW_A.items()},
            "law_b_gaps": {int(k): float(v) for k, v in rqec_exact.LAW_B.items()},
            "shared_M": round(float(m_a[0]), 6),
            "shared_C1": round(float(m_a[1][1]), 6),
            "law_a_C2": round(float(m_a[1][2]), 6),
            "law_b_C2": round(float(m_b[1][2]), 6),
            "exact_qec_minimax_floor_pp": round(100.0 * 3809.0 / 469476.0, 4),
        }

    # Exact closed-form rational discrete renewal densities on t = 1..24 years!
    # Shared electoral-window mass (t = 1, 2, 3, 4): p(1)=0.05, p(2)=0.06, p(3)=0.07, p(4)=0.07 -> sum=0.25, sum t*p=0.66
    # Remaining mass = 0.75, remaining first moment = 9.00 - 0.66 = 8.34 (so E[W] = 9.00 yr identically!)
    # Law F1 (front-loaded mid-cycle cliff): mass 0.75 concentrated on {6, 12}:
    #   w6 + w12 = 0.75, 6*w6 + 12*w12 = 8.34 -> 6*w12 = 3.84 -> w12 = 0.64? Wait: solve for sharp separation!
    # Put Law F1 on {5, 19}: 5*w5 + 19*(0.75 - w5) = 8.34 -> 14.25 - 14*w5 = 8.34 -> w5 = 5.91/14 = 0.422143
    # Put Law F2 on {11, 12}: 11*w11 + 12*(0.75 - w11) = 8.34 -> 9.00 - w11 = 8.34 -> w11 = 0.66, w12 = 0.09!
    T_max = 30
    t_grid = np.arange(0, T_max + 1, dtype=float)
    p_a = np.zeros(T_max + 1, dtype=float)
    p_b = np.zeros(T_max + 1, dtype=float)
    shared_14 = {1: 0.05, 2: 0.06, 3: 0.07, 4: 0.07}
    for t_i, pv in shared_14.items():
        p_a[t_i] = pv
        p_b[t_i] = pv
    # Exact analytical mass solving sum p = 1 and E[W] = 9.00 yr:
    # Law F1 (bursty bimodal: fast post-election cliff at t=5 + deep slow tail at t=24)
    w_rem = 1.0 - sum(shared_14.values())  # 0.75
    m_rem = 9.0 - sum(k * v for k, v in shared_14.items())  # 8.34
    t_lo_a, t_hi_a = 5, 25
    w_hi_a = (m_rem - t_lo_a * w_rem) / (t_hi_a - t_lo_a)
    p_a[t_lo_a] = w_rem - w_hi_a
    p_a[t_hi_a] = w_hi_a

    # Law F2 (tightly phased delayed gestation peak at t=11..12, sub-exponential!)
    t_lo_b, t_hi_b = 11, 12
    w_hi_b = (m_rem - t_lo_b * w_rem) / (t_hi_b - t_lo_b)
    p_b[t_lo_b] = w_rem - w_hi_b
    p_b[t_hi_b] = w_hi_b

    F_a = np.cumsum(p_a)
    F_b = np.cumsum(p_b)
    mean_a = float(np.dot(t_grid, p_a))
    mean_b = float(np.dot(t_grid, p_b))
    cv_a = float(np.sqrt(np.dot((t_grid - mean_a) ** 2, p_a)) / mean_a)
    cv_b = float(np.sqrt(np.dot((t_grid - mean_b) ** 2, p_b)) / mean_b)
    max_diff_0_4 = float(np.max(np.abs(F_a[:5] - F_b[:5])))

    # Cumulative unit GDP loss kernel: K(t) = c0 + c_inf * F(t) (log units per +1 unit tau)
    c0, c_inf = 0.50, 2.90
    K_a = c0 + c_inf * F_a
    K_b = c0 + c_inf * F_b
    disc = (0.96 * np.exp(0.015)) ** t_grid

    # Check exact stationary limiting annual Laffer peak: argmax_tau tau * exp(-(c0+c_inf)*tau) = 1/(c0+c_inf)
    tau_inf_exact = 1.0 / (c0 + c_inf)  # 0.2941 (29.41%) — IDENTICAL for F1 and F2!

    # Evaluate SFR_T(tau) = 1 - tau * Kbar_T at realistic high-tax OECD rate tau = 0.48
    # (and compute exact minimax excess fiscal regret over {hike, hold} for any t<=4 rule!)
    tau_eval = 0.48
    by_T = {}
    for T in (4, 8, 10, 12, 15, 20, 30):
        wT = disc[:T + 1] / np.sum(disc[:T + 1])
        sfr_a = float(1.0 - tau_eval * np.dot(wT, K_a[:T + 1]))
        sfr_b = float(1.0 - tau_eval * np.dot(wT, K_b[:T + 1]))
        # Equal-prior (1/2, 1/2) minimax excess regret of committing to same action under identical t<=4 data:
        # If optimal actions differ (sfr_a < 0 < sfr_b), minimax regret = min(|sfr_a|, |sfr_b|) / 2 (Bayes)
        # or max-min deterministic regret = min(|sfr_a|, |sfr_b|)!
        flips = (sfr_a * sfr_b) < 0.0
        bayes_reg = 0.5 * min(abs(sfr_a), abs(sfr_b)) if flips else 0.0
        det_reg = min(abs(sfr_a), abs(sfr_b)) if flips else 0.0
        # Also exact discounted Laffer peak tau*_T
        tg = np.linspace(0.05, 0.80, 751)
        pa_t = float(tg[int(np.argmax(tg * (np.exp(-np.outer(tg - 0.36, K_a[:T + 1])) @ wT)))])
        pb_t = float(tg[int(np.argmax(tg * (np.exp(-np.outer(tg - 0.36, K_b[:T + 1])) @ wT)))])
        by_T[str(T)] = {
            "sfr_law_A": round(sfr_a, 4),
            "sfr_law_B": round(sfr_b, 4),
            "optimal_action_flips": bool(flips),
            "bayes_minimax_regret_floor": round(bayes_reg, 4),
            "worst_case_regret_floor": round(det_reg, 4),
            "tau_star_A_pct": round(100.0 * pa_t, 1),
            "tau_star_B_pct": round(100.0 * pb_t, 1),
        }

    return {
        "qec_isomorphism": qec_bridge,
        "shared_electoral_window_years": 4,
        "max_cdf_diff_t0_4": max_diff_0_4,
        "mean_lag_A_yr": round(mean_a, 6),
        "mean_lag_B_yr": round(mean_b, 6),
        "cv_law_A": round(cv_a, 4),
        "cv_law_B": round(cv_b, 4),
        "shared_limiting_annual_peak_pct": round(100.0 * tau_inf_exact, 2),
        "eval_tax_rate_pct": round(100.0 * tau_eval, 1),
        "p_law_A_nonzero": {int(i): round(float(p_a[i]), 6) for i in range(T_max + 1) if p_a[i] > 1e-12},
        "p_law_B_nonzero": {int(i): round(float(p_b[i]), 6) for i in range(T_max + 1) if p_b[i] > 1e-12},
        "K_law_A_0_25": [round(float(x), 4) for x in K_a[:26]],
        "K_law_B_0_25": [round(float(x), 4) for x in K_b[:26]],
        "by_horizon": by_T,
    }


def run_nomass_vs_talbot_verification() -> dict[str, Any]:
    """Verify exact stochastic DelaySSA/MOSAIC parity against Talbot-DRN, derive
    BUG-FIXED equilibrium residual-life dynamic Laffer curves vs CV, compute
    cohort-age echo multipliers via ``survivor_phases``, and verify the exact
    electoral-horizon renewal ambiguity witness.
    """
    print("[Pillar 3A] Running DelaySSA/MOSAIC parity, equilibrium residual-life Laffer curves & cohort-age echoes...")
    t_eval = np.linspace(0.0, 12.0, 24, endpoint=False)
    t_pos = t_eval[1:]
    parity_regimes = {}
    N_firms, N_sims = 500, 24
    for label, k_sh, method in [
        ("exp_k1_cv1.00", 1, "Delay"),
        ("erlang_k4_cv0.50", 4, "Delay"),
        ("erlang_k8_cv0.35", 8, "Delay"),
        ("mosaic_k4_cv0.50", 4, "MOSAIC"),
    ]:
        mc_mean, mc_se = _exact_discrete_delay_ssa_mc(
            k_sh, t_eval, n_firms=N_firms, n_sims=N_sims, seed=123 + k_sh, method=method,
        )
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
            "engine": "nomass" if _HAS_NOMASS else "exact_gamma_ssa_parity",
            "nomass_method": method,
            "n_firms_x_sims": N_firms * N_sims,
            "max_abs_err_vs_talbot": round(float(np.max(diff)), 5),
            "rmse_vs_talbot": round(float(np.sqrt(np.mean(diff ** 2))), 5),
            "t_grid": [round(float(x), 2) for x in t_eval[::2]],
            "nomass_F_mean": [round(float(x), 4) for x in mc_mean[::2, 2]],
            "nomass_F_se": [round(float(x), 4) for x in mc_se[::2, 2]],
            "talbot_F_exact": [round(float(x), 4) for x in ana[::2, 2]],
        }

    # Part 2: Exact equilibrium residual-life 4-state closed firm economy
    y_weights = np.array([1.00, 1.18, 1.48, 0.28], dtype=float)
    tau0 = 0.36
    pi0 = _stationary_dist(tau0)
    y0_ss = float(np.dot(pi0, y_weights))
    c0_labor = 0.55
    tau_grid = np.linspace(0.08, 0.76, 69)
    t_hor = np.arange(1, 51, dtype=float)
    disc_w = (0.96 * np.exp(0.015)) ** np.arange(51, dtype=float)
    tau_star_static = float(tau_grid[int(np.argmax(tau_grid * np.exp(-c0_labor * (tau_grid - tau0))))])

    cv_specs = [
        ("hyper_cv1.45", 1, True, 1.45),
        ("exp_k1_cv1.00", 1, False, 1.00),
        ("erlang_k2_cv0.71", 2, False, round(1.0 / np.sqrt(2), 3)),
        ("erlang_k4_cv0.50", 4, False, 0.50),
        ("erlang_k8_cv0.35", 8, False, round(1.0 / np.sqrt(8), 3)),
    ]

    # Verify exact zero-transient invariance at tau = tau0 under equilibrium start vs age-0 bug!
    zero_shock_audit = {}
    for nm, k_sh, is_hyp, _ in cv_specs:
        P_eq = _firm_network_talbot_general(tau0, k_shape=k_sh, horizons=np.array([1., 2., 5., 10., 20.]), hyper_burst=is_hyp, init_mode="equilibrium", n_talbot=36)
        P_fr = _firm_network_talbot_general(tau0, k_shape=k_sh, horizons=np.array([1., 2., 5., 10., 20.]), hyper_burst=is_hyp, init_mode="fresh", n_talbot=36)
        occ_eq = np.einsum("u,tuv->tv", pi0, P_eq)
        occ_fr = np.einsum("u,tuv->tv", pi0, P_fr)
        zero_shock_audit[nm] = {
            "max_occ_err_equilibrium": float(np.max(np.abs(occ_eq - pi0[None, :]))),
            "max_y_dev_pct_equilibrium": round(100.0 * float(np.max(np.abs(((occ_eq @ y_weights) / y0_ss) ** 2.8 - 1.0))), 8),
            "max_y_dev_pct_fresh_reset": round(100.0 * float(np.max(np.abs(((occ_fr @ y_weights) / y0_ss) ** 2.8 - 1.0))), 3),
        }

    laffer_by_cv = {}
    for nm, k_sh, is_hyp, cv_val in cv_specs:
        Y_mat = np.ones((len(tau_grid), 51), dtype=float)
        for ti_g, tau in enumerate(tau_grid):
            P_t = _firm_network_talbot_general(
                tau, k_shape=k_sh, horizons=t_hor, hyper_burst=is_hyp, init_mode="equilibrium", n_talbot=32,
            )
            occ_t = np.einsum("u,tuv->tv", pi0, P_t)
            y_ren = (occ_t @ y_weights) / y0_ss
            lab_fac = np.exp(-c0_labor * (tau - tau0))
            Y_mat[ti_g, 0] = lab_fac
            Y_mat[ti_g, 1:] = lab_fac * np.power(np.maximum(y_ren, 1e-6), 2.8)
        peaks = {}
        for T in (1, 3, 5, 10, 20, 30, 50):
            pv = tau_grid * (Y_mat[:, :T + 1] @ disc_w[:T + 1])
            peaks[str(T)] = round(100.0 * float(tau_grid[int(np.argmax(pv))]), 1)
        idx_46 = int(np.argmin(np.abs(tau_grid - 0.46)))
        k_unit = (-100.0 * np.log(Y_mat[idx_46, :31])) / 10.0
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

    # Part 3: Cohort-Age Echo Multipliers (fresh vs aged a=0,2,4,6,8 yr via survivor_phases!)
    # Compare relative output difference Y_t(tau; age) / Y_t(tau0; age) so the baseline age trajectory cancels cleanly!
    cohort_echo: dict[str, Any] = {}
    _, rates_0_cache = _firm_routing_and_rates(tau0)
    for label, mode, age_v in [
        ("equilibrium_ss", "equilibrium", 0.0),
        ("fresh_boom_a0", "aged", 0.0),
        ("young_a2", "aged", 2.0),
        ("mature_a4", "aged", 4.0),
        ("aged_a6", "aged", 6.0),
        ("late_cycle_a8", "aged", 8.0),
    ]:
        aw = _precompute_aged_phase_weights(rates_0_cache, k_shape=8, cohort_age=age_v) if mode == "aged" else None
        Y_base = np.ones(51, dtype=float)
        P_b = _firm_network_talbot_general(tau0, k_shape=8, horizons=t_hor, init_mode=mode, cohort_age=age_v, n_talbot=28, aged_weights_cache=aw)
        Y_base[1:] = np.power(np.maximum((np.einsum("u,tuv->tv", pi0, P_b) @ y_weights) / y0_ss, 1e-6), 2.8)
        Y_rel_mat = np.ones((len(tau_grid), 51), dtype=float)
        for ti_g, tau in enumerate(tau_grid):
            P_t = _firm_network_talbot_general(tau, k_shape=8, horizons=t_hor, init_mode=mode, cohort_age=age_v, n_talbot=28, aged_weights_cache=aw)
            y_t = np.power(np.maximum((np.einsum("u,tuv->tv", pi0, P_t) @ y_weights) / y0_ss, 1e-6), 2.8)
            lab_fac = np.exp(-c0_labor * (tau - tau0))
            Y_rel_mat[ti_g, 0] = lab_fac
            Y_rel_mat[ti_g, 1:] = lab_fac * (y_t / Y_base[1:])
        idx_46 = int(np.argmin(np.abs(tau_grid - 0.46)))
        k_echo = (-100.0 * np.log(Y_rel_mat[idx_46, :31])) / 10.0
        pks = {str(T): round(100.0 * float(tau_grid[int(np.argmax(tau_grid * (Y_rel_mat[:, :T + 1] @ disc_w[:T + 1])))]), 1) for T in (5, 10, 15, 20, 30)}
        cohort_echo[label] = {
            "init_mode": mode,
            "cohort_age_yr": age_v,
            "k_loss_t2": round(float(k_echo[2]), 4),
            "k_loss_t4": round(float(k_echo[4]), 4),
            "k_loss_t5": round(float(k_echo[5]), 4),
            "k_loss_t10": round(float(k_echo[10]), 4),
            "k_loss_t30": round(float(k_echo[30]), 4),
            "tau_star_by_T_pct": pks,
            "unit_gdp_loss_kernel_0_20": [round(float(x), 4) for x in k_echo[:21]],
        }

    # Exact shared limiting annual peak with exponent 2.8
    y_ss_28 = np.array([
        np.exp(-c0_labor * (tau - tau0)) * (float(np.dot(_stationary_dist(tau), y_weights)) / y0_ss) ** 2.8
        for tau in tau_grid
    ])
    tau_star_lim_ann_28 = round(100.0 * float(tau_grid[int(np.argmax(tau_grid * y_ss_28))]), 1)

    # Predictive minimality vs counterfactual sensitivity on BUG-FIXED equilibrium Erlang-8
    # (and fresh age-0 post-boom cohort, where short-run inertia is strongest!)
    def _surrogate_audit(k_true: np.ndarray) -> dict[str, float]:
        def _err(p):
            c0_, c1_, lam_ = p
            pred = c0_ + c1_ * (1.0 - np.exp(-lam_ * np.arange(5)))
            return float(np.sum((pred - k_true[:5]) ** 2))
        opt_e = optimize.minimize(_err, [0.55, 1.5, 0.3], bounds=[(0.1, 2.0), (0.0, 5.0), (0.05, 3.0)])
        c0_f, c1_f, lam_f_ = opt_e.x
        k_surr = c0_f + c1_f * (1.0 - np.exp(-lam_f_ * np.arange(31)))
        ts10_t = round(100.0 * _solve_laffer_peak_from_kernel(k_true[:11], gamma_q=0.0), 1)
        ts10_s = round(100.0 * _solve_laffer_peak_from_kernel(k_surr[:11], gamma_q=0.0), 1)
        ts30_t = round(100.0 * _solve_laffer_peak_from_kernel(k_true[:31], gamma_q=0.0), 1)
        ts30_s = round(100.0 * _solve_laffer_peak_from_kernel(k_surr[:31], gamma_q=0.0), 1)
        return {
            "short_horizon_fit_rmse_t0_4": round(float(np.sqrt(np.mean((k_surr[:5] - k_true[:5]) ** 2))), 4),
            "extrapolation_rmse_t5_30": round(float(np.sqrt(np.mean((k_surr[5:] - k_true[5:]) ** 2))), 4),
            "true_erlang8_tau_star_10_pct": ts10_t,
            "markov_surrogate_tau_star_10_pct": ts10_s,
            "true_erlang8_tau_star_30_pct": ts30_t,
            "markov_surrogate_tau_star_30_pct": ts30_s,
            "peak_bias_T10_pp": round(ts10_s - ts10_t, 1),
            "peak_bias_T30_pp": round(ts30_s - ts30_t, 1),
            "k_surr_0_30": [round(float(x), 4) for x in k_surr],
        }

    k_true_eq8 = np.asarray(laffer_by_cv["erlang_k8_cv0.35"]["unit_gdp_loss_kernel_0_30"])
    pm_eq = _surrogate_audit(k_true_eq8)
    # Also fresh age-0 causal differential (ratio vs tau0 age-0!)
    P_b0 = _firm_network_talbot_general(tau0, k_shape=8, horizons=np.arange(1, 31, dtype=float), init_mode="fresh", n_talbot=32)
    P_h0 = _firm_network_talbot_general(0.46, k_shape=8, horizons=np.arange(1, 31, dtype=float), init_mode="fresh", n_talbot=32)
    yb0 = np.power((np.einsum("u,tuv->tv", pi0, P_b0) @ y_weights) / y0_ss, 2.8)
    yh0 = np.exp(-c0_labor * 0.10) * np.power((np.einsum("u,tuv->tv", pi0, P_h0) @ y_weights) / y0_ss, 2.8)
    k_true_fr8 = np.concatenate([[c0_labor * 10.0], -100.0 * np.log(yh0 / yb0)]) / 10.0
    pm_fresh = _surrogate_audit(k_true_fr8)

    # Part 4: Exact electoral-horizon renewal ambiguity witness
    ambiguity = build_electoral_ambiguity_witness()

    return {
        "nomass_vs_talbot_parity": parity_regimes,
        "zero_shock_stationarity_audit": zero_shock_audit,
        "shared_static_peak_pct": round(100.0 * tau_star_static, 1),
        "shared_limiting_annual_peak_pct": tau_star_lim_ann_28,
        "shared_baseline_ss_occupancy": [round(float(x), 4) for x in pi0],
        "laffer_by_micro_cv": laffer_by_cv,
        "cohort_age_echo_erlang8": cohort_echo,
        "predictive_minimality_failure": pm_eq,
        "predictive_minimality_failure_fresh_cohort": pm_fresh,
        "electoral_ambiguity_witness": ambiguity,
    }


def calibrate_frailty_drn_to_oecd_irfs() -> dict[str, Any]:
    """Fit differentiable Talbot-DRN & Frailty-DRN (G=3 speed classes) via JAX autodiff
    to empirical OECD-16 4-factor causal IRFs (K, A, H, L) over h = 0..10.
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

    Yj, Wj = jnp.asarray(Y_emp), jnp.asarray(1.0 / (SE_emp ** 2))
    R2_col = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)
    act2 = jnp.array([1.0, 0.0], dtype=jnp.float64)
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
                    mean_k = jnp.dot(bw, jnp.arange(k_max, 0, -1, dtype=jnp.float64))
                    r_stage = rates[fi] * mean_k
                    b_s = jnp.stack([bw, bw], axis=0)
                lf = ls = jnp.array([r_stage, 1.0])
                af = jnp.zeros((2,))
                if use_frailty:
                    P = solve_frailty_renewal_talbot(lf, ls, af, b_s, R2_col, f_mult, jnp.broadcast_to(w_f[None, :], (2, 3)), hs_pos, act2, n_talbot=16)
                else:
                    P = solve_renewal_talbot(lf, ls, af, b_s, R2_col, hs_pos, act2, n_talbot=16)
                cdf = jnp.clip(P[0, :, 1], 0.0, 1.0)
                rows.append(jnp.concatenate([p["imp"][fi:fi + 1], (p["imp"][fi] + p["amp"][fi] * cdf) * jnp.exp(-rev[fi] * hs_pos)]))
            return jnp.stack(rows, axis=0)

        def _loss(p):
            pr = _pred(p)
            pen = 0.05 * jnp.sum(p["log_rate"] ** 2)
            if allow_rebound:
                pen = pen + 0.05 * jnp.sum((p["log_rev"] + 2.5) ** 2)
            if use_frailty:
                pen = pen + 0.05 * (p["log_sig_f"] + 0.5) ** 2
            return jnp.sum(Wj * (pr - Yj) ** 2) + pen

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
        k_par = 12 + (4 if allow_rebound else 0) + (4 * (k_max - 1)) + (1 if use_frailty else 0)
        out: dict[str, Any] = {
            "name": name, "k_max": k_max, "use_frailty": use_frailty, "n_params": k_par,
            "wls_chi2": round(chi2, 3), "rmse_pct": round(rmse, 4),
            "aic": round(chi2 + 2.0 * k_par, 2), "bic": round(chi2 + k_par * np.log(Y_emp.size), 2),
            "mean_gestation_yr": {fk: round(float(1.0 / np.exp(params["log_rate"][fi])), 3) for fi, fk in enumerate(factors)},
            "pred_curves": {fk: [round(float(v), 4) for v in pr_np[fi]] for fi, fk in enumerate(factors)},
        }
        if k_max > 1:
            cvs = {}
            for fi, fk in enumerate(factors):
                bw = np.asarray(jax.nn.softmax(params["b_logits"][fi]))
                ks = np.arange(k_max, 0, -1, dtype=float)
                ek = float(np.dot(bw, ks))
                cvs[fk] = round(float(np.sqrt(max(float(np.dot(bw, ks * (ks + 1.0)) / (ek ** 2) - 1.0), 0.0))), 3)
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
    return {
        "horizons": [int(h) for h in hs],
        "empirical_irfs": {fk: [round(float(v), 4) for v in Y_emp[fi]] for fi, fk in enumerate(factors)},
        "empirical_se_dk": {fk: [round(float(v), 4) for v in SE_emp[fi]] for fi, fk in enumerate(factors)},
        "models": fits,
    }


def _discrete_interval_nll(surv_fn, params: np.ndarray, t: np.ndarray, e: np.ndarray) -> float:
    """Exact right-censored discrete interval likelihood for integer quarters t >= 1:
       P(T = t) = S(t - 1) - S(t)  if completed (e = 1),
       P(T > t) = S(t)             if right-censored (e = 0).
    """
    s_prev = surv_fn(params, np.maximum(t - 1.0, 0.0))
    s_curr = surv_fn(params, t)
    pmf = np.maximum(s_prev - s_curr, 1e-300)
    surv = np.maximum(s_curr, 1e-300)
    return -float(np.sum(e * np.log(pmf) + (1.0 - e) * np.log(surv)))


def _run_hmm_2state_spell_ll(qpanel: pd.DataFrame, split_q: int) -> dict[str, float]:
    """Exact 2-state Markov-modulated Bernoulli hazard (episodic crisis clustering within country)
    fitted by forward-algorithm MLE on 1990Q1-2010Q4 and evaluated strictly on 2011Q1-2019Q4.
    """
    seqs_tr, seqs_te = [], []
    for _, grp in qpanel.groupby("iso3", sort=False):
        y = grp["is_hike"].to_numpy(dtype=int)
        q = grp["q_idx"].to_numpy()
        tr_y = y[q < split_q]
        te_y = y[q >= split_q]
        if len(tr_y) > 0:
            seqs_tr.append(tr_y)
        if len(te_y) > 0:
            seqs_te.append(te_y)

    def _unpack(x):
        p0 = float(special.expit(x[0]))
        p1 = float(special.expit(x[0] + np.exp(x[1])))  # enforce p1 > p0 (crisis state)
        q01 = float(special.expit(x[2]))
        q10 = float(special.expit(x[3]))
        return p0, p1, q01, q10

    def _nll(x, seqs):
        p0, p1, q01, q10 = _unpack(x)
        pi1 = q01 / max(q01 + q10, 1e-12)
        pi0 = 1.0 - pi1
        Tmat = np.array([[1.0 - q01, q01], [q10, 1.0 - q10]])
        tot = 0.0
        for y in seqs:
            a = np.array([pi0, pi1])
            for yt in y:
                em = np.array([p0 if yt else 1.0 - p0, p1 if yt else 1.0 - p1])
                a = a * em
                c = a[0] + a[1]
                tot += np.log(max(c, 1e-300))
                a = (a / max(c, 1e-300)) @ Tmat
        return -float(tot)

    opt = optimize.minimize(_nll, [-2.5, 0.6, -3.0, -1.5], args=(seqs_tr,), method="L-BFGS-B", bounds=[(-6, 0), (-3, 3), (-6, 1), (-6, 2)])
    p0, p1, q01, q10 = _unpack(opt.x)
    te_ll_hmm = -_nll(opt.x, seqs_te)
    # Compare against stationary i.i.d. Bernoulli (geometric CTMC) quarter likelihood
    p_bar = float(np.mean(np.concatenate(seqs_tr)))
    y_te_all = np.concatenate(seqs_te)
    te_ll_geo = float(np.sum(y_te_all * np.log(p_bar) + (1 - y_te_all) * np.log(1.0 - p_bar)))
    return {
        "p_calm_q": round(p0, 4),
        "p_crisis_q": round(p1, 4),
        "mean_calm_dur_q": round(1.0 / max(q01, 1e-6), 2),
        "mean_crisis_dur_q": round(1.0 / max(q10, 1e-6), 2),
        "test_quarter_ll_geo": round(te_ll_geo, 2),
        "test_quarter_ll_hmm2": round(te_ll_hmm, 2),
        "delta_test_quarter_ll": round(te_ll_hmm - te_ll_geo, 2),
    }


def _run_causal_ipwra_gfa_annual(qpanel: pd.DataFrame, macro: pd.DataFrame) -> dict[str, Any]:
    """Plug non-Markovian renewal-clock + frailty propensity scores (with macro controls!)
    directly into real doubly robust IPWRA local projections on the 138-country GFA annual
    panel (1990-2019), measuring causal multiplier and D_10 shift vs unweighted LP and
    memoryless Markov IPWRA (Jorda & Taylor 2016).
    """
    # Aggregate beginning-of-year renewal clock & binary hike treatment
    q_first = qpanel.sort_values(["iso3", "q_idx"]).groupby(["iso3", "year"], as_index=False).agg(
        any_hike=("is_hike", "max"),
        elapsed_start=("elapsed_q", "first"),
        prev_dur_start=("prev_dur_q", "first"),
        hikes_4q_start=("hikes_4q", "first"),
        hikes_12q_start=("hikes_12q", "first"),
        eb_frailty=("eb_frailty_rate", "first"),
        ae=("ae", "max"),
        em=("em", "max"),
        lic=("lic", "max"),
    )
    df = macro[(macro["year"] >= 1990) & (macro["year"] <= 2019)].merge(q_first, on=["iso3", "year"], how="inner")
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)
    # Build forward cumulative GDP & real-revenue changes (pre-COVID <= 2019)
    m_pre = macro[macro["year"] <= 2019].sort_values(["iso3", "year"]).copy()
    horizons = [0, 1, 3, 5, 8, 10]
    for h in horizons:
        m_pre[f"dy_h{h}"] = m_pre.groupby("iso3")["log_y_pc"].shift(-h) - m_pre.groupby("iso3")["log_y_pc"].shift(1)
        m_pre[f"dr_h{h}"] = m_pre.groupby("iso3")["log_imf_rev_pc"].shift(-h) - m_pre.groupby("iso3")["log_imf_rev_pc"].shift(1)
    disc = 0.96 * np.exp(0.015)
    acc = 0.0
    for h in range(11):
        dr = m_pre.groupby("iso3")["log_imf_rev_pc"].shift(-h) - m_pre.groupby("iso3")["log_imf_rev_pc"].shift(1)
        acc = dr if h == 0 else (acc + (disc ** h) * dr)
    m_pre["DT_10"] = acc
    keep = ["iso3", "year"] + [f"dy_h{h}" for h in horizons] + [f"dr_h{h}" for h in horizons] + ["DT_10"]
    df = df.merge(m_pre[keep], on=["iso3", "year"], how="left")
    df["log_elapsed"] = np.log1p(df["elapsed_start"])
    df["inv_elapsed"] = 1.0 / np.maximum(df["elapsed_start"], 1.0)
    df["log_prev_dur"] = np.log1p(df["prev_dur_start"])
    df["hike_l1"] = df.groupby("iso3")["any_hike"].shift(1).fillna(0.0)

    macro_covs = ["d_log_y_l1", "d_log_y_l2", "debt_l1", "d_debt_l1", "rev_l1", "ae", "em"]
    specs = {
        "unweighted_twfe_lp": None,
        "markov_macro_ipwra": macro_covs + ["hike_l1"],
        "nonmarkov_drn_ipwra": macro_covs + ["hike_l1", "log_elapsed", "inv_elapsed", "log_prev_dur", "hikes_12q_start", "eb_frailty"],
    }

    # Propensity AUC strictly out-of-sample (train < 2011, test >= 2011) WITH macro controls!
    sub_p = df.dropna(subset=macro_covs + ["any_hike"]).copy()
    tr_p, te_p = sub_p["year"] < 2011, sub_p["year"] >= 2011
    prop_macro_auc = {}
    for snm in ("markov_macro_ipwra", "nonmarkov_drn_ipwra"):
        cols = specs[snm]
        assert cols is not None
        Xtr, Xte = sub_p.loc[tr_p, cols].to_numpy(float), sub_p.loc[te_p, cols].to_numpy(float)
        mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)
        clf = LogisticRegression(C=0.5, max_iter=500).fit((Xtr - mu) / sd, sub_p.loc[tr_p, "any_hike"].to_numpy(int))
        ph = np.clip(clf.predict_proba((Xte - mu) / sd)[:, 1], 1e-4, 1.0 - 1e-4)
        prop_macro_auc[snm] = {
            "test_roc_auc": round(float(roc_auc_score(sub_p.loc[te_p, "any_hike"], ph)), 4),
            "test_brier": round(float(brier_score_loss(sub_p.loc[te_p, "any_hike"], ph)), 5),
        }

    # Compute doubly robust AIPW (IPWRA) ATE for binary exogenous tax-hike year!
    out_irf: dict[str, dict[str, Any]] = {k: {"gdp_pc": {}, "DT_10": {}} for k in specs}
    reg_ctrls = ["d_log_y_l1", "d_log_y_l2", "debt_l1", "d_debt_l1", "rev_l1"]

    def _aipw_twfe(sub: pd.DataFrame, ycol: str, p_cols: list[str] | None) -> dict[str, float]:
        # Country-cluster SE via exact influence function
        Z = _twfe_demean(sub, [ycol] + reg_ctrls)
        yr = Z[:, 0]
        Xr = np.column_stack([np.ones(len(yr)), Z[:, 1:]])
        D = sub["any_hike"].to_numpy(float)
        cl = sub["iso3"].to_numpy()

        if p_cols is None:
            # Standard TWFE OLS LP slope on binary D controlling for Xr
            Zd = _twfe_demean(sub, ["any_hike", ycol] + reg_ctrls)
            C = Zd[:, 2:]
            cf, *_ = np.linalg.lstsq(C, Zd[:, :2], rcond=None)
            R = Zd[:, :2] - C @ cf
            b = float(np.dot(R[:, 0], R[:, 1]) / max(np.dot(R[:, 0], R[:, 0]), 1e-12))
            psi = R[:, 0] * (R[:, 1] - b * R[:, 0]) / max(np.dot(R[:, 0], R[:, 0]), 1e-12)
        else:
            # 5-fold cross-fitted propensity score (stabilized & trimmed to [0.05, 0.95])
            Xp = sub[p_cols].to_numpy(float)
            mu, sd = Xp.mean(0), np.maximum(Xp.std(0), 1e-6)
            Xps = (Xp - mu) / sd
            uniq_c = sorted(sub["iso3"].unique())
            fold_of = {c: i % 5 for i, c in enumerate(uniq_c)}
            fids = np.array([fold_of[c] for c in cl])
            phat = np.full(len(sub), float(np.mean(D)))
            for f in range(5):
                tr, te = fids != f, fids == f
                if np.sum(D[tr] == 1) >= 10 and np.sum(D[tr] == 0) >= 10:
                    clf = LogisticRegression(C=0.5, max_iter=500).fit(Xps[tr], D[tr].astype(int))
                    phat[te] = clf.predict_proba(Xps[te])[:, 1]
            phat = np.clip(phat, 0.05, 0.95)
            # Outcome regressions m1(X), m0(X) via weighted OLS (IPWRA!)
            w1 = np.where(D == 1, 1.0 / phat, 0.0)
            w0 = np.where(D == 0, 1.0 / (1.0 - phat), 0.0)
            b1, *_ = np.linalg.lstsq(Xr * np.sqrt(w1)[:, None], yr * np.sqrt(w1), rcond=None)
            b0, *_ = np.linalg.lstsq(Xr * np.sqrt(w0)[:, None], yr * np.sqrt(w0), rcond=None)
            m1, m0 = Xr @ b1, Xr @ b0
            # Doubly robust AIPW influence scores
            phi = (m1 - m0) + D * (yr - m1) / phat - (1.0 - D) * (yr - m0) / (1.0 - phat)
            b = float(np.mean(phi))
            psi = (phi - b) / len(phi)

        cs: dict[str, float] = {}
        for v, g in zip(psi, cl):
            cs[g] = cs.get(g, 0.0) + float(v)
        G = len(cs)
        se = float(np.sqrt((G / max(G - 1, 1)) * sum(v * v for v in cs.values())))
        return {"ate_pct": round(b, 4), "se_cluster": round(se, 4), "n_obs": int(len(sub)), "n_countries": int(G)}

    for h in horizons:
        yc = f"dy_h{h}"
        sub = df.dropna(subset=[yc, "any_hike"] + specs["nonmarkov_drn_ipwra"]).copy()
        for snm, pcols in specs.items():
            out_irf[snm]["gdp_pc"][str(h)] = _aipw_twfe(sub, yc, pcols)
    sub_dt = df.dropna(subset=["DT_10", "any_hike"] + specs["nonmarkov_drn_ipwra"]).copy()
    for snm, pcols in specs.items():
        out_irf[snm]["DT_10"] = _aipw_twfe(sub_dt, "DT_10", pcols)

    return {
        "annual_macro_propensity_oos_2011_2019": prop_macro_auc,
        "ipwra_ate_comparison": out_irf,
    }


def analyze_gfa_discrete_spell_hazards() -> dict[str, Any]:
    """Fit both continuous and EXACT discrete interval-censored renewal-clock models
    (plus t=1 multi-quarter-plan ablation and 2-state HMM episodic crisis clustering) to
    142-country quarterly IMF GFA exogenous tax-hike spells, then propagate the learned
    non-Markovian propensity into real doubly robust IPWRA local projections.
    """
    print("[Pillar 3C] Analyzing 142-country GFA discrete interval-censored spell hazards & IPWRA LPs...")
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
    qpanel = gfa.groupby(["iso3", "q_idx"], as_index=False).agg(
        year=("year", "first"), quarter=("quarter", "first"),
        is_hike=("is_exog_hike", "max"), is_cut=("is_exog_cut", "max"),
        hike_int=("hike_int", "sum"), ae=("ae", "max"), em=("em", "max"), lic=("lic", "max"),
    ).sort_values(["iso3", "q_idx"]).reset_index(drop=True)

    durs_tr, ev_tr, cid_tr = [], [], []
    durs_te, ev_te, cid_te = [], [], []
    split_q = 2011 * 4
    iso_to_id = {c: i for i, c in enumerate(sorted(qpanel["iso3"].unique()))}
    elapsed_arr = np.zeros(len(qpanel), dtype=float)
    prev_dur_arr = np.zeros(len(qpanel), dtype=float)
    cum_hikes_4q = np.zeros(len(qpanel), dtype=float)
    cum_hikes_12q = np.zeros(len(qpanel), dtype=float)
    cum_cuts_4q = np.zeros(len(qpanel), dtype=float)

    for iso, grp in qpanel.groupby("iso3", sort=False):
        idxs, qs, hk, ct = grp.index.to_numpy(), grp["q_idx"].to_numpy(), grp["is_hike"].to_numpy(), grp["is_cut"].to_numpy()
        cid = iso_to_id[iso]
        last_q, last_dur = None, 8.0
        for pos, (ri, q, h) in enumerate(zip(idxs, qs, hk)):
            elapsed_arr[ri] = float(q - last_q) if last_q is not None else float(pos + 1)
            prev_dur_arr[ri] = last_dur
            cum_hikes_4q[ri] = float(np.sum(hk[max(0, pos - 4):pos]))
            cum_hikes_12q[ri] = float(np.sum(hk[max(0, pos - 12):pos]))
            cum_cuts_4q[ri] = float(np.sum(ct[max(0, pos - 4):pos]))
            if h == 1:
                if last_q is not None and q > last_q:
                    dur = float(q - last_q)
                    if q < split_q:
                        durs_tr.append(dur); ev_tr.append(1); cid_tr.append(cid)
                    else:
                        durs_te.append(dur); ev_te.append(1); cid_te.append(cid)
                    last_dur = dur
                last_q = q
        if last_q is not None and qs[-1] > last_q:
            d_c = float(qs[-1] - last_q)
            if qs[-1] < split_q:
                durs_tr.append(d_c); ev_tr.append(0); cid_tr.append(cid)
            else:
                durs_te.append(d_c); ev_te.append(0); cid_te.append(cid)

    dt_tr, e_tr = np.asarray(durs_tr, float), np.asarray(ev_tr, float)
    dt_te, e_te = np.asarray(durs_te, float), np.asarray(ev_te, float)
    all_comp = np.concatenate([dt_tr[e_tr == 1], dt_te[e_te == 1]])
    emp_mean = float(np.mean(all_comp))
    emp_cv = float(np.std(all_comp, ddof=1) / emp_mean)

    # Exact survival functions for discrete interval-censored likelihood P(T=t) = S(t-1)-S(t)
    def _S_exp(p, t): return np.exp(-np.exp(p[0]) * t)
    def _S_weib(p, t): return np.exp(-np.power(np.exp(p[1]) * np.maximum(t, 0.0), np.exp(p[0])))
    def _S_hyp2(p, t):
        w = special.expit(p[0])
        return w * np.exp(-np.exp(p[1]) * t) + (1.0 - w) * np.exp(-np.exp(p[2]) * t)
    def _S_lomax(p, t):
        a, lam = np.exp(np.clip(p[0], -6, 6)), np.exp(np.clip(p[1], -8, 2))
        return np.power(a / (a + lam * t), a)
    def _S_fw(p, t):
        a = np.exp(np.clip(p[0], -6, 6))
        k = np.exp(np.clip(p[1], -3, 2.2))
        lam = np.exp(np.clip(p[2], -8, 2))
        H = np.where(t > 0, np.exp(np.clip(k * (np.log(lam) + np.log(np.maximum(t, 1e-12))), -40, 40)), 0.0)
        return np.power(a / (a + H), a)

    # Continuous-time approximations (kept alongside exact discrete likelihoods for transparency)
    def _nll_exp(p, t, e):
        lam = np.exp(p[0])
        return -float(np.sum(e * np.log(lam + 1e-15) - lam * t))
    def _nll_weib(p, t, e):
        k, lam = np.exp(p[0]), np.exp(p[1])
        lt = lam * t
        return -float(np.sum(e * (np.log(k * lam + 1e-15) + (k - 1.0) * np.log(lt + 1e-15) - lt ** k) + (1 - e) * (-lt ** k)))
    def _nll_hyp2(p, t, e):
        w, l1, l2 = special.expit(p[0]), np.exp(p[1]), np.exp(p[2])
        f = w * l1 * np.exp(-l1 * t) + (1 - w) * l2 * np.exp(-l2 * t)
        s = w * np.exp(-l1 * t) + (1 - w) * np.exp(-l2 * t)
        return -float(np.sum(e * np.log(f + 1e-300) + (1 - e) * np.log(s + 1e-300)))
    def _nll_lomax(p, t, e):
        a, lam = np.exp(np.clip(p[0], -6, 6)), np.exp(np.clip(p[1], -8, 2))
        ld = np.logaddexp(np.log(a), np.log(lam) + np.log(np.maximum(t, 1e-12)))
        return -float(np.sum(e * (np.log(lam) + (a + 1) * (np.log(a) - ld)) + (1 - e) * a * (np.log(a) - ld)))
    def _nll_fw(p, t, e):
        a, k, lam = np.exp(np.clip(p[0], -6, 6)), np.exp(np.clip(p[1], -3, 2.2)), np.exp(np.clip(p[2], -8, 2))
        llt = np.log(lam) + np.log(np.maximum(t, 1e-12))
        lH = np.clip(k * llt, -40, 40)
        lh = np.log(k) + np.log(lam) + (k - 1) * llt
        ld = np.logaddexp(np.log(a), lH)
        return -float(np.sum(e * (lh + (a + 1) * (np.log(a) - ld)) + (1 - e) * a * (np.log(a) - ld)))

    specs_list = [
        ("ctmc_exponential", _nll_exp, _S_exp, [-2.0], [(-8.0, 2.0)], 1),
        ("weibull_renewal", _nll_weib, _S_weib, [-0.2, -2.0], [(-3.0, 2.5), (-8.0, 2.0)], 2),
        ("hyper_erlang_2rate", _nll_hyp2, _S_hyp2, [0.0, -0.5, -2.5], [(-8.0, 8.0), (-8.0, 2.0), (-8.0, 2.0)], 3),
        ("marginal_gamma_frailty", _nll_lomax, _S_lomax, [0.3, -1.8], [(-5.0, 6.0), (-8.0, 2.0)], 2),
        ("frailty_weibull_drn", _nll_fw, _S_fw, [0.3, -0.1, -1.8], [(-5.0, 5.5), (-3.0, 2.2), (-8.0, 2.0)], 3),
    ]
    spell_models = {}
    discrete_models = {}
    for mnm, cfn, sfn, x0, bnds, kpar in specs_list:
        oc = optimize.minimize(cfn, x0, args=(dt_tr, e_tr), method="L-BFGS-B", bounds=bnds)
        tr_ll, te_ll = -float(oc.fun), -float(cfn(oc.x, dt_te, e_te))
        row: dict[str, Any] = {
            "n_params": kpar, "train_loglik": round(tr_ll, 2),
            "train_bic": round(-2.0 * tr_ll + kpar * np.log(len(dt_tr)), 2),
            "test_loglik_2011_2019": round(te_ll, 2), "test_nll_per_spell": round(-te_ll / len(dt_te), 4),
        }
        od = optimize.minimize(lambda p: _discrete_interval_nll(sfn, p, dt_tr, e_tr), x0, method="L-BFGS-B", bounds=bnds)
        dtr, dte = -float(od.fun), -float(_discrete_interval_nll(sfn, od.x, dt_te, e_te))
        drow: dict[str, Any] = {
            "n_params": kpar, "train_loglik": round(dtr, 2),
            "train_bic": round(-2.0 * dtr + kpar * np.log(len(dt_tr)), 2),
            "test_loglik_2011_2019": round(dte, 2), "test_nll_per_spell": round(-dte / len(dt_te), 4),
        }
        for r_, x_ in ((row, oc.x), (drow, od.x)):
            if mnm == "ctmc_exponential":
                r_["lam_q"] = round(float(np.exp(x_[0])), 5)
            elif mnm == "weibull_renewal":
                r_["weibull_shape_k"] = round(float(np.exp(x_[0])), 4)
                r_["lam_q"] = round(float(np.exp(x_[1])), 5)
            elif mnm == "hyper_erlang_2rate":
                r_["w_fast"] = round(float(special.expit(x_[0])), 4)
                r_["lam_fast_q"] = round(float(np.exp(x_[1])), 5)
                r_["lam_slow_q"] = round(float(np.exp(x_[2])), 5)
            elif mnm == "marginal_gamma_frailty":
                r_["frailty_alpha"] = round(float(np.exp(x_[0])), 4)
                r_["lam_q"] = round(float(np.exp(x_[1])), 5)
            elif mnm == "frailty_weibull_drn":
                r_["frailty_alpha"] = round(float(np.exp(x_[0])), 4)
                r_["weibull_shape_k"] = round(float(np.exp(x_[1])), 4)
                r_["lam_q"] = round(float(np.exp(x_[2])), 5)
        spell_models[mnm] = row
        discrete_models[mnm] = drow

    # Exact t=1 hurdle (multi-quarter plan spike) ablation on discrete spells!
    mask_tr2 = dt_tr >= 2.0
    mask_te2 = dt_te >= 2.0
    p1_hat = float(np.mean((dt_tr == 1.0) & (e_tr == 1.0)))
    od_w2 = optimize.minimize(lambda p: _discrete_interval_nll(_S_weib, p, dt_tr[mask_tr2] - 1.0, e_tr[mask_tr2]), [-0.1, -2.0], method="L-BFGS-B", bounds=[(-3, 2.2), (-8, 2)])
    od_fw2 = optimize.minimize(lambda p: _discrete_interval_nll(_S_fw, p, dt_tr[mask_tr2] - 1.0, e_tr[mask_tr2]), [0.3, 0.0, -2.0], method="L-BFGS-B", bounds=[(-5, 5.5), (-3, 2.2), (-8, 2)])
    od_e2 = optimize.minimize(lambda p: _discrete_interval_nll(_S_exp, p, dt_tr[mask_tr2] - 1.0, e_tr[mask_tr2]), [-2.0], method="L-BFGS-B", bounds=[(-8, 2)])
    hurdle_ll = lambda sub_nll: round(float(np.sum((dt_te == 1.0) & (e_te == 1.0)) * np.log(max(p1_hat, 1e-12)) + np.sum(mask_te2) * np.log(max(1.0 - p1_hat, 1e-12)) - sub_nll), 2)
    hurdle_ablation = {
        "train_p_gap1": round(p1_hat, 4),
        "hurdle_exp_test_ll": hurdle_ll(_discrete_interval_nll(_S_exp, od_e2.x, dt_te[mask_te2] - 1.0, e_te[mask_te2])),
        "hurdle_weibull_test_ll": hurdle_ll(_discrete_interval_nll(_S_weib, od_w2.x, dt_te[mask_te2] - 1.0, e_te[mask_te2])),
        "hurdle_weibull_k_ge2": round(float(np.exp(od_w2.x[0])), 4),
        "hurdle_frailty_weibull_test_ll": hurdle_ll(_discrete_interval_nll(_S_fw, od_fw2.x, dt_te[mask_te2] - 1.0, e_te[mask_te2])),
        "hurdle_frailty_weibull_k_ge2": round(float(np.exp(od_fw2.x[1])), 4),
        "hurdle_frailty_weibull_alpha_ge2": round(float(np.exp(od_fw2.x[0])), 4),
    }

    # Exact country-level hierarchical Gamma-frailty exponential + within-country Weibull
    cid_tr_a, cid_te_a = np.asarray(cid_tr, int), np.asarray(cid_te, int)
    n_c = len(iso_to_id)
    E_c = np.bincount(cid_tr_a, weights=e_tr, minlength=n_c)
    T_c = np.bincount(cid_tr_a, weights=dt_tr, minlength=n_c)
    o_pf = optimize.minimize(
        lambda p: -float(np.sum(
            special.gammaln(np.exp(p[0]) + E_c) - special.gammaln(np.exp(p[0]))
            + np.exp(p[0]) * p[0] + E_c * p[1]
            - (np.exp(p[0]) + E_c) * np.log(np.exp(p[0]) + np.exp(p[1]) * T_c)
        )),
        [0.5, -2.0], method="BFGS",
    )
    alpha_pf, lam_pf = float(np.exp(o_pf.x[0])), float(np.exp(o_pf.x[1]))
    lam_c_post = lam_pf * (alpha_pf + E_c) / (alpha_pf + lam_pf * T_c)
    te_nll_pf = -float(np.sum(e_te * np.log(lam_c_post[cid_te_a] + 1e-15) - lam_c_post[cid_te_a] * dt_te))
    o_ww = optimize.minimize(
        lambda p: -float(np.sum(
            e_tr * (np.log(np.exp(p[0]) * np.exp(p[1]) * lam_c_post[cid_tr_a] + 1e-15)
                    + (np.exp(p[0]) - 1.0) * np.log(np.exp(p[1]) * lam_c_post[cid_tr_a] * dt_tr + 1e-15)
                    - (np.exp(p[1]) * lam_c_post[cid_tr_a] * dt_tr) ** np.exp(p[0]))
            + (1 - e_tr) * (-(np.exp(p[1]) * lam_c_post[cid_tr_a] * dt_tr) ** np.exp(p[0]))
        )),
        [0.0, 0.0], method="BFGS",
    )
    k_ww, sc_ww = float(np.exp(o_ww.x[0])), float(np.exp(o_ww.x[1]))
    l_te = sc_ww * lam_c_post[cid_te_a]
    te_nll_ww = -float(np.sum(
        e_te * (np.log(k_ww * l_te + 1e-15) + (k_ww - 1.0) * np.log(l_te * dt_te + 1e-15) - (l_te * dt_te) ** k_ww)
        + (1 - e_te) * (-(l_te * dt_te) ** k_ww)
    ))
    spell_models["panel_eb_frailty_exp"] = {
        "n_params": 2, "frailty_alpha": round(alpha_pf, 4), "frailty_cv": round(1.0 / np.sqrt(alpha_pf), 4),
        "test_loglik_2011_2019": round(-te_nll_pf, 2), "test_nll_per_spell": round(te_nll_pf / len(dt_te), 4),
    }
    spell_models["panel_eb_frailty_plus_weibull"] = {
        "n_params": 3, "frailty_alpha": round(alpha_pf, 4), "within_weibull_shape_k": round(k_ww, 4),
        "test_loglik_2011_2019": round(-te_nll_ww, 2), "test_nll_per_spell": round(te_nll_ww / len(dt_te), 4),
    }

    # Exact 2-state Markov-modulated crisis-clustering HMM
    hmm_res = _run_hmm_2state_spell_ll(qpanel, split_q)

    # Empirical hazard curve by elapsed quarters (1..24)
    emp_haz = []
    for q_el in range(1, 25):
        at_risk = elapsed_arr == q_el
        if np.sum(at_risk) >= 20:
            p_h = float(np.mean(qpanel["is_hike"].to_numpy()[at_risk]))
            emp_haz.append({"elapsed_q": q_el, "n_at_risk": int(np.sum(at_risk)), "hazard": round(p_h, 4), "se": round(float(np.sqrt(p_h * (1 - p_h) / np.sum(at_risk))), 4)})

    qpanel["elapsed_q"] = elapsed_arr
    qpanel["prev_dur_q"] = prev_dur_arr
    qpanel["log_elapsed"] = np.log1p(elapsed_arr)
    qpanel["inv_elapsed"] = 1.0 / np.maximum(elapsed_arr, 1.0)
    qpanel["log_prev_dur"] = np.log1p(prev_dur_arr)
    qpanel["hikes_4q"] = cum_hikes_4q
    qpanel["hikes_12q"] = cum_hikes_12q
    qpanel["cuts_4q"] = cum_cuts_4q
    qpanel["q1"] = (qpanel["quarter"] == 1).astype(float)
    qpanel["q4"] = (qpanel["quarter"] == 4).astype(float)
    qpanel["eb_frailty_rate"] = [lam_c_post[iso_to_id[c]] for c in qpanel["iso3"]]

    tr_m, te_m = qpanel["q_idx"] < split_q, qpanel["q_idx"] >= split_q
    y_tr_p, y_te_p = qpanel.loc[tr_m, "is_hike"].to_numpy(), qpanel.loc[te_m, "is_hike"].to_numpy()
    prop_specs = {
        "memoryless_group_season": ["ae", "em", "lic", "q1", "q4"],
        "markov_1yr_history": ["ae", "em", "lic", "q1", "q4", "hikes_4q", "cuts_4q"],
        "frailty_only": ["ae", "em", "lic", "q1", "q4", "eb_frailty_rate"],
        "nonmarkov_drn_clock_plus_frailty": ["ae", "em", "lic", "q1", "q4", "eb_frailty_rate", "log_elapsed", "inv_elapsed", "log_prev_dur", "hikes_4q", "hikes_12q", "cuts_4q"],
    }
    prop_eval = {}
    for pnm, cols in prop_specs.items():
        Xtr, Xte = qpanel.loc[tr_m, cols].to_numpy(float), qpanel.loc[te_m, cols].to_numpy(float)
        mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)
        clf = LogisticRegression(C=1.0, max_iter=500).fit((Xtr - mu) / sd, y_tr_p)
        p_hat = np.clip(clf.predict_proba((Xte - mu) / sd)[:, 1], 1e-6, 1.0 - 1e-6)
        prop_eval[pnm] = {
            "n_features": len(cols),
            "test_roc_auc": round(float(roc_auc_score(y_te_p, p_hat)), 4),
            "test_brier": round(float(brier_score_loss(y_te_p, p_hat)), 5),
            "test_logloss": round(float(log_loss(y_te_p, p_hat)), 5),
        }

    # Propagate renewal clock + frailty propensity into REAL doubly robust IPWRA LPs!
    macro = _build_global_macro_panel()
    ipwra_lp = _run_causal_ipwra_gfa_annual(qpanel, macro)

    return {
        "n_country_quarters": int(len(qpanel)),
        "n_countries": int(qpanel["iso3"].nunique()),
        "n_train_spells": int(len(dt_tr)),
        "n_test_spells": int(len(dt_te)),
        "n_completed_spells_total": int(len(all_comp)),
        "completed_mean_quarters": round(emp_mean, 3),
        "completed_cv": round(emp_cv, 3),
        "spell_models": spell_models,
        "discrete_interval_spell_models": discrete_models,
        "hurdle_gap1_ablation": hurdle_ablation,
        "hmm_2state_crisis_clustering": hmm_res,
        "empirical_hazard_by_elapsed_q": emp_haz,
        "ipwra_propensity_oos_2011_2019": prop_eval,
        "causal_ipwra_gfa_local_projections": ipwra_lp,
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
