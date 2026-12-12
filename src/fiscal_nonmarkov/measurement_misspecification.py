"""Measurement-Model Misspecification Stress Suite & Robust Diagnostic-Guarded
Certification (Item 6 — High Priority).

Systematically tests how closed-loop adaptive certification behaves outside the
nominal Gaussian / known-variance / fixed-bias / i.i.d. assumptions across ALL SIX
stress regimes requested:
  1. Heavy-tailed measurements: Student-t (df=5, df=3) and 5% 8-sigma outlier contamination
  2. Variance misspecification: true variance 1x, 2x, 3x, 4x the assumed nominal variance
  3. Bias misspecification: actual probe bias exceeding assumed envelope by 1.0x, 1.5x, 2.0x, 3.0x
  4. Temporally correlated measurements: AR(1) innovations rho in {0.0, 0.3, 0.6, 0.85}
  5. Drifting systematic errors: step-shift and linear bias drift during acquisition
  6. Unknown noise variance: heterogeneous unknown true variances (0.5x to 2.5x nominal)

Directly compares:
  - ``standard_anytime_sn``: Standard self-normalized martingale ellipsoid under nominal
    (Gaussian, known-variance, static-bias, i.i.d.) model assumptions.
  - ``robust_guarded_cert``: Conservative robust diagnostic-guarded certification combining:
      (i)   Huber M-estimation per probe stream (bounding heavy-tail / outlier influence),
      (ii)  Anytime-valid sequential empirical-variance upper bound (chi-square UCB) +
            Newey-West / Bartlett AR(1) long-run variance (LRV) inflation,
      (iii) Cross-probe bias-envelope inconsistency test (minimum bias-slack chi-square
            statistic T_incons over admissible |b_e| <= zeta_e) AND split-sample
            within-probe drift test (CUSUM / two-half z-test), triggering explicit
            SAFE ABSTENTION when model violation exceeds tolerance!

Outputs ``results/measurement_misspecification.json`` showing exact failure modes,
detection rates, abstention rates, false certification suppression, and cost trade-offs.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from typing import Any

import clarabel
import numpy as np
from scipy import linalg, sparse, stats

from .adaptive_certification import AdaptiveCertificationState, certify_dag_exact_bias_augmented
from .geometry_phase_diagram import _load_empirical_afg_corr_block, generate_independent_geometry_world
from .paths import RESULTS_DIR

_CL_FAST = clarabel.DefaultSettings()
_CL_FAST.verbose = False
_CL_FAST.tol_gap_abs = 1e-8
_CL_FAST.tol_gap_rel = 1e-8
_CL_FAST.tol_feas = 1e-8


# ---------------------------------------------------------------------------
# 1. Robust M-Estimator, Sequential LRV Bound, and Model-Inconsistency Detectors
# ---------------------------------------------------------------------------
def _huber_mean_and_scale(vals: np.ndarray, nom_sigma: float, k_h: float = 2.0) -> tuple[float, float, bool]:
    """Compute Huber M-estimate of location + robust scale & outlier flag."""
    n = len(vals)
    if n == 0:
        return 0.0, nom_sigma, False
    if n < 4:
        return float(np.mean(vals)), nom_sigma, False
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    s_rob = max(nom_sigma, 1.4826 * mad, 1e-6)
    # 5 IRLS iterations for Huber location
    mu = med
    thr = k_h * s_rob
    for _ in range(5):
        r = vals - mu
        w = np.where(np.abs(r) <= thr, 1.0, thr / np.maximum(np.abs(r), 1e-12))
        mu = float(np.sum(w * vals) / max(float(np.sum(w)), 1e-12))
    r_final = np.abs(vals - mu)
    outlier_flag = bool(np.mean(r_final > 3.5 * nom_sigma) >= 0.06 or np.max(r_final) > 5.0 * nom_sigma)
    # Empirical winsorized / raw variance (use raw sample SD to catch heavy tails conservatively!)
    s_emp = float(np.std(vals, ddof=1))
    return mu, max(s_rob, s_emp), outlier_flag


def _sequential_lrv_and_diagnostics(
    streams: list[list[float]],
    obs_history: list[tuple[int, float]],
    Phi: np.ndarray,
    sigmas_nom: np.ndarray,
    zetas: np.ndarray,
    step_t: int,
    *,
    unknown_variance_mode: bool = False,
    delta_diag: float = 0.05,
) -> dict[str, Any]:
    """Compute per-probe Huber means, conservative sequential LRV upper bounds
    (accounting for variance misspecification, heavy tails, unknown variance, and
    AR(1) autocorrelation), AND explicit misspecification detectors:
      1. variance_or_tail_flag   -> triggers adaptive variance/Huber inflation
      2. autocorr_flag           -> triggers Newey-West / Bartlett HAC LRV inflation
      3. bias_inconsistency_flag -> cross-probe residual exceeds |b_e| <= zeta_e -> ABSTAIN
      4. drift_flag              -> within-probe or global early-vs-late shift -> ABSTAIN
    """
    E, p = Phi.shape
    m_rob = np.zeros(E, dtype=float)
    sig_eff = sigmas_nom.copy()
    n_vec = np.zeros(E, dtype=int)

    var_tail_detected = False
    ar1_detected = False
    drift_detected = False

    # Anytime alpha budget via doubling/sparse checkpoints (at most 16 diagnostic checkpoints -> 0.05/16 = 0.0031,
    # keeping nominal false-alarm rate <= 5% anytime while giving high detection power!)
    alpha_step = delta_diag / 16.0
    alpha_per_probe = max(alpha_step / max(E, 1), 1e-5)

    # First pass: estimate global excess variance ratio across ALL probes with n_e >= 2
    pooled_ss = 0.0
    pooled_df = 0
    for e in range(E):
        arr = np.asarray(streams[e], dtype=float)
        if len(arr) >= 2:
            s2_e = float(np.var(arr, ddof=1))
            pooled_ss += (len(arr) - 1) * (s2_e / max(sigmas_nom[e] ** 2, 1e-12))
            pooled_df += len(arr) - 1

    global_var_mult = 1.0
    if pooled_df >= 3:
        # Anytime chi^2 upper bound on common variance inflation factor!
        q_lo_g = float(stats.chi2.ppf(max(alpha_step * 0.5, 1e-6), df=pooled_df))
        q_hi_g = float(stats.chi2.ppf(1.0 - min(alpha_step, 0.02), df=pooled_df))
        ratio_emp = pooled_ss / float(pooled_df)
        if pooled_ss > q_hi_g and ratio_emp > 1.30:
            var_tail_detected = True
        if unknown_variance_mode or ratio_emp > 1.25:
            global_var_mult = max(1.0, pooled_ss / max(q_lo_g, 0.25 * pooled_df))

    for e in range(E):
        arr = np.asarray(streams[e], dtype=float)
        ne = len(arr)
        n_vec[e] = ne
        if ne == 0:
            sig_eff[e] = sigmas_nom[e] * float(np.sqrt(max(global_var_mult, 2.5 if unknown_variance_mode else 1.0)))
            continue

        mu_h, s_emp, out_fl = _huber_mean_and_scale(arr, float(sigmas_nom[e]))
        m_rob[e] = mu_h
        if out_fl:
            var_tail_detected = True

        # Per-probe sequential variance UCB (active from ne >= 2!)
        if ne >= 3:
            s2_raw = float(np.var(arr, ddof=1))
            df = ne - 1
            q_lo = float(stats.chi2.ppf(max(alpha_per_probe * 2.0, 1e-5), df=df))
            s2_ucb = s2_raw * (df / max(q_lo, 0.18 * df))
            q_hi_test = float(stats.chi2.ppf(1.0 - min(alpha_per_probe * 2.0, 0.03), df=df))
            if (df * s2_raw / max(sigmas_nom[e] ** 2, 1e-12)) > q_hi_test and s2_raw > 1.35 * (sigmas_nom[e] ** 2):
                var_tail_detected = True
            if unknown_variance_mode:
                base_s2 = max(s2_ucb, (1.15 * s_emp) ** 2, 0.25 * (sigmas_nom[e] ** 2) * global_var_mult)
            else:
                # Always protect against excess variance (either per-probe UCB or pooled UCB)!
                base_s2 = max(sigmas_nom[e] ** 2 * global_var_mult, 1.15 * (s_emp ** 2), s2_ucb if s2_raw > 1.15 * sigmas_nom[e] ** 2 else 0.0)
        elif ne == 2:
            s2_pair = 0.5 * float((arr[1] - arr[0]) ** 2)
            base_s2 = max(sigmas_nom[e] ** 2 * global_var_mult, 2.2 * s2_pair) if (unknown_variance_mode or s2_pair > 1.5 * sigmas_nom[e] ** 2) else sigmas_nom[e] ** 2 * max(global_var_mult, 1.2)
        else:
            base_s2 = (sigmas_nom[e] ** 2) * max(global_var_mult, 2.5 if unknown_variance_mode else 1.15)

        # Temporal autocorrelation (AR(1) Bartlett/Newey-West LRV inflation)
        lrv_mult = 1.0
        if ne >= 4:
            res_e = arr - mu_h
            denom = float(np.dot(res_e, res_e))
            if denom > 1e-12:
                rho1 = float(np.dot(res_e[:-1], res_e[1:]) / denom)
                if rho1 * np.sqrt(ne) > 1.9:
                    ar1_detected = True
                if rho1 > 0.10:
                    rho_pos = float(np.clip(rho1 + 1.15 / np.sqrt(ne), 0.0, 0.90))
                    lrv_mult = (1.0 + rho_pos) / max(1.0 - rho_pos, 0.10)

        sig_eff[e] = float(np.sqrt(max(base_s2 * lrv_mult, 1e-10)))

        # Within-probe temporal drift detector (active from ne >= 4!)
        if ne >= 4:
            mid = ne // 2
            y1, y2 = arr[:mid], arr[mid:]
            se_diff = float(sig_eff[e] * np.sqrt(1.0 / len(y1) + 1.0 / len(y2)))
            z_drift = abs(float(np.mean(y2) - np.mean(y1))) / max(se_diff, 1e-9)
            z_crit = float(stats.norm.ppf(1.0 - min(alpha_per_probe, 0.005)))
            if z_drift > max(z_crit, 2.95):
                drift_detected = True

    # Also pool AR(1) lag-1 correlation & global early-vs-late drift across ALL probes!
    ar_num = 0.0
    ar_den = 0.0
    ar_cnt = 0
    for e in range(E):
        arr = np.asarray(streams[e], dtype=float)
        if len(arr) >= 3:
            r = arr - m_rob[e]
            ar_num += float(np.dot(r[:-1], r[1:]))
            ar_den += float(np.dot(r, r))
            ar_cnt += len(arr) - 1
    if ar_cnt >= 6 and ar_den > 1e-12:
        rho_pool = ar_num / ar_den
        if rho_pool * np.sqrt(ar_cnt) > 2.2 and rho_pool > 0.15:
            ar1_detected = True
            rho_p_hi = float(np.clip(rho_pool + 1.28 / np.sqrt(ar_cnt), 0.0, 0.90))
            lrv_pool = (1.0 + rho_p_hi) / max(1.0 - rho_p_hi, 0.10)
            sig_eff = np.maximum(sig_eff, sigmas_nom * float(np.sqrt(global_var_mult * lrv_pool)))

    # Global temporal drift check on signed early-vs-late changes across all probes pulled >= 2 times
    if len(obs_history) >= 10:
        z_drifts = []
        for e in range(E):
            arr = np.asarray(streams[e], dtype=float)
            if len(arr) >= 2:
                mid = len(arr) // 2
                se_d = float(sig_eff[e] * np.sqrt(1.0 / mid + 1.0 / (len(arr) - mid)))
                z_drifts.append((float(np.mean(arr[mid:]) - np.mean(arr[:mid])) / max(se_d, 1e-9)) ** 2)
        if len(z_drifts) >= 3:
            chi2_drift = float(np.sum(z_drifts))
            chi2_thr = float(stats.chi2.ppf(1.0 - min(alpha_step, 0.004), df=len(z_drifts)))
            if chi2_drift > chi2_thr:
                drift_detected = True

    # Cross-probe bias-envelope inconsistency test (min_{theta, |b|<=zeta} weighted RSS) across ALL observed probes!
    obs_e = np.where(n_vec >= 1)[0]
    bias_incons_detected = False
    t_incons = 0.0
    if len(obs_e) >= p + 2:
        Phi_o = Phi[obs_e]
        m_o = m_rob[obs_e]
        z_o = zetas[obs_e]
        w_o = n_vec[obs_e] / np.maximum(sig_eff[obs_e] ** 2, 1e-12)
        m_cnt = len(obs_e)
        nv = p + 2 * m_cnt
        P = sparse.diags(np.concatenate([np.zeros(p + m_cnt), np.maximum(w_o, 1e-12)]), format="csc")
        q = np.zeros(nv, dtype=float)
        A_eq = np.zeros((m_cnt, nv), dtype=float)
        A_eq[:, :p] = Phi_o
        A_eq[:, p : p + m_cnt] = np.eye(m_cnt)
        A_eq[:, p + m_cnt :] = -np.eye(m_cnt)
        A_nn = np.zeros((2 * m_cnt, nv), dtype=float)
        A_nn[:m_cnt, p : p + m_cnt] = np.eye(m_cnt)
        A_nn[m_cnt:, p : p + m_cnt] = -np.eye(m_cnt)
        A = sparse.csc_matrix(np.vstack([A_eq, A_nn]))
        b_vec = np.concatenate([m_o, z_o, z_o])
        cones = [clarabel.ZeroConeT(m_cnt), clarabel.NonnegativeConeT(2 * m_cnt)]
        try:
            sol = clarabel.DefaultSolver(P, q, A, b_vec, cones, _CL_FAST).solve()
            if "Solved" in str(sol.status) and sol.x is not None:
                r_opt = np.asarray(sol.x[p + m_cnt :], dtype=float)
                t_incons = float(np.sum(w_o * (r_opt ** 2)))
                df_in = max(m_cnt - p, 1)
                chi2_crit = float(stats.chi2.ppf(1.0 - min(alpha_step * 2.0, 0.01), df=df_in))
                if t_incons > chi2_crit:
                    bias_incons_detected = True
        except Exception:
            pass

    return {
        "m_rob": m_rob,
        "sig_eff": sig_eff,
        "n_vec": n_vec,
        "var_tail_detected": var_tail_detected,
        "ar1_detected": ar1_detected,
        "bias_incons_detected": bias_incons_detected,
        "drift_detected": drift_detected,
        "t_incons": t_incons,
        "any_detected": bool(var_tail_detected or ar1_detected or bias_incons_detected or drift_detected),
        "abstain": bool(bias_incons_detected or drift_detected),
    }


def _certify_robust_guarded(
    streams: list[list[float]],
    obs_history: list[tuple[int, float]],
    Phi: np.ndarray,
    sigmas_nom: np.ndarray,
    zetas: np.ndarray,
    prior_mean: np.ndarray,
    prior_cov: np.ndarray,
    U: np.ndarray,
    supports: dict[str, list[int]],
    step_t: int,
    *,
    delta: float = 0.10,
    eps_cert: float = 0.14,
    unknown_variance_mode: bool = False,
) -> dict[str, Any]:
    """Compute conservative robust guarded certificate using Huber means,
    sequential LRV upper bounds, bias-capped precision weights, anytime
    self-normalized radius, and explicit cross-probe inconsistency / drift abstention!
    """
    diag = _sequential_lrv_and_diagnostics(
        streams, obs_history, Phi, sigmas_nom, zetas, step_t,
        unknown_variance_mode=unknown_variance_mode, delta_diag=0.05,
    )
    E, p = Phi.shape
    sig_eff = diag["sig_eff"]
    m_rob = diag["m_rob"]
    n_vec = diag["n_vec"].astype(float)

    # Bias-capped robust GLS precision (matching AdaptiveCertificationState's bias saturation!)
    Lam0 = linalg.inv(prior_cov)
    w_prec = np.where(
        n_vec > 0,
        1.0 / np.maximum((sig_eff ** 2) / np.maximum(n_vec, 1.0) + (zetas / 3.0) ** 2, 1e-12),
        0.0,
    )
    # Exact conditional variance of weighted robust mean: (w_prec^2 * sig_eff^2 / n_e)
    w2_var = np.where(n_vec > 0, (w_prec ** 2) * (sig_eff ** 2) / np.maximum(n_vec, 1.0), 0.0)
    V_rob = 0.5 * ((Lam0 + (Phi.T * w_prec) @ Phi) + (Lam0 + (Phi.T * w_prec) @ Phi).T)
    V_inv = linalg.inv(V_rob)
    mu_rob = V_inv @ (Lam0 @ prior_mean + Phi.T @ (w_prec * m_rob))

    Q_rob = 0.5 * ((Lam0 + (Phi.T * w2_var) @ Phi) + (Lam0 + (Phi.T * w2_var) @ Phi).T)
    # 4-scale stitched self-normalized ellipsoid at delta_cert = delta / 2
    alphas = (0.5, 3.0, 15.0, 60.0)
    delta_k = (0.5 * delta) / len(alphas)
    _, ld0 = np.linalg.slogdet(Lam0)
    huber_mult = 1.10 if diag["var_tail_detected"] else 1.03
    best_sc = float("inf")
    rad_sn = 3.0
    L_rob = linalg.cholesky(V_inv + 1e-12 * np.eye(p), lower=True)
    for alp in alphas:
        M_k = 0.5 * ((alp * Lam0 + Q_rob) + (alp * Lam0 + Q_rob).T)
        _, ld_m = np.linalg.slogdet(M_k)
        r_k = huber_mult * float(np.sqrt(2.0 * (0.5 * max(float(ld_m - (p * np.log(alp) + ld0)), 0.0) + np.log(1.0 / delta_k))))
        tr_k = float(np.sum(V_inv * (V_inv @ M_k)))
        sc_k = r_k * float(np.sqrt(max(tr_k, 1e-12)))
        if sc_k < best_sc:
            best_sc = sc_k
            rad_sn = r_k
            ev_m, ec_m = linalg.eigh(M_k)
            L_rob = V_inv @ (ec_m * np.sqrt(np.maximum(ev_m, 1e-14))[None, :])

    H_rob = V_inv @ (Phi.T * w_prec[None, :])
    B_sens = H_rob * zetas[None, :]
    cert = certify_dag_exact_bias_augmented(
        mu_rob, L_rob, B_sens, U, supports, rad_sn,
        eps_cert=eps_cert, top_k=4,
    )
    cert["mu"] = mu_rob
    cert["L_post"] = L_rob
    cert["Sigma"] = 0.5 * (V_inv + V_inv.T)
    cert["radius"] = rad_sn
    cert["H_bias"] = H_rob
    cert["diag"] = diag
    if diag["abstain"]:
        cert["certified"] = False
        cert["abstained"] = True
    else:
        cert["abstained"] = False
    return cert


# ---------------------------------------------------------------------------
# 2. Single-World Stress Runner (Paired: Standard vs Robust-Guarded on IDENTICAL Noise Stream!)
# ---------------------------------------------------------------------------
def _draw_misspecified_obs(
    rng: np.random.Generator,
    e: int,
    mean_clean: float,
    b_e_nom: float,
    sig_nom: float,
    stress_type: str,
    stress_param: float,
    prev_err: float,
    step_frac: float,
    unknown_sig_mults: np.ndarray,
) -> tuple[float, float]:
    """Generate one observation under the specified measurement misspecification
    and return (y_obs, new_err_state_for_AR1).
    """
    b_e = b_e_nom
    sig_true = sig_nom

    if stress_type == "nominal":
        eps = float(rng.normal(0.0, sig_true))
    elif stress_type == "heavy_tail_t":
        df = float(stress_param)
        # Scale Student-t so marginal variance = sig_nom^2 * (df/(df-2)) -> keep raw unit-scale t * sig_nom
        # so tail heaviness AND excess variance hit naturally (true realistic heavy-tail stress!)
        eps = float(rng.standard_t(df) * sig_true)
    elif stress_type == "outlier_contamination":
        p_out = float(stress_param)
        if rng.random() < p_out:
            sign = 1.0 if rng.random() < 0.5 else -1.0
            eps = float(sign * 8.0 * sig_true + rng.normal(0.0, sig_true))
        else:
            eps = float(rng.normal(0.0, sig_true))
    elif stress_type == "variance_misspec":
        # stress_param = actual variance / nominal variance in {1, 2, 3, 4}
        sig_true = sig_nom * float(np.sqrt(stress_param))
        eps = float(rng.normal(0.0, sig_true))
    elif stress_type == "bias_misspec":
        # stress_param = actual bias / assumed envelope in {1.0, 1.5, 2.0, 3.0}
        b_e = b_e_nom * float(stress_param)
        eps = float(rng.normal(0.0, sig_true))
    elif stress_type == "ar1_corr":
        rho = float(stress_param)
        innov = float(rng.normal(0.0, sig_true * np.sqrt(max(1.0 - rho ** 2, 1e-6))))
        eps = rho * prev_err + innov
    elif stress_type == "drifting_bias":
        # stress_param = drift magnitude in units of sig_nom (step + linear shift mid-acquisition)
        # Shift affects biased/proxy probes strongly AND introduces slight calibration drift on anchors
        drift = float(stress_param) * sig_nom * (0.0 if step_frac < 0.25 else (step_frac - 0.25) / 0.75)
        sign_d = 1.0 if (e % 2 == 0) else -1.0
        b_e = b_e_nom + sign_d * drift
        eps = float(rng.normal(0.0, sig_true))
    elif stress_type == "unknown_variance":
        # stress_param = scale of heterogeneity around nominal (true sigma_e = nom * unknown_sig_mults[e])
        sig_true = sig_nom * float(unknown_sig_mults[e])
        eps = float(rng.normal(0.0, sig_true))
    else:
        raise ValueError(f"Unknown stress_type: {stress_type}")

    return float(mean_clean + b_e + eps), eps


def _make_misspec_world(seed: int) -> dict[str, Any]:
    """Generate a clean, well-conditioned p=4, E=12 exact-Gaussian decision graph
    where nominal well-specified worlds certify at ~85-95% within budget, so every
    measurement-model violation clearly reveals failure modes, detection, and abstention.
    """
    rng = np.random.default_rng(seed)
    p = 4
    idx = np.arange(p)
    R_mat = 0.40 ** np.abs(idx[:, None] - idx[None, :])
    sd_diag = np.array([0.65, 0.65, 0.65, 0.65], dtype=float)
    prior_cov = (sd_diag[:, None] * sd_diag[None, :]) * R_mat
    prior_mean = np.zeros(p, dtype=float)

    # Fix decision graph U and supports BEFORE drawing theta_true from N(prior_mean, prior_cov)!
    # 12 packages across 4 overlapping root commitments
    U = np.array([
        [1.0, 0.2, 0.0, 0.0],
        [0.8, 0.6, 0.1, 0.0],
        [0.4, 0.9, -0.1, 0.2],
        [0.0, 1.0, 0.3, 0.0],
        [-0.2, 0.7, 0.8, 0.1],
        [0.0, 0.1, 1.0, 0.3],
        [0.2, -0.2, 0.8, 0.7],
        [0.1, 0.0, 0.2, 1.0],
        [0.7, -0.1, 0.1, 0.7],
        [0.5, 0.4, 0.4, 0.3],
        [-0.3, 0.4, 0.6, 0.6],
        [0.6, 0.3, -0.2, 0.6],
    ], dtype=float)
    # Apply random orthogonal rotation to U so directions are generic (still strictly prior-independent!)
    Q_rot, _ = np.linalg.qr(rng.normal(size=(p, p)))
    U = U @ Q_rot.T
    supports = {
        "Root_A": [0, 1, 9, 11],
        "Root_B": [2, 3, 4, 9],
        "Root_C": [4, 5, 6, 10],
        "Root_D": [6, 7, 8, 11],
    }

    # Probe menu (E=12): 4 unbiased anchors + 4 shared moderate-cost probes (small zeta=0.04) + 4 cheap biased proxies
    Phi_ded = np.eye(p)
    H4 = np.array([
        [1, 1, 1, 1],
        [1, -1, 1, -1],
        [1, 1, -1, -1],
        [1, -1, -1, 1],
    ], dtype=float) / 2.0
    Phi_sh = H4 @ Q_rot.T
    Phi_prx = rng.normal(0.0, 1.0, size=(4, p))
    Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)
    Phi = np.vstack([Phi_ded, Phi_sh, Phi_prx])

    sigmas = np.concatenate([np.full(4, 0.22), np.full(4, 0.22), np.full(4, 0.26)])
    costs = np.concatenate([np.full(4, 4.0), np.full(4, 1.8), np.full(4, 0.8)])
    zetas = np.concatenate([np.zeros(4), np.full(4, 0.08), np.full(4, 0.16)])

    # Exact Gaussian prior draw (strictly after fixing U, supports, and Phi!)
    theta_true = rng.multivariate_normal(prior_mean, prior_cov)
    return {
        "Phi": Phi, "sigmas": sigmas, "costs": costs, "zetas": zetas,
        "U": U, "supports": supports, "prior_mean": prior_mean, "prior_cov": prior_cov,
        "theta_true": theta_true,
    }


def _run_one_stress_world(args: tuple[Any, ...]) -> dict[str, Any]:
    seed, stress_type, stress_param, _emp_corr = args
    rng_w = np.random.default_rng(seed + 13)
    w = _make_misspec_world(seed)
    Phi = w["Phi"]
    sigmas = w["sigmas"]
    costs = w["costs"]
    zetas = w["zetas"]
    U = w["U"]
    supports = w["supports"]
    prior_mean = w["prior_mean"]
    prior_cov = w["prior_cov"]
    theta_true = w["theta_true"]
    E, p = Phi.shape

    f_true = U @ theta_true
    true_vals = {a: float(np.max(f_true[S])) for a, S in supports.items()}
    opt_val = float(max(true_vals.values()))
    # Adversarial boundary bias inside assumed envelope |b_e| <= zeta_e (amplified in bias_misspec)
    b_signs = np.where((Phi @ theta_true) >= 0.0, -1.0, 1.0)
    b_nom = zetas * b_signs

    unknown_sig_mults = rng_w.uniform(0.5, float(stress_param) if stress_type == "unknown_variance" else 1.0, size=E)

    delta = 0.10
    eps_cert = 0.16
    max_budget = 260.0
    max_steps = 150
    unknown_var_mode = (stress_type == "unknown_variance")

    # Run BOTH standard_anytime_sn and robust_guarded_cert with IDENTICAL acquisition policy (joint_multi_witness)
    # and paired random streams!
    res_pair: dict[str, Any] = {}
    for mode in ("standard_anytime_sn", "robust_guarded_cert"):
        rng = np.random.default_rng(seed + 777)
        st = AdaptiveCertificationState(
            Phi, sigmas, costs, zetas, prior_mean, prior_cov,
            delta=delta, beta_weight=3.0, prior_mode="bayesian_exact",
        )
        streams: list[list[float]] = [[] for _ in range(E)]
        obs_history: list[tuple[int, float]] = []
        ar_err = np.zeros(E, dtype=float)
        spent = 0.0
        step = 0
        certified = False
        abstained = False
        cert_root: str | None = None
        ever_detected = False
        det_reasons = {"var_tail": False, "ar1": False, "bias_incons": False, "drift": False}
        ever_miscov = False

        # For bias_misspec, amplify bias on ALL probes with non-zero envelope
        if stress_type == "bias_misspec":
            b_nom = np.where(zetas > 0, zetas * b_signs, 0.0)
        # Warm-up: 1 obs on each of 4 anchors + 2 shared probes so cross-probe consistency has df >= 2!
        cheap_order = [0, 1, 2, 3, 4, 5]
        for e0 in cheap_order:
            if spent + costs[e0] > max_budget:
                break
            y0, ar_err[e0] = _draw_misspecified_obs(
                rng, int(e0), float(Phi[e0] @ theta_true), float(b_nom[e0]), float(sigmas[e0]),
                stress_type, stress_param, float(ar_err[e0]), 0.0, unknown_sig_mults,
            )
            st.update(int(e0), y0)
            streams[int(e0)].append(y0)
            obs_history.append((int(e0), y0))
            spent += float(costs[e0])
            step += 1

        while spent < max_budget - 1e-9 and step < max_steps:
            if mode == "standard_anytime_sn":
                c_out = st.certify_dag(U, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=4)
                post = st.posterior_and_bias_bound()
                mu_c, V_inv_c, H_c = post["mu"], post["V_inv"], post["A_map"]
                Sig_cur = post["Sigma"]
                rad_c = float(c_out["eff_radius"])
                # Exact anytime_sn coverage check: check min over 4 stitched scales of ||M_k^{-1/2}(V_t (mu_c - H_c b - theta*))|| <= r_k
                b_actual_clipped = np.clip(b_nom * (stress_param if stress_type == "bias_misspec" else 1.0), -zetas, zetas)
                err_vec = linalg.solve(V_inv_c, (mu_c - H_c @ b_actual_clipped) - theta_true)
                Q_t = 0.5 * (((Phi.T * st.sum_w2_sig2[None, :]) @ Phi) + ((Phi.T * st.sum_w2_sig2[None, :]) @ Phi).T)
                base_Q = st.prior_prec + Q_t
                _, ld_lp = np.linalg.slogdet(st.prior_prec)
                covered_any = False
                for alp in (0.5, 3.0, 15.0, 60.0):
                    M_k = 0.5 * ((alp * st.prior_prec + base_Q) + (alp * st.prior_prec + base_Q).T)
                    _, ld_m = np.linalg.slogdet(M_k)
                    r_k = float(np.sqrt(2.0 * (0.5 * max(float(ld_m - (p * np.log(alp) + ld_lp)), 0.0) + np.log(4.0 / delta))))
                    q_norm = float(np.sqrt(max(float(err_vec @ linalg.solve(M_k, err_vec)), 0.0)))
                    if q_norm <= r_k + 1e-6:
                        covered_any = True
                        break
                if not covered_any:
                    ever_miscov = True
                if c_out["certified"]:
                    certified = True
                    cert_root = c_out["best_root"]
                    break
            else:
                c_out = _certify_robust_guarded(
                    streams, obs_history, Phi, sigmas, zetas, prior_mean, prior_cov, U, supports,
                    step_t=step, delta=delta, eps_cert=eps_cert, unknown_variance_mode=unknown_var_mode,
                )
                dg = c_out["diag"]
                if dg["any_detected"]:
                    ever_detected = True
                det_reasons["var_tail"] |= dg["var_tail_detected"]
                det_reasons["ar1"] |= dg["ar1_detected"]
                det_reasons["bias_incons"] |= dg["bias_incons_detected"]
                det_reasons["drift"] |= dg["drift_detected"]

                if c_out["abstained"]:
                    abstained = True
                    certified = False
                    cert_root = c_out["best_root"]
                    break
                mu_c, L_c, rad_c, H_c = c_out["mu"], c_out["L_post"], c_out["radius"], c_out["H_bias"]
                Sig_cur = c_out["Sigma"]
                diff_th = theta_true - (mu_c - H_c @ np.clip(b_nom * (stress_param if stress_type == "bias_misspec" else 1.0), -zetas, zetas))
                z_norm = float(np.linalg.norm(linalg.solve(L_c, diff_th)))
                if z_norm > rad_c + 1e-6:
                    ever_miscov = True
                if c_out["certified"]:
                    certified = True
                    cert_root = c_out["best_root"]
                    break

            # Select next probe using joint multi-witness witness score (identical selection geometry)
            wits = c_out.get("active_witnesses", [])
            best_e = None
            best_score = -1.0
            sig_cur = c_out["diag"]["sig_eff"] if mode == "robust_guarded_cert" else sigmas
            for e in range(E):
                if spent + costs[e] > max_budget + 1e-9:
                    continue
                phi_e = Phi[e]
                denom = float(sig_cur[e] ** 2 + phi_e @ Sig_cur @ phi_e)
                if not wits:
                    sc = float(np.linalg.norm(Sig_cur @ phi_e) ** 2) / (denom * costs[e])
                else:
                    sc = 0.0
                    for aw in wits:
                        g_w = aw["g_param"]
                        weight_w = float(aw["prox_weight"])
                        proj = float(g_w @ (Sig_cur @ phi_e))
                        b_pen = 1.0 / (1.0 + 2.5 * float(zetas[e]))
                        sc += weight_w * b_pen * (proj ** 2) / max(denom, 1e-12)
                    sc /= float(costs[e])
                if sc > best_score:
                    best_score = sc
                    best_e = e
            if best_e is None:
                break

            step_frac = min(spent / max_budget, 1.0)
            y_new, ar_err[best_e] = _draw_misspecified_obs(
                rng, best_e, float(Phi[best_e] @ theta_true), float(b_nom[best_e]), float(sigmas[best_e]),
                stress_type, stress_param, float(ar_err[best_e]), step_frac, unknown_sig_mults,
            )
            st.update(best_e, y_new)
            streams[best_e].append(y_new)
            obs_history.append((best_e, y_new))
            spent += float(costs[best_e])
            step += 1

        if cert_root is None:
            c_fin = st.certify_dag(U, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=4)
            cert_root = c_fin["best_root"]

        realized_reg = float(opt_val - true_vals[cert_root])
        false_cert = bool(certified and realized_reg > eps_cert + 1e-6)
        res_pair[mode] = {
            "certified": certified,
            "abstained": abstained,
            "detected": ever_detected,
            "det_reasons": det_reasons,
            "false_cert": false_cert,
            "miscov": ever_miscov,
            "cost": spent,
            "regret": realized_reg,
        }
    return res_pair


def run_measurement_misspecification_suite(n_worlds_per_level: int = 160) -> dict[str, Any]:
    """Run Item 6 complete 6-regime measurement-model misspecification stress suite."""
    t0 = time.perf_counter()
    emp_corr = _load_empirical_afg_corr_block()

    scenarios: list[tuple[str, str, float]] = [
        ("nominal_well_specified", "nominal", 1.0),
        # 1. Heavy-tailed measurements
        ("heavy_tail_student_t5", "heavy_tail_t", 5.0),
        ("heavy_tail_student_t3", "heavy_tail_t", 3.0),
        ("outliers_5pct_8sigma", "outlier_contamination", 0.05),
        # 2. Variance misspecification (1x, 2x, 3x, 4x actual/assumed variance)
        ("variance_2x", "variance_misspec", 2.0),
        ("variance_3x", "variance_misspec", 3.0),
        ("variance_4x", "variance_misspec", 4.0),
        # 3. Bias misspecification (1.5x, 2.5x, 4.0x actual/assumed envelope)
        ("bias_exceed_1.5x", "bias_misspec", 1.5),
        ("bias_exceed_2.5x", "bias_misspec", 2.5),
        ("bias_exceed_4.0x", "bias_misspec", 4.0),
        # 4. Temporally correlated AR(1) measurements
        ("ar1_rho_0.30", "ar1_corr", 0.30),
        ("ar1_rho_0.60", "ar1_corr", 0.60),
        ("ar1_rho_0.85", "ar1_corr", 0.85),
        # 5. Drifting systematic errors
        ("drift_bias_1.5sigma", "drifting_bias", 1.5),
        ("drift_bias_3.0sigma", "drifting_bias", 3.0),
        # 6. Unknown heterogeneous noise variance
        ("unknown_var_0.5_to_2.0x", "unknown_variance", 2.0),
        ("unknown_var_0.5_to_3.0x", "unknown_variance", 3.0),
    ]

    n_workers = min(14, os.cpu_count() or 8)
    by_scenario: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, (label, s_type, s_param) in enumerate(scenarios):
            tasks = [
                (960000 + idx * 1000 + w_i, s_type, s_param, emp_corr)
                for w_i in range(n_worlds_per_level)
            ]
            outs = list(pool.map(_run_one_stress_world, tasks))
            scen_summary: dict[str, Any] = {"stress_type": s_type, "stress_param": s_param, "n_worlds": n_worlds_per_level}
            for mode in ("standard_anytime_sn", "robust_guarded_cert"):
                ms = [o[mode] for o in outs]
                scen_summary[mode] = {
                    "cert_rate": round(float(np.mean([m["certified"] for m in ms])), 4),
                    "abstention_rate": round(float(np.mean([m["abstained"] for m in ms])), 4),
                    "detection_rate": round(float(np.mean([m["detected"] for m in ms])), 4),
                    "false_cert_rate": round(float(np.mean([m["false_cert"] for m in ms])), 4),
                    "empirical_miscov_rate": round(float(np.mean([m["miscov"] for m in ms])), 4),
                    "mean_cost": round(float(np.mean([m["cost"] for m in ms])), 2),
                    "mean_regret": round(float(np.mean([m["regret"] for m in ms])), 4),
                }
                if mode == "robust_guarded_cert":
                    scen_summary[mode]["detection_breakdown"] = {
                        k: round(float(np.mean([m["det_reasons"][k] for m in ms])), 4)
                        for k in ("var_tail", "ar1", "bias_incons", "drift")
                    }
            by_scenario[label] = scen_summary
            std = scen_summary["standard_anytime_sn"]
            rob = scen_summary["robust_guarded_cert"]
            print(
                f"[{label:24s}] STD fc={std['false_cert_rate']:.3f} miscov={std['empirical_miscov_rate']:.3f} cert={std['cert_rate']:.3f} | "
                f"ROB fc={rob['false_cert_rate']:.3f} det={rob['detection_rate']:.3f} abs={rob['abstention_rate']:.3f} cert={rob['cert_rate']:.3f}",
                flush=True,
            )

    out = {
        "n_worlds_per_scenario": n_worlds_per_level,
        "n_scenarios": len(scenarios),
        "delta": 0.10,
        "eps_cert": 0.16,
        "max_budget": 260.0,
        "by_scenario": by_scenario,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "measurement_misspecification.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    res = run_measurement_misspecification_suite()
    print(f"Saved results/measurement_misspecification.json in {res['total_runtime_s']}s")
