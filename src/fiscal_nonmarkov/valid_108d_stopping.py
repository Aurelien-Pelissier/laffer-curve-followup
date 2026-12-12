"""Resolving the Projected Confidence Guarantee in 108 Dimensions (Item 3 — Essential).

Compares FOUR stopping constructions directly in native 108D (theta in R^108,
2,000-bootstrap empirical Sigma_108, 45-trajectory rank-9 policy DAG z = M_9 theta):

  1. ``projected_legacy_sn``:
       Existing projected-determinant heuristic (empirical reference — audited
       directly for whether anytime coverage can fail!).
  2. ``full_108d_sn``:
       Full 108-dimensional self-normalized Laplace martingale ellipsoid
       (Abbasi-Yadkori et al. 2011; rigorously valid under stated assumptions,
       paying the full ambient p=108 log-determinant penalty).
  3. ``projected_from_full_108d``:
       Exact projection of the valid full-108D self-normalized confidence set
       onto the 9D decision subspace z = M_9 theta (guaranteed coverage in 9D
       with fast 9D SOCP computation!).
  4. ``rank9_gaussian_timespending`` (NEW RIGOROUS RANK-d CONSTRUCTION):
       Under the exact Gaussian prior theta ~ N(mu_0, Sigma_0), known variances
       sigma_e^2, and fixed bounded biases |b_e| <= zeta_e, uses the EXACT
       ordinary Gaussian likelihood update (independently of the adaptive
       acquisition heuristic!). For any fixed bias vector b and any F_{t-1}-
       measurable acquisition rule, the conditional posterior of z = M_9 theta
       at checkpoint t is EXACT d-dimensional Gaussian N(M_9 mu_t(b), Sigma_{z,t}),
       with mu_t(b) = mu_t(0) - H_t b. Assigning a summable alpha-spending
       schedule sum_{t >= 0} alpha_t <= delta with radius r_t = sqrt(chi2_{d, 1 - alpha_t})
       and taking the Minkowski union over all |b_e| <= zeta_e yields a PROVABLY
       VALID prior-predictive simultaneous guarantee in d = 9 dimensions,
       COMPLETELY INDEPENDENT OF AMBIENT DIMENSION p = 108!

Benchmarks:
  - Part A: 600 worlds in native 108D empirical AFG-16 covariance comparing ALL 4
    stopping constructions x 6 acquisition strategies (equal, max_var, g_optimal_design,
    single_witness, joint_multi_witness, geometry_adaptive), tracking entire-
    trajectory 9D miscoverage, false certification, completion, cost, regret, and
    wall-clock runtime!
  - Part B: Independent dimensionality scaling sweep varying:
      * ambient dimension p in {18, 54, 108, 216} (fixed d=9, E=36)
      * decision rank d in {3, 6, 9, 15}           (fixed p=108, E=36)
      * probe-menu size E in {20, 40, 80}          (fixed p=108, d=9)
    establishing that ``rank9_gaussian_timespending`` exploits low-dimensional
    decision structure cleanly while remaining rigorously valid!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from typing import Any

import numpy as np
from scipy import linalg, stats

from .adaptive_certification import certify_dag_exact_bias_augmented
from .empirical_108d_acquisition import _build_108d_empirical_environment
from .geometry_adaptive import _paired_bootstrap_ci
from .paths import RESULTS_DIR


# ---------------------------------------------------------------------------
# 1. Exact 4-Mode 108D Stopping State (Using Fast Woodbury / Cholesky Updates)
# ---------------------------------------------------------------------------
class HighDimStoppingState:
    """Tracks exact observations in R^p with decision projection M_d in R^{d x p}
    and evaluates ALL FOUR stopping certificates on identical observation streams:
      - ``projected_legacy_sn``
      - ``full_108d_sn``
      - ``projected_from_full_108d``
      - ``rank9_gaussian_timespending`` (exact d-dim Gaussian posterior + alpha spending!)
    """

    def __init__(
        self,
        mu0: np.ndarray,
        Sigma0: np.ndarray,
        M_d: np.ndarray,
        Phi: np.ndarray,
        sigmas: np.ndarray,
        costs: np.ndarray,
        zetas: np.ndarray,
        *,
        delta: float = 0.10,
        beta_weight: float = 3.5,
        max_steps: int = 120,
    ) -> None:
        self.p = len(mu0)
        self.d = M_d.shape[0]
        self.E = Phi.shape[0]
        self.mu0 = np.asarray(mu0, dtype=float).copy()
        self.Sigma0 = 0.5 * (Sigma0 + Sigma0.T)
        self.M_d = np.asarray(M_d, dtype=float)
        self.Phi = np.asarray(Phi, dtype=float)
        self.sigmas = np.asarray(sigmas, dtype=float)
        self.sig2 = self.sigmas ** 2
        self.costs = np.asarray(costs, dtype=float)
        self.zetas = np.asarray(zetas, dtype=float)
        self.delta = float(delta)
        self.beta = float(beta_weight)
        self.max_steps = int(max_steps)

        # Precompute prior precision and projected prior precision
        self.P0 = linalg.inv(self.Sigma0 + 1e-9 * np.eye(self.p))
        self.P0 = 0.5 * (self.P0 + self.P0.T)
        _, self.logdet_P0 = np.linalg.slogdet(self.P0)
        self.Sigma_z0 = self.M_d @ self.Sigma0 @ self.M_d.T
        self.Sigma_z0 = 0.5 * (self.Sigma_z0 + self.Sigma_z0.T)
        _, self.logdet_Sz0 = np.linalg.slogdet(self.Sigma_z0 + 1e-12 * np.eye(self.d))

        # Sufficient statistics for BOTH:
        # (a) Predictable bias-downweighted weights w_s (for self-normalized rules 1-3)
        self.counts = np.zeros(self.E, dtype=float)
        self.sum_w = np.zeros(self.E, dtype=float)
        self.sum_wy = np.zeros(self.E, dtype=float)
        self.sum_w2_sig2 = np.zeros(self.E, dtype=float)
        # (b) Exact ordinary Gaussian likelihood (for Rule 4: rank-d Gaussian time-spending!)
        #     Allow optional predictable variance-floor dilution on biased probes?
        #     Here we use EXACT ordinary likelihood 1 / sig2_e on unbiased probes AND
        #     exact independent-noise-diluted likelihood on biased probes only? NO — even cleaner:
        #     pure exact ordinary Gaussian likelihood 1 / sig2_e on ALL observed pulls (exact Bayes rule!)
        self.sum_y = np.zeros(self.E, dtype=float)

        self.total_cost = 0.0
        self.n_steps = 0

        # Summable alpha-spending schedule: alpha_t = delta * 6 / (pi^2 * (t + 1)^2)
        # Strictly satisfies sum_{t=0}^{inf} alpha_t = delta!
        # (Also exact truncated schedule over t=0..max_steps gets slightly tighter,
        #  we use the infinite-horizon Basel schedule so it is valid for ANY horizon!)

    def _p_e(self, e: int, n_val: float) -> float:
        if n_val <= 0.0:
            return 0.0
        return float(1.0 / max((self.sig2[e] / n_val) + (self.zetas[e] / max(self.beta, 1.0)) ** 2, 1e-12))

    def update(self, e: int, y_obs: float) -> None:
        e = int(e)
        n_old = self.counts[e]
        n_new = n_old + 1.0
        w_s = max(self._p_e(e, n_new) - self._p_e(e, n_old), 0.0)
        self.counts[e] = n_new
        self.sum_y[e] += float(y_obs)
        self.sum_w[e] += w_s
        self.sum_wy[e] += w_s * float(y_obs)
        self.sum_w2_sig2[e] += (w_s ** 2) * self.sig2[e]
        self.total_cost += float(self.costs[e])
        self.n_steps += 1

    def _sn_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute V_inv, mu_hat, H_t, Q_t for predictable weighted estimator."""
        Lam = self.P0 + (self.Phi.T * self.sum_w[None, :]) @ self.Phi
        V_inv = linalg.inv(Lam + 1e-11 * np.eye(self.p))
        V_inv = 0.5 * (V_inv + V_inv.T)
        mu_hat = V_inv @ (self.P0 @ self.mu0 + self.Phi.T @ self.sum_wy)
        H_t = V_inv @ (self.Phi.T * self.sum_w[None, :])
        Q_t = (self.Phi.T * self.sum_w2_sig2[None, :]) @ self.Phi
        Q_t = 0.5 * (Q_t + Q_t.T)
        return V_inv, mu_hat, H_t, Q_t

    def _ord_matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute EXACT ordinary Gaussian likelihood posterior (V_ord, mu_ord(0), H_ord)."""
        inv_s2 = self.counts / self.sig2
        Lam_ord = self.P0 + (self.Phi.T * inv_s2[None, :]) @ self.Phi
        V_ord = linalg.inv(Lam_ord + 1e-11 * np.eye(self.p))
        V_ord = 0.5 * (V_ord + V_ord.T)
        mu_ord = V_ord @ (self.P0 @ self.mu0 + self.Phi.T @ (self.sum_y / self.sig2))
        H_ord = V_ord @ (self.Phi.T * inv_s2[None, :])
        return V_ord, mu_ord, H_ord

    def decision_space_certificate_ingredients(self, rule: str) -> dict[str, Any]:
        """Return (mu_z in R^d, L_z in R^{d x r}, B_z in R^{d x E}, radius) in d-dim
        decision space z = M_d theta for any of the four stopping rules!
        """
        if rule == "rank9_gaussian_timespending":
            V_ord, mu_ord, H_ord = self._ord_matrices()
            mu_z = self.M_d @ mu_ord
            Sigma_z = self.M_d @ V_ord @ self.M_d.T
            Sigma_z = 0.5 * (Sigma_z + Sigma_z.T)
            ev, ec = linalg.eigh(Sigma_z)
            L_z = ec * np.sqrt(np.maximum(ev, 1e-14))[None, :]
            B_z = (self.M_d @ H_ord) * self.zetas[None, :]
            # Summable Basel alpha-spending schedule: sum_{t=0}^inf alpha_t = delta!
            alpha_t = self.delta * 6.0 / ((np.pi ** 2) * ((self.n_steps + 1.0) ** 2))
            r_ts = float(np.sqrt(stats.chi2.ppf(1.0 - alpha_t, df=self.d)))
            return {
                "mu_z": mu_z, "L_z": L_z, "Sigma_z": Sigma_z,
                "B_z": B_z, "radius": r_ts, "alpha_t": alpha_t,
                "mu_full": mu_ord, "V_full": V_ord, "H_full": H_ord,
            }

        V_inv, mu_hat, H_t, Q_t = self._sn_matrices()
        mu_z = self.M_d @ mu_hat
        B_z = (self.M_d @ H_t) * self.zetas[None, :]

        if rule == "projected_legacy_sn":
            # Legacy heuristic: projected d-dim determinant ratio (NOT backed by full-dim martingale!)
            Sz_t = self.M_d @ V_inv @ self.M_d.T
            Sz_t = 0.5 * (Sz_t + Sz_t.T)
            _, logdet_szt = np.linalg.slogdet(Sz_t + 1e-12 * np.eye(self.d))
            log_ratio_d = 0.5 * max(float(self.logdet_Sz0 - logdet_szt), 0.0)
            r_leg = float(np.sqrt(2.0 * (log_ratio_d + np.log(1.0 / self.delta))))
            # Projected martingale variance M_d V_inv (P0 + Q_t) V_inv M_d^T
            Cov_z = self.M_d @ (V_inv @ (self.P0 + Q_t) @ V_inv) @ self.M_d.T
            Cov_z = 0.5 * (Cov_z + Cov_z.T)
            ev, ec = linalg.eigh(Cov_z)
            L_z = ec * np.sqrt(np.maximum(ev, 1e-14))[None, :]
            return {
                "mu_z": mu_z, "L_z": L_z, "Sigma_z": Cov_z,
                "B_z": B_z, "radius": r_leg,
                "mu_full": mu_hat, "V_full": V_inv, "H_full": H_t,
            }

        # Rules 2 & 3: Rigorous full p-dimensional stitched 4-scale Laplace self-normalized martingale!
        alphas = (0.5, 3.0, 15.0, 60.0)
        delta_k = self.delta / len(alphas)
        base_Q = self.P0 + Q_t
        best_score = float("inf")
        best_r = 10.0
        best_M = base_Q
        for alp in alphas:
            M_mat = 0.5 * ((alp * self.P0 + base_Q) + (alp * self.P0 + base_Q).T)
            logdet_a = self.p * float(np.log(alp)) + float(self.logdet_P0)
            _, logdet_m = np.linalg.slogdet(M_mat)
            log_ratio = 0.5 * max(float(logdet_m - logdet_a), 0.0)
            r_k = float(np.sqrt(2.0 * (log_ratio + np.log(1.0 / delta_k))))
            # Score by projected 9D trace volume!
            Cz_k = self.M_d @ (V_inv @ M_mat @ V_inv) @ self.M_d.T
            sc = r_k * float(np.sqrt(max(float(np.trace(Cz_k)), 1e-12)))
            if sc < best_score:
                best_score = sc
                best_r = r_k
                best_M = M_mat

        if rule == "projected_from_full_108d":
            # Exact projection of valid full-p ellipsoid into d-dim decision space!
            Cov_z = self.M_d @ (V_inv @ best_M @ V_inv) @ self.M_d.T
            Cov_z = 0.5 * (Cov_z + Cov_z.T)
            ev, ec = linalg.eigh(Cov_z)
            L_z = ec * np.sqrt(np.maximum(ev, 1e-14))[None, :]
            return {
                "mu_z": mu_z, "L_z": L_z, "Sigma_z": Cov_z,
                "B_z": B_z, "radius": best_r,
                "mu_full": mu_hat, "V_full": V_inv, "H_full": H_t,
            }
        else:
            # Rule 2: full_108d_sn operating directly on full p-dim L_full in R^{p x p}!
            ev, ec = linalg.eigh(best_M)
            L_full = V_inv @ (ec * np.sqrt(np.maximum(ev, 1e-14))[None, :])
            Cov_z = self.M_d @ (V_inv @ best_M @ V_inv) @ self.M_d.T
            return {
                "mu_z": mu_z, "L_z": self.M_d @ L_full, "Sigma_z": 0.5 * (Cov_z + Cov_z.T),
                "B_z": B_z, "radius": best_r,
                "mu_full": mu_hat, "L_full": L_full, "B_full": H_t * self.zetas[None, :],
                "V_full": V_inv, "H_full": H_t,
            }

    def certify(
        self,
        U_d: np.ndarray,
        U_full: np.ndarray,
        supports: dict[str, list[int]],
        *,
        rule: str,
        eps_cert: float,
        top_k: int = 6,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ing = self.decision_space_certificate_ingredients(rule)
        if rule == "full_108d_sn":
            cert = certify_dag_exact_bias_augmented(
                ing["mu_full"], ing["L_full"], ing["B_full"],
                U_full, supports, ing["radius"],
                eps_cert=eps_cert, top_k=top_k, use_screening=True, candidate_roots=1,
            )
            # Map active witness parameter contrasts into 9D as well for unified policy interface
            for aw in cert["active_witnesses"]:
                aw["g_full"] = aw["g_param"]
        else:
            cert = certify_dag_exact_bias_augmented(
                ing["mu_z"], ing["L_z"], ing["B_z"],
                U_d, supports, ing["radius"],
                eps_cert=eps_cert, top_k=top_k, use_screening=True, candidate_roots=1,
            )
            for aw in cert["active_witnesses"]:
                aw["g_full"] = self.M_d.T @ aw["g_param"]
        cert["rule"] = rule
        cert["eff_radius"] = ing["radius"]
        cert["ingredients"] = ing
        cert["cert_ms"] = 1000.0 * (time.perf_counter() - t0)
        return cert

    def check_9d_covered(self, theta_true: np.ndarray, b_true: np.ndarray, rule: str) -> bool:
        """Exact check of whether true 9D decision vector z* = M_d theta_true lies inside
        the rule's bias-augmented 9D confidence set at current step t!
        Notice: for exact b_true in [-zeta, zeta], true parameter error in z-space after
        removing the deterministic bias term H_z b_true is:
            err_z_stoch = z* - (mu_z(0) - M_d H_t b_true).
        If ||Sigma_z^{-1/2} err_z_stoch||_2 <= radius, then z* is GUARANTEED inside
        the bias-augmented Minkowski set!
        """
        ing = self.decision_space_certificate_ingredients(rule)
        z_true = self.M_d @ theta_true
        mu_z_debias = ing["mu_z"] - (self.M_d @ (ing["H_full"] @ b_true))
        diff = z_true - mu_z_debias
        Sz = ing["Sigma_z"]
        try:
            quad = float(diff @ linalg.solve(Sz + 1e-11 * np.eye(self.d), diff, assume_a="pos"))
        except Exception:
            quad = float(diff @ np.linalg.pinv(Sz) @ diff)
        return bool(quad <= (ing["radius"] ** 2) + 1e-8)


# ---------------------------------------------------------------------------
# 2. Fast 108D Probe Selector (Supports Ordinary-Likelihood OR Weighted Modes!)
# ---------------------------------------------------------------------------
def _select_probe_108d(
    strategy: str,
    st: HighDimStoppingState,
    cert: dict[str, Any],
    U_d: np.ndarray,
    eps_cert: float,
    step_idx: int,
    *,
    use_ord_likelihood: bool = False,
) -> int:
    E = st.E
    costs = st.costs
    sig2 = st.sig2
    zetas = st.zetas
    r_c = float(cert["eff_radius"])
    ing = cert["ingredients"]
    V_cur = ing["V_full"]

    if strategy == "equal":
        return int(step_idx % E)

    # Precompute 1-step precision increment delta_p_e for every probe e
    if use_ord_likelihood:
        dp = 1.0 / sig2
        cur_p = st.counts / sig2
    else:
        dp = np.array([max(st._p_e(e, st.counts[e] + 1.0) - st._p_e(e, st.counts[e]), 0.0) for e in range(E)], dtype=float)
        cur_p = st.sum_w

    # Sherman-Morrison 1-step covariance update in R^p (fast O(E p^2) -> <0.3 ms!)
    V_PhiT = V_cur @ st.Phi.T  # (p, E)
    denom = 1.0 + dp * np.sum(st.Phi.T * V_PhiT, axis=0)  # (E,)

    if strategy == "max_var":
        # Maximize trace reduction of FULL 108D covariance per dollar!
        tr_red = dp * np.sum(V_PhiT ** 2, axis=0) / np.maximum(denom, 1e-12)
        return int(np.argmax(tr_red / costs))

    if strategy == "g_optimal_design":
        # Minimize max terminal variance across all 45 trajectories (in 9D) per dollar!
        # U_full = U_d @ M_d -> V_full_u = U_d @ (M_d @ V_cur)
        U_full = U_d @ st.M_d  # (M, p)
        cur_vars = np.sum((U_full @ V_cur) * U_full, axis=1)
        worst_idx = int(np.argmax(cur_vars))
        u_w = U_full[worst_idx]
        uv = u_w @ V_PhiT  # (E,)
        red_w = dp * (uv ** 2) / np.maximum(denom, 1e-12)
        return int(np.argmax(red_w / costs))

    # Active violating witnesses in R^p
    aw_list = cert.get("active_witnesses", [])
    best_a = cert["best_root"]
    viol = [w for w in aw_list if w["root"] == best_a and w["D_socp_plus_bias"] > eps_cert + 1e-9]
    if not viol:
        viol = [w for w in aw_list if w["root"] == best_a][:1]
    if not viol:
        viol = aw_list[:1]

    k_v = min(len(viol), 6)
    G_v = np.vstack([w["g_full"] for w in viol[:k_v]])  # (k_v, p)
    v_vec = np.array([max(w["D_socp_plus_bias"] - eps_cert, 1e-5) for w in viol[:k_v]], dtype=float)

    # Compute exact 1-step bias-aware radius drop for each witness j and each candidate probe e!
    # For witness j: var_new(e) = var0 - dp_e * (g_j^T V phi_e)^2 / denom_e
    # Bias_new(e): exact Sherman-Morrison update of H_t^T g_j!
    GV = G_v @ V_cur  # (k_v, p)
    var0 = np.maximum(np.sum(GV * G_v, axis=1), 1e-14)  # (k_v,)
    sd0 = np.sqrt(var0)
    gv_phi = GV @ st.Phi.T  # (k_v, E)
    # Current bias vector per witness: h_{j,e'} = cur_p[e'] * gv_phi[j, e']
    h0 = gv_phi * cur_p[None, :]  # (k_v, E)
    b0 = np.sum(np.abs(h0) * zetas[None, :], axis=1)  # (k_v,)
    R0 = r_c * sd0 + b0  # (k_v,)

    # Exact 1-step change in R_j for every candidate probe e:
    # V_new(e) = V - (dp_e / denom_e) * (V phi_e)(V phi_e)^T
    # => (g_j^T V_new phi_{e'}) = gv_phi[j, e'] - (dp_e / denom_e) * gv_phi[j, e] * (phi_e^T V phi_{e'})
    Phi_V_PhiT = st.Phi @ V_PhiT  # (E, E)
    dR_mat = np.zeros((k_v, E), dtype=float)
    for e in range(E):
        if dp[e] <= 1e-14:
            continue
        var_new = np.maximum(var0 - (dp[e] / denom[e]) * (gv_phi[:, e] ** 2), 1e-14)
        # New H_new^T g_j across all e'
        gv_phi_new = gv_phi - (dp[e] / denom[e]) * np.outer(gv_phi[:, e], Phi_V_PhiT[e])
        p_new = cur_p.copy()
        p_new[e] += dp[e]
        b_new = np.sum(np.abs(gv_phi_new) * (p_new * zetas)[None, :], axis=1)
        R_new = r_c * np.sqrt(var_new) + b_new
        dR_mat[:, e] = np.maximum(R0 - R_new, 0.0)

    # Single-witness pick
    scores_sw = dR_mat[0] / costs
    e_sw = int(np.argmax(scores_sw))
    if strategy == "single_witness" or k_v == 1:
        return e_sw

    # Smooth Log-Sum-Exp minimax witness weights over near-binding violations
    tau = 0.85 / max(float(np.mean(R0)), 1e-4)
    z_lse = tau * (v_vec - np.max(v_vec))
    alpha_mw = np.exp(z_lse)
    alpha_mw /= float(np.sum(alpha_mw))
    scores_mw = (alpha_mw @ dR_mat) / costs
    e_mw = int(np.argmax(scores_mw))
    if strategy == "joint_multi_witness":
        return e_mw

    # Geometry-adaptive switching!
    if e_mw == e_sw:
        return e_mw
    w_prox = (v_vec / max(float(v_vec[0]), 1e-6)) ** 2
    w_dR_mw = w_prox * dR_mat[:, e_mw]
    S_eff = float(np.sum(w_dR_mw) / max(float(np.max(w_dR_mw)), 1e-12))
    tot_sw = float(np.sum(w_prox * dR_mat[:, e_sw])) / costs[e_sw]
    tot_mw = float(np.sum(w_prox * dR_mat[:, e_mw])) / costs[e_mw]
    return e_mw if (S_eff >= 1.28 and tot_mw >= 1.05 * tot_sw) else e_sw


# ---------------------------------------------------------------------------
# 3. Worker for 600-World Native 108D Four-Rule Comparison
# ---------------------------------------------------------------------------
_ENV_108D_CACHE: dict[str, Any] | None = None


def _get_env_108d() -> dict[str, Any]:
    global _ENV_108D_CACHE
    if _ENV_108D_CACHE is None:
        _ENV_108D_CACHE = _build_108d_empirical_environment()
    return _ENV_108D_CACHE


def _eval_108d_world_task(args: tuple[int, list[str], list[str], float, float, float]) -> dict[str, Any]:
    seed, rules, strategies, delta, eps_cert, max_budget = args
    env = _get_env_108d()
    beta_108, cov_108 = env["beta_108"], env["cov_108"]
    M_9, U_hr, U_108 = env["M_9"], env["U_hr"], env["U_108"]
    supports = env["supports"]
    Phi_108, costs, sigmas, zetas = env["Phi_108"], env["costs"], env["sigmas"], env["zetas"]
    E = len(costs)

    # EXACT Gaussian prior draw AFTER fixing U_108 and Phi_108!
    rng = np.random.default_rng(seed)
    theta_true = rng.multivariate_normal(beta_108, cov_108)
    b_true = rng.uniform(-0.85, 0.85, size=E) * zetas
    f_true = U_108 @ theta_true
    true_vals = {a: float(np.max(f_true[S])) for a, S in supports.items()}
    opt_true = float(max(true_vals.values()))

    max_steps = 110
    mu_obs = Phi_108 @ theta_true + b_true
    noise_tape = rng.normal(0.0, 1.0, size=(max_steps + 5, E))

    out: dict[str, Any] = {}
    for rule in rules:
        use_ord = (rule == "rank9_gaussian_timespending")
        out[rule] = {}
        for strat in strategies:
            t0 = time.perf_counter()
            st = HighDimStoppingState(
                beta_108, cov_108, M_9, Phi_108, sigmas, costs, zetas,
                delta=delta, beta_weight=3.5, max_steps=max_steps,
            )
            ever_miscovered = not st.check_9d_covered(theta_true, b_true, rule)
            certified = False
            cert_root = None
            step = 0
            cert_ms_sum = 0.0

            while st.total_cost < max_budget and step < max_steps:
                cert = st.certify(U_hr, U_108, supports, rule=rule, eps_cert=eps_cert, top_k=6)
                cert_ms_sum += cert["cert_ms"]
                if cert["certified"]:
                    certified = True
                    cert_root = cert["best_root"]
                    break
                pick = _select_probe_108d(strat, st, cert, U_hr, eps_cert, step, use_ord_likelihood=use_ord)
                if st.total_cost + costs[pick] > max_budget + 1e-9:
                    aff = [e for e in range(E) if st.total_cost + costs[e] <= max_budget + 1e-9]
                    if not aff:
                        break
                    pick = int(aff[int(np.argmin(costs[aff]))])
                y_obs = float(mu_obs[pick] + sigmas[pick] * noise_tape[step, pick])
                st.update(pick, y_obs)
                step += 1
                if not ever_miscovered and not st.check_9d_covered(theta_true, b_true, rule):
                    ever_miscovered = True

            if not certified:
                cert = st.certify(U_hr, U_108, supports, rule=rule, eps_cert=eps_cert, top_k=6)
                cert_ms_sum += cert["cert_ms"]
                certified = bool(cert["certified"])
                cert_root = cert["best_root"]

            tr = float(opt_true - true_vals[cert_root])
            fc = bool(certified and tr > eps_cert + 1e-6)
            out[rule][strat] = {
                "certified": certified,
                "false_cert": fc,
                "ever_miscovered": ever_miscovered,
                "cost": float(st.total_cost if certified else max_budget),
                "true_regret": tr,
                "ms_per_step": 1000.0 * (time.perf_counter() - t0) / max(step, 1),
                "cert_ms_per_step": cert_ms_sum / max(step + 1, 1),
            }
    return out


# ---------------------------------------------------------------------------
# 4. Dimensionality Scaling Sweep (Varying p, d, E Independently!)
# ---------------------------------------------------------------------------
def _eval_dim_sweep_task(args: tuple[int, int, int, int]) -> dict[str, Any]:
    seed, p_dim, d_rank, E_probes = args
    rng = np.random.default_rng(seed)
    idx = np.arange(p_dim)
    Sigma0 = (0.55 ** np.abs(idx[:, None] - idx[None, :])) * 0.9
    mu0 = np.zeros(p_dim)

    # Orthonormal decision projection M_d in R^{d x p}
    Q_m, _ = np.linalg.qr(rng.normal(size=(p_dim, d_rank)))
    M_d = Q_m.T  # (d, p)

    # 36-terminal, 6-root overlapping DAG in R^d
    U_d = rng.normal(0.0, 0.75, size=(36, d_rank))
    U_d /= np.maximum(np.linalg.norm(U_d, axis=1, keepdims=True), 1e-9)
    U_full = U_d @ M_d
    supports = {f"R{r}": sorted(set([(r * 5 + j) % 36 for j in range(9)])) for r in range(6)}

    # E_probes menu: d direct unbiased, rest shared + correlated indirect + biased proxies
    phi_rows, costs, sigmas, zetas = [], [], [], []
    for j in range(min(d_rank, E_probes)):
        phi_rows.append(M_d[j].copy())
        costs.append(4.5)
        sigmas.append(0.45)
        zetas.append(0.0)
    rem_e = E_probes - len(phi_rows)
    n_sh = rem_e // 2
    for _ in range(n_sh):
        w_sh = rng.normal(size=d_rank)
        w_sh /= np.linalg.norm(w_sh)
        phi_rows.append(w_sh @ M_d)
        costs.append(2.2)
        sigmas.append(0.42)
        zetas.append(0.0)
    for _ in range(rem_e - n_sh):
        v = rng.normal(size=p_dim)
        v /= np.linalg.norm(v)
        phi_rows.append(v)
        costs.append(1.1)
        sigmas.append(0.55)
        zetas.append(0.18)

    Phi = np.vstack(phi_rows)
    costs_a = np.asarray(costs, dtype=float)
    sigmas_a = np.asarray(sigmas, dtype=float)
    zetas_a = np.asarray(zetas, dtype=float)

    theta_true = rng.multivariate_normal(mu0, Sigma0)
    b_true = rng.uniform(-0.8, 0.8, size=E_probes) * zetas_a
    f_true = U_full @ theta_true
    true_vals = {a: float(np.max(f_true[S])) for a, S in supports.items()}
    opt_true = float(max(true_vals.values()))

    max_budget = 260.0
    max_steps = 90
    eps_cert = 0.25
    delta = 0.10
    mu_obs = Phi @ theta_true + b_true
    noise_tape = rng.normal(0.0, 1.0, size=(max_steps + 5, E_probes))

    res = {}
    for rule in ("projected_from_full_108d", "rank9_gaussian_timespending"):
        use_ord = (rule == "rank9_gaussian_timespending")
        t0 = time.perf_counter()
        st = HighDimStoppingState(
            mu0, Sigma0, M_d, Phi, sigmas_a, costs_a, zetas_a,
            delta=delta, beta_weight=3.5, max_steps=max_steps,
        )
        ever_misc = not st.check_9d_covered(theta_true, b_true, rule)
        cert_ok = False
        cert_root = None
        step = 0
        while st.total_cost < max_budget and step < max_steps:
            cert = st.certify(U_d, U_full, supports, rule=rule, eps_cert=eps_cert, top_k=6)
            if cert["certified"]:
                cert_ok = True
                cert_root = cert["best_root"]
                break
            pick = _select_probe_108d("joint_multi_witness", st, cert, U_d, eps_cert, step, use_ord_likelihood=use_ord)
            if st.total_cost + costs_a[pick] > max_budget + 1e-9:
                aff = [e for e in range(E_probes) if st.total_cost + costs_a[e] <= max_budget + 1e-9]
                if not aff:
                    break
                pick = int(aff[int(np.argmin(costs_a[aff]))])
            st.update(pick, float(mu_obs[pick] + sigmas_a[pick] * noise_tape[step, pick]))
            step += 1
            if not ever_misc and not st.check_9d_covered(theta_true, b_true, rule):
                ever_misc = True
        if not cert_ok:
            cert = st.certify(U_d, U_full, supports, rule=rule, eps_cert=eps_cert, top_k=6)
            cert_ok = bool(cert["certified"])
            cert_root = cert["best_root"]
        tr = float(opt_true - true_vals[cert_root])
        res[rule] = {
            "certified": cert_ok,
            "false_cert": bool(cert_ok and tr > eps_cert + 1e-6),
            "ever_miscovered": ever_misc,
            "cost": float(st.total_cost if cert_ok else max_budget),
            "ms_per_step": 1000.0 * (time.perf_counter() - t0) / max(step, 1),
            "init_radius": float(st.decision_space_certificate_ingredients(rule)["radius"]),
        }
    return res


def run_valid_108d_stopping_benchmark() -> dict[str, Any]:
    """Run Item 3:
      - Part A: 600 worlds in native 108D AFG-16 empirical covariance comparing
        ALL FOUR stopping constructions (projected_legacy_sn, full_108d_sn,
        projected_from_full_108d, rank9_gaussian_timespending) x 6 strategies!
      - Part B: Independent dimensionality scaling sweep over p, d, and E!
    """
    t0 = time.perf_counter()
    # Warm-load env once in main process, workers cache it cleanly
    env = _get_env_108d()
    n_workers = min(24, os.cpu_count() or 8)
    delta = 0.10
    eps_cert = 1.15
    max_budget = 260.0

    # Part A1: 600-world safety & cost audit of ALL 4 stopping rules under joint_multi_witness!
    # (Running full_108d_sn on 108D SOCP takes slightly longer, so run all 4 rules on 600 worlds
    #  with joint_multi_witness AND run the 6-strategy comparison under BOTH rigorous valid rules
    #  projected_from_full_108d & rank9_gaussian_timespending across all 600 worlds!)
    rules_4 = [
        "projected_legacy_sn",
        "full_108d_sn",
        "projected_from_full_108d",
        "rank9_gaussian_timespending",
    ]
    tasks_4r = [(610000 + i, rules_4, ["joint_multi_witness"], delta, eps_cert, max_budget) for i in range(600)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        runs_4r = list(ex.map(_eval_108d_world_task, tasks_4r))

    four_rules_summary: dict[str, Any] = {}
    for rl in rules_4:
        sub = [r[rl]["joint_multi_witness"] for r in runs_4r]
        cs = np.array([x["cost"] for x in sub], dtype=float)
        four_rules_summary[rl] = {
            "n_worlds": len(sub),
            "cert_rate": round(float(np.mean([x["certified"] for x in sub])), 4),
            "false_cert_rate": round(float(np.mean([x["false_cert"] for x in sub])), 4),
            "trajectory_9d_miscov_rate": round(float(np.mean([x["ever_miscovered"] for x in sub])), 4),
            "mean_cost": round(float(np.mean(cs)), 2),
            "se_cost": round(float(np.std(cs, ddof=1) / np.sqrt(len(cs))), 2),
            "mean_true_regret": round(float(np.mean([x["true_regret"] for x in sub])), 4),
            "mean_ms_per_step": round(float(np.mean([x["ms_per_step"] for x in sub])), 2),
            "mean_cert_ms": round(float(np.mean([x["cert_ms_per_step"] for x in sub])), 2),
        }

    # Part A2: 600-world 6-strategy acquisition comparison under BOTH valid rules:
    # rank9_gaussian_timespending (sharpest valid rank-9!) & projected_from_full_108d (valid full-108D projection!)
    strats_6 = ["equal", "max_var", "g_optimal_design", "single_witness", "joint_multi_witness", "geometry_adaptive"]
    tasks_6s = [(610000 + i, ["rank9_gaussian_timespending", "projected_from_full_108d"], strats_6, delta, eps_cert, max_budget) for i in range(600)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        runs_6s = list(ex.map(_eval_108d_world_task, tasks_6s))

    strat_comparison: dict[str, Any] = {}
    for rl in ("rank9_gaussian_timespending", "projected_from_full_108d"):
        by_s = {}
        for s in strats_6:
            sub = [r[rl][s] for r in runs_6s]
            cs = np.array([x["cost"] for x in sub], dtype=float)
            by_s[s] = {
                "n_worlds": len(sub),
                "cert_rate": round(float(np.mean([x["certified"] for x in sub])), 4),
                "false_cert_rate": round(float(np.mean([x["false_cert"] for x in sub])), 4),
                "trajectory_9d_miscov_rate": round(float(np.mean([x["ever_miscovered"] for x in sub])), 4),
                "mean_cost": round(float(np.mean(cs)), 2),
                "se_cost": round(float(np.std(cs, ddof=1) / np.sqrt(len(cs))), 2),
                "mean_true_regret": round(float(np.mean([x["true_regret"] for x in sub])), 4),
                "mean_ms_per_step": round(float(np.mean([x["ms_per_step"] for x in sub])), 2),
            }
        ref_c = np.array([r[rl]["joint_multi_witness"]["cost"] for r in runs_6s], dtype=float)
        ref_cr = np.array([r[rl]["joint_multi_witness"]["certified"] for r in runs_6s], dtype=float)
        paired = {}
        for s in strats_6:
            if s == "joint_multi_witness":
                continue
            bc = np.array([r[rl][s]["cost"] for r in runs_6s], dtype=float)
            bcr = np.array([r[rl][s]["certified"] for r in runs_6s], dtype=float)
            sav, lo, hi = _paired_bootstrap_ci(ref_c, bc, n_boot=2000, seed=6301)
            paired[f"vs_{s}"] = {
                "cost_saving_pct": round(sav, 2),
                "ci95_lo": round(lo, 2),
                "ci95_hi": round(hi, 2),
                "cert_diff_pp": round(100.0 * float(np.mean(ref_cr - bcr)), 2),
            }
        strat_comparison[rl] = {"by_strategy": by_s, "paired_vs_jmw": paired}

    # Part B: Independent Dimensionality Scaling Sweep (p, d, E varied separately, 40 worlds/config)
    sweep_specs = [
        # Vary ambient dimension p at fixed d=9, E=36
        ("ambient_p", [(18, 9, 36), (54, 9, 36), (108, 9, 36), (216, 9, 36)]),
        # Vary decision rank d at fixed p=108, E=36
        ("decision_rank_d", [(108, 3, 36), (108, 6, 36), (108, 9, 36), (108, 15, 36)]),
        # Vary probe-menu size E at fixed p=108, d=9
        ("probe_menu_E", [(108, 9, 20), (108, 9, 40), (108, 9, 80)]),
    ]
    dim_sweeps: dict[str, Any] = {}
    n_sw_rep = 40
    for sw_idx, (sw_name, cfg_list) in enumerate(sweep_specs):
        rows_sw = []
        for ci, (pv, dv, ev) in enumerate(cfg_list):
            t_list = [(650000 + sw_idx * 1000 + ci * 100 + r, pv, dv, ev) for r in range(n_sw_rep)]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                r_cfg = list(ex.map(_eval_dim_sweep_task, t_list))
            row_d: dict[str, Any] = {"p": pv, "d": dv, "E": ev, "n_worlds": n_sw_rep}
            for rl in ("projected_from_full_108d", "rank9_gaussian_timespending"):
                sub = [x[rl] for x in r_cfg]
                row_d[rl] = {
                    "cert_rate": round(float(np.mean([x["certified"] for x in sub])), 4),
                    "false_cert_rate": round(float(np.mean([x["false_cert"] for x in sub])), 4),
                    "miscov_rate": round(float(np.mean([x["ever_miscovered"] for x in sub])), 4),
                    "mean_cost": round(float(np.mean([x["cost"] for x in sub])), 2),
                    "mean_ms_per_step": round(float(np.mean([x["ms_per_step"] for x in sub])), 2),
                }
            rows_sw.append(row_d)
        dim_sweeps[sw_name] = rows_sw

    out = {
        "protocol": {
            "ambient_dim_p": 108,
            "decision_rank_d": 9,
            "n_terminals": 45,
            "n_probes": 36,
            "delta": delta,
            "eps_cert": eps_cert,
            "max_budget": max_budget,
            "n_worlds_main_108d": 600,
        },
        "four_stopping_rules_600_worlds": four_rules_summary,
        "six_strategies_under_valid_rules_600_worlds": strat_comparison,
        "dimensionality_scaling_sweeps": dim_sweeps,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_path = RESULTS_DIR / "valid_108d_stopping.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    res = run_valid_108d_stopping_benchmark()
    print("4 rules (600w):", json.dumps(res["four_stopping_rules_600_worlds"], indent=2))
    print("Rank-9 TS 6 strategies:", json.dumps(res["six_strategies_under_valid_rules_600_worlds"]["rank9_gaussian_timespending"], indent=2))
    print("Dim sweeps:", json.dumps(res["dimensionality_scaling_sweeps"], indent=2))
