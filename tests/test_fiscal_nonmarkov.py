"""Unit and schema verification tests for ``fiscal_nonmarkov``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from fiscal_nonmarkov.joint_ucd import certify_root_actions, solve_socp_dual_challenger
from fiscal_nonmarkov.memdyn_fiscal import _two_stage_step, verify_upstream_memdyn_parity
from fiscal_nonmarkov.micro_renewal import _firm_network_talbot, _stationary_dist
from fiscal_nonmarkov.paths import RESULTS_DIR, register_companion_paths
from fiscal_nonmarkov.ppi_design import ppi_pp_regression_slope


def _assert_all_finite(obj: object, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


def test_ppi_pp_unbiased_and_dominates_classical() -> None:
    """Adaptive PPI++ never inflates SE above classical and slashes SE under strong proxy."""
    rng = np.random.default_rng(7)
    n_l, n_u = 400, 4000
    s_l = rng.normal(0.0, 1.0, n_l)
    y_l = -1.2 * s_l + rng.normal(0.0, 1.8, n_l)
    sh_l = 0.5 * (s_l + rng.normal(0.0, 0.35, n_l))  # strong + rescaled proxy
    s_u = rng.normal(0.0, 1.0, n_u)
    y_u = -1.2 * s_u + rng.normal(0.0, 1.8, n_u)
    sh_u = 0.5 * (s_u + rng.normal(0.0, 0.35, n_u))
    cl_l = np.arange(n_l) % 20
    cl_u = 20 + (np.arange(n_u) % 100)
    out = ppi_pp_regression_slope(s_l, sh_l, y_l, cl_l, sh_u, y_u, cl_u)
    assert out["se_ppi_pp"] <= out["se_class"] + 1e-12
    assert out["se_ppi_pp"] < 0.70 * out["se_class"]
    assert 0.0 < out["gamma_star"] <= 1.0
    assert abs(out["beta_ppi_pp"] - (-1.2)) < 0.35


def test_ppi_pp_pure_noise_shrinks_to_classical() -> None:
    """Under an uncorrelated proxy, PPI++ automatically shrinks gamma* near 0 with no SE inflation."""
    rng = np.random.default_rng(19)
    n_l, n_u = 300, 2000
    s_l = rng.normal(0.0, 1.0, n_l)
    y_l = -1.0 * s_l + rng.normal(0.0, 2.0, n_l)
    sh_l = rng.normal(0.0, 1.0, n_l)
    s_u = rng.normal(0.0, 1.0, n_u)
    y_u = -1.0 * s_u + rng.normal(0.0, 2.0, n_u)
    sh_u = rng.normal(0.0, 1.0, n_u)
    out = ppi_pp_regression_slope(s_l, sh_l, y_l, np.arange(n_l) % 16, sh_u, y_u, 16 + np.arange(n_u) % 80)
    assert out["se_ppi_pp"] <= out["se_class"] + 1e-12
    assert out["gamma_star"] < 0.25


def test_frailty_weibull_density_integrates_to_one() -> None:
    """Exact normalization check for marginal Gamma-frailty (Lomax) and Frailty-Weibull densities."""
    from scipy import integrate

    for alpha, k, lam in [(1.0611, 1.5324, 0.22714), (6.019, 1.0, 0.15599), (0.8, 2.2, 0.4)]:
        def _pdf(t: float) -> float:
            if t <= 0.0:
                return 0.0
            log_lt = math.log(lam) + math.log(t)
            log_H = k * log_lt
            log_h = math.log(k) + math.log(lam) + (k - 1.0) * log_lt
            log_denom = np.logaddexp(math.log(alpha), log_H)
            return float(math.exp(log_h + (alpha + 1.0) * (math.log(alpha) - log_denom)))

        area, _ = integrate.quad(_pdf, 0.0, np.inf, limit=200)
        assert area == pytest.approx(1.0, abs=1e-5)


def test_elfving_two_probe_critical_budget_switch() -> None:
    """Verify exact bias-extended Elfving LP transition across two_probe_critical_budget."""
    register_companion_paths()
    from bayesiancalib.robust_design import solve_joint_contrast_lp, two_probe_critical_budget

    Phi = np.array([[1.0], [1.0]])
    g = np.array([1.0])
    zetas = np.array([0.0, 0.25])
    obs_vars = np.array([0.55 ** 2, 0.35 ** 2])
    costs = np.array([9.0, 0.4])
    beta = 2.0
    b_crit = float(two_probe_critical_budget(
        c_biased=0.4, sigma_biased=0.35, zeta_biased=0.25,
        c_unbiased=9.0, sigma_unbiased=0.55, beta=beta,
    ))
    sol_lo = solve_joint_contrast_lp(Phi, g, zetas, budget=0.5 * b_crit, beta=beta, obs_vars=obs_vars, costs=costs)
    sol_hi = solve_joint_contrast_lp(Phi, g, zetas, budget=2.0 * b_crit, beta=beta, obs_vars=obs_vars, costs=costs)
    assert sol_lo["n"][1] > 0.0 and sol_lo["n"][0] == pytest.approx(0.0, abs=1e-6)
    assert sol_hi["n"][0] > 0.0 and sol_hi["n"][1] == pytest.approx(0.0, abs=1e-6)


def test_upstream_memdyn_unit_gain_and_causality() -> None:
    """Upstream MemDyn rollout and JAX two-stage RK4 both have exact unit steady-state gain."""
    import jax.numpy as jnp

    parity = verify_upstream_memdyn_parity()
    assert parity["upstream_y_finite"] is True
    assert parity["upstream_memdyn_unit_gain_err_z"] < 1e-3
    assert parity["upstream_memdyn_unit_gain_err_h"] < 1e-3
    assert parity["jax_rk4_unit_gain_err_z"] < 1e-6
    assert parity["jax_rk4_unit_gain_err_h"] < 1e-6

    # Strict causality: zero past input keeps (z, h) identically zero
    z0 = jnp.zeros((3,))
    h0 = jnp.zeros((3,))
    l = jnp.array([0.8, 1.0, 1.2])
    z1, h1 = _two_stage_step(z0, h0, jnp.zeros((3,)), l, l, l, l, dt=0.5)
    np.testing.assert_allclose(np.asarray(z1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h1), 0.0, atol=1e-12)


def test_talbot_drn_stationary_invariance_across_cv() -> None:
    """Renewal-theorem invariance: limiting occupancy pi(tau) is identical across k=1,2,4,8 and hyper."""
    tau = 0.48
    pi_exact = _stationary_dist(tau)
    h_long = np.array([160.0])
    for k_sh, is_hyp in [(1, False), (2, False), (4, False), (8, False), (1, True)]:
        P = _firm_network_talbot(tau, k_shape=k_sh, horizons=h_long, hyper_burst=is_hyp, n_talbot=22)
        np.testing.assert_allclose(P[0, 0, :], pi_exact, atol=2e-3)
        np.testing.assert_allclose(P[0].sum(axis=-1), 1.0, atol=1e-5)


def test_socp_dual_strong_duality_ordering_and_convex_hull() -> None:
    """Exact SOCP dual verifies strong duality, R_SOCP <= R_pair <= R_box, and Caratheodory sparsity."""
    rng = np.random.default_rng(101)
    d, M = 3, 12
    U = rng.normal(0.0, 1.0, (M, d))
    # Append interior convex combination of first 4 rows (exact zero-regret challenger!)
    w_true = np.array([0.25, 0.25, 0.30, 0.20])
    U = np.vstack([U, w_true @ U[:4]])
    theta = np.array([0.8, -0.4, 1.1])
    mu = U @ theta
    cov_th = np.array([[1.0, 0.4, -0.2], [0.4, 0.8, 0.3], [-0.2, 0.3, 1.2]])
    Sigma = U @ cov_th @ U.T
    evals, evecs = np.linalg.eigh(Sigma)
    keep = evals > 1e-10
    L = evecs[:, keep] * np.sqrt(evals[keep])

    # Interior convex hull point z=M has EXACT zero regret even at r = 10!
    d_hull = solve_socp_dual_challenger(mu, L, z_idx=M, S_idx=[0, 1, 2, 3], radius=10.0)
    assert abs(d_hull["D_socp"]) < 1e-7
    assert d_hull["duality_gap"] < 1e-7
    assert d_hull["supp_size"] <= d + 1

    # General overlapping supports obey exact ordering + robust +2*xi shift
    cert = certify_root_actions(mu, Sigma, {"A": [0, 1, 2, 3, 4], "B": [3, 4, 5, 6, 7]}, radius=2.2, xi_misspec=0.15)
    for row in cert.values():
        assert row["regret_socp"] <= row["regret_pairwise"] + 1e-7
        assert row["regret_pairwise"] <= row["regret_box_overlap"] + 1e-7
        assert row["regret_box_overlap"] <= row["regret_box_no_overlap"] + 1e-7
        assert row["max_duality_gap"] < 1e-5
        assert row["witness_supp_size"] <= row["caratheodory_bound_d_plus_1"]
        assert row["regret_socp_robust"] == pytest.approx(row["regret_socp"] + 0.30, abs=1e-4)


@pytest.mark.parametrize(
    "fname",
    [
        "pillar1_ppi_design.json",
        "pillar2_memdyn_fiscal.json",
        "pillar3_micro_renewal.json",
        "pillar4_joint_ucd.json",
    ],
)
def test_saved_result_jsons_finite_and_nonempty(fname: str) -> None:
    p = Path(RESULTS_DIR) / fname
    if not p.exists():
        pytest.skip(f"{fname} not generated yet")
    data = json.loads(p.read_text())
    assert isinstance(data, dict) and len(data) > 0
    _assert_all_finite(data, fname)
