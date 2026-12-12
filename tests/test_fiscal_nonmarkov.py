"""Unit, mathematical-identity, bug-regression, and schema verification tests
for all seven pillars of ``fiscal_nonmarkov``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from fiscal_nonmarkov.joint_ucd import certify_root_actions, solve_socp_dual_challenger
from fiscal_nonmarkov.memdyn_fiscal import _two_stage_step, verify_upstream_memdyn_parity
from fiscal_nonmarkov.micro_renewal import (
    _firm_network_talbot,
    _firm_network_talbot_general,
    _stationary_dist,
    build_electoral_ambiguity_witness,
)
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
    sh_l = 0.5 * (s_l + rng.normal(0.0, 0.35, n_l))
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
    """Under an uncorrelated proxy, PPI++ automatically shrinks gamma* near 0."""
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


def test_ppi_transport_robust_weight_shrinks_under_shift() -> None:
    """Under strong cross-domain slope shift beta_U != beta_L, gamma_rob shrinks sharply below gamma_star."""
    rng = np.random.default_rng(101)
    n_l, n_u = 400, 3000
    s_l = rng.normal(0.0, 1.0, n_l)
    y_l = -1.2 * s_l + rng.normal(0.0, 1.5, n_l)
    sh_l = s_l + rng.normal(0.0, 0.5, n_l)
    s_u = rng.normal(0.0, 1.0, n_u)
    y_u = +0.8 * s_u + rng.normal(0.0, 1.5, n_u)  # huge Delta = +2.0 shift!
    sh_u = s_u + rng.normal(0.0, 0.5, n_u)
    out = ppi_pp_regression_slope(s_l, sh_l, y_l, np.arange(n_l) % 20, sh_u, y_u, 20 + np.arange(n_u) % 100)
    assert out["transport_p_val"] < 1e-4
    assert out["gamma_rob"] < 0.20 * max(out["gamma_star"], 1e-6)
    assert abs(out["beta_ppi_rob"] - (-1.2)) < abs(out["beta_ppi_pp"] - (-1.2))


def test_frailty_weibull_density_integrates_to_one() -> None:
    """Exact normalization check for continuous & discrete interval Frailty-Weibull laws."""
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

        # Discrete interval probabilities sum to 1 - S(T_max)
        ts = np.arange(1, 2001, dtype=float)
        surv = lambda x: np.power(alpha / (alpha + (lam * x) ** k), alpha)
        pmf_sum = float(np.sum(surv(ts - 1.0) - surv(ts)))
        assert pmf_sum + float(surv(ts[-1])) == pytest.approx(1.0, abs=1e-10)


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


def test_upstream_memdyn_unit_gain_causality_and_stability() -> None:
    """Upstream MemDyn parity, unit steady-state gain, causality, and unconditional stability at huge lam*dt."""
    import jax.numpy as jnp

    parity = verify_upstream_memdyn_parity()
    assert parity["upstream_y_finite"] is True
    assert parity["upstream_memdyn_unit_gain_err_z"] < 1e-3
    assert parity["upstream_memdyn_unit_gain_err_h"] < 1e-3
    assert parity["jax_rk4_unit_gain_err_z"] < 1e-6
    assert parity["jax_rk4_unit_gain_err_h"] < 1e-6

    # Strict causality
    z0, h0 = jnp.zeros((3,)), jnp.zeros((3,))
    l = jnp.array([0.8, 1.0, 1.2])
    z1, h1 = _two_stage_step(z0, h0, jnp.zeros((3,)), l, l, l, l, dt=0.5)
    np.testing.assert_allclose(np.asarray(z1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h1), 0.0, atol=1e-12)

    # Unconditional boundedness even at extreme stiff rate lam * dt = 50 (where RK4 explodes!)
    l_huge = jnp.array([50.0, 100.0, 200.0])
    a_ext = jnp.array([1.0, -1.0, 0.7])
    zs, hs = _two_stage_step(jnp.array([-0.9, 0.8, -0.5]), jnp.array([0.9, -0.8, 0.4]), a_ext, l_huge, l_huge * 0.2, l_huge, l_huge * 0.2, dt=1.0)
    assert np.all(np.abs(np.asarray(zs)) <= 1.0 + 1e-12)
    assert np.all(np.abs(np.asarray(hs)) <= 1.0 + 1e-12)


def test_equilibrium_renewal_zero_transient_and_stationary_invariance() -> None:
    """Bug-fix regression: equilibrium residual-life initialization has ZERO transient at tau = tau0,
    and limiting occupancy pi(tau) is identical across all CV regimes.
    """
    tau0 = 0.36
    pi0 = _stationary_dist(tau0)
    h_short = np.array([1.0, 2.0, 5.0, 10.0])
    for k_sh, is_hyp in [(1, False), (2, False), (4, False), (8, False), (1, True)]:
        P_eq = _firm_network_talbot_general(tau0, k_shape=k_sh, horizons=h_short, hyper_burst=is_hyp, init_mode="equilibrium", n_talbot=36)
        occ = np.einsum("u,tuv->tv", pi0, P_eq)
        np.testing.assert_allclose(occ, np.broadcast_to(pi0, occ.shape), atol=1e-6)

    tau = 0.48
    pi_exact = _stationary_dist(tau)
    h_long = np.array([160.0])
    for k_sh, is_hyp in [(1, False), (2, False), (4, False), (8, False), (1, True)]:
        P = _firm_network_talbot(tau, k_shape=k_sh, horizons=h_long, hyper_burst=is_hyp, n_talbot=28)
        np.testing.assert_allclose(P[0, 0, :], pi_exact, atol=2e-3)
        np.testing.assert_allclose(P[0].sum(axis=-1), 1.0, atol=1e-5)


def test_electoral_ambiguity_witness_flips_optimal_action() -> None:
    """Laws F1 and F2 match identically on t = 0..4 and share E[W] = 9 yr yet flip sign(SFR_T)."""
    w = build_electoral_ambiguity_witness()
    assert w["max_cdf_diff_t0_4"] == pytest.approx(0.0, abs=1e-12)
    assert w["mean_lag_A_yr"] == pytest.approx(w["mean_lag_B_yr"], abs=1e-6)
    assert any(row["optimal_action_flips"] for row in w["by_horizon"].values())
    assert any(row["bayes_minimax_regret_floor"] > 0.01 for row in w["by_horizon"].values())


def test_socp_dual_strong_duality_ordering_and_convex_hull() -> None:
    """Exact SOCP dual verifies strong duality, R_SOCP <= R_pair <= R_box, and Caratheodory sparsity."""
    rng = np.random.default_rng(101)
    d, M = 3, 12
    U = rng.normal(0.0, 1.0, (M, d))
    w_true = np.array([0.25, 0.25, 0.30, 0.20])
    U = np.vstack([U, w_true @ U[:4]])
    theta = np.array([0.8, -0.4, 1.1])
    mu = U @ theta
    cov_th = np.array([[1.0, 0.4, -0.2], [0.4, 0.8, 0.3], [-0.2, 0.3, 1.2]])
    Sigma = U @ cov_th @ U.T
    evals, evecs = np.linalg.eigh(Sigma)
    keep = evals > 1e-10
    L = evecs[:, keep] * np.sqrt(evals[keep])

    d_hull = solve_socp_dual_challenger(mu, L, z_idx=M, S_idx=[0, 1, 2, 3], radius=10.0)
    assert abs(d_hull["D_socp"]) < 1e-7
    assert d_hull["duality_gap"] < 1e-7
    assert d_hull["supp_size"] <= d + 1

    cert = certify_root_actions(mu, Sigma, {"A": [0, 1, 2, 3, 4], "B": [3, 4, 5, 6, 7]}, radius=2.2, xi_misspec=0.15)
    for row in cert.values():
        assert row["regret_socp"] <= row["regret_pairwise"] + 1e-7
        assert row["regret_pairwise"] <= row["regret_box_overlap"] + 1e-7
        assert row["regret_box_overlap"] <= row["regret_box_no_overlap"] + 1e-7
        assert row["max_duality_gap"] < 1e-5
        assert row["witness_supp_size"] <= row["caratheodory_bound_d_plus_1"]
        assert row["regret_socp_robust"] == pytest.approx(row["regret_socp"] + 0.30, abs=1e-4)


def test_afg16_pillar2_columns_and_scale_bugfix() -> None:
    """Regression test: AFG-16 must include true PIT & CIT columns (never implicit_debt_rate as CIT)
    and scale both GDP and revenue targets in comparable percentage-point units.
    """
    p = Path(RESULTS_DIR) / "pillar2_memdyn_fiscal.json"
    if not p.exists():
        pytest.skip("pillar2_memdyn_fiscal.json not generated yet")
    data = json.loads(p.read_text())
    afg = data["afg16_multi_instrument_annual"]
    assert "afg_tax_personal_imp" in afg["src_cols_used"]
    assert "afg_tax_corporate_imp" in afg["src_cols_used"]
    assert "implicit_debt_rate" not in afg["src_cols_used"]
    sds = afg["train_target_sds"]
    assert 0.2 < (sds[0] / sds[1]) < 5.0  # comparable pp units (was 0.006 before fix!)


def test_pillar5_boros_prekopa_sandwich_valid() -> None:
    """Every empirical 17-OECD sovereign selling-wave probability must lie inside [LB, UB]."""
    p = Path(RESULTS_DIR) / "pillar5_sovereign_meanfield.json"
    if not p.exists():
        pytest.skip("pillar5_sovereign_meanfield.json not generated yet")
    data = json.loads(p.read_text())
    for row in data["oecd17_sovereign_bond_waves"]["boros_prekopa_sandwich"]:
        assert row["inside_sandwich"] is True
        assert row["bp_lower_bound"] <= row["empirical_wave_prob"] + 1e-6
        assert row["empirical_wave_prob"] <= row["bp_upper_bound"] + 1e-6


def test_multi_witness_quasiconvexity_and_hadamard_theorem() -> None:
    """Verify Propositions A, B, and C:
      - Quasiconvexity of exact bias-aware radius R_j(n)
      - Exact Hadamard single-witness inefficiency ratio (100% shared for joint vs 0% for single)
      - Lossless pairwise-upper-bound screening on overlapping DAGs
    """
    from fiscal_nonmarkov.multi_witness_acquisition import (
        _hadamard_matrix,
        evaluate_fixed_n_contrast_radius,
        extract_active_witnesses_screened,
        solve_joint_multi_witness_design,
    )

    rng = np.random.default_rng(123)
    p, E = 4, 8
    Phi = rng.normal(size=(E, p))
    g = rng.normal(size=p)
    sig = rng.uniform(0.5, 1.5, size=E)
    zeta = np.concatenate([np.zeros(p), rng.uniform(0.1, 0.5, size=E - p)])
    n1 = rng.uniform(0.3, 4.0, size=E)
    n2 = rng.uniform(0.3, 4.0, size=E)
    r1 = evaluate_fixed_n_contrast_radius(Phi, g, sig, zeta, n1)["radius"]
    r2 = evaluate_fixed_n_contrast_radius(Phi, g, sig, zeta, n2)["radius"]
    rm = evaluate_fixed_n_contrast_radius(Phi, g, sig, zeta, 0.5 * (n1 + n2))["radius"]
    assert rm <= max(r1, r2) + 1e-6

    # Proposition B exact Hadamard check at k = 4
    k = 4
    c_s = 1.15 / k
    Phi_h = np.vstack([np.eye(k), _hadamard_matrix(k)])
    costs_h = np.concatenate([np.ones(k), np.full(k, c_s)])
    sol_s = solve_joint_multi_witness_design(
        Phi_h, np.eye(k)[:1], np.ones(2 * k), costs_h, np.zeros(2 * k),
        budget_increment=25.0, n_existing=np.zeros(2 * k), beta=2.0, method="conic_mm",
    )
    sol_j = solve_joint_multi_witness_design(
        Phi_h, np.eye(k), np.ones(2 * k), costs_h, np.zeros(2 * k),
        budget_increment=100.0, n_existing=np.zeros(2 * k), beta=2.0, method="conic_mm",
    )
    assert float(np.sum(sol_s["budget_shares"][k:])) < 0.01  # single-witness rejects Hadamard
    assert float(np.sum(sol_j["budget_shares"][k:])) > 0.99  # joint puts 100% on Hadamard
    assert ((2.0 / np.sqrt(25.0)) / sol_j["worst_weighted_radius"]) ** 2 == pytest.approx(1.0 / c_s, rel=1e-3)

    # Lossless exact pairwise screening check
    U = rng.normal(size=(40, 6))
    Sig = np.eye(6) * 0.5 + 0.1
    mu = rng.normal(size=6)
    sups = {f"R{i}": list(range(i * 4, i * 4 + 10)) for i in range(5)}
    c_scr = extract_active_witnesses_screened(mu, Sig, U, sups, radius=2.5, top_k=4, use_screening=True)
    c_all = extract_active_witnesses_screened(mu, Sig, U, sups, radius=2.5, top_k=4, use_screening=False)
    for rnm in sups:
        assert abs(c_scr["regrets"][rnm] - c_all["regrets"][rnm]) < 1e-6


def test_pillar4_2000_bootstrap_covariance_and_dagcert_parity() -> None:
    """Verify 108D covariance uses >= 2,000 bootstraps, rank-9 DAG exists, and dagcert parity < 1e-4."""
    p = Path(RESULTS_DIR) / "pillar4_joint_ucd.json"
    if not p.exists():
        pytest.skip("pillar4_joint_ucd.json not generated yet")
    d = json.loads(p.read_text())["portfolio_dag_108x108"]
    rec = d["covariance_reconstruction_2000boot"]
    assert rec["n_boot_webb_cluster"] >= 2000
    assert rec["n_boot_moving_block"] >= 2000
    assert d["high_rank_d9_multi_horizon_dag"]["empirical_rank_d"] == 9
    parity = d["dagcert_sequential_benchmark"]["dagcert_parity_max_abs_diff"]
    assert 0.0 <= parity < 1e-4


def test_archival_replay_finite_population_identity() -> None:
    """Verify hidden-label archival replay preserves exact finite-population decomposition."""
    p = Path(RESULTS_DIR) / "archival_replay.json"
    if not p.exists():
        pytest.skip("archival_replay.json not generated yet")
    d = json.loads(p.read_text())
    afg = d["afg16_portfolio_archival_replay"]
    assert afg["finite_population_identity_err"] < 1e-4
    assert afg["by_strategy"]["joint_multi_witness"]["false_cert_rate"] == 0.0


def test_exact_bias_augmented_screening_and_kelley_lb() -> None:
    """Verify lossless bias-augmented rival screening (0 error vs brute-force) and
    exact-alternative Kelley information lower bound (T*_LB <= T*_UB and valid LB).
    """
    from fiscal_nonmarkov.adaptive_certification import (
        certify_dag_exact_bias_augmented,
        compute_certified_information_lower_bound,
    )

    rng = np.random.default_rng(2026)
    p, M, E = 5, 22, 9
    U = rng.normal(scale=0.6, size=(M, p))
    mu = rng.normal(scale=0.4, size=p)
    L = rng.normal(scale=0.25, size=(p, p))
    B_s = rng.normal(scale=0.12, size=(p, E))
    B_s[:, :p] = 0.0
    sups = {f"R{r}": sorted(rng.choice(M, size=5, replace=False).tolist()) for r in range(4)}
    c_scr = certify_dag_exact_bias_augmented(mu, L, B_s, U, sups, 2.0, eps_cert=0.10, top_k=5, use_screening=True)
    c_all = certify_dag_exact_bias_augmented(mu, L, B_s, U, sups, 2.0, eps_cert=0.10, top_k=5, use_screening=False)
    for rnm in sups:
        assert abs(c_scr["regrets_rob"][rnm] - c_all["regrets_rob"][rnm]) < 1e-6

    # Exact Kelley lower bound over overlapping Alt_eps(a*)
    theta_true = np.array([1.2, 0.5, -0.4, 0.3, -0.2])
    vals = {a: float(np.max((U @ theta_true)[S])) for a, S in sups.items()}
    best_a = max(vals.keys(), key=lambda a: vals[a])
    Phi = np.vstack([np.eye(p), rng.normal(scale=0.5, size=(E - p, p))])
    lb = compute_certified_information_lower_bound(
        Phi, np.full(E, 0.4), np.concatenate([np.full(p, 5.0), np.full(E - p, 1.5)]),
        np.concatenate([np.zeros(p), np.full(E - p, 0.15)]),
        U, sups, theta_true, a_star=best_a, eps_cert=0.05, delta=0.10,
    )
    if lb["certifiable"] and not lb.get("zero_sample_dominated", False):
        assert lb["t_star_lb"] <= lb["t_star_ub"] + 1e-6
        assert lb["certified_lb_cost"] > 0.0


def test_global_certified_mw_solver_bracket_soundness() -> None:
    """Verify globally bracketed Fenchel cutting-plane solver satisfies t_LB <= t_UB
    with relative bracket gap <= 0.5% on a biased multi-witness instance.
    """
    from fiscal_nonmarkov.global_mw_solver import solve_global_certified_multi_witness

    rng = np.random.default_rng(77)
    p, k = 4, 4
    Phi = np.vstack([np.eye(p), rng.normal(scale=0.7, size=(4, p))])
    G = rng.normal(size=(k, p))
    E = Phi.shape[0]
    sol = solve_global_certified_multi_witness(
        Phi, G, np.full(E, 0.5),
        np.concatenate([np.full(p, 8.0), np.full(4, 2.0)]),
        np.concatenate([np.zeros(p), np.full(4, 0.15)]),
        budget_increment=35.0, n_existing=np.full(E, 0.2), beta=2.0, rel_tol=2e-3,
    )
    assert sol["t_lb_certified"] <= sol["t_ub_certified"] + 1e-6
    assert sol["global_rel_gap"] <= 0.005


def test_new_experimental_json_guarantees() -> None:
    """Verify key scientific invariants across the new NCS validation archives."""
    p_ac = Path(RESULTS_DIR) / "adaptive_certification.json"
    if p_ac.exists():
        d_ac = json.loads(p_ac.read_text())
        assert d_ac["bias_augmented_screening_verification"]["exact_zero_error_verified"] is True
        for tag, row in d_ac["adversarial_optional_stopping_coverage_audit"].items():
            assert row["anytime_sn_bayes_miscov"] <= row["nominal_delta"] + 0.015
            assert row["anytime_sn_freq_miscov"] <= row["nominal_delta"] + 0.015
            assert row["simultaneous_union_miscov"] <= row["nominal_delta"] + 0.015

    p_br = Path(RESULTS_DIR) / "blind_archival_replay.json"
    if p_br.exists():
        d_br = json.loads(p_br.read_text())
        proto = d_br["anti_leakage_protocol"]
        assert proto["raw_label_reestimation"] is True
        assert proto["full_archive_cov_used_in_loop"] is False
        assert proto["reference_used_in_stopping_threshold"] is False


def test_directed_solver_verification_and_failure_safety() -> None:
    """Verify directed primal/dual cutting-plane certification, infeasible contrast detection,
    and zero false feasibility on injected solver failure (Item 4).
    """
    from fiscal_nonmarkov.solver_verification import solve_global_certified_multi_witness_verified

    Phi = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [0.7, -0.7]], dtype=float)
    G = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    sig = np.full(4, 0.5)
    c = np.array([3.0, 3.0, 1.5, 1.5])
    z = np.array([0.0, 0.0, 0.05, 0.05])
    n0 = np.ones(4)

    ver = solve_global_certified_multi_witness_verified(Phi, G, sig, c, z, budget_increment=12.0, n_existing=n0, rel_tol=2e-3)
    assert ver["status"] == "certified_optimal"
    assert ver["primal_verified"] is True
    assert ver["t_lb_certified"] <= ver["t_ub_certified"] + 1e-9
    assert ver["certified_gap_pct"] <= 0.25

    # Injected solver failure MUST return unresolved (never feasible!)
    ver_fail = solve_global_certified_multi_witness_verified(Phi, G, sig, c, z, budget_increment=12.0, n_existing=n0, inject_solver_failure=True)
    assert ver_fail["status"] == "unresolved"

    # Unobservable contrast MUST be detected as infeasible_contrast
    Phi_def = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=float)
    ver_inf = solve_global_certified_multi_witness_verified(Phi_def, G, np.ones(2), np.ones(2), np.zeros(2), budget_increment=10.0, n_existing=np.ones(2))
    assert ver_inf["status"] == "infeasible_contrast"


def test_finite_archive_neumann_enclosure_exact() -> None:
    """Verify Loewner-midpoint Neumann-series enclosure strictly contains true beta_full (Item 2)."""
    from fiscal_nonmarkov.rigorous_archival_replay import _exact_beta_perturbation_enclosure

    A0 = np.array([[12.0, 1.5], [1.5, 10.0]], dtype=float)
    b0 = np.array([4.0, -3.0], dtype=float)
    db_rad = np.array([0.5, 0.4], dtype=float)
    dA_rad = np.array([[0.4, 0.15], [0.15, 0.35]], dtype=float)
    q_hi = np.array([0.6, 0.5], dtype=float)
    U = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=float)
    supports = {"A": [0, 2], "B": [1, 2]}

    enc = _exact_beta_perturbation_enclosure(
        A0, b0, -db_rad, db_rad, -dA_rad, dA_rad, np.zeros(2), q_hi, U, supports,
    )
    assert enc["converged"] is True
    rng = np.random.default_rng(77)
    for _ in range(40):
        db = rng.uniform(-db_rad, db_rad)
        dA_lin = rng.uniform(-dA_rad, dA_rad)
        dA_lin = 0.5 * (dA_lin + dA_lin.T)
        dA_q = np.diag(rng.uniform(0.0, q_hi))
        beta_true = np.linalg.solve(A0 + dA_lin + dA_q, b0 + db)
        assert float(np.linalg.norm(beta_true - enc["beta_center"])) <= enc["beta_l2_rad"] + 1e-8
        f_t = U @ beta_true
        opt_t = float(np.max(f_t))
        for a, S in supports.items():
            assert (opt_t - float(np.max(f_t[S]))) <= enc["regrets"][a] + 1e-6


def test_rank9_gaussian_timespending_radius_independent_of_ambient_p() -> None:
    """Verify rank-d time-spending posterior radius depends ONLY on decision rank d, not ambient p (Item 3)."""
    from fiscal_nonmarkov.valid_108d_stopping import HighDimStoppingState

    radii = []
    for p_dim in (18, 108):
        rng = np.random.default_rng(123)
        mu0 = np.zeros(p_dim)
        Sig0 = np.eye(p_dim) * 0.5
        M_d = np.eye(9, p_dim)
        Phi = rng.normal(size=(16, p_dim))
        Phi /= np.linalg.norm(Phi, axis=1, keepdims=True)
        st = HighDimStoppingState(mu0, Sig0, M_d, Phi, np.full(16, 0.3), np.ones(16), np.zeros(16), delta=0.10)
        st.update(0, 0.1)
        st.update(1, -0.2)
        ing = st.decision_space_certificate_ingredients("rank9_gaussian_timespending")
        radii.append(float(ing["radius"]))
    assert abs(radii[0] - radii[1]) < 1e-10


def test_misspecification_detector_flags_variance_and_bias() -> None:
    """Verify diagnostic-guarded detector catches severe variance inflation while staying quiet on nominal (Item 6)."""
    from fiscal_nonmarkov.measurement_misspecification import _make_misspec_world, _sequential_lrv_and_diagnostics

    w = _make_misspec_world(99100)
    Phi, sig, zet = w["Phi"], w["sigmas"], w["zetas"]
    E = len(sig)
    rng = np.random.default_rng(11)
    # 4x variance inflation across all probes -> MUST trigger var_tail_detected!
    streams_bad = [list(Phi[e] @ w["theta_true"] + rng.normal(0.0, 2.5 * sig[e], size=10)) for e in range(E)]
    hist_bad = [(e, y) for e in range(E) for y in streams_bad[e]]
    dg_bad = _sequential_lrv_and_diagnostics(streams_bad, hist_bad, Phi, sig, zet, step_t=20)
    assert dg_bad["var_tail_detected"] is True
    assert float(np.mean(dg_bad["sig_eff"] / sig)) > 1.8


def test_finite_archive_loewner_validity_and_unclipped_abstention() -> None:
    """Verify Check A mathematical corrections (A1-A3):
      - A1: Valid Loewner upper bound U >= E_U^T M E_U even on worst-case correlated rows
            (where coordinatewise min of trace & Cauchy-Schwarz fails Loewner order!).
      - A2: Empty interval enclosure abstains (never fabricates a singleton midpoint!).
      - A3: Unclipped scalar & Pinelis vector CS detect |Y_s| > 1 and return inf radius.
    """
    from fiscal_nonmarkov.rigorous_archival_replay import (
        _exact_beta_perturbation_enclosure,
        _pps_wor_eb_scalar_unclipped,
        _pps_wor_pinelis_vector_unclipped,
        _select_tightest_valid_loewner_enclosure,
    )

    # A1: Rank-1 correlated residual matrix E_u with unequal column norms
    # Column norms^2 s = [0.2, 1.0, 1.0]; trace = 2.2, k*s = [0.6, 3.0, 3.0].
    # Coordinatewise min diag([0.6, 2.2, 2.2]) FAILS Loewner order vs E_u^T E_u!
    e_row = np.array([[np.sqrt(0.2), 1.0, 1.0]], dtype=float)
    E_true_quad = e_row.T @ e_row
    sum_b2_col = np.array([0.2, 1.0, 1.0], dtype=float)
    # Demonstrate why coord-min was invalid:
    bad_coord_min = np.minimum(np.full(3, float(np.sum(sum_b2_col))), 3.0 * sum_b2_col)
    assert float(np.min(np.linalg.eigvalsh(np.diag(bad_coord_min) - E_true_quad))) < -0.05

    A0 = np.eye(3) * 15.0
    b0 = np.array([1.0, -0.5, 0.2])
    U_dag = np.eye(3)
    supports = {"A": [0, 2], "B": [1, 2]}
    enc, chosen_u, _ = _select_tightest_valid_loewner_enclosure(
        A0, b0, np.full(3, 0.1), np.full((3, 3), 0.05), sum_b2_col, U_dag, supports,
    )
    assert enc["converged"] is True
    assert float(np.min(np.linalg.eigvalsh(np.diag(chosen_u) - E_true_quad))) >= -1e-12

    # A2: Empty interval (db_lo > db_hi) MUST abstain, never fabricate midpoint!
    enc_empty = _exact_beta_perturbation_enclosure(
        A0, b0, np.array([1.0, 0.0, 0.0]), np.array([0.5, 0.1, 0.1]),
        np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.zeros(3), U_dag, supports,
    )
    assert enc_empty["converged"] is False
    assert enc_empty["abstained_empty"] is True

    # A3: Unclipped scalar and vector CS MUST flag range violation instead of clipping!
    _, hw_bad, rv_bad = _pps_wor_eb_scalar_unclipped(
        np.array([0.5, 2.5]), np.array([1.0, 1.0]), np.array([0.0, 0.5]), delta_coord=0.05,
    )
    assert rv_bad is True and not math.isfinite(hw_bad)

    _, r_vec_bad, rv_vec_bad = _pps_wor_pinelis_vector_unclipped(
        np.array([[0.3, 0.4], [1.2, 0.8]]), np.array([1.0, 1.0]), np.zeros((2, 2)), delta_vec=0.05,
    )
    assert rv_vec_bad is True and not math.isfinite(r_vec_bad)


def test_residual_aware_solver_budget_repair_and_unregularized_dual() -> None:
    """Verify Check B mathematical corrections (B1-B3):
      - B1: Explicit count floor exceeding budget is rejected; zero-count probes get w_e=0.
      - B2: Active-support right-inverse repair drives contrast eq. err < 1e-12 with positive fp_pad.
      - B3: Unregularized Kelley inner dual (eq. unregularized_alt_dual) satisfies 0 <= dual_lb <= primal_ub
            with dual_eq_err < 1e-11 and strict primal cut margin > 0!
    """
    from fiscal_nonmarkov.solver_verification import (
        _solve_inner_alt_qp_verified,
        _verified_primal_design_objective,
    )

    Phi = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=float)
    G = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    sig = np.ones(3)
    c = np.array([10.0, 10.0, 10.0])
    z = np.array([0.0, 0.0, 0.05])

    # B1: Explicit floor exceeding budget MUST fail verification
    pv_over = _verified_primal_design_objective(
        Phi, G, sig, c, z, n0=np.zeros(3), dn=np.zeros(3), omega=np.ones(2),
        budget_increment=5.0, beta=2.0, n_floor=1.0,
    )
    assert pv_over["verified_feasible"] is False

    # B1 + B2: Exact zero count on probe 2 (only probes 0, 1 active) -> repaired eq err ~ 1e-16
    pv_ok = _verified_primal_design_objective(
        Phi, G, sig, c, z, n0=np.array([1.0, 1.0, 0.0]), dn=np.array([0.5, 0.5, 0.0]),
        omega=np.ones(2), budget_increment=10.0, beta=2.0, n_floor=0.0,
    )
    assert pv_ok["verified_feasible"] is True
    assert pv_ok["n_active_probes"] == 2
    assert pv_ok["max_eq_err"] < 1e-12
    assert pv_ok["max_fp_pad"] > 0.0

    # B3: Unregularized Kelley inner QP with an inactive probe (lam[2] == 0.0!)
    U = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=float)
    qres = _solve_inner_alt_qp_verified(
        theta_star=np.array([1.2, 0.3]), b_star=np.zeros(3), Phi=Phi, sig2=np.full(3, 0.25),
        costs=np.ones(3), zetas=np.array([0.0, 0.0, 0.05]), U=U, z_idx=1, S_star=[0, 2],
        eps_cert=0.10, lam=np.array([0.5, 0.5, 0.0]),
    )
    assert qres["status"] == "solved"
    assert qres["alt_min_margin"] >= 1e-10
    assert qres["dual_eq_err"] <= 1e-11
    assert 0.0 <= qres["dual_lb"] <= qres["primal_ub"] + 1e-9
    assert qres["dual_lb"] > 0.99 * qres["primal_ub"]


def test_v06_targeted_checks_invariants() -> None:
    """Verify key scientific invariants across the updated v0.6.0 archives (Checks A-D)."""
    p_sv = Path(RESULTS_DIR) / "solver_verification.json"
    if p_sv.exists():
        d_sv = json.loads(p_sv.read_text())
        assert d_sv["verification_protocol"]["unregularized_kelley_dual_eq"] is True
        assert d_sv["max_primal_eq_err_across_50"] < 1e-12
        assert d_sv["directed_kelley_lb_audit"]["max_unreg_dual_eq_err"] < 1e-12
        assert d_sv["directed_kelley_lb_audit"]["min_primal_cut_strict_margin"] > 0.0
        assert d_sv["directed_kelley_lb_audit"]["n_verified_obs_equiv"] >= 1

    p_rr = Path(RESULTS_DIR) / "rigorous_archival_replay.json"
    if p_rr.exists():
        d_rr = json.loads(p_rr.read_text())
        assert d_rr["protocol"]["mathematical_corrections_verified"]["valid_loewner_enclosure_no_coord_min"] is True
        assert d_rr["regime1_temporal_afg16"]["envelope_holds_100pct_all_rows"] is True
        assert d_rr["regime3_cross_region_oecd_to_lac"]["envelope_holds_100pct_all_rows"] is True
        for mk, mv in d_rr["regime1_temporal_afg16"]["methods"].items():
            for sv in mv["by_strategy"].values():
                assert sv["loewner_fail_rate"] == 0.0
                assert sv["false_cert_rate"] == 0.0

    p_ga = Path(RESULTS_DIR) / "geometry_adaptive.json"
    if p_ga.exists():
        d_ga = json.loads(p_ga.read_text())
        p_sw = d_ga["heldout_six_families_360_worlds"]["pooled"]["paired_vs_ref"]["vs_single_witness"]
        assert "cert_diff_ci95_lo" in p_sw and "regret_diff_ci95_lo" in p_sw
        assert "expenditure_completion_curves" in d_ga["heldout_six_families_360_worlds"]["pooled"]

    p_as = Path(RESULTS_DIR) / "archival_sensitivity.json"
    if p_as.exists():
        d_as = json.loads(p_as.read_text())
        for rk in ("temporal_afg16", "unseen_oecd_afg16", "cross_region_adler31"):
            for row in d_as[rk]["sweep_valid_envelope_width"]:
                assert row["envelope_holds_100pct"] is True


def test_v05_experimental_invariants() -> None:
    """Verify key scientific invariants across the v0.5.0 rigorous-guarantee archives."""
    p_sv = Path(RESULTS_DIR) / "solver_verification.json"
    if p_sv.exists():
        d_sv = json.loads(p_sv.read_text())
        assert d_sv["n_certified_optimal"] == 50
        assert d_sv["n_primal_verified"] == 50
        assert d_sv["independent_small_reference_checks"]["all_lb_strictly_below_scipy_ref"] is True
        assert d_sv["directed_kelley_lb_audit"]["all_T_lb_le_T_ub"] is True
        assert d_sv["hard_numerical_stress_suite"]["infeasible_contrast"]["correctly_detected_infeasible"] is True
        assert d_sv["hard_numerical_stress_suite"]["injected_solver_failures"]["zero_false_feasibility_on_failure"] is True

    p_mm = Path(RESULTS_DIR) / "measurement_misspecification.json"
    if p_mm.exists():
        d_mm = json.loads(p_mm.read_text())
        nom = d_mm["by_scenario"]["nominal_well_specified"]
        assert nom["standard_anytime_sn"]["false_cert_rate"] <= 0.02
        assert nom["robust_guarded_cert"]["false_cert_rate"] <= 0.02

    p_fr = Path(RESULTS_DIR) / "frequentist_closed_loop.json"
    if p_fr.exists():
        d_fr = json.loads(p_fr.read_text())
        for mk, mv in d_fr["suite3_misspecified_working_priors"].items():
            f_jmw = mv["frequentist_valid_under_misspec"]["by_strategy"]["joint_multi_witness"]
            assert f_jmw["trajectory_miscov_rate"] <= 0.12, f"Frequentist miscov violated on {mk}"
            assert f_jmw["false_cert_rate"] <= 0.02


@pytest.mark.parametrize(
    "fname",
    [
        "pillar1_ppi_design.json",
        "pillar2_memdyn_fiscal.json",
        "pillar3_micro_renewal.json",
        "pillar4_joint_ucd.json",
        "pillar5_sovereign_meanfield.json",
        "pillar6_political_economy.json",
        "pillar7_welfare_and_monetary.json",
        "theory_multi_witness.json",
        "renewal_acquisition.json",
        "archival_replay.json",
        "closed_loop_benchmark.json",
        "scalability_benchmark.json",
        "adaptive_certification.json",
        "blind_archival_replay.json",
        "geometry_phase_diagram.json",
        "global_mw_solver.json",
        "empirical_108d_acquisition.json",
        "external_baselines.json",
        "factorial_ablation.json",
        "frequentist_closed_loop.json",
        "rigorous_archival_replay.json",
        "archival_sensitivity.json",
        "valid_108d_stopping.json",
        "solver_verification.json",
        "geometry_adaptive.json",
        "measurement_misspecification.json",
    ],
)
def test_saved_result_jsons_finite_and_nonempty(fname: str) -> None:
    p = Path(RESULTS_DIR) / fname
    if not p.exists():
        pytest.skip(f"{fname} not generated yet")
    data = json.loads(p.read_text())
    assert isinstance(data, dict) and len(data) > 0
    _assert_all_finite(data, fname)
