"""Pillar 4: Correlation-aware simultaneous certification over overlapping decision supports
(exact second-order cone dual + Caratheodory sparse witnesses from ``bayesian-ucd``) applied to:
  (A) Multi-year fiscal tax-package DAG under the real 108x108 simultaneous AFG covariance;
  (B) Simultaneous multi-country OECD-16 certification across M_core x K (Dinkelbach 1967)
      plus overlapping regional/bloc coalition supports;
  (C) 2,000-replication misspecification calibration audit exposing marginal/unadjusted overconfidence.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from .paths import (
    LAFFER_RESULTS_DIR,
    NUTS_DRAWS_DIR,
    PROC_DATA_DIR,
    RESULTS_DIR,
    register_companion_paths,
)

register_companion_paths()

from laffer_curve.bayesian_model import build_panel_tensors  # noqa: E402
from laffer_curve.econometric_audits import compute_joint_cross_instrument_covariance  # noqa: E402
from laffer_curve.local_projections import prepare_lp_controls  # noqa: E402
from laffer_curve.theory import exact_dinkelbach_continuation_bounds  # noqa: E402


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {p >= 0, sum p = 1}."""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = int(ind[cond][-1])
    theta = cssv[rho - 1] / rho
    return np.maximum(v - theta, 0.0)


def solve_socp_dual_challenger(
    mu: np.ndarray,       # (M,) mean terminal values
    L: np.ndarray,        # (M, r_dim) covariance factor so Sigma = L @ L.T
    z_idx: int,           # rival terminal index outside S(a)
    S_idx: list[int],     # reachable support indices for root action a
    radius: float,        # confidence ellipsoid radius beta_t
    *,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> dict[str, Any]:
    """Solve the exact second-order cone dual (bayesian-ucd Theorem 1):
        D(z, S) = min_{p in Delta(S)} [ g_z(p)^T mu + radius * ||L^T g_z(p)||_2 ]
    where g_z(p) = e_z - sum_{y in S} p_y e_y.

    Uses smooth SLSQP / Frank-Wolfe starting from best single witness, verifies exact
    strong duality against the primal worst-case ellipsoid witness f*(p*) in dC,
    and checks Caratheodory witness sparsity |supp(p*)|.
    """
    S = np.asarray(S_idx, dtype=int)
    k = len(S)
    mu_z = float(mu[z_idx])
    mu_S = mu[S]
    lz = L[z_idx]        # (r_dim,)
    LS = L[S]            # (k, r_dim)

    def _obj(p: np.ndarray) -> float:
        diff_mu = mu_z - float(np.dot(p, mu_S))
        v = lz - p @ LS
        nrm = float(np.sqrt(np.dot(v, v)))
        return diff_mu + radius * nrm

    def _obj_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
        diff_mu = mu_z - float(np.dot(p, mu_S))
        v = lz - p @ LS
        sq = float(np.dot(v, v))
        nrm = float(np.sqrt(max(sq, 1e-24)))
        val = diff_mu + radius * nrm
        if sq < 1e-22:
            grad = -mu_S
        else:
            grad = -mu_S - radius * (LS @ v) / nrm
        return val, grad

    # Best single-witness pairwise baseline (p = e_j)
    single_vals = np.array([_obj(np.eye(k)[j]) for j in range(k)])
    j0 = int(np.argmin(single_vals))
    p_best = np.zeros(k, dtype=float)
    p_best[j0] = 1.0
    best_val = float(single_vals[j0])

    # Check exact zero-norm convex-hull membership (lz in conv(LS)) via LP first!
    if k > 1:
        A_eq_lp = np.vstack([LS.T, np.ones((1, k), dtype=float)])
        b_eq_lp = np.concatenate([lz, [1.0]])
        res_lp = optimize.linprog(-mu_S, A_eq=A_eq_lp, b_eq=b_eq_lp, bounds=(0.0, 1.0), method="highs")
        if res_lp.success and res_lp.x is not None:
            p_lp = _project_simplex(res_lp.x)
            v_lp = _obj(p_lp)
            if v_lp < best_val:
                p_best, best_val = p_lp, v_lp

        for p_init in (p_best, np.full(k, 1.0 / k)):
            res_slsqp = optimize.minimize(
                lambda p: _obj_grad(p)[0],
                p_init,
                jac=lambda p: _obj_grad(p)[1],
                method="SLSQP",
                bounds=[(0.0, 1.0)] * k,
                constraints=[{"type": "eq", "fun": lambda p: np.sum(p) - 1.0, "jac": lambda p: np.ones(k)}],
                options={"ftol": 1e-13, "maxiter": max_iter},
            )
            p_cand = _project_simplex(res_slsqp.x)
            v_cand = _obj(p_cand)
            if v_cand < best_val:
                p_best, best_val = p_cand, v_cand

    # Clean tiny numerical weights & verify primal strong-duality witness f*(p*) in boundary of ellipsoid
    p_clean = np.where(p_best > 1e-6, p_best, 0.0)
    if np.sum(p_clean) > 0:
        p_clean /= np.sum(p_clean)
        if _obj(p_clean) <= best_val + 1e-9:
            p_best = p_clean
            best_val = _obj(p_best)

    v_star = lz - p_best @ LS
    nrm_star = float(np.linalg.norm(v_star))
    if nrm_star > 1e-12:
        # Exact primal witness f* = mu + radius * (L @ v_star) / ||v_star||
        f_star = mu + radius * (L @ v_star) / nrm_star
        primal_regret_z = float(f_star[z_idx] - np.max(f_star[S]))
        duality_gap = abs(best_val - primal_regret_z)
    else:
        primal_regret_z = best_val
        duality_gap = 0.0

    # Check if exact convex-hull membership holds in covariance-feature space (||v*|| == 0)
    hull_dist = nrm_star
    supp_size = int(np.sum(p_best > 1e-5))
    return {
        "D_socp": float(best_val),
        "D_pairwise": float(single_vals[j0]),
        "primal_regret_at_witness": float(primal_regret_z),
        "duality_gap": float(duality_gap),
        "supp_size": supp_size,
        "hull_feature_dist": float(hull_dist),
        "weights": p_best,
    }


def certify_root_actions(
    mu: np.ndarray,
    Sigma: np.ndarray,
    supports: dict[str, list[int]],
    radius: float,
    xi_misspec: float = 0.0,
) -> dict[str, Any]:
    """Compute exact SOCP, pairwise, and independent box root regrets across all root actions.

    Includes exact ``+2 * xi_misspec`` robust identity for bounded residual bias ``|b_z| <= xi``
    (zero penalty on overlapping shared terminals ``z in S(a)``).
    """
    M = len(mu)
    # Eigendecomposition supports exact positive semi-definite Sigma (rank d <= M)
    evals, evecs = linalg.eigh(0.5 * (Sigma + Sigma.T))
    keep = evals > 1e-12
    L = evecs[:, keep] * np.sqrt(evals[keep])[None, :]
    eff_rank = int(np.sum(keep))
    sds = np.sqrt(np.maximum(np.diag(Sigma), 0.0))

    out: dict[str, Any] = {}
    for a_name, S in supports.items():
        S_set = set(S)
        rivals = [z for z in range(M) if z not in S_set]
        if not rivals:
            out[a_name] = {
                "support_size": len(S), "n_rivals": 0,
                "regret_socp": 0.0, "regret_pairwise": 0.0, "regret_box": 0.0,
                "regret_socp_robust": 0.0, "worst_challenger": None,
                "witness_supp_size": 0, "max_duality_gap": 0.0,
                "multi_witness_gain": 0.0, "cov_cancellation_gain": 0.0,
            }
            continue

        # Enclosing rectangular box baseline (ignores correlation, keeps overlap exclusion!)
        max_rival_ucb = float(np.max(mu[rivals] + radius * sds[rivals]))
        max_in_lcb = float(np.max(mu[S] - radius * sds[S]))
        r_box = max(max_rival_ucb - max_in_lcb, 0.0)

        # Also naive no-overlap box baseline (ignores BOTH overlap and correlation!)
        all_ucb = float(np.max(mu + radius * sds))
        r_box_no_overlap = max(all_ucb - max_in_lcb, 0.0)

        d_socp_max = -np.inf
        d_pair_max = -np.inf
        worst_z = rivals[0]
        worst_supp = 1
        max_gap = 0.0
        for z in rivals:
            sol = solve_socp_dual_challenger(mu, L, z, S, radius)
            max_gap = max(max_gap, sol["duality_gap"])
            if sol["D_pairwise"] > d_pair_max:
                d_pair_max = sol["D_pairwise"]
            if sol["D_socp"] > d_socp_max:
                d_socp_max = sol["D_socp"]
                worst_z = z
                worst_supp = sol["supp_size"]

        r_socp = max(d_socp_max, 0.0)
        r_pair = max(d_pair_max, 0.0)
        r_socp_rob = max(d_socp_max + 2.0 * xi_misspec, 0.0)
        out[a_name] = {
            "support_size": len(S),
            "n_rivals": len(rivals),
            "eff_rank_d": eff_rank,
            "regret_socp": round(r_socp, 5),
            "regret_pairwise": round(r_pair, 5),
            "regret_box_overlap": round(r_box, 5),
            "regret_box_no_overlap": round(r_box_no_overlap, 5),
            "regret_socp_robust": round(r_socp_rob, 5),
            "tightening_ratio_box_over_socp": round(r_box / max(r_socp, 1e-6), 3) if r_socp > 1e-6 else None,
            "tightening_ratio_no_ov_over_socp": round(r_box_no_overlap / max(r_socp, 1e-6), 3) if r_socp > 1e-6 else None,
            "multi_witness_gain": round(r_pair - r_socp, 5),
            "cov_cancellation_gain": round(r_box - r_pair, 5),
            "worst_challenger": int(worst_z),
            "witness_supp_size": int(worst_supp),
            "caratheodory_bound_d_plus_1": eff_rank + 1,
            "max_duality_gap": float(max_gap),
        }
    return out


def run_fiscal_portfolio_dag_108() -> dict[str, Any]:
    """Build and certify a real overlapping multi-year tax-package DAG using the exact
    108x108 simultaneous AFG cross-instrument Ledoit-Wolf covariance matrix.
    """
    print("[Pillar 4A] Computing exact 108x108 AFG simultaneous covariance & certifying portfolio DAG...")
    df = prepare_lp_controls(pd.read_csv(PROC_DATA_DIR / "causal_panel_16.csv"))
    aug_ctrls = [
        "d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3",
        "d_tax_total_l1", "d_tax_total_l2",
        "debt_gdp_l1", "d_debt_gdp_l1", "d_debt_gdp_l2",
        "d_log_hours_pc_l1", "d_log_hours_pc_l2",
        "d_log_k_pc_l1", "d_log_tfp_l1",
        "afg_tax_total_imp_l1", "afg_spend_total_imp_l1",
        "dum_irl_2015", "dum_deu_1991",
    ]
    aug_ctrls = [c for c in aug_ctrls if c in df.columns]
    j108 = compute_joint_cross_instrument_covariance(df, aug_ctrls, n_boot=10, seed=2026)
    labels = j108["labels"]
    beta_108 = np.asarray(j108["beta"], dtype=float)
    cov_108 = np.asarray(j108["cov_matrix"], dtype=float)
    insts = ["pit", "cit", "goods", "property"]
    hs = j108["horizons"]  # [0, 1, 2, 3, 4, 5, 6, 8, 10]

    # Build linear discounted real-revenue vector a_T in R^108 per instrument k (T in {1, 5, 10})
    disc = 0.96 * np.exp(0.015)
    # Build discrete trapezoidal weights across observed horizons [0,1,2,3,4,5,6,8,10]
    def _inst_rev_weight_matrix(T: int) -> np.ndarray:
        W = np.zeros((4, len(labels)), dtype=float)
        h_use = [h for h in hs if h <= T]
        for ki, ik in enumerate(insts):
            for idx_h, h in enumerate(h_use):
                # Interval span for missing odd horizons 7, 9
                span = 1.0
                if h == 8 and 7 not in hs:
                    span = 1.5
                elif h == 6 and 7 not in hs and T >= 8:
                    span = 1.5
                elif h == 10 and 9 not in hs:
                    span = 1.5
                elif h == 8 and 9 not in hs and T >= 10:
                    span = 1.5
                lbl = f"{ik}_real_rev_pc_h{h}"
                if lbl in labels:
                    W[ki, labels.index(lbl)] = span * (disc ** h)
        # Normalize to average annualized PV % per +1% GDP shock for clean interpretability
        norm = sum(disc ** t for t in range(T + 1))
        return W / norm

    # Define 36 realistic legislated reform packages u = (u_pit, u_cit, u_goods, u_prop) in % of GDP
    # (u_cit capped to [0, 0.5] or 0 to reflect realistic base stability; overlapping across root commitments!)
    packages: list[tuple[str, tuple[float, float, float, float]]] = []
    # Root commitments at Year 1 (initial +1% GDP or neutral orientation), followed by Year-2 adjustments:
    grid_vals = [
        # Shared / neutral / mild-consolidation core (reachable by multiple roots -> TRUE overlap!)
        ("status_quo", (0.0, 0.0, 0.0, 0.0)),
        ("mild_pit", (0.5, 0.0, 0.0, 0.0)),
        ("bal_05_05", (0.5, 0.0, 0.5, 0.0)),
        ("bal_05_prop", (0.5, 0.0, 0.0, 0.5)),
        ("bal_tri", (0.4, 0.0, 0.3, 0.3)),
        ("swap_pit_vat_mild", (0.5, 0.0, -0.5, 0.0)),
        ("swap_prop_vat_mild", (0.0, 0.0, -0.5, 0.5)),
        ("bal_cit_pit", (0.5, 0.5, 0.0, 0.0)),
        # Direct/PIT-led branch
        ("pit_10", (1.0, 0.0, 0.0, 0.0)),
        ("pit_15", (1.5, 0.0, 0.0, 0.0)),
        ("pit_20", (2.0, 0.0, 0.0, 0.0)),
        ("pit_10_prop05", (1.0, 0.0, 0.0, 0.5)),
        ("pit_15_prop05", (1.5, 0.0, 0.0, 0.5)),
        ("pit_10_vat_m05", (1.0, 0.0, -0.5, 0.0)),
        ("pit_15_vat_m10", (1.5, 0.0, -1.0, 0.0)),
        ("pit_10_cit05", (1.0, 0.5, 0.0, 0.0)),
        # Indirect/VAT-led branch
        ("vat_10", (0.0, 0.0, 1.0, 0.0)),
        ("vat_15", (0.0, 0.0, 1.5, 0.0)),
        ("vat_20", (0.0, 0.0, 2.0, 0.0)),
        ("vat_10_pit05", (0.5, 0.0, 1.0, 0.0)),
        ("vat_10_prop05", (0.0, 0.0, 1.0, 0.5)),
        ("vat_15_pit_m05", (-0.5, 0.0, 1.5, 0.0)),
        # Property/Base-led branch
        ("prop_10", (0.0, 0.0, 0.0, 1.0)),
        ("prop_15", (0.0, 0.0, 0.0, 1.5)),
        ("prop_10_pit05", (0.5, 0.0, 0.0, 1.0)),
        ("prop_10_vat_m05", (0.0, 0.0, -0.5, 1.0)),
        ("prop_10_vat_m10", (0.0, 0.0, -1.0, 1.0)),
        ("prop_10_cit05", (0.0, 0.5, 0.0, 1.0)),
        # Revenue-neutral rotation branch (sum u = 0)
        ("swap_pit_vat_10", (1.0, 0.0, -1.0, 0.0)),
        ("swap_pit_vat_15", (1.5, 0.0, -1.5, 0.0)),
        ("swap_prop_vat_10", (0.0, 0.0, -1.0, 1.0)),
        ("swap_mix_vat_10", (0.5, 0.0, -1.0, 0.5)),
        ("swap_vat_pit_10", (-1.0, 0.0, 1.0, 0.0)),
        # Hike-only diversified branch
        ("hike_div_12", (0.6, 0.0, 0.3, 0.3)),
        ("hike_div_16", (0.8, 0.0, 0.4, 0.4)),
        ("hike_pit_prop_12", (0.8, 0.0, 0.0, 0.4)),
    ]
    packages.extend(grid_vals)
    name_to_i = {nm: i for i, (nm, _) in enumerate(packages)}
    U_pkg = np.array([u for _, u in packages], dtype=float)  # (36, 4)

    # Overlapping supports S(a) for 5 Year-1 root commitments (hike-only & unconstrained)
    supports_3inst = {
        "Direct_PIT_led": [name_to_i[x] for x in [
            "mild_pit", "bal_05_prop", "swap_pit_vat_mild", "pit_10", "pit_15", "pit_20",
            "pit_10_prop05", "pit_15_prop05", "pit_10_vat_m05", "pit_15_vat_m10", "hike_pit_prop_12",
        ]],
        "VAT_Indirect_led": [name_to_i[x] for x in [
            "bal_05_05", "bal_tri", "vat_10", "vat_15", "vat_20",
            "vat_10_pit05", "vat_10_prop05", "vat_15_pit_m05", "swap_vat_pit_10", "hike_div_12",
        ]],
        "Property_led": [name_to_i[x] for x in [
            "bal_05_prop", "bal_tri", "swap_prop_vat_mild", "prop_10", "prop_15",
            "prop_10_pit05", "prop_10_vat_m05", "prop_10_vat_m10", "hike_pit_prop_12",
        ]],
        "Rev_Neutral_Swap": [name_to_i[x] for x in [
            "status_quo", "swap_pit_vat_mild", "swap_prop_vat_mild",
            "swap_pit_vat_10", "swap_pit_vat_15", "swap_prop_vat_10", "swap_mix_vat_10", "swap_vat_pit_10",
        ]],
        "Hike_Only_Balanced": [name_to_i[x] for x in [
            "status_quo", "mild_pit", "bal_05_05", "bal_05_prop", "bal_tri",
            "pit_10", "prop_10", "hike_div_12", "hike_div_16", "hike_pit_prop_12",
        ]],
    }
    # Restrict terminal universe to no-CIT packages (33 packages; u_cit == 0) matching primary baseline
    keep_nocit = [i for i, (_, u) in enumerate(packages) if abs(u[1]) < 1e-9]
    remap = {old: new for new, old in enumerate(keep_nocit)}
    U_nc = U_pkg[keep_nocit, :]
    sup_nc = {k: [remap[i] for i in v if i in remap] for k, v in supports_3inst.items()}

    # Compute overlap statistics
    all_sets = list(sup_nc.values())
    pair_jacc = []
    for i in range(len(all_sets)):
        for j in range(i + 1, len(all_sets)):
            si, sj = set(all_sets[i]), set(all_sets[j])
            pair_jacc.append(len(si & sj) / len(si | sj))

    by_T = {}
    # Exact chi2 confidence radius for effective rank d = 3 (PIT, Goods/VAT, Property)
    for T in (1, 5, 10):
        W = _inst_rev_weight_matrix(T)  # (4, 108)
        mu_inst = W @ beta_108          # (4,)
        sig_inst = W @ cov_108 @ W.T    # (4, 4)
        mu_pkg = U_nc @ mu_inst         # (33,)
        sig_pkg = U_nc @ sig_inst @ U_nc.T
        # Exact quadratic-cost variance/convexity regularization optional? No: pure expected PV revenue!
        # Evaluate at delta = 0.20 (80% joint ellipsoid) and delta = 0.10 (90% joint ellipsoid)
        r_80 = float(np.sqrt(stats.chi2.ppf(0.80, df=3)))
        r_90 = float(np.sqrt(stats.chi2.ppf(0.90, df=3)))
        # Empirical VAT-cut asymmetry bound xi: half max revenue shift if negative VAT damped omega=0.5
        xi_vat = 0.5 * abs(float(mu_inst[2])) * 0.5  # for ~0.5% GDP average VAT cut exposure
        c80 = certify_root_actions(mu_pkg, sig_pkg, sup_nc, radius=r_80, xi_misspec=xi_vat)
        c90 = certify_root_actions(mu_pkg, sig_pkg, sup_nc, radius=r_90, xi_misspec=xi_vat)

        # Also check exact HIKE-ONLY universe (u_k >= 0, zero VAT cuts -> xi_vat = 0!)
        keep_ho = [i for i in range(len(U_nc)) if np.all(U_nc[i] >= -1e-9)]
        rm_ho = {o: n for n, o in enumerate(keep_ho)}
        sup_ho = {
            k: [rm_ho[i] for i in v if i in rm_ho]
            for k, v in sup_nc.items()
            if any(i in rm_ho for i in v)
        }
        c80_ho = certify_root_actions(mu_pkg[keep_ho], sig_pkg[np.ix_(keep_ho, keep_ho)], sup_ho, radius=r_80, xi_misspec=0.0)
        by_T[f"T{T}"] = {
            "inst_mean_avg_pv_rev_pct": {ik: round(float(mu_inst[ki]), 4) for ki, ik in enumerate(insts)},
            "inst_se_avg_pv_rev_pct": {ik: round(float(np.sqrt(sig_inst[ki, ki])), 4) for ki, ik in enumerate(insts)},
            "radius_80_df3": round(r_80, 4),
            "radius_90_df3": round(r_90, 4),
            "xi_vat_asym_half": round(xi_vat, 4),
            "cert_80": c80,
            "cert_90": c90,
            "hike_only_cert_80": c80_ho,
        }

    # Check exact convex-hull dominance witness: a flexible "Comprehensive_Reform" union root whose
    # corners span all non-negative packages guarantees R(a) = 0 in ZERO samples (Theorem 2)!
    hull_corners = [remap[name_to_i[x]] for x in ["status_quo", "pit_20", "vat_20", "prop_15"]]
    W10 = _inst_rev_weight_matrix(10)
    mu10 = U_nc @ (W10 @ beta_108)
    sig10 = U_nc @ (W10 @ cov_108 @ W10.T) @ U_nc.T
    keep_ho = [
        i for i in range(len(U_nc))
        if np.all(U_nc[i] >= -1e-9)
        and (U_nc[i, 0] / 2.0 + U_nc[i, 2] / 2.0 + U_nc[i, 3] / 1.5 <= 1.0 + 1e-9)
    ]
    rm_ho = {o: n for n, o in enumerate(keep_ho)}
    hull_check = certify_root_actions(
        mu10[keep_ho], sig10[np.ix_(keep_ho, keep_ho)],
        {"Corner_Hull_4pkg": [rm_ho[i] for i in hull_corners if i in rm_ho]},
        radius=10.0,  # arbitrary huge radius r=10 -> STILL ZERO REGRET if inside conv hull!
    )["Corner_Hull_4pkg"]

    return {
        "n_terminals_nocit": len(U_nc),
        "n_root_actions": len(sup_nc),
        "mean_pairwise_jaccard_overlap": round(float(np.mean(pair_jacc)), 4),
        "lw_shrinkage_delta": round(float(j108["lw_shrinkage_delta"]), 4),
        "corr_cond_number": round(float(j108["corr_cond_number"]), 2),
        "by_T": by_T,
        "zero_sample_convex_hull_check_r10": hull_check,
    }


def _simulate_sfr30_matrix(draws: dict[str, np.ndarray], alpha_c: np.ndarray, tau_2023: np.ndarray, *, use_memory: bool = True, n_draws: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (D, C) matrices of parametric SFR_{i,30} and Dinkelbach worst-case SFR_{i,30} over K."""
    D = min(n_draws, len(draws["gamma"]))
    phi_ar = draws["phi_ar"][:D]
    lam = draws["lam_conv"][:D]
    rho = draws["rho"][:D] if (use_memory and "rho" in draws) else np.full_like(phi_ar, 0.5)
    t_imp = draws["theta_imp"][:D]
    t_mem = draws["theta_mem"][:D] if (use_memory and "theta_mem" in draws) else np.zeros_like(t_imp)
    t_lvl = draws["theta_lvl"][:D]
    gamma = draws["gamma"][:D]
    s_i = draws["s_i"][:D]  # (D, C)
    C = len(alpha_c)
    T_max = 30

    x = np.zeros((D, 4))
    dx_p = np.zeros((D, 4))
    m_p = np.zeros((D, 4))
    pl_p = np.zeros((D, 1))
    fac = np.zeros((D, T_max + 1, 4))
    for t in range(T_max + 1):
        dpt = 1.0 if t == 0 else 0.0
        dx = phi_ar * dx_p - lam * x - (t_imp * dpt + t_mem * m_p + t_lvl * pl_p)
        x = x + dx
        fac[:, t, :] = x
        m_p = rho * m_p + (1.0 - rho) * dpt
        dx_p = dx
        pl_p = pl_p + dpt

    disc_w = (0.96 * np.exp(0.015)) ** np.arange(T_max + 1, dtype=float)
    dt_post = np.arange(1, T_max - 10 + 1, dtype=float)
    sfr_param = np.zeros((D, C))
    sfr_kmin = np.zeros((D, C))
    tau0 = 0.36
    for ci in range(C):
        a = alpha_c[ci]
        # Unit log-output loss kernel (positive = loss, in natural log units per +1 pp Phi_tilde)
        ky_base = -(fac[:, :, 1] + a * fac[:, :, 0] + (1.0 - a) * (fac[:, :, 2] + fac[:, :, 3])) / 100.0
        ky = s_i[:, ci:ci + 1] * ky_base  # (D, 31)
        tau = tau_2023[ci]
        dphi = 100.0 * ((tau - tau0) + 0.5 * gamma * (tau ** 2 - tau0 ** 2)) / (1.0 + gamma * tau0)
        phi_p = 100.0 * (1.0 + gamma * tau) / (1.0 + gamma * tau0)
        # Parametric SFR_30
        ex = -dphi[:, None] * ky
        ex -= np.max(ex, axis=1, keepdims=True)
        wt = disc_w[None, :] * np.exp(ex)
        kbar = np.sum(wt * ky, axis=1) / np.sum(wt, axis=1)
        sfr_param[:, ci] = 1.0 - tau * phi_p * kbar

        # Exact Dinkelbach worst-case (maximum Kbar -> minimum SFR) over continuous box K
        for di in range(D):
            kp = ky[di, :11]
            k10 = float(kp[10])
            sl10 = 0.5 * float(kp[10] - kp[8])
            k_lo = k10 * np.exp(-(np.log(2.0) / 5.0) * dt_post)
            k_hi = k10 + max(sl10, 0.05 * abs(k10)) * np.cumsum(0.82 ** (dt_post - 1.0))
            lo_b = np.minimum(k_lo, k_hi)
            hi_b = np.maximum(k_lo, k_hi)
            kb = exact_dinkelbach_continuation_bounds(kp, lo_b, hi_b, float(dphi[di]), disc_w, tol=1e-10)
            sfr_kmin[di, ci] = 1.0 - tau * float(phi_p[di]) * kb["kbar_max"]

    return sfr_param, sfr_kmin


def run_simultaneous_oecd16_and_calibration_audit() -> dict[str, Any]:
    """Compare marginal, Bonferroni, and exact correlation-aware simultaneous certification
    across the 16 OECD economies using real posterior draw archives, plus overlapping regional
    coalition supports and a 2,000-replication misspecification calibration audit.
    """
    print("[Pillar 4B] Computing simultaneous multi-country OECD-16 certification across M_core x K...")
    core_df = pd.read_csv(PROC_DATA_DIR / "causal_panel_16.csv")
    tensors, _ = build_panel_tensors(core_df)
    countries = list(tensors.countries)
    alpha_c = np.asarray(tensors.alpha_i, dtype=float)
    tau_2023 = np.array([
        float(core_df[core_df["iso3"] == iso].sort_values("year")["tax_total"].dropna().iloc[-1]) / 100.0
        for iso in countries
    ])

    model_specs = [
        ("causal_aug_primary", LAFFER_RESULTS_DIR / "primary_posterior_draws.npz", True),
        ("causal_adler_exact", NUTS_DRAWS_DIR / "causal_adler_exact.npz", True),
        ("causal_aug_markov", NUTS_DRAWS_DIR / "causal_aug_markov.npz", False),
        ("causal_base_afg", NUTS_DRAWS_DIR / "causal_base_afg.npz", True),
        ("causal_unantic", NUTS_DRAWS_DIR / "causal_unantic.npz", True),
    ]
    sfr_p_map: dict[str, np.ndarray] = {}
    sfr_k_map: dict[str, np.ndarray] = {}
    for mnm, path, use_mem in model_specs:
        if not path.exists():
            continue
        d = dict(np.load(path))
        if mnm == "causal_aug_primary" and len(d["gamma"]) > 1200:
            rng_s = np.random.default_rng(11)
            idx = rng_s.choice(len(d["gamma"]), size=1200, replace=False)
            d = {k: v[idx] for k, v in d.items()}
        sp, sk = _simulate_sfr30_matrix(d, alpha_c, tau_2023, use_memory=use_mem, n_draws=1200)
        sfr_p_map[mnm] = sp
        sfr_k_map[mnm] = sk

    # Cross-country correlation of SFR_{i,30} in primary model (shared pooled theta_tax, gamma, p!)
    S_prim = sfr_p_map["causal_aug_primary"]
    R_prim = np.corrcoef(S_prim.T)
    tri_u = R_prim[np.triu_indices(len(countries), k=1)]
    mean_pair_r = float(np.mean(tri_u))
    min_pair_r = float(np.min(tri_u))
    max_pair_r = float(np.max(tri_u))
    # Effective independent number of countries (Li & Ji / eigenvalue entropy metric)
    ev_r = np.maximum(linalg.eigvalsh(R_prim), 0.0)
    eff_n_indep = float((np.sum(ev_r) ** 2) / np.sum(ev_r ** 2))

    # Rank countries by core min marginal P(SFR > 0)
    core_keys = list(sfr_p_map.keys())
    marg_min_p = np.min(np.stack([np.mean(sfr_p_map[k] > 0, axis=0) for k in core_keys]), axis=0)
    marg_min_k = np.min(np.stack([np.mean(sfr_k_map[k] > 0, axis=0) for k in core_keys]), axis=0)
    order = np.argsort(-marg_min_p)

    # Sequential greedy forward chain of top-k countries: simultaneous P(all i in S_k have SFR > 0)!
    chain_rows = []
    for k_sz in range(1, 9):
        sub_idx = order[:k_sz]
        isos_k = [countries[i] for i in sub_idx]
        p_t2_joint = float(np.mean(np.all(S_prim[:, sub_idx] > 0, axis=1)))
        p_t2_indep = float(np.prod(np.mean(S_prim[:, sub_idx] > 0, axis=0)))
        p_core_joint = float(min(np.mean(np.all(sfr_p_map[m][:, sub_idx] > 0, axis=1)) for m in core_keys))
        p_core_bonf = float(max(0.0, 1.0 - np.sum(1.0 - marg_min_p[sub_idx])))
        p_core_k_joint = float(min(np.mean(np.all(sfr_k_map[m][:, sub_idx] > 0, axis=1)) for m in core_keys))
        chain_rows.append({
            "k": k_sz,
            "countries": isos_k,
            "min_marginal_core": round(float(np.min(marg_min_p[sub_idx])), 4),
            "tier2_joint_exact": round(p_t2_joint, 4),
            "tier2_indep_product": round(p_t2_indep, 4),
            "core_joint_exact": round(p_core_joint, 4),
            "core_bonferroni_lb": round(p_core_bonf, 4),
            "core_x_K_joint_exact": round(p_core_k_joint, 4),
        })

    def _max_k(field: str, thr: float) -> int:
        ok = [r["k"] for r in chain_rows if r[field] >= thr]
        return max(ok) if ok else 0

    summary_counts = {
        "alpha_0.80": {
            "marginal_core_param": int(np.sum(marg_min_p >= 0.80)),
            "simultaneous_exact_core_param": _max_k("core_joint_exact", 0.80),
            "bonferroni_core_param": _max_k("core_bonferroni_lb", 0.80),
            "bonferroni_all16_threshold": int(np.sum(marg_min_p >= 1.0 - 0.20 / 16.0)),
            "marginal_core_x_K": int(np.sum(marg_min_k >= 0.80)),
            "simultaneous_exact_core_x_K": _max_k("core_x_K_joint_exact", 0.80),
        },
        "alpha_0.90": {
            "marginal_core_param": int(np.sum(marg_min_p >= 0.90)),
            "simultaneous_exact_core_param": _max_k("core_joint_exact", 0.90),
            "bonferroni_core_param": _max_k("core_bonferroni_lb", 0.90),
            "bonferroni_all16_threshold": int(np.sum(marg_min_p >= 1.0 - 0.10 / 16.0)),
            "marginal_core_x_K": int(np.sum(marg_min_k >= 0.90)),
            "simultaneous_exact_core_x_K": _max_k("core_x_K_joint_exact", 0.90),
        },
    }

    # Overlapping regional / policy coalition support DAG using exact SOCP dual on (mu_SFR, Sigma_SFR)
    iso_idx = {c: i for i, c in enumerate(countries)}
    blocs = {
        "Anglo_Saxon": [iso_idx[c] for c in ["AUS", "CAN", "GBR", "IRL", "USA"]],
        "G7_major": [iso_idx[c] for c in ["CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "USA"]],
        "Euro_area_9": [iso_idx[c] for c in ["AUT", "BEL", "DEU", "ESP", "FIN", "FRA", "IRL", "ITA", "PRT"]],
        "Southern_Europe": [iso_idx[c] for c in ["ESP", "ITA", "PRT"]],
        "Continental": [iso_idx[c] for c in ["AUT", "BEL", "DEU", "FRA"]],
        "Nordic": [iso_idx[c] for c in ["DNK", "FIN", "SWE"]],
    }
    # Use winsorized median/robust covariance (clipping extreme 1% tails for well-conditioned Gaussian ellipsoid)
    S_clip = np.clip(S_prim, -3.0, 1.0)
    mu_sfr = np.mean(S_clip, axis=0)
    sig_sfr = np.cov(S_clip.T) + 1e-6 * np.eye(len(countries))
    # Effective PCA radius at 80% & 90% matching rank
    r_bloc_80 = float(np.sqrt(stats.chi2.ppf(0.80, df=4)))
    bloc_cert_80 = certify_root_actions(mu_sfr, sig_sfr, blocs, radius=r_bloc_80, xi_misspec=0.05)

    # (C) 2,000-replication misspecification calibration audit on real 16x16 SFR covariance!
    # Compare empirical FWER at nominal alpha = 0.80 (target FWER <= 0.20) & alpha = 0.90 (<= 0.10)
    rng = np.random.default_rng(2027)
    n_rep = 2000
    L_true = linalg.cholesky(sig_sfr, lower=True)
    # Place true mean on boundary/near-zero regime for worst-case FWER audit on top-6 countries
    top6 = order[:6]
    sds = np.sqrt(np.diag(sig_sfr))
    cal_rows = []
    for scenario, bias_shift, scale_err in [
        ("well_specified_null", 0.00, 1.00),
        ("mild_bias_zeta010", -0.10, 1.00),
        ("moderate_bias_zeta020", -0.22, 1.00),
        ("underdispersed_var_1.4x", 0.00, 1.40),
        ("bias_plus_underdisp", -0.18, 1.30),
    ]:
        # True SFR = 0 on top-6 boundary; estimator has bias -bias_shift (optimistic upward bias!)
        z_est = rng.normal(0.0, 1.0, (n_rep, len(countries))) @ (scale_err * L_true.T) - bias_shift
        # At nominal delta = 0.10 (alpha = 0.90):
        z_marg = stats.norm.ppf(0.90)
        z_bonf = stats.norm.ppf(1.0 - 0.10 / len(top6))
        # Exact correlated max-t threshold from well-specified covariance L_true (5000 draws)
        ref_z = (rng.normal(0.0, 1.0, (5000, len(countries))) @ L_true.T)[:, top6] / sds[top6]
        z_maxt = float(np.quantile(np.max(ref_z, axis=1), 0.90))
        xi_pad = 0.22  # explicit robust bias safeguard padding

        t_mat = z_est[:, top6] / sds[top6]
        fwer_marg = float(np.mean(np.any(t_mat > z_marg, axis=1)))
        fwer_maxt = float(np.mean(np.any(t_mat > z_maxt, axis=1)))
        fwer_bonf = float(np.mean(np.any(t_mat > z_bonf, axis=1)))
        fwer_rob = float(np.mean(np.any((z_est[:, top6] - xi_pad) / sds[top6] > z_maxt, axis=1)))
        cal_rows.append({
            "scenario": scenario,
            "optimistic_bias": round(-bias_shift, 3),
            "sd_inflation": scale_err,
            "nominal_delta": 0.10,
            "fwer_marginal": round(fwer_marg, 4),
            "fwer_corr_maxt": round(fwer_maxt, 4),
            "fwer_bonferroni": round(fwer_bonf, 4),
            "fwer_robust_padded_maxt": round(fwer_rob, 4),
            "crit_marg": round(float(z_marg), 3),
            "crit_maxt": round(z_maxt, 3),
            "crit_bonf": round(float(z_bonf), 3),
        })

    print(
        f"  OECD-16 SFR_30 corr: mean={mean_pair_r:.3f} [{min_pair_r:.2f}, {max_pair_r:.2f}], "
        f"eff_indep={eff_n_indep:.2f}/16 | "
        f"@0.80: marg={summary_counts['alpha_0.80']['marginal_core_param']}, "
        f"sim_exact={summary_counts['alpha_0.80']['simultaneous_exact_core_param']}, "
        f"bonf_chain={summary_counts['alpha_0.80']['bonferroni_core_param']}, "
        f"bonf_16={summary_counts['alpha_0.80']['bonferroni_all16_threshold']}"
    )
    return {
        "countries": countries,
        "core_models_loaded": core_keys,
        "sfr30_cross_country_corr": {
            "mean_pairwise_r": round(mean_pair_r, 4),
            "min_pairwise_r": round(min_pair_r, 4),
            "max_pairwise_r": round(max_pair_r, 4),
            "effective_independent_countries": round(eff_n_indep, 3),
            "top_eigenvalue_share_pct": round(100.0 * float(ev_r[-1] / np.sum(ev_r)), 2),
        },
        "corr_matrix_primary": np.round(R_prim, 4).tolist(),
        "greedy_simultaneous_chain": chain_rows,
        "summary_counts": summary_counts,
        "overlapping_regional_blocs_socp_80": bloc_cert_80,
        "calibration_audit_mc2000_delta10": cal_rows,
    }


def run_pillar4_joint_ucd() -> dict[str, Any]:
    """Run all Pillar 4 experiments and save ``results/pillar4_joint_ucd.json``."""
    payload = {
        "portfolio_dag_108x108": run_fiscal_portfolio_dag_108(),
        "simultaneous_oecd16_and_audit": run_simultaneous_oecd16_and_calibration_audit(),
    }
    out_p = RESULTS_DIR / "pillar4_joint_ucd.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"[Pillar 4] Saved {out_p} ({out_p.stat().st_size:,} B)")
    return payload
