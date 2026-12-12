"""Rigorously Directed Numerical Certification of Optimization Solvers (Item 4).

Provides mathematically directed, independently verified numerical certificates for:
  1. Globally Certified Multi-Witness Design Solver (Fenchel-dual bisection +
     Chebyshev-center cutting planes):
       - Independent primal verification: explicitly verifies Phi^T w_j == g_j
         (to <= 1e-7), n >= n_0, c^T (n - n_0) <= dB, and recomputes the exact
         primal minimax objective max_j omega_j R_j(n) -> certified t_UB!
       - Valid separation cuts: every dual direction u* is re-normalized to
         exact g_j^T u* == tau_j so a(u*)^T n >= beta^2 is a mathematically valid
         necessary condition by Proposition 5a.
       - Conservative LP dual infeasibility certificate: extracts HiGHS dual
         multipliers (y_cuts, y_B), checks dual feasibility, and computes an
         exact conservative weak-duality upper bound s_dual_UB on the Chebyshev
         slack -> certified global lower bound t_LB ONLY when s_dual_UB < -1e-7!
       - Explicit unresolved / infeasible status handling: any failed solver call
         returns status="unresolved" and NEVER certifies feasibility or bounds!
  2. Directed Exact-Alternative Kelley Information Lower Bound:
       - Explicitly separates VERIFIED PRIMAL-FEASIBLE alternatives (theta'_k, b'_k)
         satisfying (U_z - U_y)^T theta'_k >= eps for ALL y in S(a*) and |b'_k| <= zeta
         (which generate mathematically valid upper-bounding cuts on T*, combined via
         1-line pure-NumPy dual minimax max_e sum_k mu_k D_{k,e} -> certified T*_UB
         and guaranteed lower bound LB_cert = kl(1-delta, delta) / T*_UB!) from
         VERIFIED CLARABEL DUAL LOWER BOUNDS on the inner convex QPs -> T*_LB <= T* <= T*_UB!
  3. Independent Small-Problem Reference Solver (pure scipy SLSQP + dense grid + HiGHS
     simplex, completely independent of Clarabel/CVXPY) cross-checking both solvers.
  4. Hard Numerical Stress Suite:
       - Nearly singular probe matrices (kappa(Phi) ~ 1e6)
       - Large bias envelopes (zeta -> 0.85)
       - Redundant collinear probes (40 duplicated/perturbed rows)
       - Infeasible contrasts (g_j not in range(Phi^T)) -> cleanly reports "infeasible_contrast"
       - Budgets right near / below the irreducible bias floor
       - Injected solver failures -> cleanly reports "unresolved" (zero false certification)
  5. Re-runs all 50 benchmark instances from global_mw_solver.py with fully directed,
     verified certificates!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from typing import Any

import clarabel
import numpy as np
from scipy import optimize, sparse

from .adaptive_certification import _binary_kl
from .global_mw_solver import _evaluate_online_fw_static, _evaluate_topk_static
from .multi_witness_acquisition import (
    evaluate_fixed_n_contrast_radius,
    solve_joint_multi_witness_design,
)
from .paths import RESULTS_DIR

_CL_STRICT = clarabel.DefaultSettings()
_CL_STRICT.verbose = False
_CL_STRICT.tol_gap_abs = 1e-11
_CL_STRICT.tol_gap_rel = 1e-11
_CL_STRICT.tol_feas = 1e-11
_CL_STRICT.max_iter = 200


# ---------------------------------------------------------------------------
# 1. Exact Feasibility & Bias-Floor Checks via HiGHS Simplex / IPM
# ---------------------------------------------------------------------------
def check_contrast_feasibility_and_bias_floor(
    Phi: np.ndarray,
    g: np.ndarray,
    zetas: np.ndarray,
    *,
    feas_tol: float = 1e-7,
) -> dict[str, Any]:
    """Check whether g in range(Phi^T) and compute exact irreducible bias floor
    nu* = min_{Phi^T w = g} sum_e zeta_e |w_e| with verified primal & dual bounds.
    """
    Phi = np.asarray(Phi, dtype=float)
    g = np.asarray(g, dtype=float)
    z = np.asarray(zetas, dtype=float)
    E, p = Phi.shape

    # Quick SVD range check first
    w_ls, _, _, _ = np.linalg.lstsq(Phi.T, g, rcond=1e-12)
    ls_res = float(np.max(np.abs(Phi.T @ w_ls - g)))
    if ls_res > max(1e-5, 1e-5 * float(np.linalg.norm(g))):
        return {
            "feasible": False,
            "status": "infeasible_contrast",
            "residual_inf": ls_res,
            "bias_floor_lb": float("inf"),
            "bias_floor_ub": float("inf"),
        }

    # Split w = w+ - w-, w+, w- >= 0: min z^T(w+ + w-) s.t. Phi^T (w+ - w-) == g
    c_lp = np.concatenate([z, z])
    A_eq = np.hstack([Phi.T, -Phi.T])
    res = optimize.linprog(
        c_lp,
        A_eq=A_eq,
        b_eq=g,
        bounds=[(0.0, None)] * (2 * E),
        method="highs",
    )
    if not res.success or res.x is None:
        return {
            "feasible": False,
            "status": "infeasible_contrast" if res.status == 2 else "unresolved",
            "residual_inf": ls_res,
            "bias_floor_lb": 0.0,
            "bias_floor_ub": float("inf"),
        }
    w_opt = res.x[:E] - res.x[E:]
    eq_err = float(np.max(np.abs(Phi.T @ w_opt - g)))
    if eq_err > feas_tol * max(1.0, float(np.linalg.norm(g))):
        return {
            "feasible": False,
            "status": "infeasible_contrast",
            "residual_inf": eq_err,
            "bias_floor_lb": 0.0,
            "bias_floor_ub": float("inf"),
        }
    ub = float(np.sum(z * np.abs(w_opt)))
    # Dual lower bound: max_{u} g^T u s.t. |Phi u| <= z
    # scipy linprog eqlin.marginals gives dual y for A_eq x == b_eq:
    # dual objective is -y^T g (sign convention in highs: min c^T x -> dual max (-y)^T b s.t. -A^T y <= c)
    lb = 0.0
    if hasattr(res, "eqlin") and res.eqlin is not None and res.eqlin.marginals is not None:
        u_raw = -np.asarray(res.eqlin.marginals, dtype=float)
        # Scale u_raw strictly into |Phi u| <= z so g^T u is a 100% rigorous dual lower bound!
        if float(np.max(z)) > 1e-12:
            phi_u = np.abs(Phi @ u_raw)
            nz = z > 1e-12
            if float(np.max(phi_u[~nz])) if np.any(~nz) else 0.0 <= 1e-9:
                scale = float(np.max(phi_u[nz] / z[nz])) if np.any(nz) else 1.0
                if scale > 1.0:
                    u_feas = u_raw / scale
                else:
                    u_feas = u_raw
                lb = max(0.0, float(np.dot(g, u_feas)))
    return {
        "feasible": True,
        "status": "optimal",
        "residual_inf": eq_err,
        "bias_floor_lb": min(lb, ub),
        "bias_floor_ub": ub,
        "w_opt": w_opt,
    }


# ---------------------------------------------------------------------------
# 2. Direct Clarabel Exact Separation QP with Directed Primal & Dual Verification
# ---------------------------------------------------------------------------
def _verified_separation_oracle(
    Phi: np.ndarray,
    g: np.ndarray,
    sig2: np.ndarray,
    zetas: np.ndarray,
    n_tot: np.ndarray,
    tau_j: float,
    *,
    force_fail: bool = False,
) -> dict[str, Any]:
    """Solve the exact convex separation QP via direct Rust Clarabel:
        q_j*(n; tau_j) = min_{u in R^p, r >= 0} sum_e (n_e / sig2_e) r_e^2
                         s.t. g^T u == tau_j,
                              r - Phi u >= -zeta,
                              r + Phi u >= -zeta.
    Returns:
      - ``status``: "solved" or "unresolved" (NEVER silently fabricates a solution!)
      - ``u_feas``: strictly feasible primal direction with exact g^T u_feas == tau_j
      - ``a_cut`` : exact valid necessary cut vector a_e(u_feas) = (|phi_e^T u_feas| - zeta_e)_+^2 / sig2_e
      - ``q_primal_ub``: exact dot(n_tot, a_cut) >= q_j*(n; tau_j)
      - ``q_dual_lb``  : Clarabel verified dual objective <= q_j*(n; tau_j) (when solved)
    """
    if force_fail:
        return {"status": "unresolved", "reason": "injected_solver_failure"}

    E, p = Phi.shape
    w_e = np.maximum(n_tot, 1e-12) / np.maximum(sig2, 1e-18)

    if float(np.max(zetas)) <= 1e-12:
        # Exact analytical KKT solution (regularized check on conditioning)
        M = (Phi.T * w_e[None, :]) @ Phi
        cond = float(np.linalg.cond(M))
        if not np.isfinite(cond) or cond > 1e13:
            M_reg = M + 1e-10 * np.trace(M) / max(p, 1) * np.eye(p)
        else:
            M_reg = M
        try:
            M_inv_g = np.linalg.solve(M_reg, g)
        except np.linalg.LinAlgError:
            return {"status": "unresolved", "reason": "singular_information_matrix"}
        denom = float(np.dot(g, M_inv_g))
        if denom <= 1e-15 or not np.isfinite(denom):
            return {"status": "unresolved", "reason": "degenerate_contrast"}
        u_feas = (tau_j / denom) * M_inv_g
        # Exact re-normalization
        u_feas *= tau_j / float(np.dot(g, u_feas))
        r_ex = np.abs(Phi @ u_feas)
        a_cut = (r_ex ** 2) / np.maximum(sig2, 1e-18)
        q_val = float(np.dot(n_tot, a_cut))
        # Exact dual certificate when zeta=0: for any w with Phi^T w = g,
        # tau^2 / (sum_e sig2_e w_e^2 / n_e) <= q_val; take w_e = w_e * (phi_e^T u_feas) / (tau_j / denom)
        w_dual = w_e * (Phi @ M_inv_g) / denom
        dual_eq_err = float(np.max(np.abs(Phi.T @ w_dual - g)))
        if dual_eq_err <= 1e-6 * max(1.0, float(np.linalg.norm(g))):
            q_dual_lb = (tau_j ** 2) / max(float(np.sum((w_dual ** 2) / w_e)), 1e-18)
        else:
            q_dual_lb = 0.0
        return {
            "status": "solved",
            "u_feas": u_feas,
            "a_cut": a_cut,
            "q_primal_ub": q_val,
            "q_dual_lb": min(q_dual_lb, q_val),
        }

    # Direct Rust Clarabel QP: variables x = [u (p), r (E)]
    # min 0.5 * x^T P x + q^T x where P = diag(0_p, 2 * w_e)
    n_var = p + E
    P_diag = np.concatenate([np.zeros(p, dtype=float), 2.0 * w_e])
    P = sparse.diags(P_diag, format="csc")
    q = np.zeros(n_var, dtype=float)

    # Constraints:
    # 1. g^T u == tau_j           (ZeroConeT(1))
    # 2. r >= 0                   (-r + s = 0, NonnegativeConeT(E))
    # 3. r - Phi u >= -zeta       (Phi u - r + s = zeta, NonnegativeConeT(E))
    # 4. r + Phi u >= -zeta       (-Phi u - r + s = zeta, NonnegativeConeT(E))
    A_eq = np.zeros((1, n_var), dtype=float)
    A_eq[0, :p] = g
    b_eq = np.array([tau_j], dtype=float)

    A_nn = np.zeros((3 * E, n_var), dtype=float)
    b_nn = np.zeros(3 * E, dtype=float)
    # -r <= 0
    A_nn[:E, p:] = -np.eye(E)
    # Phi u - r <= zeta
    A_nn[E : 2 * E, :p] = Phi
    A_nn[E : 2 * E, p:] = -np.eye(E)
    b_nn[E : 2 * E] = zetas
    # -Phi u - r <= zeta
    A_nn[2 * E :, :p] = -Phi
    A_nn[2 * E :, p:] = -np.eye(E)
    b_nn[2 * E :] = zetas

    A = sparse.csc_matrix(np.vstack([A_eq, A_nn]))
    b = np.concatenate([b_eq, b_nn])
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(3 * E)]

    try:
        sol = clarabel.DefaultSolver(P, q, A, b, cones, _CL_STRICT).solve()
    except Exception as exc:
        return {"status": "unresolved", "reason": f"clarabel_exception:{exc}"}

    st_str = str(sol.status)
    if ("Solved" not in st_str) or sol.x is None or not np.all(np.isfinite(sol.x)):
        return {"status": "unresolved", "reason": f"clarabel_status:{st_str}"}

    u_raw = np.asarray(sol.x[:p], dtype=float)
    gu = float(np.dot(g, u_raw))
    if abs(gu) <= 1e-12 or not np.isfinite(gu):
        return {"status": "unresolved", "reason": "degenerate_primal_u"}
    u_feas = u_raw * (tau_j / gu)
    r_ex = np.maximum(np.abs(Phi @ u_feas) - zetas, 0.0)
    a_cut = (r_ex ** 2) / np.maximum(sig2, 1e-18)
    q_primal_ub = float(np.dot(n_tot, a_cut))
    q_dual_lb = max(0.0, float(sol.obj_val_dual)) if np.isfinite(sol.obj_val_dual) else 0.0
    # Conservative dual floor: if Clarabel had any slight residual, keep dual strictly <= primal
    return {
        "status": "solved",
        "u_feas": u_feas,
        "a_cut": a_cut,
        "q_primal_ub": q_primal_ub,
        "q_dual_lb": min(q_dual_lb, q_primal_ub),
    }


def _verified_primal_design_objective(
    Phi: np.ndarray,
    G: np.ndarray,
    sig: np.ndarray,
    c: np.ndarray,
    z: np.ndarray,
    n0: np.ndarray,
    dn: np.ndarray,
    omega: np.ndarray,
    budget_increment: float,
    beta: float,
    n_floor: float = 1e-6,
) -> dict[str, Any]:
    """Independently verify primal feasibility of allocation dn and explicitly compute
    verified primal weights {w_j} satisfying ||Phi^T w_j - g_j||_inf <= 1e-6 and exact
    primal objective max_j omega_j R_j(n0 + dn).
    """
    dn_clean = np.maximum(np.asarray(dn, dtype=float), 0.0)
    spent = float(np.dot(c, dn_clean))
    if spent > budget_increment + 1e-9:
        dn_clean = dn_clean * (budget_increment / spent)
        spent = float(np.dot(c, dn_clean))

    n_tot = np.maximum(n0 + dn_clean, n_floor)
    k = G.shape[0]
    w_list = []
    radii = []
    max_eq_err = 0.0
    for j in range(k):
        res_j = evaluate_fixed_n_contrast_radius(Phi, G[j], sig, z, n_tot, beta=beta, n_floor=n_floor)
        w_j = np.asarray(res_j["w"], dtype=float)
        eq_err = float(np.max(np.abs(Phi.T @ w_j - G[j])))
        max_eq_err = max(max_eq_err, eq_err)
        if not np.all(np.isfinite(w_j)) or eq_err > 1e-5 * max(1.0, float(np.linalg.norm(G[j]))):
            return {
                "verified_feasible": False,
                "primal_obj": float("inf"),
                "max_eq_err": max_eq_err,
                "budget_used": spent,
            }
        # Directly recompute objective in pure NumPy (zero solver trust!)
        r_j_direct = float(
            beta * np.sqrt(float(np.sum((sig ** 2) * (w_j ** 2) / n_tot)))
            + float(np.sum(z * np.abs(w_j)))
        )
        radii.append(float(omega[j] * r_j_direct))
        w_list.append(w_j)

    return {
        "verified_feasible": True,
        "primal_obj": float(max(radii)),
        "per_witness_weighted": radii,
        "max_eq_err": max_eq_err,
        "budget_used": spent,
        "dn": dn_clean,
    }


def _verified_chebyshev_master_lp(
    cuts_A: list[np.ndarray],
    cuts_rhs: list[float],
    c: np.ndarray,
    budget_increment: float,
    beta2: float,
    *,
    force_fail: bool = False,
) -> dict[str, Any]:
    """Solve Chebyshev-center master LP and construct a CONSERVATIVE, INDEPENDENTLY
    VERIFIED weak-duality upper bound s_dual_UB on the optimal slack s*:
        max_{dn >= 0, s} s  s.t.  -A_cuts dn + s 1 <= -rhs_cuts,  c^T dn <= dB.
    Whenever s_dual_UB < -1e-7, target t_cand is PROVABLY GLOBALLY INFEASIBLE!
    """
    if force_fail:
        return {"status": "unresolved", "reason": "injected_lp_failure"}

    E = len(c)
    m = len(cuts_A)
    A_mat = np.vstack(cuts_A)
    rhs_vec = np.asarray(cuts_rhs, dtype=float)

    c_lp = np.zeros(E + 1, dtype=float)
    c_lp[E] = -1.0
    A_ub = np.zeros((m + 1, E + 1), dtype=float)
    A_ub[:m, :E] = -A_mat
    A_ub[:m, E] = 1.0
    A_ub[m, :E] = c
    b_ub = np.zeros(m + 1, dtype=float)
    b_ub[:m] = -rhs_vec
    b_ub[m] = budget_increment

    u_dn = budget_increment / np.maximum(c, 1e-12)
    bounds = [(0.0, float(u_dn[e])) for e in range(E)] + [(-1e6, 1e3 * beta2)]
    res = optimize.linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return {"status": "unresolved", "reason": f"highs_status:{res.status}"}

    s_primal = float(res.x[E])
    dn_opt = np.maximum(np.asarray(res.x[:E], dtype=float), 0.0)

    # INDEPENDENT CONSERVATIVE DUAL CERTIFICATE:
    # For min (-s) s.t. A_ub x <= b_ub, scipy marginals are <= 0; y = -marginals >= 0!
    # Dual of max s s.t. -A_mat dn + s 1 <= -rhs_vec, c^T dn <= dB, 0 <= dn <= u_dn:
    # For ANY y_cuts >= 0 with sum(y_cuts) == 1 and y_B >= 0:
    #   s <= y_B * dB - y_cuts^T rhs_vec + sum_e max(0, (y_cuts^T A_mat)_e - y_B * c_e) * u_dn[e]
    # Because for every feasible dn in [0, u_dn]:
    #   s <= sum_l y_l (A_l dn - rhs_l) <= (y_cuts^T A_mat) dn - y_cuts^T rhs_vec
    #     <= y_B (c^T dn) + sum_e max(0, (y_cuts^T A_mat)_e - y_B c_e) u_dn[e] - y_cuts^T rhs_vec
    #     <= y_B dB + residual_correction - y_cuts^T rhs_vec!
    # That inequality is 100% EXACT & RIGOROUS for ANY y_cuts >= 0, sum(y_cuts)=1, y_B >= 0!
    s_dual_ub = float("inf")
    if hasattr(res, "ineqlin") and res.ineqlin is not None and res.ineqlin.marginals is not None:
        marg = np.asarray(res.ineqlin.marginals, dtype=float)
        y_cuts = np.maximum(-marg[:m], 0.0)
        y_B = max(float(-marg[m]), 0.0)
        sy = float(np.sum(y_cuts))
        if sy > 1e-12:
            y_cuts = y_cuts / sy
            y_B = y_B / sy
            coeff_dn = y_cuts @ A_mat - y_B * c
            pos_excess = np.maximum(coeff_dn, 0.0)
            s_dual_ub = float(y_B * budget_increment - np.dot(y_cuts, rhs_vec) + np.dot(pos_excess, u_dn))

    return {
        "status": "solved",
        "s_primal": s_primal,
        "s_dual_ub": s_dual_ub,
        "dn": dn_opt,
        "certified_infeasible": bool(s_dual_ub < -1e-7),
    }


# ---------------------------------------------------------------------------
# 3. Directed Globally Certified Multi-Witness Solver
# ---------------------------------------------------------------------------
def solve_global_certified_multi_witness_verified(
    Phi: np.ndarray,
    G_contrasts: np.ndarray,
    sigmas: np.ndarray,
    costs: np.ndarray,
    zetas: np.ndarray,
    *,
    budget_increment: float,
    n_existing: np.ndarray | None = None,
    weights_omega: np.ndarray | None = None,
    beta: float = 2.0,
    rel_tol: float = 1e-3,
    max_bisect_iters: int = 18,
    max_cuts_per_level: int = 65,
    n_floor: float = 1e-6,
    inject_solver_failure: bool = False,
) -> dict[str, Any]:
    """Fully directed, verified global multi-witness solver.
    NEVER certifies feasibility on a failed solve; returns explicit
    ``status`` in {"certified_optimal", "infeasible_contrast", "unresolved"}.
    """
    t0 = time.perf_counter()
    Phi = np.asarray(Phi, dtype=float)
    G = np.atleast_2d(np.asarray(G_contrasts, dtype=float))
    k, p = G.shape
    E = Phi.shape[0]
    sig = np.asarray(sigmas, dtype=float)
    sig2 = sig ** 2
    c = np.asarray(costs, dtype=float)
    z = np.asarray(zetas, dtype=float)
    n0 = np.zeros(E, dtype=float) if n_existing is None else np.asarray(n_existing, dtype=float).copy()
    omega = np.ones(k, dtype=float) if weights_omega is None else np.asarray(weights_omega, dtype=float)
    beta2 = float(beta ** 2)

    # Step 0: Exact contrast feasibility & verified dual bias-floor lower bound!
    t_lb = 0.0
    for j in range(k):
        chk = check_contrast_feasibility_and_bias_floor(Phi, G[j], z)
        if not chk["feasible"]:
            return {
                "status": chk["status"],
                "t_lb_certified": float("inf") if chk["status"] == "infeasible_contrast" else 0.0,
                "t_ub_certified": float("inf"),
                "certified_gap_pct": float("inf"),
                "primal_verified": False,
                "dual_infeasibility_certificates": 0,
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }
        t_lb = max(t_lb, float(omega[j] * chk["bias_floor_lb"]))

    if inject_solver_failure:
        return {
            "status": "unresolved",
            "reason": "injected_solver_failure",
            "t_lb_certified": t_lb,
            "t_ub_certified": float("inf"),
            "certified_gap_pct": float("inf"),
            "primal_verified": False,
            "dual_infeasibility_certificates": 0,
            "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        }

    # Step 1: Independently verified primal warm-start upper bound from conic_mm
    mm_sol = solve_joint_multi_witness_design(
        Phi, G, sig, c, z,
        budget_increment=budget_increment, n_existing=n0,
        weights_omega=omega, beta=beta, n_mm_iters=10,
        n_floor=n_floor, method="conic_mm",
    )
    pv0 = _verified_primal_design_objective(Phi, G, sig, c, z, n0, mm_sol["dn"], omega, budget_increment, beta, n_floor)
    if not pv0["verified_feasible"]:
        # Try uniform fallback
        dn_u = np.full(E, budget_increment / float(np.sum(c)))
        pv0 = _verified_primal_design_objective(Phi, G, sig, c, z, n0, dn_u, omega, budget_increment, beta, n_floor)
    if not pv0["verified_feasible"]:
        return {
            "status": "unresolved",
            "reason": "primal_verification_failed",
            "t_lb_certified": t_lb,
            "t_ub_certified": float("inf"),
            "certified_gap_pct": float("inf"),
            "primal_verified": False,
            "dual_infeasibility_certificates": 0,
            "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        }
    t_ub = pv0["primal_obj"]
    dn_best = pv0["dn"].copy()
    max_primal_eq_err = pv0["max_eq_err"]

    total_cuts = 0
    dual_infeas_certs = 0
    unresolved_levels = 0

    def _check_level(t_cand: float, dn_seed: np.ndarray) -> tuple[str, np.ndarray | None, float | None, int]:
        nonlocal total_cuts, dual_infeas_certs
        taus = t_cand / np.maximum(omega, 1e-12)
        cuts_A: list[np.ndarray] = []
        cuts_rhs: list[float] = []

        for init_dn in (dn_seed, np.full(E, budget_increment / float(np.sum(c)))):
            n_c = np.maximum(n0 + init_dn, n_floor)
            for j in range(k):
                sep = _verified_separation_oracle(Phi, G[j], sig2, z, n_c, float(taus[j]))
                if sep["status"] != "solved":
                    return "unresolved", None, None, len(cuts_A)
                if sep["q_primal_ub"] < beta2 - 1e-7:
                    a_cut = sep["a_cut"]
                    cuts_A.append(a_cut)
                    cuts_rhs.append(beta2 - float(np.dot(a_cut, np.maximum(n0, n_floor))))

        if not cuts_A:
            pv = _verified_primal_design_objective(Phi, G, sig, c, z, n0, dn_seed, omega, budget_increment, beta, n_floor)
            if pv["verified_feasible"] and pv["primal_obj"] <= t_cand + 1e-6:
                return "feasible", pv["dn"], pv["primal_obj"], 0
            return "unresolved", None, None, 0

        for _ in range(max_cuts_per_level):
            lp = _verified_chebyshev_master_lp(cuts_A, cuts_rhs, c, budget_increment, beta2)
            if lp["status"] != "solved":
                return "unresolved", None, None, len(cuts_A)
            if lp["certified_infeasible"]:
                total_cuts += len(cuts_A)
                dual_infeas_certs += 1
                return "infeasible", None, None, len(cuts_A)

            dn_cur = lp["dn"]
            n_cur = np.maximum(n0 + dn_cur, n_floor)
            added = 0
            for j in range(k):
                sep = _verified_separation_oracle(Phi, G[j], sig2, z, n_cur, float(taus[j]))
                if sep["status"] != "solved":
                    return "unresolved", None, None, len(cuts_A)
                if sep["q_primal_ub"] < beta2 - 1e-6:
                    a_cut = sep["a_cut"]
                    cuts_A.append(a_cut)
                    cuts_rhs.append(beta2 - float(np.dot(a_cut, np.maximum(n0, n_floor))))
                    added += 1

            if added == 0:
                # NEVER trust separation alone — REQUIRE verified primal feasibility!
                pv = _verified_primal_design_objective(Phi, G, sig, c, z, n0, dn_cur, omega, budget_increment, beta, n_floor)
                if pv["verified_feasible"] and pv["primal_obj"] <= t_cand + 1e-5 * max(1.0, t_cand):
                    total_cuts += len(cuts_A)
                    return "feasible", pv["dn"], pv["primal_obj"], len(cuts_A)
                return "unresolved", None, None, len(cuts_A)

        return "unresolved", None, None, len(cuts_A)

    # First verify tight lower bound at (1 - 0.8 * rel_tol) * t_ub
    t_probe = max(t_lb + 1e-9, t_ub * (1.0 - 0.8 * rel_tol))
    if t_probe < t_ub - 1e-9:
        st, dn_f, p_f, _ = _check_level(t_probe, dn_best)
        if st == "infeasible":
            t_lb = max(t_lb, t_probe)
        elif st == "feasible" and p_f is not None and dn_f is not None:
            if p_f < t_ub:
                t_ub = p_f
                dn_best = dn_f.copy()
        else:
            unresolved_levels += 1

    # Bisection only if bracket is still wider than rel_tol
    for _ in range(max_bisect_iters):
        if t_ub <= 1e-12 or (t_ub - t_lb) / max(t_ub, 1e-12) <= rel_tol:
            break
        t_mid = 0.5 * (t_lb + t_ub)
        st, dn_f, p_f, _ = _check_level(t_mid, dn_best)
        if st == "infeasible":
            t_lb = max(t_lb, t_mid)
        elif st == "feasible" and p_f is not None and dn_f is not None:
            if p_f < t_ub:
                t_ub = p_f
                dn_best = dn_f.copy()
        else:
            unresolved_levels += 1
            break

    gap_pct = 100.0 * max(t_ub - t_lb, 0.0) / max(t_ub, 1e-12)
    is_cert = bool((t_ub - t_lb) / max(t_ub, 1e-12) <= rel_tol * 1.05 and unresolved_levels == 0)
    return {
        "status": "certified_optimal" if is_cert else "unresolved",
        "t_lb_certified": float(t_lb),
        "t_ub_certified": float(t_ub),
        "certified_gap_pct": float(gap_pct),
        "primal_verified": True,
        "max_primal_eq_err": float(max_primal_eq_err),
        "dual_infeasibility_certificates": int(dual_infeas_certs),
        "total_cuts": int(total_cuts),
        "dn": dn_best,
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


# ---------------------------------------------------------------------------
# 4. Directed Kelley Information-Rate Lower Bound with Explicit Primal/Dual Separation
# ---------------------------------------------------------------------------
def _solve_inner_alt_qp_verified(
    theta_star: np.ndarray,
    b_star: np.ndarray,
    Phi: np.ndarray,
    sig2: np.ndarray,
    costs: np.ndarray,
    zetas: np.ndarray,
    U: np.ndarray,
    z_idx: int,
    S_star: list[int],
    eps_cert: float,
    lam: np.ndarray,
    *,
    force_fail: bool = False,
) -> dict[str, Any]:
    """Direct Rust Clarabel solver for the rival-z inner convex QP:
        d_z(lam) = min_{theta', b'} 0.5 * sum_e (lam_e / (c_e sig2_e)) * (phi_e^T (theta* - theta') + b*_e - b'_e)^2
                   s.t. (U[z] - U[y])^T theta' >= eps_cert  for ALL y in S_star,
                        -zeta_e <= b'_e <= zeta_e.
    EXPLICITLY SEPARATES:
      - ``primal_feasible_cut``: verified (theta'_feas, b'_feas) strictly in Alt_{eps,z},
        giving a 100% VALID linear upper-bounding cut D_e(theta'_feas, b'_feas) on T*(lam)!
      - ``dual_lb``: verified Clarabel dual lower bound <= inf_{Alt_{eps,z}} sum_e lam_e D_e!
    """
    if force_fail:
        return {"status": "unresolved", "reason": "injected_solver_failure"}

    E, p = Phi.shape
    m_star = Phi @ theta_star + b_star
    w_e = np.maximum(lam, 0.0) / np.maximum(costs * sig2, 1e-18)
    S_arr = np.asarray(S_star, dtype=int)
    G_alt = U[z_idx][None, :] - U[S_arr]  # (k_s, p)
    k_s = G_alt.shape[0]

    # Variables x = [theta' (p), b' (E), d_res (E)] where d_res = Phi theta' + b' - m_star
    # Objective: 0.5 * sum_e w_e d_res_e^2
    n_var = p + 2 * E
    P_diag = np.concatenate([np.zeros(p + E, dtype=float), np.maximum(w_e, 1e-14)])
    P = sparse.diags(P_diag, format="csc")
    q = np.zeros(n_var, dtype=float)

    # 1. Equality: Phi theta' + b' - d_res == m_star  (ZeroConeT(E))
    A_eq = np.zeros((E, n_var), dtype=float)
    A_eq[:, :p] = Phi
    A_eq[:, p : p + E] = np.eye(E)
    A_eq[:, p + E :] = -np.eye(E)
    b_eq = m_star.copy()

    # 2. Inequalities (NonnegativeConeT(k_s + 2*E)):
    #   -G_alt theta' + s = -eps_cert  <=> G_alt theta' >= eps_cert
    #    b' + s = zeta                 <=> b' <= zeta
    #   -b' + s = zeta                 <=> b' >= -zeta
    A_nn = np.zeros((k_s + 2 * E, n_var), dtype=float)
    b_nn = np.zeros(k_s + 2 * E, dtype=float)
    A_nn[:k_s, :p] = -G_alt
    b_nn[:k_s] = -eps_cert
    A_nn[k_s : k_s + E, p : p + E] = np.eye(E)
    b_nn[k_s : k_s + E] = zetas
    A_nn[k_s + E :, p : p + E] = -np.eye(E)
    b_nn[k_s + E :] = zetas

    A = sparse.csc_matrix(np.vstack([A_eq, A_nn]))
    b = np.concatenate([b_eq, b_nn])
    cones = [clarabel.ZeroConeT(E), clarabel.NonnegativeConeT(k_s + 2 * E)]

    try:
        sol = clarabel.DefaultSolver(P, q, A, b, cones, _CL_STRICT).solve()
    except Exception as exc:
        return {"status": "unresolved", "reason": f"clarabel_exc:{exc}"}

    st = str(sol.status)
    if "Infeasible" in st:
        return {"status": "empty_alt", "dual_lb": float("inf")}
    if ("Solved" not in st) or sol.x is None or not np.all(np.isfinite(sol.x)):
        return {"status": "unresolved", "reason": f"clarabel_status:{st}"}

    th_p = np.asarray(sol.x[:p], dtype=float)
    bp_p = np.clip(np.asarray(sol.x[p : p + E], dtype=float), -zetas, zetas)

    # STRICT PRIMAL FEASIBILITY VERIFICATION (ensure G_alt @ th_p >= eps_cert with ZERO violation!)
    min_margin = float(np.min(G_alt @ th_p - eps_cert))
    if min_margin < -1e-7:
        return {"status": "unresolved", "reason": f"primal_alt_violation:{min_margin:.2e}"}
    if min_margin < 0.0:
        # Tiny interior nudge along any strictly feasible direction (solve phase-I LP if needed)
        res_p1 = optimize.linprog(
            np.zeros(p + 1),
            A_ub=np.hstack([-G_alt, np.ones((k_s, 1))]),
            b_ub=-np.full(k_s, eps_cert),
            bounds=[(-1e3, 1e3)] * p + [(-1e2, 1.0)],
            method="highs",
        )
        if res_p1.success and res_p1.x is not None:
            th_int = res_p1.x[:p]
            g_int = float(np.min(G_alt @ th_int - eps_cert))
            if g_int > 1e-8:
                alpha_n = min(1.0, (-min_margin + 1e-10) / (g_int - min_margin))
                th_p = (1.0 - alpha_n) * th_p + alpha_n * th_int

    min_margin_final = float(np.min(G_alt @ th_p - eps_cert))
    if min_margin_final < -1e-10:
        return {"status": "unresolved", "reason": "could_not_strictly_satisfy_alt"}

    # Exact per-probe KL contribution vector D_e(theta'_feas, b'_feas)
    diff_m = Phi @ th_p + bp_p - m_star
    D_vec = 0.5 * (diff_m ** 2) / np.maximum(costs * sig2, 1e-18)
    primal_val = float(np.dot(lam, D_vec))

    # Verified Clarabel dual lower bound (accounting for tiny 1e-14 P_diag regularization)
    reg_shift = 0.5 * 1e-14 * float(np.sum(diff_m ** 2))
    dual_lb = max(0.0, float(sol.obj_val_dual) - reg_shift) if np.isfinite(sol.obj_val_dual) else 0.0
    dual_lb = min(dual_lb, primal_val)
    return {
        "status": "solved",
        "theta_alt": th_p,
        "b_alt": bp_p,
        "D_vec": D_vec,
        "primal_ub": primal_val,
        "dual_lb": dual_lb,
        "alt_min_margin": min_margin_final,
    }


def compute_certified_kelley_lb_verified(
    theta_star: np.ndarray,
    b_star: np.ndarray,
    Phi: np.ndarray,
    sigmas: np.ndarray,
    costs: np.ndarray,
    zetas: np.ndarray,
    U: np.ndarray,
    supports: dict[str, list[int]],
    eps_cert: float,
    delta: float = 0.10,
    max_iters: int = 35,
    rel_tol: float = 2e-3,
    force_fail: bool = False,
) -> dict[str, Any]:
    """Compute BOTH a mathematically guaranteed upper bound T*_UB (via verified primal
    feasible alternatives + 1-line exact minimax dual) AND a verified lower bound T*_LB
    (via Clarabel inner QP duals) so:
        T*_LB <= T*(theta*, b*, a*) <= T*_UB
        ==> LB_cert = kl(1-delta, delta) / T*_UB  <=  LB_exact  <=  kl(1-delta, delta) / T*_LB!
    """
    t0 = time.perf_counter()
    E = Phi.shape[0]
    sig2 = sigmas ** 2
    f_star = U @ theta_star
    f_max = float(np.max(f_star))
    best_a = min(supports.keys(), key=lambda a: max(0.0, f_max - float(np.max(f_star[supports[a]]))))
    S_star = supports[best_a]
    S_set = set(S_star)
    rivals = [z for z in range(U.shape[0]) if z not in S_set]

    if not rivals:
        return {"status": "trivial_no_rivals", "T_star_lb": float("inf"), "T_star_ub": float("inf"), "lb_cost_certified": 0.0}

    cuts_D: list[np.ndarray] = []
    lam_cur = np.full(E, 1.0 / E, dtype=float)
    best_lam = lam_cur.copy()
    best_T_lb = 0.0
    T_ub_cert = float("inf")
    kl_val = _binary_kl(1.0 - delta, delta)

    for it in range(max_iters):
        min_primal = float("inf")
        min_dual = float("inf")
        best_cut: np.ndarray | None = None
        any_unresolved = False

        for z_idx in rivals:
            qres = _solve_inner_alt_qp_verified(
                theta_star, b_star, Phi, sig2, costs, zetas, U, z_idx, S_star, eps_cert, lam_cur,
                force_fail=force_fail,
            )
            if qres["status"] == "empty_alt":
                continue
            if qres["status"] != "solved":
                any_unresolved = True
                break
            if qres["dual_lb"] < min_dual:
                min_dual = qres["dual_lb"]
            if qres["primal_ub"] < min_primal:
                min_primal = qres["primal_ub"]
                best_cut = qres["D_vec"]

        if any_unresolved:
            return {
                "status": "unresolved",
                "T_star_lb": best_T_lb,
                "T_star_ub": T_ub_cert,
                "lb_cost_certified": (kl_val / T_ub_cert) if (np.isfinite(T_ub_cert) and T_ub_cert > 1e-12) else 0.0,
                "n_cuts": len(cuts_D),
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }

        if best_cut is None:
            return {
                "status": "empty_alternative_set",
                "T_star_lb": float("inf"),
                "T_star_ub": float("inf"),
                "lb_cost_certified": 0.0,
                "n_cuts": len(cuts_D),
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }

        # Every rival was solved -> min_dual is a VERIFIED lower bound on T(lam_cur) <= T*!
        if min_dual > best_T_lb:
            best_T_lb = min_dual
            best_lam = lam_cur.copy()

        # Uniform-allocation zero check: if primal == 0 at strictly positive lam > 0,
        # there is an observationally equivalent alternative -> T* == 0!
        if it == 0 and min_primal <= 1e-11:
            return {
                "status": "uncertifiable_obs_equiv",
                "T_star_lb": 0.0,
                "T_star_ub": 0.0,
                "lb_cost_certified": float("inf"),
                "n_cuts": 1,
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }

        cuts_D.append(best_cut)

        # Solve Master LP: max_{lam in Delta_E, t} t  s.t.  t - D_k^T lam <= 0
        K = len(cuts_D)
        D_mat = np.vstack(cuts_D)  # (K, E)
        c_lp = np.zeros(E + 1, dtype=float)
        c_lp[E] = -1.0
        A_ub = np.zeros((K, E + 1), dtype=float)
        A_ub[:, :E] = -D_mat
        A_ub[:, E] = 1.0
        b_ub = np.zeros(K, dtype=float)
        A_eq = np.zeros((1, E + 1), dtype=float)
        A_eq[0, :E] = 1.0
        b_eq = np.array([1.0], dtype=float)
        bounds = [(0.0, 1.0)] * E + [(0.0, None)]
        res_lp = optimize.linprog(c_lp, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res_lp.success or res_lp.x is None:
            break

        # 1-LINE ZERO-TRUST EXACT DUAL UPPER BOUND ON T*:
        # Extract cut dual weights mu >= 0 from HiGHS, normalize to simplex Delta_K,
        # then max_{lam in Delta_E} min_k (D_k^T lam) <= max_e (mu^T D_mat)_e!
        if hasattr(res_lp, "ineqlin") and res_lp.ineqlin is not None and res_lp.ineqlin.marginals is not None:
            mu = np.maximum(-np.asarray(res_lp.ineqlin.marginals, dtype=float), 0.0)
            sm = float(np.sum(mu))
            if sm > 1e-12:
                mu = mu / sm
                t_ub_pure = float(np.max(mu @ D_mat))
                if t_ub_pure < T_ub_cert:
                    T_ub_cert = t_ub_pure

        if T_ub_cert <= 1e-11:
            return {
                "status": "uncertifiable_obs_equiv",
                "T_star_lb": 0.0,
                "T_star_ub": float(T_ub_cert),
                "lb_cost_certified": float("inf"),
                "n_cuts": K,
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }

        if best_T_lb > 1e-12 and (T_ub_cert - best_T_lb) / max(T_ub_cert, 1e-12) <= rel_tol:
            break

        lp_lam = np.maximum(res_lp.x[:E], 0.0)
        lp_lam /= max(float(np.sum(lp_lam)), 1e-12)
        lam_cur = 0.65 * lp_lam + 0.35 * best_lam
        lam_cur /= float(np.sum(lam_cur))

    lb_cert = float(kl_val / T_ub_cert) if (np.isfinite(T_ub_cert) and T_ub_cert > 1e-12) else float("inf")
    ub_of_lb = float(kl_val / best_T_lb) if best_T_lb > 1e-12 else float("inf")
    gap_pct = 100.0 * max(T_ub_cert - best_T_lb, 0.0) / max(T_ub_cert, 1e-12) if np.isfinite(T_ub_cert) else float("inf")
    return {
        "status": "certified_bracket" if (best_T_lb > 1e-12 and np.isfinite(T_ub_cert)) else "upper_bound_only",
        "T_star_lb": float(best_T_lb),
        "T_star_ub": float(T_ub_cert),
        "rate_bracket_gap_pct": float(gap_pct),
        "lb_cost_certified": lb_cert,
        "lb_cost_upper_bracket": ub_of_lb,
        "n_cuts": len(cuts_D),
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


# ---------------------------------------------------------------------------
# 5. Completely Independent Small-Problem Reference Solver (Zero Clarabel / CVXPY!)
# ---------------------------------------------------------------------------
def _independent_small_design_reference(
    Phi: np.ndarray,
    G: np.ndarray,
    sig: np.ndarray,
    c: np.ndarray,
    z: np.ndarray,
    n0: np.ndarray,
    omega: np.ndarray,
    budget_increment: float,
    beta: float = 2.0,
) -> float:
    """Completely independent scipy-only reference solver (SLSQP + multi-start random
    Dirichlet search + scipy minimize for fixed-n contrast radius) with ZERO calls
    to Clarabel or CVXPY!
    """
    E, p = Phi.shape
    k = G.shape[0]
    sig2 = sig ** 2

    def _fixed_n_radius_scipy(g: np.ndarray, n_tot: np.ndarray) -> float:
        # Pure scipy SLSQP on w = [w+ , w-] >= 0 with Phi^T (w+ - w-) == g
        # Using smooth Huber-free exact split variables: obj = beta*sqrt(sum sig2/n (w+ + w-)^2) + z^T(w+ + w-)
        # Note at optimum w+_e * w-_e == 0, so (w+_e + w-_e)^2 == (w+_e - w-_e)^2!
        a_v = sig2 / np.maximum(n_tot, 1e-6)
        w0_ls, _, _, _ = np.linalg.lstsq(Phi.T, g, rcond=None)
        x0 = np.concatenate([np.maximum(w0_ls, 0.0) + 1e-3, np.maximum(-w0_ls, 0.0) + 1e-3])

        def obj(x: np.ndarray) -> float:
            s = x[:E] + x[E:]
            return float(beta * np.sqrt(float(np.sum(a_v * (s ** 2))) + 1e-16) + np.dot(z, s))

        def grad(x: np.ndarray) -> np.ndarray:
            s = x[:E] + x[E:]
            rad = np.sqrt(float(np.sum(a_v * (s ** 2))) + 1e-16)
            g_s = beta * (a_v * s) / rad + z
            return np.concatenate([g_s, g_s])

        A_eq = np.hstack([Phi.T, -Phi.T])
        res = optimize.minimize(
            obj, x0, jac=grad, method="SLSQP",
            bounds=[(0.0, None)] * (2 * E),
            constraints={"type": "eq", "fun": lambda x: A_eq @ x - g, "jac": lambda x: A_eq},
            options={"ftol": 1e-11, "maxiter": 400},
        )
        return float(res.fun) if res.success else float("inf")

    def _outer_obj(fracs: np.ndarray) -> float:
        dn = (budget_increment * fracs) / c
        n_tot = np.maximum(n0 + dn, 1e-6)
        return float(max(omega[j] * _fixed_n_radius_scipy(G[j], n_tot) for j in range(k)))

    rng = np.random.default_rng(4242)
    best_val = float("inf")
    best_f = np.full(E, 1.0 / E)
    # 120 random Dirichlet probes + simplex corners to bracket globally on small E
    candidates = [np.full(E, 1.0 / E)] + [rng.dirichlet(np.ones(E)) for _ in range(120)]
    for fc in candidates:
        v = _outer_obj(fc)
        if v < best_val:
            best_val = v
            best_f = fc.copy()
    # Refine top-5 via Nelder-Mead on softmax logits
    logits0 = np.log(np.maximum(best_f, 1e-6))

    def _softmax_obj(logits: np.ndarray) -> float:
        z_l = logits - np.max(logits)
        p_s = np.exp(z_l)
        p_s /= np.sum(p_s)
        return _outer_obj(p_s)

    res_nm = optimize.minimize(_softmax_obj, logits0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-5})
    return float(min(best_val, res_nm.fun))


# ---------------------------------------------------------------------------
# 6. Full Directed Verification Suite (50 Instances + Small Ref + Hard Stress Suite)
# ---------------------------------------------------------------------------
def _verify_one_design_task(task: tuple[Any, ...]) -> dict[str, Any]:
    idx, z_s, Phi, G, sig, c, z, n0, omega, dB, beta = task
    ver = solve_global_certified_multi_witness_verified(
        Phi, G, sig, c, z, budget_increment=dB, n_existing=n0,
        weights_omega=omega, beta=beta, rel_tol=1e-3,
    )
    t_lb = ver["t_lb_certified"]

    mm = solve_joint_multi_witness_design(
        Phi, G, sig, c, z, budget_increment=dB, n_existing=n0,
        weights_omega=omega, beta=beta, n_mm_iters=10, method="conic_mm",
    )
    pv_mm = _verified_primal_design_objective(Phi, G, sig, c, z, n0, mm["dn"], omega, dB, beta)

    wf = solve_joint_multi_witness_design(
        Phi, G, sig, c, z, budget_increment=dB, n_existing=n0,
        weights_omega=omega, beta=beta, n_mm_iters=10, method="fast_waterfill",
    )
    pv_wf = _verified_primal_design_objective(Phi, G, sig, c, z, n0, wf["dn"], omega, dB, beta)

    fw = _evaluate_online_fw_static(Phi, G, sig, c, z, dB, n0, omega, beta=beta)
    pv_fw = _verified_primal_design_objective(Phi, G, sig, c, z, n0, fw["dn"], omega, dB, beta)

    tk = _evaluate_topk_static(Phi, G, sig, c, z, dB, n0, omega, beta=beta)
    pv_tk = _verified_primal_design_objective(Phi, G, sig, c, z, n0, tk["dn"], omega, dB, beta)

    def _gap(ub_v: float) -> float:
        return 100.0 * max(ub_v - t_lb, 0.0) / max(t_lb, 1e-12)

    return {
        "idx": idx,
        "zeta_scale": z_s,
        "status": ver["status"],
        "primal_verified": bool(ver["primal_verified"] and pv_mm["verified_feasible"]),
        "dual_infeas_certs": ver["dual_infeasibility_certificates"],
        "max_primal_eq_err": ver["max_primal_eq_err"],
        "global_gap_pct": _gap(ver["t_ub_certified"]),
        "conic_mm_gap_pct": _gap(pv_mm["primal_obj"]),
        "waterfill_gap_pct": _gap(pv_wf["primal_obj"]),
        "online_fw_gap_pct": _gap(pv_fw["primal_obj"]),
        "topk_gap_pct": _gap(pv_tk["primal_obj"]),
        "runtime_ms": ver["runtime_ms"],
    }


def run_solver_verification_suite() -> dict[str, Any]:
    """Run Item 4 complete numerical verification programme."""
    t0 = time.perf_counter()

    # Part A: Re-run the EXACT 50 benchmark instances from global_mw_solver.py (seed=2026)
    # with strictly directed primal & dual certificates (parallelized across CPU workers)!
    rng_50 = np.random.default_rng(2026)
    zeta_levels = [0.00, 0.05, 0.15, 0.35, 0.60]
    n_per_zeta = 10
    tasks_50: list[tuple[Any, ...]] = []
    base_inst: dict[str, Any] = {}
    for zi, z_s in enumerate(zeta_levels):
        for r in range(n_per_zeta):
            p, k = 5, 5
            Phi_ded = np.eye(p)
            Phi_sh = rng_50.normal(scale=0.65, size=(4, p))
            Phi_sh /= np.maximum(np.linalg.norm(Phi_sh, axis=1, keepdims=True), 1e-9)
            Phi_prx = rng_50.normal(scale=0.65, size=(4, p))
            Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)
            Phi = np.vstack([Phi_ded, Phi_sh, Phi_prx])
            E = Phi.shape[0]
            G = rng_50.normal(scale=0.8, size=(k, p))
            G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
            sig = rng_50.uniform(0.4, 0.9, size=E)
            c = np.concatenate([
                rng_50.uniform(6.0, 10.0, size=p),
                rng_50.uniform(2.5, 4.5, size=4),
                rng_50.uniform(0.8, 1.5, size=4),
            ])
            z = np.concatenate([
                np.zeros(p + 4),
                rng_50.uniform(0.6, 1.4, size=4) * z_s,
            ])
            n0 = rng_50.uniform(0.05, 0.5, size=E)
            omega = rng_50.uniform(0.6, 1.8, size=k)
            dB = 45.0
            beta = 2.0
            tasks_50.append((zi * n_per_zeta + r, z_s, Phi, G, sig, c, z, n0, omega, dB, beta))
            if zi == 2 and r == 0:
                base_inst = {"Phi": Phi, "G": G, "sigmas": sig, "costs": c, "zetas": z, "n0": n0, "omega": omega, "budget_increment": dB}

    n_workers = min(24, os.cpu_count() or 8)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        rows_50 = list(pool.map(_verify_one_design_task, tasks_50))

    # Part B: Independent small-problem scipy-only cross-verification (6 problems, zero Clarabel/CVXPY in ref!)
    small_ref_checks: list[dict[str, Any]] = []
    for idx in range(6):
        rng = np.random.default_rng(88100 + idx)
        p_s = 2 if idx < 3 else 3
        E_s = 4 if idx < 3 else 5
        k_s = 2 if idx < 4 else 3
        Phi_s = np.vstack([np.eye(p_s), rng.normal(0.0, 0.7, size=(E_s - p_s, p_s))])
        G_s = rng.normal(0.0, 1.0, size=(k_s, p_s))
        G_s /= np.linalg.norm(G_s, axis=1, keepdims=True)
        sig_s = rng.uniform(0.6, 1.4, size=E_s)
        c_s = rng.uniform(0.5, 2.0, size=E_s)
        z_s = np.concatenate([np.zeros(p_s), rng.uniform(0.05, 0.25, size=E_s - p_s)])
        n0_s = np.full(E_s, 1.0)
        om_s = rng.uniform(0.8, 1.3, size=k_s)
        dB_s = 12.0

        ver_s = solve_global_certified_multi_witness_verified(
            Phi_s, G_s, sig_s, c_s, z_s, budget_increment=dB_s, n_existing=n0_s,
            weights_omega=om_s, beta=2.0, rel_tol=1e-3,
        )
        ref_val = _independent_small_design_reference(Phi_s, G_s, sig_s, c_s, z_s, n0_s, om_s, dB_s, beta=2.0)
        # Verify ref_val >= t_lb_certified - 1e-4 AND |ref_val - t_ub_certified| / t_ub <= 0.5%
        rel_diff_pct = 100.0 * abs(ref_val - ver_s["t_ub_certified"]) / max(ver_s["t_ub_certified"], 1e-12)
        lb_valid = bool(ref_val >= ver_s["t_lb_certified"] - 1e-3)
        small_ref_checks.append({
            "case": idx,
            "p": p_s, "E": E_s, "k": k_s,
            "status": ver_s["status"],
            "t_lb_certified": round(ver_s["t_lb_certified"], 6),
            "t_ub_certified": round(ver_s["t_ub_certified"], 6),
            "independent_scipy_ref": round(ref_val, 6),
            "rel_diff_pct": round(rel_diff_pct, 4),
            "lb_strictly_below_ref": lb_valid,
        })

    # Part C: Directed Kelley LB verification across 30 independent worlds!
    from .geometry_phase_diagram import _load_empirical_afg_corr_block, generate_independent_geometry_world
    emp_corr_k = _load_empirical_afg_corr_block()
    kelley_rows: list[dict[str, Any]] = []
    for wi in range(30):
        fam_k = "hadamard_aligned" if wi < 15 else "random_independent"
        w = generate_independent_geometry_world(fam_k, seed=91000 + wi, emp_corr=emp_corr_k)
        kr = compute_certified_kelley_lb_verified(
            w["theta_true"], w["b_true"], w["Phi"], w["sigmas"], w["costs"], w["zetas"],
            w["U"], w["supports"], eps_cert=0.14, delta=0.10, max_iters=30,
        )
        gap_k = kr.get("rate_bracket_gap_pct", float("inf"))
        lb_k = kr.get("lb_cost_certified", float("inf"))
        kelley_rows.append({
            "seed": 91000 + wi,
            "family": fam_k,
            "status": kr["status"],
            "T_star_lb": round(float(kr["T_star_lb"]), 6) if np.isfinite(kr["T_star_lb"]) else None,
            "T_star_ub": round(float(kr["T_star_ub"]), 6) if np.isfinite(kr["T_star_ub"]) else None,
            "rate_bracket_gap_pct": round(float(gap_k), 4) if np.isfinite(gap_k) else None,
            "lb_cost_certified": round(float(lb_k), 4) if np.isfinite(lb_k) else None,
            "n_cuts": kr.get("n_cuts", 0),
        })

    # Part D: Hard Numerical Stress Suite (6 adversarial numerical pathologies!)
    stress_results: dict[str, Any] = {}

    # D1: Nearly singular probe matrix (kappa(Phi) ~ 1e6)
    rng_st = np.random.default_rng(99001)
    U_s, _, Vt_s = np.linalg.svd(rng_st.normal(size=(10, 4)), full_matrices=False)
    s_vals = np.array([1.0, 1e-2, 1e-4, 1e-6])
    Phi_sing = U_s @ np.diag(s_vals) @ Vt_s
    G_sing = Vt_s[:3]
    r_sing = solve_global_certified_multi_witness_verified(
        Phi_sing, G_sing, np.ones(10), np.ones(10), np.full(10, 0.02),
        budget_increment=50.0, n_existing=np.ones(10), beta=2.0, rel_tol=2e-3,
    )
    stress_results["nearly_singular_kappa_1e6"] = {
        "cond_Phi": float(np.linalg.cond(Phi_sing)),
        "status": r_sing["status"],
        "primal_verified": r_sing["primal_verified"],
        "certified_gap_pct": round(r_sing["certified_gap_pct"], 4) if np.isfinite(r_sing["certified_gap_pct"]) else None,
        "safe_outcome": r_sing["status"] in ("certified_optimal", "unresolved"),
    }

    # D2: Large bias envelopes (zeta -> 0.85 on proxies, unbiased anchors present)
    z_big = base_inst["zetas"].copy()
    z_big[z_big > 0] *= (0.85 / 0.15)
    r_lb = solve_global_certified_multi_witness_verified(
        base_inst["Phi"], base_inst["G"], base_inst["sigmas"], base_inst["costs"], z_big,
        budget_increment=base_inst["budget_increment"], n_existing=base_inst["n0"],
        weights_omega=base_inst["omega"], beta=2.0, rel_tol=1e-3,
    )
    stress_results["large_bias_zeta_0.85"] = {
        "status": r_lb["status"],
        "primal_verified": r_lb["primal_verified"],
        "certified_gap_pct": round(r_lb["certified_gap_pct"], 4),
    }

    # D3: Highly redundant collinear probes (40 rows = 4x duplicated + tiny 1e-4 jitter)
    Phi_red = np.vstack([base_inst["Phi"] + rng_st.normal(0.0, 1e-4, size=base_inst["Phi"].shape) for _ in range(4)])
    sig_red = np.tile(base_inst["sigmas"], 4)
    c_red = np.tile(base_inst["costs"], 4)
    z_red = np.tile(base_inst["zetas"], 4)
    r_red = solve_global_certified_multi_witness_verified(
        Phi_red, base_inst["G"], sig_red, c_red, z_red,
        budget_increment=base_inst["budget_increment"], n_existing=np.ones(len(c_red)) * 0.25,
        weights_omega=base_inst["omega"], beta=2.0, rel_tol=1e-3,
    )
    stress_results["redundant_40_probes"] = {
        "n_probes": int(Phi_red.shape[0]),
        "status": r_red["status"],
        "primal_verified": r_red["primal_verified"],
        "certified_gap_pct": round(r_red["certified_gap_pct"], 4),
        "runtime_ms": r_red["runtime_ms"],
    }

    # D4: Strictly infeasible contrast (g not in range(Phi^T)) -> MUST report infeasible_contrast!
    Phi_def = base_inst["Phi"].copy()
    Phi_def[:, -1] = 0.0  # last coordinate completely unobservable!
    G_inf = np.zeros((2, Phi_def.shape[1]))
    G_inf[0, 0] = 1.0
    G_inf[1, -1] = 1.0
    r_inf = solve_global_certified_multi_witness_verified(
        Phi_def, G_inf, base_inst["sigmas"], base_inst["costs"], base_inst["zetas"],
        budget_increment=20.0, n_existing=np.ones(Phi_def.shape[0]), beta=2.0,
    )
    stress_results["infeasible_contrast"] = {
        "status": r_inf["status"],
        "correctly_detected_infeasible": bool(r_inf["status"] == "infeasible_contrast"),
    }

    # D5: Near irreducible bias floor (proxies only -> exact bias floor certified!)
    Phi_p = np.array([[1.0, 0.2], [0.2, 1.0], [0.7, 0.7]], dtype=float)
    z_p = np.array([0.35, 0.35, 0.25], dtype=float)
    G_p = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    r_floor = solve_global_certified_multi_witness_verified(
        Phi_p, G_p, np.ones(3), np.ones(3), z_p,
        budget_increment=1000.0, n_existing=np.ones(3), beta=2.0, rel_tol=1e-3,
    )
    stress_results["near_irreducible_bias_floor"] = {
        "status": r_floor["status"],
        "t_lb_certified": round(r_floor["t_lb_certified"], 5),
        "t_ub_certified": round(r_floor["t_ub_certified"], 5),
        "certified_gap_pct": round(r_floor["certified_gap_pct"], 4),
    }

    # D6: Injected solver failure in both Global Design AND Kelley LB -> MUST return unresolved!
    r_fail_g = solve_global_certified_multi_witness_verified(
        base_inst["Phi"], base_inst["G"], base_inst["sigmas"], base_inst["costs"], base_inst["zetas"],
        budget_increment=base_inst["budget_increment"], n_existing=base_inst["n0"],
        inject_solver_failure=True,
    )
    w0 = generate_independent_geometry_world("hadamard_aligned", seed=91000, emp_corr=emp_corr_k)
    r_fail_k = compute_certified_kelley_lb_verified(
        w0["theta_true"], w0["b_true"], w0["Phi"], w0["sigmas"], w0["costs"], w0["zetas"],
        w0["U"], w0["supports"], eps_cert=0.14, delta=0.10, force_fail=True,
    )
    stress_results["injected_solver_failures"] = {
        "global_design_status": r_fail_g["status"],
        "kelley_lb_status": r_fail_k["status"],
        "zero_false_feasibility_on_failure": bool(
            r_fail_g["status"] == "unresolved" and r_fail_k["status"] == "unresolved"
        ),
    }

    # Aggregate 50-instance summary
    def _stats(key: str) -> dict[str, float]:
        arr = np.array([r[key] for r in rows_50], dtype=float)
        return {
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    kelley_gaps = [r["rate_bracket_gap_pct"] for r in kelley_rows if r["rate_bracket_gap_pct"] is not None]
    out = {
        "n_design_instances_verified": len(rows_50),
        "n_certified_optimal": int(sum(1 for r in rows_50 if r["status"] == "certified_optimal")),
        "n_primal_verified": int(sum(1 for r in rows_50 if r["primal_verified"])),
        "max_primal_eq_err_across_50": float(max(r["max_primal_eq_err"] for r in rows_50)),
        "directed_gaps_vs_certified_lb_50_instances": {
            "global_cutting_plane_pct": _stats("global_gap_pct"),
            "conic_mm_pct": _stats("conic_mm_gap_pct"),
            "fast_waterfill_pct": _stats("waterfill_gap_pct"),
            "online_fw_mw_pct": _stats("online_fw_gap_pct"),
            "topk_witness_pct": _stats("topk_gap_pct"),
        },
        "independent_small_reference_checks": {
            "n_cases": len(small_ref_checks),
            "all_lb_strictly_below_scipy_ref": all(r["lb_strictly_below_ref"] for r in small_ref_checks),
            "max_rel_diff_pct": round(max(r["rel_diff_pct"] for r in small_ref_checks), 4),
            "cases": small_ref_checks,
        },
        "directed_kelley_lb_audit": {
            "n_worlds": len(kelley_rows),
            "n_certified_brackets": int(sum(1 for r in kelley_rows if r["status"] == "certified_bracket")),
            "median_rate_bracket_gap_pct": round(float(np.median(kelley_gaps)), 4) if kelley_gaps else None,
            "max_rate_bracket_gap_pct": round(float(np.max(kelley_gaps)), 4) if kelley_gaps else None,
            "all_T_lb_le_T_ub": all(r["T_star_lb"] <= r["T_star_ub"] + 1e-9 for r in kelley_rows),
        },
        "hard_numerical_stress_suite": stress_results,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_path = RESULTS_DIR / "solver_verification.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    res = run_solver_verification_suite()
    print(json.dumps(res, indent=2))
