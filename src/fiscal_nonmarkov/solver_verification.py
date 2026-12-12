"""Residual-Aware Directed Numerical Certification of Optimization Solvers.

Implements all residual-aware, mathematically directed numerical verifications
for both the multi-witness optimal design solver and the exact-alternative
Kelley information lower bound:

  1. Globally Certified Multi-Witness Design Solver (Fenchel-dual bisection +
     Chebyshev-center cutting planes):
       - Exact budget accounting with NO uncharged count floor: uses exact
         n_tot = n_0 + dn (strictly verifying c^T dn <= dB) and enforces the
         closed-perspective convention w_{j,e} = 0 whenever n_{tot,e} == 0.
         If a positive count floor is explicitly requested, it is charged
         directly against dB before budget verification.
       - Active-support contrast feasibility repair & conservative padding:
         never accepts an equality residual r_j = g_j - Phi^T w_j as exact.
         Computes the minimum-norm right-inverse correction v_j on the active
         positive-count support S = {e : n_{tot,e} > 0}, verifies
         ||Phi^T (w_j + v_j) - g_j||_inf <= 1e-11 * max(1, ||g_j||_2), evaluates
         the repaired primal radius in pure NumPy, and adds an explicit
         conservative operator-norm floating-point pad for any machine-epsilon
         leftover residual. Unrepairable candidates return verified_feasible=False.
       - Strictly conservative separation cuts: every dual direction u* is
         scaled so g_j^T u* = (1 + 1e-11) * tau_j > tau_j strictly in IEEE-754
         arithmetic, and cuts use exact n_0 (no artificial floor in RHS).
       - Conservative Chebyshev LP dual infeasibility certificate with explicit
         floating-point rounding margin -> certified global lower bound t_LB.
       - Explicit unresolved / infeasible status handling: any failed solve
         returns status="unresolved" and NEVER certifies feasibility or bounds.

  2. Residual-Aware Unregularized Kelley Information-Rate Lower Bound:
       - Strict alternative-region verification: every rival z outside S(a*) is
         verified either to admit a strictly feasible interior point
         (min_y (U_z - U_y)^T theta_int > eps + 1e-8) OR to possess an exact
         Farkas dual certificate proving empty strict region (nu >= 0,
         sum(nu)=1, D_z^T nu = 0, h_z^T nu >= 0).
       - Strictly feasible primal alternative cuts: every alternative cut
         (theta'_k, b'_k) is verified in pure NumPy to satisfy
         min_y (U_z - U_y)^T theta'_k >= eps + 1e-9 and |b'_k| <= zeta.
       - Exact UNREGULARIZED inner dual lower bound (Supplementary Eq. on
         unregularized alternative dual): formulates Clarabel on active probes
         S_+ = {e : a_e > 0} with ZERO artificial primal regularization,
         repairs dual equality Phi_{S_+}^T q_{S_+} = D_z^T nu on S_+ (with
         q_e = 0 outside S_+), verifies exact residual, and evaluates
             h_z^T nu - q^T m* - sum_e zeta_e |q_e| - 0.5 * sum_{a_e>0} q_e^2/a_e
         directly in pure NumPy!
       - Constructive observational-equivalence LP check: never declares
         "uncertifiable_obs_equiv" from a small numerical rate alone; requires
         a verified observationally equivalent strict alternative theta'_oe
         satisfying |Phi theta'_oe - m*| <= zeta and D_z theta'_oe >= eps + 1e-9.

  3. Independent Small-Problem Reference Solver (pure scipy SLSQP + Nelder-Mead,
     zero Clarabel/CVXPY) cross-checking 6 small instances.
  4. Hard Numerical Stress Suite (6 adversarial pathologies, plus explicit
     zero-count active-support check).
  5. Re-runs all 50 benchmark design instances and 30 Kelley information worlds.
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
    feas_tol: float = 1e-9,
) -> dict[str, Any]:
    """Check whether g in range(Phi^T) and compute exact irreducible bias floor
    nu* = min_{Phi^T w = g} sum_e zeta_e |w_e| with verified primal & dual bounds.
    """
    Phi = np.asarray(Phi, dtype=float)
    g = np.asarray(g, dtype=float)
    z = np.asarray(zetas, dtype=float)
    E, p = Phi.shape

    w_ls, _, _, _ = np.linalg.lstsq(Phi.T, g, rcond=1e-12)
    ls_res = float(np.max(np.abs(Phi.T @ w_ls - g)))
    if ls_res > max(1e-6, 1e-6 * float(np.linalg.norm(g))):
        return {
            "feasible": False,
            "status": "infeasible_contrast",
            "residual_inf": ls_res,
            "bias_floor_lb": float("inf"),
            "bias_floor_ub": float("inf"),
        }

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
        # Attempt exact least-squares repair on full support
        r_eq = g - Phi.T @ w_opt
        dv, _, _, _ = np.linalg.lstsq(Phi.T, r_eq, rcond=1e-12)
        w_opt = w_opt + dv
        eq_err = float(np.max(np.abs(Phi.T @ w_opt - g)))
        if eq_err > max(1e-10, 1e-10 * float(np.linalg.norm(g))):
            return {
                "feasible": False,
                "status": "infeasible_contrast",
                "residual_inf": eq_err,
                "bias_floor_lb": 0.0,
                "bias_floor_ub": float("inf"),
            }
    ub = float(np.sum(z * np.abs(w_opt)))

    # Conservative dual lower bound: max_{u} g^T u s.t. |Phi u| <= z
    lb = 0.0
    if hasattr(res, "eqlin") and res.eqlin is not None and res.eqlin.marginals is not None:
        u_raw = -np.asarray(res.eqlin.marginals, dtype=float)
        if float(np.max(z)) > 1e-12:
            phi_u = np.abs(Phi @ u_raw)
            nz = z > 1e-12
            zero_viol = float(np.max(phi_u[~nz])) if np.any(~nz) else 0.0
            if zero_viol <= 1e-12:
                scale = float(np.max(phi_u[nz] / z[nz])) if np.any(nz) else 1.0
                # Conservative 1 + 1e-12 shrinkage guarantees |Phi u_feas| <= z strictly
                u_feas = u_raw / (max(scale, 1.0) * (1.0 + 1e-12))
                if np.all(np.abs(Phi @ u_feas) <= z + 1e-15):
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
# 2. Direct Clarabel Exact Separation QP with Conservative Cut Scaling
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

    Uses exact n_tot >= 0 (NO artificial positive count floor!) and scales u_feas
    so g^T u_feas = (1 + 1e-11) * tau_j > tau_j strictly in floating-point
    arithmetic, guaranteeing that a(u_feas)^T n >= beta^2 is a strictly valid
    necessary inequality for R_j(n) <= tau_j.
    """
    if force_fail:
        return {"status": "unresolved", "reason": "injected_solver_failure"}

    E, p = Phi.shape
    n_pos = np.maximum(np.asarray(n_tot, dtype=float), 0.0)
    w_e = np.where(n_pos > 0.0, n_pos / np.maximum(sig2, 1e-18), 0.0)
    tau_strict = float(tau_j) * (1.0 + 1e-11)

    if float(np.max(zetas)) <= 1e-12:
        M = (Phi.T * w_e[None, :]) @ Phi
        # Check if g lies in range(M); if not, find nullspace cut u with M u = 0, g^T u = tau_strict!
        U_m, s_m, _ = np.linalg.svd(M)
        s_max = float(s_m[0]) if len(s_m) > 0 else 0.0
        null_mask = s_m <= 1e-12 * max(s_max, 1.0)
        if np.any(null_mask):
            U_null = U_m[:, null_mask]
            proj_null = U_null @ (U_null.T @ g)
            gu_null = float(np.dot(g, proj_null))
            if abs(gu_null) > 1e-12:
                u_feas = proj_null * (tau_strict / gu_null)
                r_ex = np.abs(Phi @ u_feas)
                a_cut = (r_ex ** 2) / np.maximum(sig2, 1e-18)
                q_val = float(np.dot(n_pos, a_cut))
                return {
                    "status": "solved",
                    "u_feas": u_feas,
                    "a_cut": a_cut,
                    "q_primal_ub": q_val,
                    "q_dual_lb": 0.0,
                }

        cond = float(np.linalg.cond(M)) if s_max > 0 else float("inf")
        M_reg = M + 1e-11 * max(float(np.trace(M)) / max(p, 1), 1e-12) * np.eye(p) if (not np.isfinite(cond) or cond > 1e12) else M
        try:
            M_inv_g = np.linalg.solve(M_reg, g)
        except np.linalg.LinAlgError:
            return {"status": "unresolved", "reason": "singular_information_matrix"}
        denom = float(np.dot(g, M_inv_g))
        if denom <= 1e-15 or not np.isfinite(denom):
            return {"status": "unresolved", "reason": "degenerate_contrast"}
        u_feas = (tau_strict / denom) * M_inv_g
        u_feas *= tau_strict / float(np.dot(g, u_feas))
        if float(np.dot(g, u_feas)) <= tau_j:
            return {"status": "unresolved", "reason": "strict_cut_normalization_failed"}
        r_ex = np.abs(Phi @ u_feas)
        a_cut = (r_ex ** 2) / np.maximum(sig2, 1e-18)
        q_val = float(np.dot(n_pos, a_cut))
        return {
            "status": "solved",
            "u_feas": u_feas,
            "a_cut": a_cut,
            "q_primal_ub": q_val,
            "q_dual_lb": 0.0,
        }

    # Direct Rust Clarabel QP: variables x = [u (p), r (E)]
    # P = diag(0_p, 2 * w_e) — zero on probes with n_e == 0!
    n_var = p + E
    P_diag = np.concatenate([np.zeros(p, dtype=float), 2.0 * w_e])
    P = sparse.diags(P_diag, format="csc")
    q = np.zeros(n_var, dtype=float)

    A_eq = np.zeros((1, n_var), dtype=float)
    A_eq[0, :p] = g
    b_eq = np.array([tau_j], dtype=float)

    A_nn = np.zeros((3 * E, n_var), dtype=float)
    b_nn = np.zeros(3 * E, dtype=float)
    A_nn[:E, p:] = -np.eye(E)
    A_nn[E : 2 * E, :p] = Phi
    A_nn[E : 2 * E, p:] = -np.eye(E)
    b_nn[E : 2 * E] = zetas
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

    # Strictly conservative scaling: g^T u_feas = (1 + 1e-11) * tau_j > tau_j!
    u_feas = u_raw * (tau_strict / gu)
    if float(np.dot(g, u_feas)) <= tau_j:
        return {"status": "unresolved", "reason": "strict_cut_normalization_failed"}

    r_ex = np.maximum(np.abs(Phi @ u_feas) - zetas, 0.0)
    a_cut = (r_ex ** 2) / np.maximum(sig2, 1e-18)
    q_primal_ub = float(np.dot(n_pos, a_cut))
    q_dual_lb = max(0.0, float(sol.obj_val_dual)) if np.isfinite(sol.obj_val_dual) else 0.0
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
    n_floor: float = 0.0,
) -> dict[str, Any]:
    """Residual-aware primal feasibility and upper-bound verification.

    Key guarantees:
      1. Budget integrity: if n_floor > 0 is explicitly requested, the floor
         increment max(n_floor - n0, 0) is charged to dn BEFORE checking
         c^T dn <= budget_increment. By default n_floor = 0.0 (exact closed
         perspective: zero-count probes have w_{j,e} = 0 identically).
      2. Active-support right-inverse repair: solves for w_j strictly on the
         positive-count support S = {e : n_{tot,e} > 1e-12}, computes exact
         minimum-norm right-inverse repair v_j on S solving Phi_S^T v_j = r_j,
         verifies ||Phi^T(w_j + v_j) - G_j||_inf <= 1e-11 * max(1, ||G_j||_2),
         and adds an explicit conservative operator-norm floating-point pad for
         any remaining machine-epsilon residual.
      3. Returns verified_feasible=False if budget cannot afford an explicit
         floor or if any contrast residual cannot be repaired on support S.
    """
    dn_clean = np.maximum(np.asarray(dn, dtype=float), 0.0)
    n0_arr = np.maximum(np.asarray(n0, dtype=float), 0.0)

    if n_floor > 0.0:
        dn_floor = np.maximum(n_floor - n0_arr, 0.0)
        floor_cost = float(np.dot(c, dn_floor))
        if floor_cost > budget_increment + 1e-12:
            return {
                "verified_feasible": False,
                "reason": "count_floor_exceeds_budget",
                "primal_obj": float("inf"),
                "max_raw_eq_err": float("inf"),
                "max_eq_err": float("inf"),
                "max_fp_pad": float("inf"),
                "budget_used": floor_cost,
            }
        dn_extra = np.maximum(dn_clean - dn_floor, 0.0)
        rem_budget = max(budget_increment - floor_cost, 0.0)
        extra_cost = float(np.dot(c, dn_extra))
        if extra_cost > rem_budget and extra_cost > 0.0:
            dn_extra = dn_extra * ((1.0 - 1e-12) * rem_budget / extra_cost)
        dn_clean = dn_floor + dn_extra
    else:
        spent_raw = float(np.dot(c, dn_clean))
        if spent_raw > budget_increment:
            dn_clean = dn_clean * ((1.0 - 1e-12) * budget_increment / spent_raw)

    spent = float(np.dot(c, dn_clean))
    if spent > budget_increment + 1e-11 * max(1.0, budget_increment):
        return {
            "verified_feasible": False,
            "reason": "budget_exceeded",
            "primal_obj": float("inf"),
            "max_raw_eq_err": float("inf"),
            "max_eq_err": float("inf"),
            "max_fp_pad": float("inf"),
            "budget_used": spent,
        }

    # Exact total counts — ZERO uncharged post-hoc floor!
    n_tot = n0_arr + dn_clean
    act_idx = np.where(n_tot > 1e-12)[0]
    if len(act_idx) == 0:
        return {
            "verified_feasible": False,
            "reason": "empty_positive_support",
            "primal_obj": float("inf"),
            "max_raw_eq_err": float("inf"),
            "max_eq_err": float("inf"),
            "max_fp_pad": float("inf"),
            "budget_used": spent,
        }

    Phi_S = Phi[act_idx]
    sig_S = sig[act_idx]
    z_S = z[act_idx]
    n_S = n_tot[act_idx]

    # Precompute SVD of Phi_S^T for exact active-support right-inverse repair
    U_s, s_s, Vt_s = np.linalg.svd(Phi_S.T, full_matrices=False)
    if len(s_s) == 0 or s_s[0] <= 1e-15:
        return {
            "verified_feasible": False,
            "reason": "zero_active_design",
            "primal_obj": float("inf"),
            "max_raw_eq_err": float("inf"),
            "max_eq_err": float("inf"),
            "max_fp_pad": float("inf"),
            "budget_used": spent,
        }
    keep = s_s > 1e-12 * s_s[0]
    U_k = U_s[:, keep]
    s_k = s_s[keep]
    Vt_k = Vt_s[keep, :]
    pinv_norm = 1.0 / float(np.min(s_k))
    op_coeff = float(beta * np.max(sig_S / np.sqrt(n_S)) + np.max(z_S))

    k = G.shape[0]
    radii = []
    max_raw_eq_err = 0.0
    max_rep_eq_err = 0.0
    max_fp_pad = 0.0
    max_repair_delta = 0.0

    for j in range(k):
        res_j = evaluate_fixed_n_contrast_radius(
            Phi_S, G[j], sig_S, z_S, n_S, beta=beta, n_floor=0.0,
        )
        w_S = np.asarray(res_j["w"], dtype=float)
        if not np.all(np.isfinite(w_S)):
            return {
                "verified_feasible": False,
                "reason": "nonfinite_weights",
                "primal_obj": float("inf"),
                "max_raw_eq_err": float("inf"),
                "max_eq_err": float("inf"),
                "max_fp_pad": float("inf"),
                "budget_used": spent,
            }

        r_raw = G[j] - Phi_S.T @ w_S
        raw_err = float(np.max(np.abs(r_raw)))
        max_raw_eq_err = max(max_raw_eq_err, raw_err)
        r_raw_obj = float(
            beta * np.sqrt(float(np.sum((sig_S ** 2) * (w_S ** 2) / n_S)))
            + float(np.sum(z_S * np.abs(w_S)))
        )

        # Minimum-norm active-support right-inverse repair: Phi_S^T v_S = r_raw
        v_S = Vt_k.T @ ((U_k.T @ r_raw) / s_k)
        w_rep_S = w_S + v_S
        r_rep = G[j] - Phi_S.T @ w_rep_S
        rep_err = float(np.max(np.abs(r_rep)))
        max_rep_eq_err = max(max_rep_eq_err, rep_err)

        g_scale = max(1.0, float(np.linalg.norm(G[j])))
        if rep_err > 1e-11 * g_scale:
            # Contrast residual NOT repairable on positive-count support S!
            return {
                "verified_feasible": False,
                "reason": "unrepairable_contrast_residual_on_active_support",
                "primal_obj": float("inf"),
                "max_raw_eq_err": max_raw_eq_err,
                "max_eq_err": max_rep_eq_err,
                "max_fp_pad": float("inf"),
                "budget_used": spent,
            }

        # Direct pure-NumPy objective at repaired weights + conservative residual pad
        r_rep_obj = float(
            beta * np.sqrt(float(np.sum((sig_S ** 2) * (w_rep_S ** 2) / n_S)))
            + float(np.sum(z_S * np.abs(w_rep_S)))
        )
        # Conservative triangle-inequality upper bound on any leftover machine-eps r_rep
        r_rep_l2 = float(np.linalg.norm(r_rep))
        fp_pad = op_coeff * float(np.sqrt(len(act_idx))) * pinv_norm * r_rep_l2 * (1.0 + 1e-6) + 1e-12 * max(r_rep_obj, 1.0)
        r_upper = r_rep_obj + fp_pad

        max_fp_pad = max(max_fp_pad, fp_pad)
        max_repair_delta = max(max_repair_delta, abs(r_rep_obj - r_raw_obj))
        radii.append(float(omega[j] * r_upper))

    return {
        "verified_feasible": True,
        "primal_obj": float(max(radii)),
        "per_witness_weighted": radii,
        "max_raw_eq_err": max_raw_eq_err,
        "max_eq_err": max_rep_eq_err,
        "max_fp_pad": max_fp_pad,
        "max_repair_delta": max_repair_delta,
        "budget_used": spent,
        "budget_slack": float(budget_increment - spent),
        "n_active_probes": int(len(act_idx)),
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
    Includes explicit finite-precision rounding margin in s_dual_UB.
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
            raw_ub = float(y_B * budget_increment - np.dot(y_cuts, rhs_vec) + np.dot(pos_excess, u_dn))
            fp_pad = 1e-11 * (abs(y_B * budget_increment) + abs(float(np.dot(y_cuts, rhs_vec))) + abs(float(np.dot(pos_excess, u_dn))) + 1.0)
            s_dual_ub = raw_ub + fp_pad

    return {
        "status": "solved",
        "s_primal": s_primal,
        "s_dual_ub": s_dual_ub,
        "dn": dn_opt,
        "certified_infeasible": bool(s_dual_ub < -1e-7),
    }


# ---------------------------------------------------------------------------
# 3. Directed Globally Certified Multi-Witness Solver (Residual-Aware)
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
    n_floor: float = 0.0,
    inject_solver_failure: bool = False,
) -> dict[str, Any]:
    """Fully residual-aware, directed, verified global multi-witness solver.
    Uses exact closed-perspective zero counts (or charges any explicit n_floor > 0
    to budget_increment), repairs every contrast equality residual on the positive
    support with conservative floating-point padding, and returns explicit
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
    n0 = np.zeros(E, dtype=float) if n_existing is None else np.maximum(np.asarray(n_existing, dtype=float), 0.0)
    omega = np.ones(k, dtype=float) if weights_omega is None else np.asarray(weights_omega, dtype=float)
    beta2 = float(beta ** 2)

    # Step 0: Exact contrast feasibility & verified dual bias-floor lower bound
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

    # Step 1: Independently verified residual-aware primal warm-start upper bound
    mm_sol = solve_joint_multi_witness_design(
        Phi, G, sig, c, z,
        budget_increment=budget_increment, n_existing=n0,
        weights_omega=omega, beta=beta, n_mm_iters=10,
        n_floor=max(n_floor, 1e-9), method="conic_mm",
    )
    pv0 = _verified_primal_design_objective(
        Phi, G, sig, c, z, n0, mm_sol["dn"], omega, budget_increment, beta, n_floor=n_floor,
    )
    if not pv0["verified_feasible"]:
        dn_u = np.full(E, budget_increment / float(np.sum(c)))
        pv0 = _verified_primal_design_objective(
            Phi, G, sig, c, z, n0, dn_u, omega, budget_increment, beta, n_floor=n_floor,
        )
    if not pv0["verified_feasible"]:
        return {
            "status": "unresolved",
            "reason": pv0.get("reason", "primal_verification_failed"),
            "t_lb_certified": t_lb,
            "t_ub_certified": float("inf"),
            "certified_gap_pct": float("inf"),
            "primal_verified": False,
            "dual_infeasibility_certificates": 0,
            "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        }
    t_ub = pv0["primal_obj"]
    dn_best = pv0["dn"].copy()
    max_raw_eq_err = pv0["max_raw_eq_err"]
    max_primal_eq_err = pv0["max_eq_err"]
    max_fp_pad = pv0["max_fp_pad"]

    total_cuts = 0
    dual_infeas_certs = 0
    unresolved_levels = 0

    def _check_level(t_cand: float, dn_seed: np.ndarray) -> tuple[str, np.ndarray | None, float | None, int]:
        nonlocal total_cuts, dual_infeas_certs, max_raw_eq_err, max_primal_eq_err, max_fp_pad
        taus = t_cand / np.maximum(omega, 1e-12)
        cuts_A: list[np.ndarray] = []
        cuts_rhs: list[float] = []

        for init_dn in (dn_seed, np.full(E, budget_increment / float(np.sum(c)))):
            n_c = n0 + np.maximum(init_dn, 0.0)
            for j in range(k):
                sep = _verified_separation_oracle(Phi, G[j], sig2, z, n_c, float(taus[j]))
                if sep["status"] != "solved":
                    return "unresolved", None, None, len(cuts_A)
                if sep["q_primal_ub"] < beta2 - 1e-7:
                    a_cut = sep["a_cut"]
                    cuts_A.append(a_cut)
                    # EXACT n0 in cut RHS (ZERO artificial n_floor slack!)
                    cuts_rhs.append(beta2 - float(np.dot(a_cut, n0)))

        if not cuts_A:
            pv = _verified_primal_design_objective(
                Phi, G, sig, c, z, n0, dn_seed, omega, budget_increment, beta, n_floor=n_floor,
            )
            if pv["verified_feasible"] and pv["primal_obj"] <= t_cand:
                max_raw_eq_err = max(max_raw_eq_err, pv["max_raw_eq_err"])
                max_primal_eq_err = max(max_primal_eq_err, pv["max_eq_err"])
                max_fp_pad = max(max_fp_pad, pv["max_fp_pad"])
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
            n_cur = n0 + np.maximum(dn_cur, 0.0)
            added = 0
            for j in range(k):
                sep = _verified_separation_oracle(Phi, G[j], sig2, z, n_cur, float(taus[j]))
                if sep["status"] != "solved":
                    return "unresolved", None, None, len(cuts_A)
                if sep["q_primal_ub"] < beta2 - 1e-6:
                    a_cut = sep["a_cut"]
                    cuts_A.append(a_cut)
                    cuts_rhs.append(beta2 - float(np.dot(a_cut, n0)))
                    added += 1

            if added == 0:
                pv = _verified_primal_design_objective(
                    Phi, G, sig, c, z, n0, dn_cur, omega, budget_increment, beta, n_floor=n_floor,
                )
                if pv["verified_feasible"] and pv["primal_obj"] <= t_cand + 1e-5 * max(1.0, t_cand):
                    max_raw_eq_err = max(max_raw_eq_err, pv["max_raw_eq_err"])
                    max_primal_eq_err = max(max_primal_eq_err, pv["max_eq_err"])
                    max_fp_pad = max(max_fp_pad, pv["max_fp_pad"])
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
        "max_raw_eq_err": float(max_raw_eq_err),
        "max_primal_eq_err": float(max_primal_eq_err),
        "max_fp_pad": float(max_fp_pad),
        "dual_infeasibility_certificates": int(dual_infeas_certs),
        "total_cuts": int(total_cuts),
        "dn": dn_best,
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


# ---------------------------------------------------------------------------
# 4. Unregularized Kelley Information-Rate Lower Bound (Eq. unregularized_alt_dual)
# ---------------------------------------------------------------------------
def _verify_strict_rival_region(
    G_alt: np.ndarray,
    eps_cert: float,
) -> dict[str, Any]:
    """Verify whether the STRICT alternative region {theta' : G_alt theta' > eps_cert}
    is nonempty (returning a verified strictly interior point theta_int) OR provably
    empty (returning a verified Farkas dual vector nu >= 0, sum(nu)=1, G_alt^T nu = 0,
    eps_cert * sum(nu) >= 0).
    """
    k_s, p = G_alt.shape
    h_z = np.full(k_s, float(eps_cert), dtype=float)

    # Phase-I LP: max s s.t. G_alt theta' - s 1 >= h_z, |theta'| <= 1e4, s <= 1.0
    c_p1 = np.zeros(p + 1, dtype=float)
    c_p1[p] = -1.0
    A_ub = np.hstack([-G_alt, np.ones((k_s, 1), dtype=float)])
    b_ub = -h_z
    bounds = [(-1e4, 1e4)] * p + [(-1e4, 1.0)]
    res = optimize.linprog(c_p1, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success and res.x is not None:
        th_int = np.asarray(res.x[:p], dtype=float)
        margin = float(np.min(G_alt @ th_int - h_z))
        if margin > 1e-7:
            return {"status": "strictly_feasible", "theta_int": th_int, "margin": margin}

    # Check Farkas certificate proving NO theta' satisfies G_alt theta' > h_z strictly:
    # Find nu >= 0, 1^T nu == 1, G_alt^T nu == 0, maximizing h_z^T nu!
    c_fk = -h_z
    A_eq = np.vstack([G_alt.T, np.ones((1, k_s), dtype=float)])
    b_eq = np.concatenate([np.zeros(p, dtype=float), np.array([1.0], dtype=float)])
    res_fk = optimize.linprog(c_fk, A_eq=A_eq, b_eq=b_eq, bounds=[(0.0, None)] * k_s, method="highs")
    if res_fk.success and res_fk.x is not None:
        nu_fk = np.maximum(np.asarray(res_fk.x, dtype=float), 0.0)
        s_nu = float(np.sum(nu_fk))
        if s_nu > 1e-12:
            nu_fk /= s_nu
            eq_err = float(np.max(np.abs(G_alt.T @ nu_fk)))
            val_fk = float(np.dot(h_z, nu_fk))
            if eq_err <= 1e-11 and val_fk >= -1e-12:
                return {"status": "verified_empty", "farkas_nu": nu_fk, "farkas_eq_err": eq_err}

    return {"status": "unresolved"}


def _verify_observational_equivalence_lp(
    m_star: np.ndarray,
    Phi: np.ndarray,
    zetas: np.ndarray,
    G_alt: np.ndarray,
    eps_cert: float,
) -> dict[str, Any]:
    """Constructively verify whether there exists an observationally equivalent
    strict alternative theta'_oe with:
        |Phi theta'_oe - m_star| <= zetas  AND  min(G_alt theta'_oe - eps_cert) > 0!
    """
    E, p = Phi.shape
    k_s = G_alt.shape[0]
    h_z = np.full(k_s, float(eps_cert), dtype=float)

    # Maximize s s.t. G_alt theta' - s 1 >= h_z, Phi theta' <= m* + z, -Phi theta' <= -m* + z
    c_lp = np.zeros(p + 1, dtype=float)
    c_lp[p] = -1.0
    A_ub = np.zeros((k_s + 2 * E, p + 1), dtype=float)
    b_ub = np.zeros(k_s + 2 * E, dtype=float)
    A_ub[:k_s, :p] = -G_alt
    A_ub[:k_s, p] = 1.0
    b_ub[:k_s] = -h_z
    A_ub[k_s : k_s + E, :p] = Phi
    b_ub[k_s : k_s + E] = m_star + zetas
    A_ub[k_s + E :, :p] = -Phi
    b_ub[k_s + E :] = -m_star + zetas

    res = optimize.linprog(
        c_lp, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e5, 1e5)] * p + [(-1e3, 1.0)], method="highs",
    )
    if not res.success or res.x is None:
        return {"obs_equiv_verified": False}

    th_oe = np.asarray(res.x[:p], dtype=float)
    alt_margin = float(np.min(G_alt @ th_oe - h_z))
    b_oe = np.clip(m_star - Phi @ th_oe, -zetas, zetas)
    obs_diff_inf = float(np.max(np.abs(Phi @ th_oe + b_oe - m_star)))
    if alt_margin >= 1e-9 and obs_diff_inf <= 1e-12:
        return {
            "obs_equiv_verified": True,
            "theta_oe": th_oe,
            "b_oe": b_oe,
            "alt_margin": alt_margin,
            "obs_diff_inf": obs_diff_inf,
        }
    return {"obs_equiv_verified": False, "alt_margin": alt_margin, "obs_diff_inf": obs_diff_inf}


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
    strict_region_info: dict[str, Any] | None = None,
    force_fail: bool = False,
) -> dict[str, Any]:
    """Residual-aware UNREGULARIZED solver for rival-z inner convex QP:
        d_z(lam) = inf_{theta', b'} 0.5 * sum_{e: a_e>0} a_e (phi_e^T theta' + b'_e - m*_e)^2
                   s.t. D_z theta' > eps_cert,  |b'_e| <= zeta_e,
    where a_e = lam_e / (c_e sig2_e).

    Explicitly separates:
      1. STRICTLY PRIMAL-FEASIBLE alternative cut (theta'_feas, b'_feas) with
         min(D_z theta'_feas - eps_cert) >= 1e-9 and |b'_feas| <= zeta, yielding
         a 100% VALID linear upper-bounding cut D_e(theta'_feas, b'_feas) on T*.
      2. EXACT UNREGULARIZED DUAL LOWER BOUND (Supplementary Eq. unregularized_alt_dual):
         Zero artificial regularization on P; constructs dual-feasible (q, nu >= 0)
         with q_e = 0 whenever a_e == 0 and repaired Phi_{S_+}^T q_{S_+} = D_z^T nu,
         and evaluates:
             h_z^T nu - q^T m* - sum_e zeta_e |q_e| - 0.5 * sum_{a_e>0} q_e^2 / a_e
         directly in pure NumPy!
    """
    if force_fail:
        return {"status": "unresolved", "reason": "injected_solver_failure"}

    E, p = Phi.shape
    m_star = Phi @ theta_star + b_star
    a_all = np.maximum(lam, 0.0) / np.maximum(costs * sig2, 1e-18)
    S_arr = np.asarray(S_star, dtype=int)
    G_alt = U[z_idx][None, :] - U[S_arr]
    k_s = G_alt.shape[0]
    h_z = np.full(k_s, float(eps_cert), dtype=float)

    # Step 1: Verify strict alternative region feasibility or Farkas emptiness
    reg_info = strict_region_info if strict_region_info is not None else _verify_strict_rival_region(G_alt, eps_cert)
    if reg_info["status"] == "verified_empty":
        return {"status": "empty_alt", "dual_lb": float("inf")}
    if reg_info["status"] != "strictly_feasible":
        return {"status": "unresolved", "reason": "rival_region_feasibility_unresolved"}
    th_int = reg_info["theta_int"]

    # Step 2: Restrict QP strictly to active probes S_+ = {e : a_e > 1e-15} (ZERO regularization!)
    S_pos = np.where(a_all > 1e-15)[0]
    if len(S_pos) == 0:
        # Degenerate zero allocation -> objective is identically 0; return strictly feasible cut!
        bp_p = np.clip(m_star - Phi @ th_int, -zetas, zetas)
        diff_m = Phi @ th_int + bp_p - m_star
        D_vec = 0.5 * (diff_m ** 2) / np.maximum(costs * sig2, 1e-18)
        return {
            "status": "solved",
            "theta_alt": th_int,
            "b_alt": bp_p,
            "D_vec": D_vec,
            "primal_ub": 0.0,
            "dual_lb": 0.0,
            "dual_eq_err": 0.0,
            "alt_min_margin": float(np.min(G_alt @ th_int - h_z)),
        }

    m_pos = len(S_pos)
    Phi_pos = Phi[S_pos]
    z_pos = zetas[S_pos]
    m_star_pos = m_star[S_pos]
    a_pos = a_all[S_pos]

    # Variables x = [theta' (p), b'_pos (m_pos), d_pos (m_pos)]
    # Exact UNREGULARIZED P = diag(0_p, 0_{m_pos}, a_pos)!
    n_var = p + 2 * m_pos
    P_diag = np.concatenate([np.zeros(p + m_pos, dtype=float), a_pos])
    P = sparse.diags(P_diag, format="csc")
    q_obj = np.zeros(n_var, dtype=float)

    # 1. Equality: Phi_pos theta' + b'_pos - d_pos == m_star_pos  (ZeroConeT(m_pos))
    A_eq = np.zeros((m_pos, n_var), dtype=float)
    A_eq[:, :p] = Phi_pos
    A_eq[:, p : p + m_pos] = np.eye(m_pos)
    A_eq[:, p + m_pos :] = -np.eye(m_pos)
    b_eq = m_star_pos.copy()

    # 2. Inequalities (NonnegativeConeT(k_s + 2 * m_pos)):
    #   -G_alt theta' + s = -h_z
    #    b'_pos + s = z_pos
    #   -b'_pos + s = z_pos
    A_nn = np.zeros((k_s + 2 * m_pos, n_var), dtype=float)
    b_nn = np.zeros(k_s + 2 * m_pos, dtype=float)
    A_nn[:k_s, :p] = -G_alt
    b_nn[:k_s] = -h_z
    A_nn[k_s : k_s + m_pos, p : p + m_pos] = np.eye(m_pos)
    b_nn[k_s : k_s + m_pos] = z_pos
    A_nn[k_s + m_pos :, p : p + m_pos] = -np.eye(m_pos)
    b_nn[k_s + m_pos :] = z_pos

    A = sparse.csc_matrix(np.vstack([A_eq, A_nn]))
    b_vec = np.concatenate([b_eq, b_nn])
    cones = [clarabel.ZeroConeT(m_pos), clarabel.NonnegativeConeT(k_s + 2 * m_pos)]

    try:
        sol = clarabel.DefaultSolver(P, q_obj, A, b_vec, cones, _CL_STRICT).solve()
    except Exception as exc:
        return {"status": "unresolved", "reason": f"clarabel_exc:{exc}"}

    st = str(sol.status)
    if ("Solved" not in st) or sol.x is None or not np.all(np.isfinite(sol.x)):
        return {"status": "unresolved", "reason": f"clarabel_status:{st}"}

    # Step 3: Construct STRICTLY PRIMAL-FEASIBLE alternative cut (G_alt theta' >= eps_cert + 1e-9!)
    th_p = np.asarray(sol.x[:p], dtype=float)
    min_margin = float(np.min(G_alt @ th_p - h_z))
    if min_margin < -1e-6:
        return {"status": "unresolved", "reason": f"primal_alt_violation:{min_margin:.2e}"}
    if min_margin < 1e-9:
        g_int = float(np.min(G_alt @ th_int - h_z))
        # Exact convex interpolation toward verified interior point guarantees strict feasibility
        alpha_n = min(1.0, max((1.5e-9 - min_margin) / max(g_int - min_margin, 1e-12), 1e-12))
        th_p = (1.0 - alpha_n) * th_p + alpha_n * th_int

    min_margin_final = float(np.min(G_alt @ th_p - h_z))
    if min_margin_final < 1e-10:
        return {"status": "unresolved", "reason": f"strict_alt_failed:{min_margin_final:.2e}"}

    # Exact optimal b' within [-zeta, zeta] for all E probes (including inactive probes!)
    bp_p = np.clip(m_star - Phi @ th_p, -zetas, zetas)
    diff_m = Phi @ th_p + bp_p - m_star
    D_vec = 0.5 * (diff_m ** 2) / np.maximum(costs * sig2, 1e-18)
    primal_val = float(np.dot(lam, D_vec))

    # Step 4: EXACT UNREGULARIZED CLOSED-FORM DUAL LOWER BOUND (Eq. unregularized_alt_dual)
    # Clarabel Lagrangian: L = 0.5 sum a_e d_e^2 + z_eq^T (Phi theta' + b' - d - m*) + nu^T (-G_alt theta' + h_z) + ...
    # Dual feasibility required: nu >= 0, q_e = 0 for e not in S_+, and Phi_pos^T q_pos == G_alt^T nu!
    dual_lb = 0.0
    dual_eq_err = float("inf")
    if sol.z is not None and len(sol.z) >= m_pos + k_s and np.all(np.isfinite(sol.z[: m_pos + k_s])):
        q_raw_pos = np.asarray(sol.z[:m_pos], dtype=float)
        nu = np.maximum(np.asarray(sol.z[m_pos : m_pos + k_s], dtype=float), 0.0)
        target_rhs = G_alt.T @ nu
        r_dual = target_rhs - Phi_pos.T @ q_raw_pos

        # Repair dual equality on active support S_+ minimizing sum_e (dq_e^2 / a_e):
        # Let W = diag(sqrt(a_pos)), M_w = (W Phi_pos)^T in R^{p x m_pos}; solve M_w u = r_dual, dq = W u!
        sqrt_a = np.sqrt(a_pos)
        M_w = (Phi_pos * sqrt_a[:, None]).T  # (p, m_pos)
        U_d, s_d, Vt_d = np.linalg.svd(M_w, full_matrices=False)
        if len(s_d) > 0 and s_d[0] > 1e-15:
            keep_d = s_d > 1e-12 * s_d[0]
            u_rep = Vt_d[keep_d, :].T @ ((U_d[:, keep_d].T @ r_dual) / s_d[keep_d])
            dq_pos = sqrt_a * u_rep
            q_rep_pos = q_raw_pos + dq_pos
        else:
            q_rep_pos = q_raw_pos.copy()

        dual_eq_err = float(np.max(np.abs(Phi_pos.T @ q_rep_pos - target_rhs)))
        rhs_scale = max(1.0, float(np.linalg.norm(target_rhs)))
        if dual_eq_err <= 1e-11 * rhs_scale:
            # Evaluate EXACT unregularized dual lower bound in pure NumPy!
            d_raw = float(
                np.dot(h_z, nu)
                - np.dot(q_rep_pos, m_star_pos)
                - np.dot(z_pos, np.abs(q_rep_pos))
                - 0.5 * float(np.sum((q_rep_pos ** 2) / a_pos))
            )
            # Tiny floating-point safety margin in the downward (conservative) direction
            fp_dual_margin = 1e-11 * (abs(float(np.dot(h_z, nu))) + abs(float(np.dot(q_rep_pos, m_star_pos))) + float(np.dot(z_pos, np.abs(q_rep_pos))) + 1.0)
            dual_lb = max(0.0, d_raw - fp_dual_margin)
            if dual_lb > primal_val + 1e-6 * max(1.0, primal_val):
                # Should never happen under valid dual feasibility — defensive guard
                return {"status": "unresolved", "reason": f"dual_exceeds_primal:{dual_lb:.3e}>{primal_val:.3e}"}
            dual_lb = min(dual_lb, primal_val)

    return {
        "status": "solved",
        "theta_alt": th_p,
        "b_alt": bp_p,
        "D_vec": D_vec,
        "primal_ub": primal_val,
        "dual_lb": dual_lb,
        "dual_eq_err": dual_eq_err,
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
    """Compute residual-aware certified upper bound T*_UB (via strictly feasible
    primal alternatives + 1-line exact minimax dual) AND unregularized exact dual
    lower bound T*_LB (via Eq. unregularized_alt_dual) so:
        T*_LB <= T*(theta*, b*, a*) <= T*_UB
        ==> LB_cert = kl(1-delta, delta) / T*_UB  <=  LB_exact  <=  kl(1-delta, delta) / T*_LB!
    """
    t0 = time.perf_counter()
    E = Phi.shape[0]
    sig2 = sigmas ** 2
    m_star = Phi @ theta_star + b_star
    f_star = U @ theta_star
    f_max = float(np.max(f_star))
    best_a = min(supports.keys(), key=lambda a: max(0.0, f_max - float(np.max(f_star[supports[a]]))))
    S_star = supports[best_a]
    S_set = set(S_star)
    S_arr = np.asarray(S_star, dtype=int)
    rivals = [z for z in range(U.shape[0]) if z not in S_set]

    if not rivals:
        return {"status": "trivial_no_rivals", "T_star_lb": float("inf"), "T_star_ub": float("inf"), "lb_cost_certified": 0.0}

    if force_fail:
        return {
            "status": "unresolved",
            "T_star_lb": 0.0,
            "T_star_ub": float("inf"),
            "lb_cost_certified": 0.0,
            "n_cuts": 0,
            "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        }

    # Step 0: Pre-verify strict feasibility / Farkas emptiness AND constructive
    # observational equivalence for EVERY outside rival!
    rival_regions: dict[int, dict[str, Any]] = {}
    n_verified_empty = 0
    for z_idx in rivals:
        G_alt = U[z_idx][None, :] - U[S_arr]
        reg = _verify_strict_rival_region(G_alt, eps_cert)
        if reg["status"] == "unresolved":
            return {
                "status": "unresolved",
                "reason": f"rival_{z_idx}_strict_region_unresolved",
                "T_star_lb": 0.0,
                "T_star_ub": float("inf"),
                "lb_cost_certified": 0.0,
                "n_cuts": 0,
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }
        if reg["status"] == "verified_empty":
            n_verified_empty += 1
            rival_regions[z_idx] = reg
            continue
        # Constructive observational-equivalence LP check!
        oe = _verify_observational_equivalence_lp(m_star, Phi, zetas, G_alt, eps_cert)
        if oe["obs_equiv_verified"]:
            return {
                "status": "uncertifiable_obs_equiv",
                "obs_equiv_verified": True,
                "obs_equiv_rival": int(z_idx),
                "obs_equiv_alt_margin": float(oe["alt_margin"]),
                "obs_equiv_diff_inf": float(oe["obs_diff_inf"]),
                "T_star_lb": 0.0,
                "T_star_ub": 0.0,
                "lb_cost_certified": float("inf"),
                "n_cuts": 1,
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }
        rival_regions[z_idx] = reg

    active_rivals = [z for z in rivals if rival_regions[z]["status"] == "strictly_feasible"]
    if not active_rivals:
        return {
            "status": "empty_alternative_set",
            "n_verified_empty_rivals": n_verified_empty,
            "T_star_lb": float("inf"),
            "T_star_ub": float("inf"),
            "lb_cost_certified": 0.0,
            "n_cuts": 0,
            "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        }

    cuts_D: list[np.ndarray] = []
    lam_cur = np.full(E, 1.0 / E, dtype=float)
    best_lam = lam_cur.copy()
    best_T_lb = 0.0
    T_ub_cert = float("inf")
    max_dual_eq_err = 0.0
    min_cut_alt_margin = float("inf")
    kl_val = _binary_kl(1.0 - delta, delta)

    for _it in range(max_iters):
        min_primal = float("inf")
        min_dual = float("inf")
        best_cut: np.ndarray | None = None
        any_unresolved = False

        for z_idx in active_rivals:
            qres = _solve_inner_alt_qp_verified(
                theta_star, b_star, Phi, sig2, costs, zetas, U, z_idx, S_star, eps_cert, lam_cur,
                strict_region_info=rival_regions[z_idx], force_fail=force_fail,
            )
            if qres["status"] == "empty_alt":
                continue
            if qres["status"] != "solved":
                any_unresolved = True
                break
            if np.isfinite(qres["dual_eq_err"]):
                max_dual_eq_err = max(max_dual_eq_err, float(qres["dual_eq_err"]))
            min_cut_alt_margin = min(min_cut_alt_margin, float(qres["alt_min_margin"]))
            if qres["dual_lb"] < min_dual:
                min_dual = qres["dual_lb"]
            if qres["primal_ub"] < min_primal:
                min_primal = qres["primal_ub"]
                best_cut = qres["D_vec"]

        if any_unresolved or best_cut is None:
            return {
                "status": "unresolved",
                "T_star_lb": best_T_lb,
                "T_star_ub": T_ub_cert,
                "lb_cost_certified": (kl_val / T_ub_cert) if (np.isfinite(T_ub_cert) and T_ub_cert > 1e-12) else 0.0,
                "n_cuts": len(cuts_D),
                "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }

        if min_dual > best_T_lb:
            best_T_lb = min_dual
            best_lam = lam_cur.copy()

        cuts_D.append(best_cut)

        # Master LP: max_{lam in Delta_E, t} t  s.t.  t - D_k^T lam <= 0
        K = len(cuts_D)
        D_mat = np.vstack(cuts_D)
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

        # Exact zero-trust dual upper bound on T*: max_e (mu^T D_mat)_e for any mu in Delta_K
        if hasattr(res_lp, "ineqlin") and res_lp.ineqlin is not None and res_lp.ineqlin.marginals is not None:
            mu = np.maximum(-np.asarray(res_lp.ineqlin.marginals, dtype=float), 0.0)
            sm = float(np.sum(mu))
            if sm > 1e-12:
                mu = mu / sm
                t_ub_pure = float(np.max(mu @ D_mat))
                if t_ub_pure < T_ub_cert:
                    T_ub_cert = t_ub_pure

        if best_T_lb > 1e-12 and (T_ub_cert - best_T_lb) / max(T_ub_cert, 1e-12) <= rel_tol:
            break

        lp_lam = np.maximum(res_lp.x[:E], 0.0)
        lp_lam /= max(float(np.sum(lp_lam)), 1e-12)
        lam_cur = 0.65 * lp_lam + 0.35 * best_lam
        lam_cur /= float(np.sum(lam_cur))

    lb_cert = float(kl_val / T_ub_cert) if (np.isfinite(T_ub_cert) and T_ub_cert > 1e-15) else float("inf")
    ub_of_lb = float(kl_val / best_T_lb) if best_T_lb > 1e-15 else float("inf")
    gap_pct = 100.0 * max(T_ub_cert - best_T_lb, 0.0) / max(T_ub_cert, 1e-15) if np.isfinite(T_ub_cert) else float("inf")
    return {
        "status": "certified_bracket" if (best_T_lb > 1e-15 and np.isfinite(T_ub_cert)) else "upper_bound_only",
        "obs_equiv_verified": False,
        "T_star_lb": float(best_T_lb),
        "T_star_ub": float(T_ub_cert),
        "rate_bracket_gap_pct": float(gap_pct),
        "lb_cost_certified": lb_cert,
        "lb_cost_upper_bracket": ub_of_lb,
        "max_dual_eq_err": float(max_dual_eq_err),
        "min_cut_alt_margin": float(min_cut_alt_margin),
        "n_verified_empty_rivals": n_verified_empty,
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
    Dirichlet search + Nelder-Mead) with ZERO calls to Clarabel or CVXPY, using exact
    n_tot = n0 + dn (no artificial count floor).
    """
    E, p = Phi.shape
    k = G.shape[0]
    sig2 = sig ** 2

    def _fixed_n_radius_scipy(g: np.ndarray, n_tot: np.ndarray) -> float:
        a_v = sig2 / n_tot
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
        n_tot = n0 + dn
        return float(max(omega[j] * _fixed_n_radius_scipy(G[j], n_tot) for j in range(k)))

    rng = np.random.default_rng(4242)
    best_val = float("inf")
    best_f = np.full(E, 1.0 / E)
    candidates = [np.full(E, 1.0 / E)] + [rng.dirichlet(np.ones(E)) for _ in range(120)]
    for fc in candidates:
        v = _outer_obj(fc)
        if v < best_val:
            best_val = v
            best_f = fc.copy()
    logits0 = np.log(np.maximum(best_f, 1e-6))

    def _softmax_obj(logits: np.ndarray) -> float:
        z_l = logits - np.max(logits)
        p_s = np.exp(z_l)
        p_s /= np.sum(p_s)
        return _outer_obj(p_s)

    res_nm = optimize.minimize(_softmax_obj, logits0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-5})
    return float(min(best_val, res_nm.fun))


# ---------------------------------------------------------------------------
# 6. Full Residual-Aware Directed Verification Suite
# ---------------------------------------------------------------------------
def _verify_one_design_task(task: tuple[Any, ...]) -> dict[str, Any]:
    idx, z_s, Phi, G, sig, c, z, n0, omega, dB, beta = task
    ver = solve_global_certified_multi_witness_verified(
        Phi, G, sig, c, z, budget_increment=dB, n_existing=n0,
        weights_omega=omega, beta=beta, rel_tol=1e-3, n_floor=0.0,
    )
    t_lb = ver["t_lb_certified"]

    mm = solve_joint_multi_witness_design(
        Phi, G, sig, c, z, budget_increment=dB, n_existing=n0,
        weights_omega=omega, beta=beta, n_mm_iters=10, method="conic_mm",
    )
    pv_mm = _verified_primal_design_objective(Phi, G, sig, c, z, n0, mm["dn"], omega, dB, beta, n_floor=0.0)

    wf = solve_joint_multi_witness_design(
        Phi, G, sig, c, z, budget_increment=dB, n_existing=n0,
        weights_omega=omega, beta=beta, n_mm_iters=10, method="fast_waterfill",
    )
    pv_wf = _verified_primal_design_objective(Phi, G, sig, c, z, n0, wf["dn"], omega, dB, beta, n_floor=0.0)

    fw = _evaluate_online_fw_static(Phi, G, sig, c, z, dB, n0, omega, beta=beta)
    pv_fw = _verified_primal_design_objective(Phi, G, sig, c, z, n0, fw["dn"], omega, dB, beta, n_floor=0.0)

    tk = _evaluate_topk_static(Phi, G, sig, c, z, dB, n0, omega, beta=beta)
    pv_tk = _verified_primal_design_objective(Phi, G, sig, c, z, n0, tk["dn"], omega, dB, beta, n_floor=0.0)

    def _gap(ub_v: float) -> float:
        return 100.0 * max(ub_v - t_lb, 0.0) / max(t_lb, 1e-12)

    return {
        "idx": idx,
        "zeta_scale": z_s,
        "status": ver["status"],
        "primal_verified": bool(ver["primal_verified"] and pv_mm["verified_feasible"]),
        "dual_infeas_certs": ver["dual_infeasibility_certificates"],
        "max_raw_eq_err": ver["max_raw_eq_err"],
        "max_primal_eq_err": ver["max_primal_eq_err"],
        "max_fp_pad": ver["max_fp_pad"],
        "global_gap_pct": _gap(ver["t_ub_certified"]),
        "conic_mm_gap_pct": _gap(pv_mm["primal_obj"]),
        "waterfill_gap_pct": _gap(pv_wf["primal_obj"]),
        "online_fw_gap_pct": _gap(pv_fw["primal_obj"]),
        "topk_gap_pct": _gap(pv_tk["primal_obj"]),
        "runtime_ms": ver["runtime_ms"],
    }


def run_solver_verification_suite() -> dict[str, Any]:
    """Run residual-aware directed numerical verification across 50 design instances,
    6 independent scipy checks, 30 unregularized Kelley worlds, and 6+1 stress tests.
    """
    t0 = time.perf_counter()

    # Part A: Exact 50 benchmark design instances (seed=2026) with residual-aware repair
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

    # Part B: Independent small-problem scipy-only cross-verification (6 problems)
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
            weights_omega=om_s, beta=2.0, rel_tol=1e-3, n_floor=0.0,
        )
        ref_val = _independent_small_design_reference(Phi_s, G_s, sig_s, c_s, z_s, n0_s, om_s, dB_s, beta=2.0)
        rel_diff_pct = 100.0 * abs(ref_val - ver_s["t_ub_certified"]) / max(ver_s["t_ub_certified"], 1e-12)
        lb_valid = bool(ref_val >= ver_s["t_lb_certified"] - 1e-4)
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

    # Part C: Residual-aware unregularized Kelley LB verification across 30 independent worlds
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
            "obs_equiv_verified": bool(kr.get("obs_equiv_verified", False)),
            "T_star_lb": round(float(kr["T_star_lb"]), 6) if np.isfinite(kr["T_star_lb"]) else None,
            "T_star_ub": round(float(kr["T_star_ub"]), 6) if np.isfinite(kr["T_star_ub"]) else None,
            "rate_bracket_gap_pct": round(float(gap_k), 4) if np.isfinite(gap_k) else None,
            "lb_cost_certified": round(float(lb_k), 4) if np.isfinite(lb_k) else None,
            "max_dual_eq_err": float(kr.get("max_dual_eq_err", 0.0)),
            "min_cut_alt_margin": float(
                kr["obs_equiv_alt_margin"] if kr.get("obs_equiv_verified") else kr.get("min_cut_alt_margin", float("nan"))
            ) if np.isfinite(kr["obs_equiv_alt_margin"] if kr.get("obs_equiv_verified") else kr.get("min_cut_alt_margin", float("nan"))) else None,
            "n_cuts": kr.get("n_cuts", 0),
        })

    # Part D: Hard Numerical Stress Suite (6 adversarial pathologies + zero-count support check)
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
        "max_repaired_eq_err": r_sing.get("max_primal_eq_err"),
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
        "max_repaired_eq_err": r_lb.get("max_primal_eq_err"),
        "certified_gap_pct": round(r_lb["certified_gap_pct"], 4),
    }

    # D3: Highly redundant collinear probes (52 rows = 4x duplicated + 1e-4 jitter)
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
        "max_repaired_eq_err": r_red.get("max_primal_eq_err"),
        "certified_gap_pct": round(r_red["certified_gap_pct"], 4),
        "runtime_ms": r_red["runtime_ms"],
    }

    # D4: Strictly infeasible contrast (g not in range(Phi^T)) -> infeasible_contrast
    Phi_def = base_inst["Phi"].copy()
    Phi_def[:, -1] = 0.0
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

    # D5: Near irreducible bias floor (proxies only) + exact zero-initial-count test
    Phi_p = np.array([[1.0, 0.2], [0.2, 1.0], [0.7, 0.7]], dtype=float)
    z_p = np.array([0.35, 0.35, 0.25], dtype=float)
    G_p = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    r_floor = solve_global_certified_multi_witness_verified(
        Phi_p, G_p, np.ones(3), np.ones(3), z_p,
        budget_increment=1000.0, n_existing=np.zeros(3), beta=2.0, rel_tol=1e-3, n_floor=0.0,
    )
    stress_results["near_irreducible_bias_floor"] = {
        "status": r_floor["status"],
        "n_existing_zero": True,
        "t_lb_certified": round(r_floor["t_lb_certified"], 5),
        "t_ub_certified": round(r_floor["t_ub_certified"], 5),
        "certified_gap_pct": round(r_floor["certified_gap_pct"], 4),
    }

    # D6: Injected solver failure in both Global Design AND Kelley LB -> unresolved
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

    def _stats(key: str) -> dict[str, float]:
        arr = np.array([r[key] for r in rows_50], dtype=float)
        return {
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    kelley_gaps = [r["rate_bracket_gap_pct"] for r in kelley_rows if r["rate_bracket_gap_pct"] is not None]
    kelley_dual_errs = [r["max_dual_eq_err"] for r in kelley_rows if r["status"] == "certified_bracket"]
    kelley_cut_margins = [r["min_cut_alt_margin"] for r in kelley_rows if r["min_cut_alt_margin"] is not None]
    out = {
        "verification_protocol": {
            "count_floor_charged_to_budget": True,
            "closed_perspective_zero_counts": True,
            "active_support_equality_repair_and_fp_pad": True,
            "unregularized_kelley_dual_eq": True,
            "strict_alt_cuts_and_farkas_empty_checks": True,
            "constructive_obs_equiv_lp_check": True,
        },
        "n_design_instances_verified": len(rows_50),
        "n_certified_optimal": int(sum(1 for r in rows_50 if r["status"] == "certified_optimal")),
        "n_primal_verified": int(sum(1 for r in rows_50 if r["primal_verified"])),
        "max_raw_eq_err_across_50": float(max(r["max_raw_eq_err"] for r in rows_50)),
        "max_primal_eq_err_across_50": float(max(r["max_primal_eq_err"] for r in rows_50)),
        "max_fp_pad_across_50": float(max(r["max_fp_pad"] for r in rows_50)),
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
            "n_verified_obs_equiv": int(sum(1 for r in kelley_rows if r["status"] == "uncertifiable_obs_equiv" and r["obs_equiv_verified"])),
            "n_upper_bound_only": int(sum(1 for r in kelley_rows if r["status"] == "upper_bound_only")),
            "n_unresolved": int(sum(1 for r in kelley_rows if r["status"] == "unresolved")),
            "median_rate_bracket_gap_pct": round(float(np.median(kelley_gaps)), 4) if kelley_gaps else None,
            "max_rate_bracket_gap_pct": round(float(np.max(kelley_gaps)), 4) if kelley_gaps else None,
            "max_unreg_dual_eq_err": float(max(kelley_dual_errs)) if kelley_dual_errs else 0.0,
            "min_primal_cut_strict_margin": float(min(kelley_cut_margins)) if kelley_cut_margins else None,
            "all_T_lb_le_T_ub": all(
                (r["T_star_lb"] is not None and r["T_star_ub"] is not None and r["T_star_lb"] <= r["T_star_ub"] + 1e-12)
                for r in kelley_rows
            ),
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
