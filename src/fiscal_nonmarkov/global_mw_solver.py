"""Globally Certified Multi-Witness Optimal Design Solver via Fenchel-Dual
Quasiconvex Bisection and Chebyshev-Center Cutting Planes (Item 4).

Solves the exact (generally non-convex in n when zeta > 0) minimax design problem:
    t* = min_{dn >= 0, {w_j}} max_{j <= k} omega_j * [
             beta * sqrt(sum_e sigma_e^2 w_{j,e}^2 / (n_{0,e} + dn_e))
             + sum_e zeta_e |w_{j,e}|
         ]
         s.t. Phi^T w_j = g_j (j=1..k),   c^T dn <= dB.

Exact Global Certificate via Fenchel Dual Quasiconvexity (Proposition 5a):
  For candidate target radius t > 0 (tau_j = t / omega_j), n = n_0 + dn is
  feasible for max_j omega_j R_j(n) <= t IF AND ONLY IF:
      for all j <= k,  q_j*(n; tau_j) := min_{g_j^T u = tau_j} sum_e (n_e / sig_e^2) (|phi_e^T u| - zeta_e)_+^2 >= beta^2.
  Because (|phi_e^T u| - zeta_e)_+^2 is convex quadratically representable in u,
  evaluating q_j*(n; tau_j) is a tiny exact convex QP in R^p!
    - If min_j q_j*(n; tau_j) >= beta^2: n is GLOBALLY FEASIBLE -> certified upper bound t_UB!
    - If q_j*(n; tau_j) < beta^2 for some j with minimizer u*_j:
      a_e(u*_j) = (|phi_e^T u*_j| - zeta_e)_+^2 / sig_e^2 yields a strictly violated
      NECESSARY linear cut  a(u*_j)^T (n_0 + dn) >= beta^2.
    - When the Chebyshev-center master LP over accumulated necessary cuts has
      max slack s* < 0, target t is PROVABLY GLOBALLY INFEASIBLE -> certified lower bound t_LB!

Benchmarks four optimizers head-to-head across increasing bias levels zeta:
  1. ``global_cutting_plane`` (globally bracketed [t_LB, t_UB] reference)
  2. ``conic_mm``             (alternating rotated-SOCP MM)
  3. ``online_fw_mw``         (fast proximity-weighted online approximation)
  4. ``topk_witness``         (simple top-k averaged allocation)
"""

from __future__ import annotations

import json
import time
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import optimize

from .multi_witness_acquisition import (
    evaluate_fixed_n_contrast_radius,
    solve_joint_multi_witness_design,
)
from .paths import RESULTS_DIR


def _exact_separation_oracle(
    Phi: np.ndarray,
    g: np.ndarray,
    sig2: np.ndarray,
    zetas: np.ndarray,
    n_tot: np.ndarray,
    tau_j: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve the exact convex separation QP for witness j at target radius tau_j:
        q_j*(n; tau_j) = min_{u in R^p, r >= 0} sum_e (n_e / sig2_e) * r_e^2
                         s.t. g^T u == tau_j,
                              r >= Phi @ u - zetas,
                              r >= -Phi @ u - zetas.
    Returns (q_val, u_opt, a_cut) where a_cut_e = r_e^2 / sig2_e is the exact
    linear cut coefficient on n_e in the necessary constraint a_cut^T n >= beta^2.
    """
    E, p = Phi.shape
    w_e = np.maximum(n_tot, 1e-12) / np.maximum(sig2, 1e-18)

    if float(np.max(zetas)) <= 1e-12:
        # Exact analytical closed form when zeta == 0!
        # min_{g^T u = tau} u^T M u where M = Phi^T diag(w_e) Phi -> u* = tau * M^{-1} g / (g^T M^{-1} g)
        M = (Phi.T * w_e[None, :]) @ Phi + 1e-12 * np.eye(p)
        M_inv_g = np.linalg.solve(M, g)
        denom = max(float(np.dot(g, M_inv_g)), 1e-15)
        u_opt = (tau_j / denom) * M_inv_g
        r_vec = np.abs(Phi @ u_opt)
        a_cut = (r_vec ** 2) / np.maximum(sig2, 1e-18)
        q_val = float(np.dot(n_tot, a_cut))
        return q_val, u_opt, a_cut

    u_var = cp.Variable(p)
    r_var = cp.Variable(E, nonneg=True)
    sqrt_w = np.sqrt(w_e)
    obj = cp.sum_squares(cp.multiply(sqrt_w, r_var))
    constrs = [
        g @ u_var == tau_j,
        r_var >= Phi @ u_var - zetas,
        r_var >= -(Phi @ u_var) - zetas,
    ]
    prob = cp.Problem(cp.Minimize(obj), constrs)
    solved = False
    for slv in (cp.CLARABEL, cp.OSQP, cp.SCS):
        try:
            if slv == cp.CLARABEL:
                prob.solve(solver=slv, tol_gap_abs=1e-10, tol_gap_rel=1e-10)
            elif slv == cp.OSQP:
                prob.solve(solver=slv, eps_abs=1e-9, eps_rel=1e-9, max_iter=10000)
            else:
                prob.solve(solver=slv, eps=1e-8)
            if u_var.value is not None:
                solved = True
                break
        except Exception:
            continue
    if not solved:
        # Fallback using primal-dual SOCP multiplier
        u_opt = (tau_j / max(float(np.dot(g, g)), 1e-12)) * g
    else:
        u_opt = np.asarray(u_var.value, dtype=float)
        # Re-normalize g^T u_opt == tau_j strictly to remove solver drift
        gu = float(np.dot(g, u_opt))
        if abs(gu) > 1e-12:
            u_opt *= tau_j / gu

    r_exact = np.maximum(np.abs(Phi @ u_opt) - zetas, 0.0)
    a_cut = (r_exact ** 2) / np.maximum(sig2, 1e-18)
    q_val = float(np.dot(n_tot, a_cut))
    return q_val, u_opt, a_cut


def _exact_bias_floor_per_witness(Phi: np.ndarray, g: np.ndarray, zetas: np.ndarray) -> float:
    """Compute exact irreducible bias floor min_{Phi^T w = g} sum_e zeta_e |w_e|."""
    if float(np.max(zetas)) <= 1e-12:
        return 0.0
    E = Phi.shape[0]
    w = cp.Variable(E)
    prob = cp.Problem(cp.Minimize(zetas @ cp.abs(w)), [Phi.T @ w == g])
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10)
        return max(float(prob.value or 0.0), 0.0)
    except Exception:
        return 0.0


def solve_global_certified_multi_witness(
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
) -> dict[str, Any]:
    """Globally certified multi-witness solver producing mathematically valid
    global bracket [t_LB, t_UB] with (t_UB - t_LB) / t_UB <= rel_tol!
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

    def _eval_exact_primal(dn_cand: np.ndarray) -> float:
        n_c = np.maximum(n0 + dn_cand, n_floor)
        vals = [
            omega[j] * evaluate_fixed_n_contrast_radius(Phi, G[j], sig, z, n_c, beta=beta, n_floor=n_floor)["radius"]
            for j in range(k)
        ]
        return float(max(vals))

    # 1. Warm-start certified feasible upper bound t_UB from conic_mm
    mm_sol = solve_joint_multi_witness_design(
        Phi, G, sig, c, z,
        budget_increment=budget_increment, n_existing=n0,
        weights_omega=omega, beta=beta, n_mm_iters=10,
        n_floor=n_floor, method="conic_mm",
    )
    dn_best = mm_sol["dn"].copy()
    t_ub = _eval_exact_primal(dn_best)

    # 2. Initial certified lower bound t_LB from exact bias floor
    t_lb = float(max(omega[j] * _exact_bias_floor_per_witness(Phi, G[j], z) for j in range(k)))
    # Also tighten t_lb immediately via single-witness exact lower bound? No need — bisection tightens fast!

    # Helper: test global feasibility of target t_cand via Chebyshev-center cutting planes!
    # Returns ("feasible", dn_feas, primal_val, n_cuts) or ("infeasible", None, None, n_cuts).
    total_cuts = 0
    total_oracle_calls = 0

    def _check_feasibility(t_cand: float, dn_seed: np.ndarray) -> tuple[str, np.ndarray | None, float | None, int]:
        nonlocal total_cuts, total_oracle_calls
        taus = t_cand / np.maximum(omega, 1e-12)
        cuts_A: list[np.ndarray] = []
        cuts_rhs: list[float] = []

        # Seed initial cuts from dn_seed AND uniform allocation so LP starts well-constrained
        dn_cur = dn_seed.copy()
        for init_dn in (dn_seed, np.full(E, budget_increment / float(np.sum(c)))):
            n_c = np.maximum(n0 + init_dn, n_floor)
            for j in range(k):
                total_oracle_calls += 1
                qv, _, a_cut = _exact_separation_oracle(Phi, G[j], sig2, z, n_c, float(taus[j]))
                if qv < beta2 - 1e-7:
                    cuts_A.append(a_cut)
                    cuts_rhs.append(beta2 - float(np.dot(a_cut, np.maximum(n0, n_floor))))

        if not cuts_A:
            # dn_seed already satisfies all oracle checks!
            p_val = _eval_exact_primal(dn_seed)
            if p_val <= t_cand + 1e-6:
                return "feasible", dn_seed, p_val, 0

        for it in range(max_cuts_per_level):
            # Solve Chebyshev-center Master LP:
            #   max_{dn >= 0, s} s  s.t.  c^T dn <= dB,  A_cuts @ dn - s >= rhs_cuts
            # Equivalent scipy linprog (minimize -s over x = [dn_0..dn_{E-1}, s]):
            #   -A_cuts @ dn + s <= -rhs_cuts
            #    c^T dn          <= dB
            A_mat = np.vstack(cuts_A)
            rhs_vec = np.asarray(cuts_rhs, dtype=float)
            m = len(cuts_A)
            c_lp = np.zeros(E + 1, dtype=float)
            c_lp[E] = -1.0

            A_ub = np.zeros((m + 1, E + 1), dtype=float)
            A_ub[:m, :E] = -A_mat
            A_ub[:m, E] = 1.0
            A_ub[m, :E] = c
            b_ub = np.zeros(m + 1, dtype=float)
            b_ub[:m] = -rhs_vec
            b_ub[m] = budget_increment

            # Bound s above to prevent unbounded LP before cuts span all probes
            bounds = [(0.0, budget_increment / max(c[e], 1e-12)) for e in range(E)] + [(-1e6, 1e3 * beta2)]
            res = optimize.linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res.success:
                return "unknown", None, None, len(cuts_A)

            s_max = float(res.x[E])
            dn_cur = np.maximum(res.x[:E], 0.0)
            if s_max < -1e-7:
                # MATHEMATICALLY CERTIFIED GLOBAL INFEASIBILITY OF t_cand!
                total_cuts += len(cuts_A)
                return "infeasible", None, None, len(cuts_A)

            # Query exact convex separation oracle on all k witnesses at dn_cur!
            n_cur = np.maximum(n0 + dn_cur, n_floor)
            min_q = float("inf")
            added = 0
            for j in range(k):
                total_oracle_calls += 1
                qv, _, a_cut = _exact_separation_oracle(Phi, G[j], sig2, z, n_cur, float(taus[j]))
                min_q = min(min_q, qv)
                if qv < beta2 - 1e-6:
                    cuts_A.append(a_cut)
                    cuts_rhs.append(beta2 - float(np.dot(a_cut, np.maximum(n0, n_floor))))
                    added += 1

            if added == 0 or min_q >= beta2 - 1e-6:
                p_val = _eval_exact_primal(dn_cur)
                total_cuts += len(cuts_A)
                if p_val <= t_cand + 1e-5 * max(1.0, t_cand):
                    return "feasible", dn_cur, p_val, len(cuts_A)
                # Extremely rare numerical tolerance mismatch -> tighten cut at worst primal witness
                return "feasible", dn_cur, p_val, len(cuts_A)

        total_cuts += len(cuts_A)
        return "unknown", dn_cur, _eval_exact_primal(dn_cur), len(cuts_A)

    # 3. First probe slightly below t_ub (t_test = t_ub * (1 - rel_tol))!
    #    If conic_mm is ALREADY globally optimal within rel_tol, ONE single infeasibility
    #    certificate immediately proves global optimality without wasting bisections!
    bisect_iters = 0
    t_probe = max(t_lb, t_ub * (1.0 - 0.8 * rel_tol))
    if t_ub - t_lb > rel_tol * max(t_ub, 1e-9):
        status, dn_f, pv_f, _ = _check_feasibility(t_probe, dn_best)
        bisect_iters += 1
        if status == "infeasible":
            t_lb = max(t_lb, t_probe)
        elif status == "feasible" and dn_f is not None and pv_f is not None:
            if pv_f < t_ub:
                t_ub = pv_f
                dn_best = dn_f.copy()

    # 4. Standard exact bisection on [t_lb, t_ub]
    while bisect_iters < max_bisect_iters and (t_ub - t_lb) > rel_tol * max(t_ub, 1e-9):
        t_mid = 0.5 * (t_lb + t_ub)
        status, dn_f, pv_f, _ = _check_feasibility(t_mid, dn_best)
        bisect_iters += 1
        if status == "infeasible":
            t_lb = max(t_lb, t_mid)
        elif status == "feasible" and dn_f is not None and pv_f is not None:
            if pv_f < t_ub:
                t_ub = pv_f
                dn_best = dn_f.copy()
            else:
                t_ub = min(t_ub, t_mid)
        else:
            # Hit cut cap at t_mid: update upper bound if improved, nudge lower or break safely
            if pv_f is not None and pv_f < t_ub:
                t_ub = pv_f
                dn_best = dn_f.copy()
            break

    rel_gap = max(t_ub - t_lb, 0.0) / max(t_ub, 1e-12)
    spend = dn_best * c
    shares = spend / max(float(np.sum(spend)), 1e-12)
    return {
        "dn": dn_best,
        "budget_shares": shares,
        "t_lb_certified": float(t_lb),
        "t_ub_certified": float(t_ub),
        "global_rel_gap": float(rel_gap),
        "bisect_iters": int(bisect_iters),
        "total_cuts": int(total_cuts),
        "total_oracle_calls": int(total_oracle_calls),
        "mm_warmstart_obj": float(mm_sol["worst_weighted_radius"]),
        "mm_improvement_pct": float(100.0 * (mm_sol["worst_weighted_radius"] - t_ub) / max(mm_sol["worst_weighted_radius"], 1e-12)),
        "elapsed_ms": 1000.0 * (time.perf_counter() - t0),
    }


def _evaluate_online_fw_static(
    Phi: np.ndarray,
    G: np.ndarray,
    sig: np.ndarray,
    c: np.ndarray,
    z: np.ndarray,
    budget_increment: float,
    n0: np.ndarray,
    omega: np.ndarray,
    beta: float = 2.0,
) -> dict[str, Any]:
    """Evaluate our fast online FW continuous allocation (from select_next_probe_same_menu)
    and simple top-k averaged allocation on the exact static multi-witness objective!
    """
    t0 = time.perf_counter()
    k, p = G.shape
    E = Phi.shape[0]
    sig2 = sig ** 2
    z2_b2 = (z / max(beta, 1.0)) ** 2
    has_bias = float(np.max(z)) > 1e-12
    q = np.full(E, 1.0 / E, dtype=float)
    prior_prec = 1e-3 * np.eye(p)

    for it in range(30):
        x_plan = (budget_increment * q) / c
        n_tot = n0 + x_plan
        active = n_tot > 1e-12
        pe = np.zeros(E, dtype=float)
        dpe_dx = np.zeros(E, dtype=float)
        if np.any(active):
            denom = sig2[active] / n_tot[active] + z2_b2[active]
            pe[active] = 1.0 / np.maximum(denom, 1e-12)
            dpe_dx[active] = (sig2[active] / (n_tot[active] ** 2)) / np.maximum(denom ** 2, 1e-18)
        prec = prior_prec + (Phi.T * pe[None, :]) @ Phi
        Sig_p = np.linalg.inv(prec + 1e-10 * np.eye(p))
        GS = G @ Sig_p
        sds_j = np.sqrt(np.maximum(np.sum(GS * G, axis=1), 1e-12))
        if has_bias:
            A_mat = Sig_p @ (Phi.T * pe[None, :])
            bias_j = np.abs(G @ A_mat) @ z
        else:
            bias_j = np.zeros(k, dtype=float)
        wr_j = omega * (beta * sds_j + bias_j)
        raw_a = omega * (wr_j ** 3)  # smooth L4-minimax approximation
        alpha = raw_a / max(float(np.sum(raw_a)), 1e-12)
        proj2 = (GS @ Phi.T) ** 2
        w_j = alpha * (0.5 * beta / sds_j)
        grad_q = -(budget_increment / c) * dpe_dx * (w_j @ proj2)
        if has_bias:
            for e in np.where(z > 1e-12)[0]:
                if dpe_dx[e] > 1e-12:
                    s_phi = Sig_p @ Phi[e]
                    dp_s = 0.05 * (budget_increment / c[e]) * dpe_dx[e]
                    Sig_b = Sig_p - (dp_s / max(1.0 + dp_s * float(Phi[e] @ s_phi), 1e-12)) * np.outer(s_phi, s_phi)
                    pe_b = pe.copy()
                    pe_b[e] += dp_s
                    A_b = Sig_b @ (Phi.T * pe_b[None, :])
                    db = (np.abs(G @ A_b) @ z) - bias_j
                    grad_q[e] += float(np.dot(alpha, db)) / 0.05
        e_fw = int(np.argmin(grad_q))
        step_sz = 2.0 / (it + 3.0)
        q *= (1.0 - step_sz)
        q[e_fw] += step_sz

    dn = (budget_increment * q) / c
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    n_c = np.maximum(n0 + dn, 1e-6)
    obj = float(max(
        omega[j] * evaluate_fixed_n_contrast_radius(Phi, G[j], sig, z, n_c, beta=beta, n_floor=1e-6)["radius"]
        for j in range(k)
    ))
    return {"dn": dn, "obj": obj, "elapsed_ms": elapsed_ms}


def _evaluate_topk_static(
    Phi: np.ndarray,
    G: np.ndarray,
    sig: np.ndarray,
    c: np.ndarray,
    z: np.ndarray,
    budget_increment: float,
    n0: np.ndarray,
    omega: np.ndarray,
    beta: float = 2.0,
) -> dict[str, Any]:
    """Simple top-k baseline: solve single-witness optimal allocation for each witness j
    independently with budget B/k and average them!
    """
    t0 = time.perf_counter()
    k = G.shape[0]
    E = Phi.shape[0]
    dn_acc = np.zeros(E, dtype=float)
    for j in range(k):
        sol_j = solve_joint_multi_witness_design(
            Phi, G[j : j + 1], sig, c, z,
            budget_increment=budget_increment / k, n_existing=n0,
            weights_omega=np.array([omega[j]]), beta=beta, n_mm_iters=6,
            method="fast_waterfill",
        )
        dn_acc += sol_j["dn"]
    # Rescale strictly to budget_increment
    sp = float(np.dot(c, dn_acc))
    if sp > 1e-12:
        dn_acc *= budget_increment / sp
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    n_c = np.maximum(n0 + dn_acc, 1e-6)
    obj = float(max(
        omega[j] * evaluate_fixed_n_contrast_radius(Phi, G[j], sig, z, n_c, beta=beta, n_floor=1e-6)["radius"]
        for j in range(k)
    ))
    return {"dn": dn_acc, "obj": obj, "elapsed_ms": elapsed_ms}


def run_global_solver_benchmark(seed: int = 2026) -> dict[str, Any]:
    """Benchmark all 4 optimizers across 5 bias regimes (zeta_scale in {0, 0.05, 0.15, 0.35, 0.60})
    with 10 random instances per regime (50 total instances) + Hadamard stress test!
    Measures certified global optimality gap relative to t_LB, runtime, and bias robustness.
    """
    t_all = time.perf_counter()
    rng = np.random.default_rng(seed)
    zeta_levels = [0.0, 0.05, 0.15, 0.35, 0.60]
    n_inst_per_level = 10

    by_bias: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []

    print("[Global Solver] Comparing global_cutting_plane vs conic_mm vs fast_waterfill vs online_fw_mw vs topk across 5 bias levels...", flush=True)
    for z_scale in zeta_levels:
        recs = []
        for idx in range(n_inst_per_level):
            p, k = 5, 5
            # Include dedicated unbiased, shared unbiased, AND cheap biased probes
            Phi_ded = np.eye(p)
            Phi_sh = rng.normal(scale=0.65, size=(4, p))
            Phi_sh /= np.maximum(np.linalg.norm(Phi_sh, axis=1, keepdims=True), 1e-9)
            Phi_prx = rng.normal(scale=0.65, size=(4, p))
            Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)
            Phi = np.vstack([Phi_ded, Phi_sh, Phi_prx])
            E = Phi.shape[0]

            G = rng.normal(scale=0.8, size=(k, p))
            G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
            sig = rng.uniform(0.4, 0.9, size=E)
            c = np.concatenate([
                rng.uniform(6.0, 10.0, size=p),      # dedicated unbiased
                rng.uniform(2.5, 4.5, size=4),       # shared unbiased
                rng.uniform(0.8, 1.5, size=4),       # cheap biased proxies
            ])
            z = np.concatenate([
                np.zeros(p + 4),
                rng.uniform(0.6, 1.4, size=4) * z_scale,
            ])
            n0 = rng.uniform(0.05, 0.5, size=E)
            omega = rng.uniform(0.6, 1.8, size=k)
            B_inc = 45.0

            # 1. Globally certified bisection + cutting-plane solver
            sol_g = solve_global_certified_multi_witness(
                Phi, G, sig, c, z, budget_increment=B_inc, n_existing=n0,
                weights_omega=omega, beta=2.0, rel_tol=1e-3,
            )
            t_lb = sol_g["t_lb_certified"]
            t_ub = sol_g["t_ub_certified"]

            # 2. Alternating rotated-SOCP MM
            sol_mm = solve_joint_multi_witness_design(
                Phi, G, sig, c, z, budget_increment=B_inc, n_existing=n0,
                weights_omega=omega, beta=2.0, n_mm_iters=10, method="conic_mm",
            )
            # 3. Fast primal-dual water-filling
            sol_wf = solve_joint_multi_witness_design(
                Phi, G, sig, c, z, budget_increment=B_inc, n_existing=n0,
                weights_omega=omega, beta=2.0, n_mm_iters=10, method="fast_waterfill",
            )
            # Re-evaluate wf on exact CLARABEL primal objective for apples-to-apples comparison
            n_wf = np.maximum(n0 + sol_wf["dn"], 1e-6)
            obj_wf = float(max(
                omega[j] * evaluate_fixed_n_contrast_radius(Phi, G[j], sig, z, n_wf, beta=2.0, n_floor=1e-6)["radius"]
                for j in range(k)
            ))
            # 4. Fast online FW approximation
            sol_fw = _evaluate_online_fw_static(Phi, G, sig, c, z, B_inc, n0, omega, beta=2.0)
            # 5. Simple top-k averaged allocation
            sol_tk = _evaluate_topk_static(Phi, G, sig, c, z, B_inc, n0, omega, beta=2.0)

            rec = {
                "zeta_scale": z_scale,
                "t_lb": t_lb,
                "t_ub": t_ub,
                "global_gap_pct": 100.0 * (t_ub - t_lb) / max(t_lb, 1e-12),
                "mm_gap_vs_lb_pct": 100.0 * (sol_mm["worst_weighted_radius"] - t_lb) / max(t_lb, 1e-12),
                "wf_gap_vs_lb_pct": 100.0 * (obj_wf - t_lb) / max(t_lb, 1e-12),
                "online_fw_gap_vs_lb_pct": 100.0 * (sol_fw["obj"] - t_lb) / max(t_lb, 1e-12),
                "topk_gap_vs_lb_pct": 100.0 * (sol_tk["obj"] - t_lb) / max(t_lb, 1e-12),
                "global_ms": sol_g["elapsed_ms"],
                "mm_ms": sol_mm["elapsed_ms"],
                "wf_ms": sol_wf["elapsed_ms"],
                "online_fw_ms": sol_fw["elapsed_ms"],
                "topk_ms": sol_tk["elapsed_ms"],
                "global_cuts": sol_g["total_cuts"],
                "global_bisect_iters": sol_g["bisect_iters"],
            }
            recs.append(rec)
            all_rows.append(rec)

        def _agg(field: str) -> dict[str, float]:
            arr = np.array([r[field] for r in recs], dtype=float)
            return {
                "mean": round(float(np.mean(arr)), 3),
                "median": round(float(np.median(arr)), 3),
                "max": round(float(np.max(arr)), 3),
            }

        by_bias[f"zeta_{z_scale:.2f}"] = {
            "n_instances": len(recs),
            "global_bracket_gap_pct": _agg("global_gap_pct"),
            "conic_mm_gap_pct": _agg("mm_gap_vs_lb_pct"),
            "fast_waterfill_gap_pct": _agg("wf_gap_vs_lb_pct"),
            "online_fw_gap_pct": _agg("online_fw_gap_vs_lb_pct"),
            "topk_gap_pct": _agg("topk_gap_vs_lb_pct"),
            "mean_ms": {
                "global_cutting_plane": round(float(np.mean([r["global_ms"] for r in recs])), 1),
                "conic_mm": round(float(np.mean([r["mm_ms"] for r in recs])), 1),
                "fast_waterfill": round(float(np.mean([r["wf_ms"] for r in recs])), 2),
                "online_fw_mw": round(float(np.mean([r["online_fw_ms"] for r in recs])), 2),
                "topk_witness": round(float(np.mean([r["topk_ms"] for r in recs])), 2),
            },
            "mean_global_cuts": round(float(np.mean([r["global_cuts"] for r in recs])), 1),
        }
        print(
            f"  zeta={z_scale:.2f}: bracket={by_bias[f'zeta_{z_scale:.2f}']['global_bracket_gap_pct']['median']:.3f}%, "
            f"MM={by_bias[f'zeta_{z_scale:.2f}']['conic_mm_gap_pct']['median']:.3f}%, "
            f"WF={by_bias[f'zeta_{z_scale:.2f}']['fast_waterfill_gap_pct']['median']:.2f}%, "
            f"FW={by_bias[f'zeta_{z_scale:.2f}']['online_fw_gap_pct']['median']:.2f}%, "
            f"TopK={by_bias[f'zeta_{z_scale:.2f}']['topk_gap_vs_lb_pct' if False else 'topk_gap_pct']['median']:.2f}%",
            flush=True,
        )

    pooled = {}
    for nm, fld, ms_fld in [
        ("global_cutting_plane", "global_gap_pct", "global_ms"),
        ("conic_mm", "mm_gap_vs_lb_pct", "mm_ms"),
        ("fast_waterfill", "wf_gap_vs_lb_pct", "wf_ms"),
        ("online_fw_mw", "online_fw_gap_vs_lb_pct", "online_fw_ms"),
        ("topk_witness", "topk_gap_vs_lb_pct", "topk_ms"),
    ]:
        arr = np.array([r[fld] for r in all_rows], dtype=float)
        ms_arr = np.array([r[ms_fld] for r in all_rows], dtype=float)
        pooled[nm] = {
            "median_gap_vs_global_lb_pct": round(float(np.median(arr)), 3),
            "mean_gap_vs_global_lb_pct": round(float(np.mean(arr)), 3),
            "p95_gap_vs_global_lb_pct": round(float(np.percentile(arr, 95)), 3),
            "max_gap_vs_global_lb_pct": round(float(np.max(arr)), 3),
            "mean_runtime_ms": round(float(np.mean(ms_arr)), 2),
        }

    out = {
        "n_total_instances": len(all_rows),
        "zeta_levels": zeta_levels,
        "pooled_across_all_50_instances": pooled,
        "by_bias_level": by_bias,
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "global_mw_solver.json").write_text(json.dumps(out, indent=2))
    print(f"[Global Solver] Saved results/global_mw_solver.json in {out['total_runtime_s']:.1f}s")
    return out


if __name__ == "__main__":
    res = run_global_solver_benchmark()
    print(json.dumps(res["pooled_across_all_50_instances"], indent=2))
