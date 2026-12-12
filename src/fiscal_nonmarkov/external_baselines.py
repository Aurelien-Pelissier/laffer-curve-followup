"""External Algorithmic Baselines from Optimal Experimental Design and Linear
Best-Arm Identification / Robust Pure Exploration (Item 6).

Adapts four established literature baselines cleanly to the overlapping-DAG
decision problem, all evaluated on the EXACT SAME evidence menu, unit costs,
deterministic bias envelopes, and rigorous ``anytime_sn`` stopping certificate:

  1. ``g_optimal_design``    : Kiefer-Wolfowitz cost-weighted G-optimal experimental
                               design minimizing worst-case prediction variance
                               max_{z in Z} u_z^T V(n)^{-1} u_z over terminal outcomes.
  2. ``xy_transductive_bai`` : Transductive linear-bandit XY-allocation (Soare et al.
                               2014; Fiez et al. 2019 RAGE) minimizing max contrast
                               variance over pairwise rival-vs-continuation directions
                               (without convex-hull mixture witnesses or bias envelopes).
  3. ``track_and_stop``      : Linear Track-and-Stop (Garivier & Kaufmann 2016;
                               Jedra & Proutiere 2020) solving the plug-in Chernoff
                               information-rate allocation with C-tracking & forced
                               exploration.
  4. ``robust_pe_lin``       : Misspecified / robust linear pure exploration (Camilleri
                               et al. 2021 / robust RAGE) incorporating bias envelopes
                               into pairwise transductive elimination (without
                               convex-hull mixture witnesses or minimax water-filling).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from typing import Any

import numpy as np
from scipy import linalg

from .adaptive_certification import AdaptiveCertificationState
from .multi_witness_acquisition import select_next_probe_same_menu
from .paths import RESULTS_DIR


EXTERNAL_STRATEGIES = [
    "g_optimal_design",
    "xy_transductive_bai",
    "track_and_stop",
    "robust_pe_lin",
]


def _fw_minimax_variance_allocation(
    Phi: np.ndarray,
    Y_dirs: np.ndarray,
    sig2: np.ndarray,
    costs: np.ndarray,
    prior_prec: np.ndarray,
    n_existing: np.ndarray,
    plan_budget: float,
    *,
    bias_var_floor: np.ndarray | None = None,
    n_iters: int = 25,
) -> np.ndarray:
    """Cost-weighted Frank-Wolfe solver for G-optimal / XY-transductive design:
        min_{q in Delta_E} max_{y in Y_dirs} y^T V(n_0 + plan_budget * q / c)^{-1} y.
    Returns continuous cost-share vector q in Delta_E.
    """
    E, p = Phi.shape
    q = np.full(E, 1.0 / E, dtype=float)
    z2 = np.zeros(E, dtype=float) if bias_var_floor is None else np.asarray(bias_var_floor, dtype=float)

    for it in range(n_iters):
        n_tot = n_existing + (plan_budget * q) / costs
        act = n_tot > 1e-12
        pe = np.zeros(E, dtype=float)
        dpe = np.zeros(E, dtype=float)
        if np.any(act):
            denom = sig2[act] / n_tot[act] + z2[act]
            pe[act] = 1.0 / np.maximum(denom, 1e-12)
            dpe[act] = (sig2[act] / (n_tot[act] ** 2)) / np.maximum(denom ** 2, 1e-18)
        prec = prior_prec + (Phi.T * pe[None, :]) @ Phi
        V_inv = linalg.inv(prec + 1e-11 * np.eye(p))
        YV = Y_dirs @ V_inv
        v_y = np.maximum(np.sum(YV * Y_dirs, axis=1), 1e-12)
        # Softmax smoothing of max_{y in Y_dirs} v_y for smooth subgradient ascent
        v_max = float(np.max(v_y))
        temp = max(0.08 * v_max, 1e-9)
        w_sm = np.exp(np.clip((v_y - v_max) / temp, -40.0, 0.0))
        w_sm /= max(float(np.sum(w_sm)), 1e-12)
        # Directional derivative d(v_y)/dq_e = -(plan_budget / c_e) * dpe_e * (y^T V_inv phi_e)^2
        proj2 = (YV @ Phi.T) ** 2
        grad_q = -(plan_budget / costs) * dpe * (w_sm @ proj2)
        e_fw = int(np.argmin(grad_q))
        step = 2.0 / (it + 3.0)
        q *= (1.0 - step)
        q[e_fw] += step

    q = np.maximum(q, 0.0)
    q /= max(float(np.sum(q)), 1e-12)
    return q


def select_next_probe_external_or_internal(
    strategy: str,
    state: AdaptiveCertificationState,
    cert: dict[str, Any],
    U: np.ndarray,
    supports: dict[str, list[int]],
    *,
    radius: float,
    eps_cert: float = 0.0,
    lookahead_budget: float | None = None,
    top_k: int = 8,
    step_idx: int = 0,
    track_cum_q: np.ndarray | None = None,
) -> tuple[int, dict[str, Any]]:
    """Unified dispatcher supporting BOTH our 6 internal policies AND 4 external literature
    baselines under the EXACT same evidence state, costs, bias envelopes, and stopping rule!
    """
    if strategy not in EXTERNAL_STRATEGIES:
        return select_next_probe_same_menu(
            strategy, state, cert, U, supports,
            radius=radius, eps_cert=eps_cert,
            lookahead_budget=lookahead_budget, top_k=top_k, step_idx=step_idx,
        )

    t0 = time.perf_counter()
    Phi = state.Phi
    E, p = Phi.shape
    sig2 = state.sig2
    c = state.costs
    z = state.zetas
    post = state.posterior_and_bias_bound()
    mu = post["mu"]
    Sigma = post["Sigma"]
    B_plan = float(lookahead_budget) if lookahead_budget is not None else float(5.0 * np.mean(c))

    # 1. Kiefer-Wolfowitz G-optimal design (minimizing max terminal prediction variance)
    if strategy == "g_optimal_design":
        q_g = _fw_minimax_variance_allocation(
            Phi, U, sig2, c, state.prior_prec, state.counts, B_plan,
            bias_var_floor=None, n_iters=20,
        )
        # C-tracking on cumulative cost shares (or exact greedy variance drop weighted by q_g)
        cur_spend = state.counts * c
        tot_spend = float(np.sum(cur_spend)) + B_plan
        target_counts = (q_g * tot_spend) / c
        chosen = int(np.argmax((target_counts - state.counts) / np.maximum(c, 1e-9)))
        return chosen, {"q_alloc": q_g.tolist(), "elapsed_ms": 1000.0 * (time.perf_counter() - t0)}

    # Build pairwise rival-vs-continuation contrast set Y_pair for transductive BAI & robust PE!
    best_root = cert["best_root"]
    S_best = np.asarray(supports[best_root], dtype=int)
    mu_z = U @ mu
    # Top-2 highest-mean continuations in S(best_root)
    top_y_idx = S_best[np.argsort(-mu_z[S_best])[: min(2, len(S_best))]]
    # Active violating rivals (or top_k rivals)
    aw_list = cert.get("active_witnesses", [])
    rival_ids = [aw["z_idx"] for aw in aw_list if aw["D_socp_plus_bias"] > eps_cert + 1e-9]
    if not rival_ids:
        rival_ids = [aw["z_idx"] for aw in aw_list[: max(1, min(top_k, len(aw_list)))]]
    if not rival_ids:
        rival_ids = [i for i in range(U.shape[0]) if i not in set(supports[best_root])][:3]

    # Pairwise differences (NO convex-hull mixture witnesses!)
    Y_pair_rows = []
    for z_id in rival_ids[:top_k]:
        for y_id in top_y_idx:
            Y_pair_rows.append(U[z_id] - U[y_id])
    Y_pair = np.vstack(Y_pair_rows)

    # 2. Transductive Linear-Bandit XY-Allocation (Soare 2014 / Fiez 2019 RAGE)
    #    Classic un-biased transductive XY design: ignores deterministic bias envelopes zeta_e
    #    and minimizes max pairwise contrast variance over cost-weighted probe shares.
    if strategy == "xy_transductive_bai":
        q_xy = _fw_minimax_variance_allocation(
            Phi, Y_pair, sig2, c, state.prior_prec, state.counts, B_plan,
            bias_var_floor=None, n_iters=22,
        )
        # Select next probe via exact 1-step variance reduction weighted by XY target deficit
        cur_spend = state.counts * c
        tgt_spend = q_xy * (float(np.sum(cur_spend)) + float(np.mean(c)))
        deficit = (tgt_spend - cur_spend) / np.maximum(c, 1e-9)
        chosen = int(np.argmax(deficit))
        return chosen, {"q_alloc": q_xy.tolist(), "elapsed_ms": 1000.0 * (time.perf_counter() - t0)}

    # 3. Linear Track-and-Stop (Garivier & Kaufmann 2016; Jedra & Proutiere 2020)
    #    Solves plug-in Chernoff optimal cost allocation max_{lam in Delta_E} min_j gap_j^2 / (2 g_j^T M(lam)^{-1} g_j)
    #    with forced exploration sqrt(t)/E and C-tracking!
    if strategy == "track_and_stop":
        # Forced exploration safeguard (Garivier & Kaufmann C-tracking: pull under-sampled probe if n_e < sqrt(t)/2)
        min_req = 0.35 * np.sqrt(max(step_idx, 1)) / max(E / 4.0, 1.0)
        if step_idx < E and np.min(state.counts) < 1.0:
            # Initialize cheap-first spanning exploration for plug-in stability
            unseen = np.where(state.counts < 1.0)[0]
            # Pick probe maximizing leverage / cost among unseen probes
            lev_scores = np.array([float(Phi[e] @ Sigma @ Phi[e]) / c[e] for e in unseen])
            chosen = int(unseen[int(np.argmax(lev_scores))])
            return chosen, {"mode": "init_explore", "elapsed_ms": 1000.0 * (time.perf_counter() - t0)}

        y_star = int(top_y_idx[0])
        G_ts = np.vstack([U[z_id] - U[y_star] for z_id in rival_ids[:top_k]])
        gaps_ts = np.array([
            max(float(eps_cert + mu_z[y_star] - mu_z[z_id]), 0.08)
            for z_id in rival_ids[:top_k]
        ], dtype=float)
        # Plug-in bias-aware effective noise variance sig2 + (z / beta)^2 so Track-and-Stop
        # doesn't catastrophically stall on biased proxies!
        eff_sig2 = sig2 + (z / max(state.beta, 1.0)) ** 2
        lam = np.full(E, 1.0 / E, dtype=float)
        best_lam = lam.copy()
        best_rate = -1.0
        for it in range(28):
            prec_e = np.maximum(lam, 1e-8) / (c * eff_sig2)
            M = (Phi.T * prec_e[None, :]) @ Phi + 1e-6 * state.prior_prec
            M_inv = linalg.inv(M)
            GM = G_ts @ M_inv
            vars_j = np.maximum(np.sum(GM * G_ts, axis=1), 1e-12)
            rates = 0.5 * (gaps_ts ** 2) / vars_j
            j_min = int(np.argmin(rates))
            if float(rates[j_min]) > best_rate:
                best_rate = float(rates[j_min])
                best_lam = lam.copy()
            # Exact gradient of rate_j w.r.t. lam_e: 0.5 * (gap_j / var_j)^2 * (g_j^T M^{-1} phi_e)^2 / (c_e eff_sig2_e)
            proj_j = GM[j_min] @ Phi.T
            grad = 0.5 * ((gaps_ts[j_min] / vars_j[j_min]) ** 2) * (proj_j ** 2) / (c * eff_sig2)
            gn = float(np.max(np.abs(grad)))
            if gn > 1e-12:
                lr = 0.7 / np.sqrt(it + 1.0)
                lam = lam * np.exp(lr * grad / gn)
                lam /= max(float(np.sum(lam)), 1e-12)

        # C-tracking on cumulative cost allocation
        if track_cum_q is not None:
            track_cum_q += best_lam
            target_spend = track_cum_q * float(np.mean(c))
        else:
            target_spend = best_lam * (float(np.sum(state.counts * c)) + float(np.mean(c)))
        cur_spend = state.counts * c
        # Under-sampled forced exploration safeguard on unbiased spanning probes
        under = np.where((state.counts < min_req) & (z <= 1e-12))[0]
        if len(under) > 0 and step_idx % 6 == 0:
            chosen = int(under[int(np.argmin(state.counts[under]))])
        else:
            chosen = int(np.argmax((target_spend - cur_spend) / np.maximum(c, 1e-9)))
        return chosen, {"q_alloc": best_lam.tolist(), "elapsed_ms": 1000.0 * (time.perf_counter() - t0)}

    # 4. Robust Linear Pure Exploration (Camilleri et al. 2021 / Robust RAGE)
    #    Incorporates bias envelopes zeta_e into pairwise XY-design (NO convex-hull mixture
    #    witnesses, NO exact L1 propagated-bias Danskin dual water-filling).
    if strategy == "robust_pe_lin":
        z2_floor = (z / max(state.beta, 1.0)) ** 2
        q_rob = _fw_minimax_variance_allocation(
            Phi, Y_pair, sig2, c, state.prior_prec, state.counts, B_plan,
            bias_var_floor=z2_floor, n_iters=22,
        )
        cur_spend = state.counts * c
        tgt_spend = q_rob * (float(np.sum(cur_spend)) + float(np.mean(c)))
        chosen = int(np.argmax((tgt_spend - cur_spend) / np.maximum(c, 1e-9)))
        return chosen, {"q_alloc": q_rob.tolist(), "elapsed_ms": 1000.0 * (time.perf_counter() - t0)}

    raise ValueError(f"Unhandled strategy: {strategy}")


def _eval_external_world_task(args: tuple[Any, ...]) -> dict[str, Any]:
    """Evaluate all 4 external baselines + 4 internal policies on one world under
    the EXACT SAME rigorous ``anytime_sn`` stopping certificate!
    """
    from .closed_loop_benchmark import _generate_world

    world_type, ax_or_fam, lv, w_seed, n_seed, emp_corr = args
    if world_type == "standard":
        world = _generate_world(ax_or_fam, lv, seed=w_seed, emp_corr=emp_corr)
    else:
        from .geometry_phase_diagram import generate_independent_geometry_world
        world = generate_independent_geometry_world(ax_or_fam, seed=w_seed, emp_corr=emp_corr)

    Phi = world["Phi"]
    sigmas = world["sigmas"]
    costs = world["costs"]
    zetas = world["zetas"]
    U = world["U"]
    supports = world["supports"]
    E = len(costs)

    delta = 0.10
    eps_cert = 0.14
    max_budget = float(120.0 * np.median(costs))
    max_steps = 400
    top_k = 8
    mu_obs_true = Phi @ world["theta_true"] + world["b_true"]

    rng = np.random.default_rng(n_seed)
    noise_tape = rng.normal(0.0, 1.0, size=(max_steps + 5, E))

    all_strats = [
        "equal",
        "max_var",
        "g_optimal_design",
        "xy_transductive_bai",
        "track_and_stop",
        "robust_pe_lin",
        "single_witness",
        "topk_witness",
        "joint_multi_witness",
    ]

    res: dict[str, Any] = {}
    for strat in all_strats:
        t0 = time.perf_counter()
        st = AdaptiveCertificationState(
            Phi, sigmas, costs, zetas, world["prior_mean"], world["prior_cov"],
            delta=delta, beta_weight=3.5, prior_mode="bayesian_exact",
        )
        cum_q = np.zeros(E, dtype=float)
        certified = False
        cert_root = None
        step = 0
        while st.total_cost < max_budget and step < max_steps:
            cert = st.certify_dag(U, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=top_k)
            if cert["certified"]:
                certified = True
                cert_root = cert["best_root"]
                break
            eff_r = float(cert.get("eff_radius", 2.0))
            pick, _ = select_next_probe_external_or_internal(
                strat, st, cert, U, supports,
                radius=eff_r, eps_cert=eps_cert,
                lookahead_budget=5.0 * float(np.mean(costs)),
                top_k=top_k, step_idx=step, track_cum_q=cum_q,
            )
            if st.total_cost + costs[pick] > max_budget + 1e-9:
                aff = [e for e in range(E) if st.total_cost + costs[e] <= max_budget + 1e-9]
                if not aff:
                    break
                pick = int(aff[int(np.argmin(costs[aff]))])
            y_obs = float(mu_obs_true[pick] + sigmas[pick] * noise_tape[step, pick])
            st.update(pick, y_obs)
            step += 1

        if not certified:
            cert = st.certify_dag(U, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=top_k)
            certified = bool(cert["certified"])
            cert_root = cert["best_root"]

        true_reg = float(world["opt_true"] - world["true_vals"][cert_root])
        false_cert = bool(certified and (true_reg > eps_cert + 1e-6))
        res[strat] = {
            "certified": certified,
            "false_cert": false_cert,
            "cost": float(st.total_cost if certified else max_budget),
            "raw_cost_spent": float(st.total_cost),
            "true_regret": true_reg,
            "n_steps": step,
            "ms_per_step": float(1000.0 * (time.perf_counter() - t0) / max(step, 1)),
        }
    return res


def run_external_baselines_benchmark() -> dict[str, Any]:
    """Compare all 4 external literature baselines (G-optimal, XY-Transductive BAI,
    Track-and-Stop, Robust Linear PE) against internal controls and joint_multi_witness
    under the IDENTICAL rigorous ``anytime_sn`` stopping rule across TWO test suites:
      Suite A: 140 unseen worlds across the 7 held-out stress axes (Hadamard-structured)
      Suite B: 120 completely independent-geometry worlds (random, sparse, redundant, empirical).
    """
    from .closed_loop_benchmark import _load_empirical_afg_corr_block

    t0 = time.perf_counter()
    emp_corr = _load_empirical_afg_corr_block()
    n_workers = min(32, os.cpu_count() or 8)

    all_strats = [
        "equal",
        "max_var",
        "g_optimal_design",
        "xy_transductive_bai",
        "track_and_stop",
        "robust_pe_lin",
        "single_witness",
        "topk_witness",
        "joint_multi_witness",
    ]

    def _agg(recs: list[dict[str, Any]], seed_b: int) -> dict[str, Any]:
        by_s = {}
        for s in all_strats:
            rows = [r[s] for r in recs]
            costs = np.array([x["cost"] for x in rows], dtype=float)
            certs = np.array([x["certified"] for x in rows], dtype=float)
            fcerts = np.array([x["false_cert"] for x in rows], dtype=float)
            regs = np.array([x["true_regret"] for x in rows], dtype=float)
            ms = np.array([x["ms_per_step"] for x in rows], dtype=float)
            by_s[s] = {
                "n_worlds": len(rows),
                "cert_rate": round(float(np.mean(certs)), 4),
                "false_cert_rate": round(float(np.mean(fcerts)), 4),
                "mean_cost": round(float(np.mean(costs)), 2),
                "se_cost": round(float(np.std(costs, ddof=1) / np.sqrt(len(costs))), 2),
                "mean_true_regret": round(float(np.mean(regs)), 4),
                "mean_ms_per_step": round(float(np.mean(ms)), 2),
            }
        mw_c = np.array([r["joint_multi_witness"]["cost"] for r in recs], dtype=float)
        mw_cert = np.array([r["joint_multi_witness"]["certified"] for r in recs], dtype=float)
        brng = np.random.default_rng(seed_b)
        idx = brng.integers(0, len(mw_c), size=(2000, len(mw_c)))
        paired = {}
        for base in all_strats:
            if base == "joint_multi_witness":
                continue
            bc = np.array([r[base]["cost"] for r in recs], dtype=float)
            bcert = np.array([r[base]["certified"] for r in recs], dtype=float)
            diff = bc - mw_c
            bsav = 100.0 * np.mean(diff[idx], axis=1) / np.maximum(np.mean(bc[idx], axis=1), 1e-9)
            bgain = 100.0 * np.mean((mw_cert - bcert)[idx], axis=1)
            paired[f"vs_{base}"] = {
                "cost_saving_pct": round(float(100.0 * np.mean(diff) / max(float(np.mean(bc)), 1e-9)), 2),
                "ci95_lo": round(float(np.percentile(bsav, 2.5)), 2),
                "ci95_hi": round(float(np.percentile(bsav, 97.5)), 2),
                "cert_gain_pp": round(float(100.0 * np.mean(mw_cert - bcert)), 2),
                "ci95_cert_lo": round(float(np.percentile(bgain, 2.5)), 2),
                "ci95_cert_hi": round(float(np.percentile(bgain, 97.5)), 2),
            }
        return {"by_strategy": by_s, "paired_joint_mw": paired}

    axis_specs = [
        ("axis1_near_binding_rivals", [1, 2, 4, 8]),
        ("axis2_support_overlap", ["none", "medium", "high"]),
        ("axis3_correlation_strength", [0.0, 0.50, 0.82]),
        ("axis4_holding_time_dispersion", [0.35, 1.00, 1.45]),
        ("axis5_proxy_bias_transport_shift", [0.0, 0.45, 1.10]),
        ("axis6_cost_ratio_heterogeneity", [2.0, 10.0, 40.0]),
        ("axis7_decision_horizon", [3, 10, 20]),
    ]
    tasks_a = []
    sc = 71000
    for ax_name, levels in axis_specs:
        for i in range(20):
            tasks_a.append(("standard", ax_name, levels[i % len(levels)], sc, sc + 300000, emp_corr))
            sc += 1

    indep_fams = ["random_independent", "sparse_instrument_horizon", "highly_redundant_menu", "empirically_calibrated_menu"]
    tasks_b = []
    sc_b = 72000
    for fam in indep_fams:
        for i in range(30):
            tasks_b.append(("independent", fam, None, sc_b, sc_b + 300000, emp_corr))
            sc_b += 1

    print(f"[External Baselines] Running 140 structured + 120 independent-geometry worlds across 9 policies on {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        recs_a = list(pool.map(_eval_external_world_task, tasks_a))
        recs_b = list(pool.map(_eval_external_world_task, tasks_b))

    agg_a = _agg(recs_a, seed_b=8101)
    agg_b = _agg(recs_b, seed_b=8102)
    out = {
        "stopping_certificate": "anytime_sn (delta=0.10, exact bias-augmented rival SOCP)",
        "suite_a_structured_140_worlds": agg_a,
        "suite_b_independent_geometry_120_worlds": agg_b,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "external_baselines.json").write_text(json.dumps(out, indent=2))
    print(f"[External Baselines] Saved results/external_baselines.json in {out['total_runtime_s']:.1f}s")
    return out


if __name__ == "__main__":
    res = run_external_baselines_benchmark()
    print("Suite A paired:", json.dumps(res["suite_a_structured_140_worlds"]["paired_joint_mw"], indent=2))
    print("Suite B paired:", json.dumps(res["suite_b_independent_geometry_120_worlds"]["paired_joint_mw"], indent=2))
