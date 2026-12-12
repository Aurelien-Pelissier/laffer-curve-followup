"""Integrated Four-Layer Factorial Ablation in a Single Unified Environment (Item 8).

Tests the central conceptual thesis of the paper inside ONE unified empirically
motivated decision environment where all four computational layers interact
simultaneously:
  - Layer 1 (Renewal Memory): Early aggregate probes (h in [1, 4]) are blind to
    non-Markovian late-horizon / cohort-echo renewal tails (coords 4..5), whereas
    long-horizon & cohort-duration probes distinguish them.
  - Layer 2 (Transport Calibration): Cheap GFA-style proxy probes carry genuine
    systematic transport shift b_e (|b_e| <= zeta_e) that fools uncalibrated models.
  - Layer 3 (Joint Covariance + Overlapping Support Certification): Reconstructed
    2,000-bootstrap AFG-16 correlations and overlapping multi-phase root supports
    enable shared-uncertainty cancellation and convex-hull mixture witnesses.
  - Layer 4 (Joint Multi-Witness Acquisition): Multiple co-binding rivals
    simultaneously block certification while shared multi-instrument/cohort panels
    resolve several witnesses at once.

Evaluates 6 factorial variants on identical 120 worlds & noise tapes under rigorous
``anytime_sn`` adaptive stopping:
  1. ``full_framework``              (Reference: all 4 layers active)
  2. ``no_renewal_memory``           (Markovian truncation of late-horizon renewal coords)
  3. ``no_transport_calibration``    (Sets zeta = 0, ignoring proxy transport shift)
  4. ``no_joint_covariance``         (Diagonal prior & uncertainty covariance)
  5. ``no_overlapping_certification``(Non-overlapping conservative box certification)
  6. ``no_multi_witness``            (Single-witness targeting instead of joint MW)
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
from .closed_loop_benchmark import _load_empirical_afg_corr_block
from .multi_witness_acquisition import select_next_probe_same_menu
from .paths import RESULTS_DIR


ABLATION_VARIANTS = [
    "full_framework",
    "no_renewal_memory",
    "no_transport_calibration",
    "no_joint_covariance",
    "no_overlapping_certification",
    "no_multi_witness",
]


def _generate_unified_ablation_world(seed: int, emp_corr: np.ndarray) -> dict[str, Any]:
    """Generate one unified 4-layer world (p=8: coords 0..3 short/med fiscal,
    coords 4..5 late non-Markovian renewal/cohort tails, coords 6..7 decision-irrelevant
    macro noise) using the authentic empirical AFG-16 correlation structure!
    """
    rng = np.random.default_rng(seed)
    p = 8
    p_early = 4
    p_dec = 6  # 0..3 early/med + 4..5 late renewal tails; 6..7 macro nuisance
    M = 24
    n_roots = 5

    # Authentic empirical AFG-16 correlation block with stronger coupling across horizons
    R_mat = 0.70 * emp_corr + 0.30 * (0.65 ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :]))
    np.fill_diagonal(R_mat, 1.0)
    ev, ec = linalg.eigh(0.5 * (R_mat + R_mat.T))
    R_mat = (ec * np.maximum(ev, 0.08)[None, :]) @ ec.T
    sd_r = np.sqrt(np.diag(R_mat))
    R_mat = 0.5 * ((R_mat / np.outer(sd_r, sd_r)) + (R_mat / np.outer(sd_r, sd_r)).T)

    sd_diag = np.array([0.52, 0.52, 0.52, 0.52, 0.68, 0.68, 1.25, 1.25], dtype=float)
    prior_cov = (sd_diag[:, None] * sd_diag[None, :]) * R_mat
    prior_mean = np.zeros(p, dtype=float)

    # Draw theta_true from empirical distribution, ensuring late-horizon renewal coordinates
    # genuinely matter for distinguishing the optimal policy from short-run lookalikes!
    theta_true = rng.multivariate_normal(prior_mean, prior_cov)
    if float(np.linalg.norm(theta_true[:p_dec])) < 0.9:
        theta_true[:p_dec] *= 1.2 / max(float(np.linalg.norm(theta_true[:p_dec])), 1e-6)
    # Guarantee late renewal tail signal has nontrivial magnitude so Markov truncation can err
    if float(np.linalg.norm(theta_true[p_early:p_dec])) < 0.65:
        theta_true[p_early:p_dec] = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.55, 0.85, size=2)

    # Build overlapping DAG with 3-4 co-binding rivals, including a "short-run trap" rival
    # that looks BETTER on early coords 0..3 but WORSE once late renewal tails 4..5 are included!
    u0 = np.zeros(p)
    u0[:p_dec] = theta_true[:p_dec] / max(float(np.linalg.norm(theta_true[:p_dec])), 1e-9)
    opt_val = float(np.dot(u0, theta_true))

    Q_sub, _ = np.linalg.qr(np.column_stack([u0[:p_dec], rng.normal(size=(p_dec, p_dec - 1))]))
    Q_orth = np.zeros((p, p_dec))
    Q_orth[:p_dec, :] = Q_sub

    U = np.zeros((M, p))
    U[0] = u0
    root0_supp = [0]
    # Auxiliary overlapping packages in Root_0 (creates genuine convex-hull mixture advantage!)
    for a_i in range(1, 4):
        pert = np.zeros(p)
        pert[:p_dec] = rng.normal(0.0, 0.22, size=p_dec)
        ua = u0 + pert
        ua -= max(float(np.dot(ua, theta_true)) - (opt_val - 0.05), 0.0) * u0 / max(opt_val, 0.2)
        U[a_i] = ua
        root0_supp.append(a_i)

    # Rival 4: "Electoral / Markovian Trap" package — strictly HIGHER than u0 on early coords 0..3
    # (+0.28 ahead on early coords!) yet strictly WORSE overall (-0.30 behind once late renewal coords 4..5 enter!)
    e_dir = np.zeros(p)
    e_dir[:p_early] = theta_true[:p_early] / max(float(np.linalg.norm(theta_true[:p_early])), 1e-6)
    l_dir = np.zeros(p)
    l_dir[p_early:p_dec] = -theta_true[p_early:p_dec] / max(float(np.linalg.norm(theta_true[p_early:p_dec])), 1e-6)
    u_trap = u0 + 0.42 * e_dir + 0.85 * l_dir
    # Tune exact overall gap to ~0.30 so it is a genuine near-binding rival
    cur_g = float(np.dot(u0 - u_trap, theta_true))
    if cur_g < 0.24 or cur_g > 0.44:
        # Adjust strictly on late coords so early advantage stays intact!
        late_norm = max(float(np.dot(-l_dir, theta_true)), 0.3)
        u_trap = u_trap + ((cur_g - 0.32) / late_norm) * (-l_dir)
    U[4] = u_trap

    # Rivals 5, 6, 7: 3 additional co-binding orthogonal rivals (total 4 co-binding rivals!)
    rival_starts = [4]
    cursor = 5
    for j in range(3):
        dir_j = Q_orth[:, 1 + (j % (p_dec - 1))]
        gap_j = float(rng.uniform(0.26, 0.40))
        ur = u0 + 0.72 * dir_j
        cg = float(np.dot(u0 - ur, theta_true))
        ur = ur + ((cg - gap_j) / max(opt_val, 0.2)) * u0
        U[cursor] = ur
        rival_starts.append(cursor)
        cursor += 1

    while cursor < M:
        uf = np.zeros(p)
        uf[:p_dec] = rng.normal(0.0, 0.50, size=p_dec)
        cv = float(np.dot(uf, theta_true))
        if cv > opt_val - 0.55:
            uf -= ((cv - (opt_val - rng.uniform(0.60, 1.0))) / max(opt_val, 0.2)) * u0
        U[cursor] = uf
        cursor += 1

    # Overlapping supports (substantial Jaccard overlap with Root_0 auxiliary hubs 1, 2!)
    supports: dict[str, list[int]] = {"Root_0": root0_supp}
    rem = [i for i in range(M) if i not in set(root0_supp)]
    for r in range(1, n_roots):
        sr = [rival_starts[r - 1]]
        sr.extend([root0_supp[1], root0_supp[2]] if r % 2 == 1 else [root0_supp[1]])
        cand = [x for x in rem if x not in sr]
        sr.extend(rng.choice(cand, size=min(3, len(cand)), replace=False).tolist())
        supports[f"Root_{r}"] = sorted(set(sr))

    # Build unified heterogeneous probe menu (E = 18 probes):
    #   [0..3]  : 4 cheap early-only aggregate probes (ONLY load on coords 0..3; BLIND to late renewal 4..5!)
    #   [4..5]  : 2 dedicated late-horizon / cohort-age renewal probes (unbiased, higher cost = 8.5)
    #   [6..7]  : 2 cheap decision-irrelevant macro-noise probes (load on coords 6..7 only!)
    #   [8..13] : 6 shared multi-instrument + cohort-panel unbiased probes (dense random orthogonal mix
    #             across coords 0..5, moderate cost = 4.2 — genuinely informative across multiple witnesses!)
    #   [14..17]: 4 cheap biased GFA-style proxy probes (cost = 1.0, strong transport shift zeta = 0.28!)
    Phi_ded = np.eye(p)
    G_sh = rng.normal(0.0, 1.0, size=(6, p_dec))
    Q_sh, _ = np.linalg.qr(G_sh.T)
    Phi_sh = np.zeros((6, p), dtype=float)
    Phi_sh[:, :p_dec] = Q_sh.T
    Phi_prx = rng.normal(0.0, 1.0, size=(4, p))
    Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)

    Phi = np.vstack([Phi_ded, Phi_sh, Phi_prx])
    E = Phi.shape[0]
    probe_cats = (
        ["early_only"] * 4
        + ["late_renewal"] * 2
        + ["macro_nuisance"] * 2
        + ["shared_panel"] * 6
        + ["shifted_proxy"] * 4
    )
    sigmas = np.concatenate([
        np.full(4, 0.25),
        np.full(2, 0.24),
        np.full(2, 0.30),
        np.full(6, 0.23),
        np.full(4, 0.28),
    ])
    costs = np.concatenate([
        np.full(4, 7.5),     # dedicated early statutory audits
        np.full(2, 8.5),     # dedicated late cohort-age / long-horizon audits
        np.full(2, 1.3),     # cheap macro nuisance
        np.full(6, 4.0),     # shared unbiased multi-instrument & duration panels
        np.full(4, 1.0),     # cheap transport-shifted GFA proxies
    ])
    zetas = np.concatenate([np.zeros(14), np.full(4, 0.30)])

    # Inject genuine adversarial transport shift b_true inside envelope (pushes proxies toward wrong root!)
    b_true = np.zeros(E, dtype=float)
    # Orient proxy bias to favor rival u_trap over u0 (realistic adverse transport shift!)
    g_trap = u_trap - u0
    for ei in range(14, 18):
        sgn = 1.0 if float(np.dot(Phi[ei], g_trap)) >= 0.0 else -1.0
        b_true[ei] = sgn * rng.uniform(0.75, 0.95) * zetas[ei]

    # Markovian misspecified utility matrix (truncates late renewal coords 4..5!)
    U_markov = U.copy()
    U_markov[:, p_early:p_dec] = 0.0

    t_vals = {a: float(np.max((U @ theta_true)[S])) for a, S in supports.items()}
    true_best = max(t_vals.keys(), key=lambda a: t_vals[a])
    return {
        "p": p, "M": M, "U": U, "U_markov": U_markov, "supports": supports,
        "Phi": Phi, "sigmas": sigmas, "costs": costs, "zetas": zetas,
        "probe_cats": probe_cats, "prior_mean": prior_mean, "prior_cov": prior_cov,
        "theta_true": theta_true, "b_true": b_true,
        "true_vals": t_vals, "opt_true": max(t_vals.values()), "true_best": true_best,
    }


def _certify_non_overlapping_box(
    st: AdaptiveCertificationState,
    U: np.ndarray,
    supports: dict[str, list[int]],
    *,
    eps_cert: float,
    top_k: int = 8,
) -> dict[str, Any]:
    """Non-overlapping conservative marginal-box certification (Layer 3 ablation):
    Ignores support overlap & convex-hull mixtures, computing conservative box regret
    max_{z not in S(a)} [mu_z + rad_z] - max_{y in S(a)} [mu_y - rad_y] (where rad_i
    includes both ellipsoid + propagated bias upper bound on terminal i independently!).
    """
    post = st.posterior_and_bias_bound()
    mu = post["mu"]
    V_inv = post["V_inv"]
    H_t = post["A_map"]
    B_sens = H_t * st.zetas[None, :]
    Q_t = (st.Phi.T * st.sum_w2_sig2[None, :]) @ st.Phi
    Q_t = 0.5 * (Q_t + Q_t.T)
    A_0 = st.alpha_mix * st.prior_prec
    M_mat = 0.5 * ((A_0 + st.prior_prec + Q_t) + (A_0 + st.prior_prec + Q_t).T)
    _, la = np.linalg.slogdet(A_0)
    _, lm = np.linalg.slogdet(M_mat)
    r_sn = float(np.sqrt(2.0 * (0.5 * max(float(lm - la), 0.0) + np.log(1.0 / st.delta))))
    ev_m, ec_m = linalg.eigh(M_mat)
    L_theta = V_inv @ (ec_m * np.sqrt(np.maximum(ev_m, 1e-14))[None, :])

    mu_z = U @ mu
    rad_z = r_sn * np.linalg.norm(U @ L_theta, axis=1) + np.sum(np.abs(U @ B_sens), axis=1)
    ucb = mu_z + rad_z
    lcb = mu_z - rad_z

    regrets_rob = {}
    M = U.shape[0]
    best_y_by_root = {}
    for a, S in supports.items():
        S_set = set(S)
        rivals = [z for z in range(M) if z not in S_set]
        y_lcb = S[int(np.argmax(lcb[S]))]
        best_y_by_root[a] = y_lcb
        regrets_rob[a] = max(float(np.max(ucb[rivals]) - lcb[y_lcb]), 0.0)

    ranked = sorted(regrets_rob.keys(), key=lambda a: regrets_rob[a])
    best_r = ranked[0]
    y_b = best_y_by_root[best_r]
    S_set = set(supports[best_r])
    rivals = [z for z in range(M) if z not in S_set]
    rivals.sort(key=lambda z: -(ucb[z] - lcb[y_b]))
    aws = []
    for z in rivals[:top_k]:
        g_p = U[z] - U[y_b]
        d_box = float(ucb[z] - lcb[y_b])
        viol = d_box - eps_cert
        eff_gap = max(eps_cert - float(mu_z[z] - mu_z[y_b]), 0.05)
        aws.append({
            "root": best_r, "z_idx": z, "D_socp": d_box, "D_socp_plus_bias": d_box,
            "mean_diff": float(mu_z[z] - mu_z[y_b]),
            "sd_diff": float(np.linalg.norm(L_theta.T @ g_p)),
            "g_param": g_p, "eff_gap": eff_gap,
            "prox_weight": (1.0 / eff_gap) * (1.0 + max(viol, 0.0) / eff_gap),
        })
    return {
        "best_root": best_r,
        "ranked_roots": ranked,
        "regrets": regrets_rob,
        "regrets_rob": regrets_rob,
        "best_regret": regrets_rob[best_r],
        "best_regret_rob": regrets_rob[best_r],
        "certified": bool(regrets_rob[best_r] <= eps_cert + 1e-9),
        "active_witnesses": aws,
        "eff_radius": r_sn,
    }


def _run_ablation_world_task(args: tuple[int, np.ndarray]) -> dict[str, Any]:
    w_seed, emp_corr = args
    w = _generate_unified_ablation_world(w_seed, emp_corr)
    Phi = w["Phi"]
    sigmas = w["sigmas"]
    costs = w["costs"]
    zetas = w["zetas"]
    U = w["U"]
    U_markov = w["U_markov"]
    supports = w["supports"]
    cats = w["probe_cats"]
    E = len(costs)

    delta = 0.10
    eps_cert = 0.14
    max_budget = 560.0
    max_steps = 400
    top_k = 8
    mu_obs_true = Phi @ w["theta_true"] + w["b_true"]
    rng = np.random.default_rng(w_seed + 700000)
    noise_tape = rng.normal(0.0, 1.0, size=(max_steps + 5, E))

    res: dict[str, Any] = {}
    for var in ABLATION_VARIANTS:
        U_use = U_markov if var == "no_renewal_memory" else U
        z_use = np.zeros_like(zetas) if var == "no_transport_calibration" else zetas
        cov_use = np.diag(np.diag(w["prior_cov"])) if var == "no_joint_covariance" else w["prior_cov"]
        strat_use = "single_witness" if var == "no_multi_witness" else "joint_multi_witness"

        st = AdaptiveCertificationState(
            Phi, sigmas, costs, z_use, w["prior_mean"], cov_use,
            delta=delta, beta_weight=3.5, prior_mode="bayesian_exact",
        )
        certified = False
        cert_root = None
        step = 0

        while st.total_cost < max_budget and step < max_steps:
            if var == "no_overlapping_certification":
                cert = _certify_non_overlapping_box(st, U_use, supports, eps_cert=eps_cert, top_k=top_k)
            else:
                cert = st.certify_dag(U_use, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=top_k)
            if cert["certified"]:
                certified = True
                cert_root = cert["best_root"]
                break
            eff_r = float(cert.get("eff_radius", 2.0))
            pick, _ = select_next_probe_same_menu(
                strat_use, st, cert, U_use, supports,
                radius=eff_r, eps_cert=eps_cert,
                lookahead_budget=5.0 * float(np.mean(costs)),
                top_k=top_k, step_idx=step,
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
            if var == "no_overlapping_certification":
                cert = _certify_non_overlapping_box(st, U_use, supports, eps_cert=eps_cert, top_k=top_k)
            else:
                cert = st.certify_dag(U_use, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=top_k)
            certified = bool(cert["certified"])
            cert_root = cert["best_root"]

        true_reg = float(w["opt_true"] - w["true_vals"][cert_root])
        false_cert = bool(certified and (true_reg > eps_cert + 1e-6))

        spend = st.counts * costs
        tot_s = max(float(np.sum(spend)), 1e-9)
        cat_shares = {}
        for cn in ("early_only", "late_renewal", "macro_nuisance", "shared_panel", "shifted_proxy"):
            mk = np.array([c == cn for c in cats], dtype=bool)
            cat_shares[cn] = float(np.sum(spend[mk]) / tot_s)
        # Genuinely discriminating informative evidence = unbiased late renewal + unbiased shared panels!
        info_share = cat_shares["late_renewal"] + cat_shares["shared_panel"]

        res[var] = {
            "certified": certified,
            "false_cert": false_cert,
            "cost": float(st.total_cost if certified else max_budget),
            "raw_cost_spent": float(st.total_cost),
            "true_regret": true_reg,
            "n_steps": step,
            "informative_share": info_share,
            "cat_shares": cat_shares,
        }
    return res


def run_factorial_ablation(n_worlds: int = 120, seed: int = 97000) -> dict[str, Any]:
    """Run the 6-variant integrated 4-layer factorial ablation across 120 worlds."""
    t0 = time.perf_counter()
    emp_corr = _load_empirical_afg_corr_block()
    n_workers = min(32, os.cpu_count() or 8)
    print(f"[Factorial Ablation] Running 6 variants across {n_worlds} unified 4-layer worlds on {n_workers} workers...", flush=True)
    tasks = [(seed + i, emp_corr) for i in range(n_worlds)]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        recs = list(pool.map(_run_ablation_world_task, tasks))

    summary = {}
    for var in ABLATION_VARIANTS:
        rows = [r[var] for r in recs]
        cs = np.array([x["cost"] for x in rows], dtype=float)
        regs = np.array([x["true_regret"] for x in rows], dtype=float)
        summary[var] = {
            "n_worlds": len(rows),
            "cert_rate": round(float(np.mean([x["certified"] for x in rows])), 4),
            "false_cert_rate": round(float(np.mean([x["false_cert"] for x in rows])), 4),
            "mean_cost": round(float(np.mean(cs)), 2),
            "se_cost": round(float(np.std(cs, ddof=1) / np.sqrt(len(cs))), 2),
            "mean_true_regret": round(float(np.mean(regs)), 4),
            "se_true_regret": round(float(np.std(regs, ddof=1) / np.sqrt(len(regs))), 4),
            "informative_budget_share_pct": round(100.0 * float(np.mean([x["informative_share"] for x in rows])), 2),
            "category_shares_pct": {
                cn: round(100.0 * float(np.mean([x["cat_shares"][cn] for x in rows])), 2)
                for cn in ("early_only", "late_renewal", "macro_nuisance", "shared_panel", "shifted_proxy")
            },
        }

    # Paired bootstrap 95% CIs vs full_framework
    ref_c = np.array([r["full_framework"]["cost"] for r in recs], dtype=float)
    ref_reg = np.array([r["full_framework"]["true_regret"] for r in recs], dtype=float)
    ref_fc = np.array([r["full_framework"]["false_cert"] for r in recs], dtype=float)
    brng = np.random.default_rng(9801)
    idx = brng.integers(0, len(ref_c), size=(2000, len(ref_c)))
    paired = {}
    for var in ABLATION_VARIANTS:
        if var == "full_framework":
            continue
        vc = np.array([r[var]["cost"] for r in recs], dtype=float)
        vreg = np.array([r[var]["true_regret"] for r in recs], dtype=float)
        vfc = np.array([r[var]["false_cert"] for r in recs], dtype=float)
        dc = vc - ref_c
        bc_pct = 100.0 * np.mean(dc[idx], axis=1) / np.maximum(np.mean(ref_c[idx], axis=1), 1e-9)
        dreg = np.mean((vreg - ref_reg)[idx], axis=1)
        dfc = 100.0 * np.mean((vfc - ref_fc)[idx], axis=1)
        paired[f"{var}_vs_full"] = {
            "extra_cost_pct": round(float(100.0 * np.mean(dc) / max(float(np.mean(ref_c)), 1e-9)), 2),
            "ci95_extra_cost_lo": round(float(np.percentile(bc_pct, 2.5)), 2),
            "ci95_extra_cost_hi": round(float(np.percentile(bc_pct, 97.5)), 2),
            "extra_regret": round(float(np.mean(vreg - ref_reg)), 4),
            "ci95_extra_regret_lo": round(float(np.percentile(dreg, 2.5)), 4),
            "ci95_extra_regret_hi": round(float(np.percentile(dreg, 97.5)), 4),
            "extra_false_cert_pp": round(float(100.0 * np.mean(vfc - ref_fc)), 2),
            "ci95_extra_fc_lo_pp": round(float(np.percentile(dfc, 2.5)), 2),
            "ci95_extra_fc_hi_pp": round(float(np.percentile(dfc, 97.5)), 2),
        }

    out = {
        "n_worlds": n_worlds,
        "stopping_certificate": "anytime_sn (delta=0.10, exact bias-augmented rival SOCP)",
        "by_variant": summary,
        "paired_vs_full_framework": paired,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "factorial_ablation.json").write_text(json.dumps(out, indent=2))
    print(f"[Factorial Ablation] Saved results/factorial_ablation.json in {out['total_runtime_s']:.1f}s")
    return out


if __name__ == "__main__":
    res = run_factorial_ablation()
    print(json.dumps(res["by_variant"], indent=2))
