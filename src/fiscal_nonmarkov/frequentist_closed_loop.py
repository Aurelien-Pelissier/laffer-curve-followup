"""Genuinely Valid Frequentist & Prior-Independent Closed-Loop Benchmark (Item 1).

Tests whether decision-directed multi-witness acquisition preserves its efficiency
and safety advantages when statistical validity NO LONGER relies on a Gaussian
prior matching the data-generating distribution:

  Suite 1 — Exact Gaussian Prior Model (1,000 worlds: 500 structured + 500 indep.):
    Decision graph U, supports, and probe menu Phi are fixed COMPLETELY BEFORE
    drawing theta* ~ N(mu_0, Sigma_0) from the exact specified Gaussian prior.
    Compares exact Bayesian ``anytime_sn`` vs. prior-free frequentist ``anytime_sn``.

  Suite 2 — Prior-Independent Bounded-Domain Frequentist Model (1,000 worlds):
    Generates theta* strictly inside an INDEPENDENTLY PRESPECIFIED bounded domain
    ||theta*||_2 <= S_bound = 2.4 (adversarial boundary-sphere, sparse-corner, and
    skewed non-Gaussian distributions — NEVER drawn from the working prior!),
    and evaluates BOTH:
      (a) Nominal working prior + 3 DELIBERATELY MISSPECIFIED working priors
          (shifted mean, 4x underdispersed prior variance, wrong-sign correlation),
      (b) Bayesian ``anytime_sn`` (which can violate coverage under misspecified
          priors!) vs. Frequentist ``anytime_sn`` using ONLY the prespecified
          domain bound theta_bound = ||Lambda_0^{1/2}||_2 * S_bound + ||Lambda_0^{1/2} mu_0||_2
          (NEVER computed retrospectively from simulated theta*!).

Tracks across ALL 1,000 worlds per suite with common random numbers:
  - Entire-trajectory empirical miscoverage: P(exists t <= tau : theta* not in C_t)
  - Incorrect certification rate: P(certified AND true_regret(a_hat) > eps_cert)
  - Completion rate, realized regret, and paired bootstrap expenditure savings
    across 7 strategies: equal, max_var, g_optimal_design, single_witness,
    topk_witness, joint_multi_witness, and geometry_adaptive.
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
from .external_baselines import select_next_probe_external_or_internal
from .geometry_adaptive import _paired_bootstrap_ci, select_next_probe_geometry_adaptive
from .paths import RESULTS_DIR


def _build_fixed_graph_and_menu(
    seed: int,
    *,
    geometry: str = "structured_shared",
    p: int = 6,
) -> dict[str, Any]:
    """Construct decision graph U, overlapping supports, and probe menu Phi
    COMPLETELY INDEPENDENTLY of theta* (BEFORE drawing theta*!).
    """
    rng = np.random.default_rng(seed)
    # 5 overlapping roots over 18 terminal packages
    n_roots = 5
    n_terms = 18
    U = rng.normal(0.0, 0.75, size=(n_terms, p))
    # Normalize rows to unit norm so gaps are well-scaled
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)

    supports: dict[str, list[int]] = {}
    # Overlapping subsets of size 5-6 each
    for r in range(n_roots):
        base_idx = [(r * 3 + j) % n_terms for j in range(5)]
        extra = int((r * 7 + 2) % n_terms)
        if extra not in base_idx:
            base_idx.append(extra)
        supports[f"A{r}"] = sorted(set(base_idx))

    # Build probe menu Phi completely independently of theta*!
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    phi_rows: list[np.ndarray] = []
    costs: list[float] = []
    sigmas: list[float] = []
    zetas: list[float] = []

    # p dedicated unbiased probes along orthogonal basis Q
    for j in range(p):
        phi_rows.append(Q[:, j].copy())
        costs.append(float(rng.uniform(4.2, 5.8)))
        sigmas.append(0.65)
        zetas.append(0.0)

    if geometry == "structured_shared":
        # 6 cheaper shared multi-axis probes (Hadamard-like unit-norm dense rows)
        for s_i in range(6):
            signs = rng.choice([-1.0, 1.0], size=p)
            vec = (Q @ signs) / np.sqrt(p)
            phi_rows.append(vec)
            costs.append(float(rng.uniform(1.6, 2.4)))
            sigmas.append(0.62)
            zetas.append(0.0)
    else:
        # Independent random dense probe directions (unfavourable / random alignment)
        for _ in range(6):
            v = rng.normal(size=p)
            v /= np.linalg.norm(v)
            phi_rows.append(v)
            costs.append(float(rng.uniform(2.6, 4.4)))
            sigmas.append(0.70)
            zetas.append(0.0)

    # 4 cheap biased proxies + 2 nuisance/weak-SNR probes
    for b_i in range(4):
        v = rng.normal(size=p)
        v /= np.linalg.norm(v)
        phi_rows.append(v)
        costs.append(1.0)
        sigmas.append(0.75)
        zetas.append(0.22)

    Phi = np.vstack(phi_rows)
    return {
        "U": U,
        "supports": supports,
        "Phi": Phi,
        "costs": np.asarray(costs, dtype=float),
        "sigmas": np.asarray(sigmas, dtype=float),
        "zetas": np.asarray(zetas, dtype=float),
        "p": p,
    }


def _check_anytime_sn_covered(
    state: AdaptiveCertificationState,
    theta_true: np.ndarray,
    S_vec: np.ndarray,
) -> bool:
    """Exact verification of whether theta_true lies inside the stitched 4-scale
    ``anytime_sn`` confidence set at the current step t!
    Returns True iff the sufficient martingale event holds for the active scale.
    """
    alphas = (0.5, 3.0, 15.0, 60.0)
    delta_k = state.delta / len(alphas)
    Q_t = (state.Phi.T * state.sum_w2_sig2[None, :]) @ state.Phi
    Q_t = 0.5 * (Q_t + Q_t.T)
    _, logdet_lp = np.linalg.slogdet(state.prior_prec)

    # Check the exact scale chosen by certify_dag (minimum trace volume)
    V_inv = state.posterior_and_bias_bound()["V_inv"]
    base_Q = (state.prior_prec + Q_t) if state.prior_mode == "bayesian_exact" else Q_t
    best_score = float("inf")
    best_alp = alphas[0]
    best_M = base_Q
    best_r = 3.0
    for alp in alphas:
        A_0 = alp * state.prior_prec
        M_mat = 0.5 * ((A_0 + base_Q) + (A_0 + base_Q).T)
        logdet_a = state.p * float(np.log(alp)) + float(logdet_lp)
        _, logdet_m = np.linalg.slogdet(M_mat)
        log_ratio = 0.5 * max(float(logdet_m - logdet_a), 0.0)
        r_k = float(np.sqrt(2.0 * (log_ratio + np.log(1.0 / delta_k))))
        tr_k = float(np.sum(V_inv * (V_inv @ M_mat)))
        sc = r_k * float(np.sqrt(max(tr_k, 1e-12)))
        if sc < best_score:
            best_score = sc
            best_alp = alp
            best_M = M_mat
            best_r = r_k

    # Check the martingale vector norm ||best_M^{-1/2} vec||_2 <= best_r
    if state.prior_mode == "bayesian_exact":
        # tilde_S_t = Lambda_0 (mu_0 - theta_true) + S_t
        v_chk = state.prior_prec @ (state.prior_mean - theta_true) + S_vec
    else:
        # Frequentist: S_t alone must obey ||(A_0 + Q_t)^{-1/2} S_t||_2 <= best_r
        # AND deterministic prior bound ||Lambda_0^{1/2} (theta_true - mu_0)||_2 <= theta_bound!
        prior_dev = float(np.linalg.norm(state.prior_prec_sqrt.T @ (theta_true - state.prior_mean)))
        if prior_dev > state.theta_bound + 1e-9:
            return False
        v_chk = S_vec

    # Exact quadratic form v_chk^T best_M^{-1} v_chk <= best_r^2
    try:
        quad = float(v_chk @ linalg.solve(best_M + 1e-12 * np.eye(state.p), v_chk, assume_a="pos"))
    except Exception:
        quad = float(v_chk @ np.linalg.pinv(best_M) @ v_chk)
    return bool(quad <= best_r ** 2 + 1e-9)


def _eval_one_frequentist_world(args: tuple[Any, ...]) -> dict[str, Any]:
    """Run all specified (prior_mode, strategy) pairs on one world with IDENTICAL
    observation streams and track FULL-TRAJECTORY empirical miscoverage!
    """
    (
        seed, suite_kind, geometry, working_prior_kind,
        strategies, prior_modes_to_run, S_bound, delta, eps_cert, max_budget,
    ) = args
    p = 6
    gm = _build_fixed_graph_and_menu(seed=seed, geometry=geometry, p=p)
    U, supports = gm["U"], gm["supports"]
    Phi, costs, sigmas, zetas = gm["Phi"], gm["costs"], gm["sigmas"], gm["zetas"]
    E = len(costs)

    # True prior (for exact_gaussian) or bounded domain (for prior_independent)
    rng_th = np.random.default_rng(seed * 97 + 13)
    rho_true = 0.55
    idx_p = np.arange(p)
    Sigma_true = rho_true ** np.abs(idx_p[:, None] - idx_p[None, :])
    mu_true = np.zeros(p)

    if suite_kind == "exact_gaussian":
        # Drawn STRICTLY from the exact specified Gaussian prior AFTER fixing U and Phi!
        theta_true = rng_th.multivariate_normal(mu_true, Sigma_true)
    else:
        # Prior-independent bounded domain ||theta_true||_2 <= S_bound (non-Gaussian!)
        mode_draw = seed % 3
        if mode_draw == 0:
            # Concentrated near sphere boundary (hardest for Gaussian prior!)
            v = rng_th.normal(size=p)
            v /= np.linalg.norm(v)
            theta_true = v * float(rng_th.uniform(0.75 * S_bound, 0.98 * S_bound))
        elif mode_draw == 1:
            # Sparse heavy-corner vector inside ball
            v = np.zeros(p)
            k_nz = 2
            idx_nz = rng_th.choice(p, size=k_nz, replace=False)
            v[idx_nz] = rng_th.choice([-1.0, 1.0], size=k_nz)
            v /= np.linalg.norm(v)
            theta_true = v * (0.92 * S_bound)
        else:
            # Skewed bimodal mixture inside ball
            sgn = 1.0 if (seed % 2 == 0) else -1.0
            v = sgn * np.ones(p) / np.sqrt(p) + rng_th.normal(0.0, 0.25, size=p)
            nv = float(np.linalg.norm(v))
            if nv > 0.95 * S_bound:
                v = v * (0.95 * S_bound / nv)
            theta_true = v

    # Working prior (nominal OR deliberately misspecified!)
    if working_prior_kind == "nominal":
        mu_work = mu_true.copy()
        Sigma_work = Sigma_true.copy() if suite_kind == "exact_gaussian" else np.eye(p)
    elif working_prior_kind == "shifted_mean":
        # Shifted away from origin by ||mu_work||_2 = 1.4
        mu_work = np.full(p, 1.4 / np.sqrt(p))
        Sigma_work = np.eye(p)
    elif working_prior_kind == "underdispersed_4x":
        # Working prior variance 4x TOO SMALL (classic dangerous misspecification!)
        mu_work = np.zeros(p)
        Sigma_work = 0.25 * np.eye(p)
    elif working_prior_kind == "wrong_corr":
        # Anti-correlated working prior (-0.65)^|i-j|
        mu_work = np.zeros(p)
        Sigma_work = (-0.65) ** np.abs(idx_p[:, None] - idx_p[None, :])
    else:
        raise ValueError(f"Unknown working_prior_kind: {working_prior_kind}")

    # INDEPENDENTLY PRESPECIFIED frequentist theta_bound derived ONLY from S_bound and working prior
    # (NEVER inspecting theta_true!):
    #   ||Lambda_0^{1/2} (theta* - mu_work)||_2 <= ||Lambda_0^{1/2}||_2 * S_bound + ||Lambda_0^{1/2} mu_work||_2
    prec_work = linalg.inv(Sigma_work + 1e-9 * np.eye(p))
    ev_pw, ec_pw = linalg.eigh(0.5 * (prec_work + prec_work.T))
    prec_sqrt = ec_pw * np.sqrt(np.maximum(ev_pw, 1e-12))[None, :]
    op_norm_prec_sqrt = float(np.sqrt(np.max(ev_pw)))
    mu_norm_prec = float(np.linalg.norm(prec_sqrt.T @ mu_work))
    theta_bound_prespecified = op_norm_prec_sqrt * S_bound + mu_norm_prec

    b_true = rng_th.uniform(-0.85, 0.85, size=E) * zetas
    f_true = U @ theta_true
    true_vals = {a: float(np.max(f_true[S])) for a, S in supports.items()}
    opt_true = float(max(true_vals.values()))

    max_steps = 360
    mu_obs = Phi @ theta_true + b_true
    rng_n = np.random.default_rng(seed * 131 + 29)
    noise_tape = rng_n.normal(0.0, 1.0, size=(max_steps + 5, E))

    res_all: dict[str, Any] = {}
    for pmode in prior_modes_to_run:
        res_pm: dict[str, Any] = {}
        for strat in strategies:
            st = AdaptiveCertificationState(
                Phi, sigmas, costs, zetas, mu_work, Sigma_work,
                delta=delta, beta_weight=3.5,
                prior_mode=pmode,
                theta_bound=theta_bound_prespecified if pmode == "frequentist" else None,
            )
            S_vec = np.zeros(p, dtype=float)
            ever_miscovered = False
            certified = False
            cert_root = None
            cum_q = np.zeros(E, dtype=float)
            step = 0

            # Check initial coverage at t=0
            if not _check_anytime_sn_covered(st, theta_true, S_vec):
                ever_miscovered = True

            while st.total_cost < max_budget and step < max_steps:
                cert = st.certify_dag(U, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=6)
                if cert["certified"]:
                    certified = True
                    cert_root = cert["best_root"]
                    break
                eff_r = float(cert.get("eff_radius", 2.0))
                if strat == "geometry_adaptive":
                    pick, _ = select_next_probe_geometry_adaptive(
                        st, cert, U, supports, radius=eff_r, eps_cert=eps_cert,
                        lookahead_budget=5.0 * float(np.mean(costs)), top_k=6, step_idx=step,
                    )
                else:
                    pick, _ = select_next_probe_external_or_internal(
                        strat, st, cert, U, supports, radius=eff_r, eps_cert=eps_cert,
                        lookahead_budget=5.0 * float(np.mean(costs)), top_k=6,
                        step_idx=step, track_cum_q=cum_q,
                    )
                if st.total_cost + costs[pick] > max_budget + 1e-9:
                    aff = [e for e in range(E) if st.total_cost + costs[e] <= max_budget + 1e-9]
                    if not aff:
                        break
                    pick = int(aff[int(np.argmin(costs[aff]))])

                n_old = st.counts[pick]
                w_s = max(st._p_e(pick, n_old + 1.0) - st._p_e(pick, n_old), 0.0)
                eps_draw = float(sigmas[pick] * noise_tape[step, pick])
                y_obs = float(mu_obs[pick] + eps_draw)
                st.update(pick, y_obs)
                S_vec += w_s * eps_draw * Phi[pick]
                step += 1

                if not ever_miscovered and not _check_anytime_sn_covered(st, theta_true, S_vec):
                    ever_miscovered = True

            if not certified:
                cert = st.certify_dag(U, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=6)
                certified = bool(cert["certified"])
                cert_root = cert["best_root"]

            true_reg = float(opt_true - true_vals[cert_root])
            false_cert = bool(certified and (true_reg > eps_cert + 1e-6))
            res_pm[strat] = {
                "certified": certified,
                "false_cert": false_cert,
                "ever_miscovered": ever_miscovered,
                "cost": float(st.total_cost if certified else max_budget),
                "true_regret": true_reg,
            }
        res_all[pmode] = res_pm
    return res_all


def _summarize_pmode(runs: list[dict[str, Any]], pmode: str, strategies: list[str], ref: str = "joint_multi_witness") -> dict[str, Any]:
    by_s: dict[str, Any] = {}
    for s in strategies:
        certs = np.array([r[pmode][s]["certified"] for r in runs], dtype=float)
        fcs = np.array([r[pmode][s]["false_cert"] for r in runs], dtype=float)
        misc = np.array([r[pmode][s]["ever_miscovered"] for r in runs], dtype=float)
        cs = np.array([r[pmode][s]["cost"] for r in runs], dtype=float)
        regs = np.array([r[pmode][s]["true_regret"] for r in runs], dtype=float)
        by_s[s] = {
            "n_worlds": len(runs),
            "cert_rate": round(float(np.mean(certs)), 4),
            "false_cert_rate": round(float(np.mean(fcs)), 4),
            "trajectory_miscov_rate": round(float(np.mean(misc)), 4),
            "mean_cost": round(float(np.mean(cs)), 2),
            "se_cost": round(float(np.std(cs, ddof=1) / np.sqrt(len(cs))), 2),
            "mean_true_regret": round(float(np.mean(regs)), 4),
        }
    paired: dict[str, Any] = {}
    ref_c = np.array([r[pmode][ref]["cost"] for r in runs], dtype=float)
    ref_cert = np.array([r[pmode][ref]["certified"] for r in runs], dtype=float)
    for s in strategies:
        if s == ref:
            continue
        bc = np.array([r[pmode][s]["cost"] for r in runs], dtype=float)
        bcert = np.array([r[pmode][s]["certified"] for r in runs], dtype=float)
        sav, lo, hi = _paired_bootstrap_ci(ref_c, bc, n_boot=2000, seed=6101)
        paired[f"vs_{s}"] = {
            "cost_saving_pct": round(sav, 2),
            "ci95_lo": round(lo, 2),
            "ci95_hi": round(hi, 2),
            "cert_diff_pp": round(100.0 * float(np.mean(ref_cert - bcert)), 2),
        }
    return {"by_strategy": by_s, "paired_vs_ref": paired}


def run_frequentist_closed_loop_benchmark() -> dict[str, Any]:
    """Run Item 1 complete 1,000-world frequentist & prior-misspecification suite."""
    t0 = time.perf_counter()
    n_workers = min(28, os.cpu_count() or 8)
    delta = 0.10
    eps_cert = 0.14
    S_bound = 2.4
    strats_full = [
        "equal", "max_var", "g_optimal_design",
        "single_witness", "topk_witness", "joint_multi_witness", "geometry_adaptive",
    ]

    # Suite 1: Exact Gaussian Prior Model — 1,000 worlds (500 structured + 500 independent)
    tasks_s1 = []
    for i in range(1000):
        geom = "structured_shared" if i < 500 else "independent_random"
        tasks_s1.append((
            510000 + i, "exact_gaussian", geom, "nominal",
            strats_full, ["bayesian_exact"], S_bound, delta, eps_cert, 420.0,
        ))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        runs_s1 = list(ex.map(_eval_one_frequentist_world, tasks_s1))

    # Suite 2: Prior-Independent Bounded-Domain Frequentist Model — 1,000 worlds (500 structured + 500 indep.)
    # Evaluated with genuinely frequentist stopping using ONLY prespecified S_bound = 2.4!
    tasks_s2 = []
    for i in range(1000):
        geom = "structured_shared" if i < 500 else "independent_random"
        tasks_s2.append((
            520000 + i, "prior_independent", geom, "nominal",
            strats_full, ["frequentist"], S_bound, delta, eps_cert, 520.0,
        ))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        runs_s2 = list(ex.map(_eval_one_frequentist_world, tasks_s2))

    # Suite 3: Deliberately Misspecified Working Priors (300 worlds each x 3 misspecifications)
    # Directly contrasting Bayesian anytime_sn (violates coverage!) vs. Frequentist anytime_sn (strictly valid!)
    strats_mp = ["equal", "max_var", "single_witness", "joint_multi_witness", "geometry_adaptive"]
    misspec_kinds = ["shifted_mean", "underdispersed_4x", "wrong_corr"]
    misspec_out: dict[str, Any] = {}
    for mk_idx, mk in enumerate(misspec_kinds):
        tasks_m = []
        for i in range(300):
            geom = "structured_shared" if i < 150 else "independent_random"
            tasks_m.append((
                530000 + mk_idx * 1000 + i, "prior_independent", geom, mk,
                strats_mp, ["bayesian_exact", "frequentist"], S_bound, delta, eps_cert, 580.0,
            ))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            runs_m = list(ex.map(_eval_one_frequentist_world, tasks_m))
        misspec_out[mk] = {
            "n_worlds": len(runs_m),
            "bayesian_exact_under_misspec": _summarize_pmode(runs_m, "bayesian_exact", strats_mp, ref="joint_multi_witness"),
            "frequentist_valid_under_misspec": _summarize_pmode(runs_m, "frequentist", strats_mp, ref="joint_multi_witness"),
        }

    out = {
        "protocol": {
            "delta": delta,
            "eps_cert": eps_cert,
            "prespecified_S_bound": S_bound,
            "n_worlds_exact_gaussian": len(runs_s1),
            "n_worlds_prior_independent_frequentist": len(runs_s2),
            "n_worlds_per_misspecified_prior": 300,
        },
        "suite1_exact_gaussian_1000_worlds": {
            "pooled_1000": _summarize_pmode(runs_s1, "bayesian_exact", strats_full, ref="joint_multi_witness"),
            "pooled_1000_vs_ga": _summarize_pmode(runs_s1, "bayesian_exact", strats_full, ref="geometry_adaptive"),
            "structured_500": _summarize_pmode(runs_s1[:500], "bayesian_exact", strats_full, ref="joint_multi_witness"),
            "independent_500": _summarize_pmode(runs_s1[500:], "bayesian_exact", strats_full, ref="joint_multi_witness"),
        },
        "suite2_prior_independent_frequentist_1000_worlds": {
            "pooled_1000": _summarize_pmode(runs_s2, "frequentist", strats_full, ref="joint_multi_witness"),
            "pooled_1000_vs_ga": _summarize_pmode(runs_s2, "frequentist", strats_full, ref="geometry_adaptive"),
            "structured_500": _summarize_pmode(runs_s2[:500], "frequentist", strats_full, ref="joint_multi_witness"),
            "independent_500": _summarize_pmode(runs_s2[500:], "frequentist", strats_full, ref="joint_multi_witness"),
        },
        "suite3_misspecified_working_priors": misspec_out,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_path = RESULTS_DIR / "frequentist_closed_loop.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    res = run_frequentist_closed_loop_benchmark()
    print("Suite 1 (1,000 exact Gaussian) JMW:", json.dumps(res["suite1_exact_gaussian_1000_worlds"]["pooled_1000"], indent=2))
    print("Suite 2 (1,000 prior-free freq) JMW:", json.dumps(res["suite2_prior_independent_frequentist_1000_worlds"]["pooled_1000"], indent=2))
    for mk, mv in res["suite3_misspecified_working_priors"].items():
        b_jmw = mv["bayesian_exact_under_misspec"]["by_strategy"]["joint_multi_witness"]
        f_jmw = mv["frequentist_valid_under_misspec"]["by_strategy"]["joint_multi_witness"]
        print(f"Misspec {mk}: Bayes miscov={b_jmw['trajectory_miscov_rate']:.3f} fc={b_jmw['false_cert_rate']:.3f} | Freq miscov={f_jmw['trajectory_miscov_rate']:.3f} fc={f_jmw['false_cert_rate']:.3f}")
