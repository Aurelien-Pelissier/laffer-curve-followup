"""Geometry-Adaptive Acquisition Policy & Disentangled Phase Diagrams (Item 5).

Develops a principled ``geometry_adaptive`` acquisition rule that uses ONLY the
current certificate and probe menu (zero look-ahead leakage!) to decide at each
step whether shared multi-witness optimization or focused single-witness design
is superior for the local witness geometry:

  1. Extracts near-binding violating witnesses G_t = {g_{1,t}, ..., g_{k_v,t}}
     and computes geometric diagnostics (effective co-binding count k_eff,
     cross-witness sharing leverage S_eff).
  2. When k_v == 1, directly takes single-witness design.
  3. When k_v >= 2, evaluates BOTH candidate selections (``single_witness`` and
     ``joint_multi_witness``) at a common look-ahead budget dB_look under the
     exact working uncertainty model, comparing:
       (a) empirical cross-witness sharing index S_eff of the MW candidate probe
           (exact online analogue of Proposition 6's Hadamard sharing ratio!), AND
       (b) predicted total weighted uncertainty drop & worst remaining certificate
           violation across all co-binding rivals.
     Automatically selects multi-witness mode when shared probes genuinely inform
     multiple co-binding contrasts; switches cleanly to single-witness mode on
     dedicated/adverse probe menus!

Evaluates ``geometry_adaptive`` on:
  - 360 completely fresh held-out worlds across all 6 independent measurement-
    geometry families (60 worlds/family, seeds 820000+) under valid ``anytime_sn``.
  - THREE DISENTANGLED PHASE DIAGRAMS varying one physical factor at a time:
      (A) Directional alignment m in {1, 2, 3, 4} (fixed cost ratio & noise ratio),
      (B) Cost ratio c_shared/c_ded in {0.25, 0.50, 0.85, 1.35} (fixed align & noise),
      (C) Noise ratio sig_shared/sig_ded in {0.55, 0.90, 1.30, 1.80} (fixed align & cost).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from typing import Any

import numpy as np

from .adaptive_certification import AdaptiveCertificationState
from .external_baselines import select_next_probe_external_or_internal
from .geometry_phase_diagram import _load_empirical_afg_corr_block, generate_independent_geometry_world
from .multi_witness_acquisition import select_next_probe_same_menu
from .paths import RESULTS_DIR


def _paired_bootstrap_ci(
    ref_costs: np.ndarray,
    base_costs: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 7101,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for percentage cost saving 100*(1 - mean(ref)/mean(base))."""
    ref = np.asarray(ref_costs, dtype=float)
    base = np.asarray(base_costs, dtype=float)
    n = len(ref)
    pt = 100.0 * (1.0 - float(np.mean(ref)) / max(float(np.mean(base)), 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = 100.0 * (1.0 - np.mean(ref[idx], axis=1) / np.maximum(np.mean(base[idx], axis=1), 1e-12))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _paired_bootstrap_diff_ci(
    ref_vals: np.ndarray,
    base_vals: np.ndarray,
    *,
    scale: float = 1.0,
    n_boot: int = 2000,
    seed: int = 7102,
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for scaled mean difference scale * mean(ref - base)."""
    diffs = scale * (np.asarray(ref_vals, dtype=float) - np.asarray(base_vals, dtype=float))
    n = len(diffs)
    pt = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return pt, float(lo), float(hi)


# ---------------------------------------------------------------------------
# 1. Geometry-Adaptive Acquisition Selector
# ---------------------------------------------------------------------------
def select_next_probe_geometry_adaptive(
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
    sharing_threshold: float = 1.28,
) -> tuple[int, dict[str, Any]]:
    """Geometry-adaptive probe selector switching dynamically between
    ``single_witness`` and ``joint_multi_witness`` using ONLY the current
    certificate and probe menu (zero look-ahead leakage!).
    """
    t0 = time.perf_counter()
    Phi = state.Phi
    costs = state.costs
    sig2 = state.sig2
    zetas = state.zetas
    bw2 = max(state.beta, 1.0) ** 2
    B_plan = float(lookahead_budget) if lookahead_budget is not None else float(5.0 * np.mean(costs))

    aw_list = cert.get("active_witnesses", [])
    best_a = cert["best_root"]
    viol_wits = [w for w in aw_list if w["root"] == best_a and w["D_socp_plus_bias"] > eps_cert + 1e-9]
    if not viol_wits:
        viol_wits = [w for w in aw_list if w["root"] == best_a][:1]
    if not viol_wits:
        viol_wits = aw_list[:1]

    # Single binding rival -> exact single-witness design directly (zero overhead!)
    if len(viol_wits) <= 1:
        e_sw, _ = select_next_probe_same_menu(
            "single_witness", state, cert, U, supports,
            radius=radius, eps_cert=eps_cert,
            lookahead_budget=B_plan, top_k=top_k, step_idx=step_idx,
        )
        return e_sw, {
            "mode": "single_witness",
            "k_viol": len(viol_wits),
            "S_eff": 1.0,
            "elapsed_ms": 1000.0 * (time.perf_counter() - t0),
        }

    k_v = min(len(viol_wits), 6)
    viol_wits = viol_wits[:k_v]
    G_v = np.vstack([w["g_param"] for w in viol_wits])
    v_vec = np.array([max(w["D_socp_plus_bias"] - eps_cert, 1e-5) for w in viol_wits], dtype=float)
    w_prox = (v_vec / max(float(v_vec[0]), 1e-6)) ** 2
    k_eff = float((np.sum(w_prox) ** 2) / max(float(np.sum(w_prox ** 2)), 1e-12))

    # Candidate A: Single-witness probe
    e_sw, _ = select_next_probe_same_menu(
        "single_witness", state, cert, U, supports,
        radius=radius, eps_cert=eps_cert,
        lookahead_budget=B_plan, top_k=top_k, step_idx=step_idx,
    )
    # Candidate B: Joint multi-witness probe
    e_mw, _ = select_next_probe_same_menu(
        "joint_multi_witness", state, cert, U, supports,
        radius=radius, eps_cert=eps_cert,
        lookahead_budget=B_plan, top_k=top_k, step_idx=step_idx,
    )
    if e_sw == e_mw:
        return e_mw, {
            "mode": "agree",
            "k_viol": k_v,
            "k_eff": round(k_eff, 3),
            "S_eff": 1.0,
            "elapsed_ms": 1000.0 * (time.perf_counter() - t0),
        }

    def _work_radii(n_vec: np.ndarray) -> np.ndarray:
        eff_p = np.where(
            n_vec > 0.0,
            1.0 / (sig2 / np.maximum(n_vec, 1e-12) + (zetas ** 2) / bw2),
            0.0,
        )
        Lam = state.prior_prec + (Phi.T * eff_p[None, :]) @ Phi
        V = np.linalg.inv(Lam + 1e-12 * np.eye(state.p))
        H = V @ (Phi.T * eff_p[None, :])
        sd_v = np.sqrt(np.maximum(np.sum((G_v @ V) * G_v, axis=1), 0.0))
        b_v = np.sum(np.abs(G_v @ H) * zetas[None, :], axis=1)
        return float(radius) * sd_v + b_v

    R0 = _work_radii(state.counts)

    # 1. Empirical cross-witness sharing index S_eff of candidate e_mw
    n_mw1 = state.counts.copy()
    n_mw1[e_mw] += 1.0
    dR_mw1 = np.maximum(R0 - _work_radii(n_mw1), 0.0)
    w_dR = w_prox * dR_mw1
    S_eff = float(np.sum(w_dR) / max(float(np.max(w_dR)), 1e-12))

    # 2. Equal-budget look-ahead comparison at dB_look
    dB_look = 3.0 * max(float(costs[e_sw]), float(costs[e_mw]), float(np.median(costs)))
    n_look_sw = state.counts.copy()
    n_look_sw[e_sw] += dB_look / max(float(costs[e_sw]), 1e-9)
    n_look_mw = state.counts.copy()
    n_look_mw[e_mw] += dB_look / max(float(costs[e_mw]), 1e-9)

    R_look_sw = _work_radii(n_look_sw)
    R_look_mw = _work_radii(n_look_mw)
    tot_gain_sw = float(np.sum(w_prox * np.maximum(R0 - R_look_sw, 0.0)))
    tot_gain_mw = float(np.sum(w_prox * np.maximum(R0 - R_look_mw, 0.0)))
    worst_viol_sw = float(np.max(v_vec - (R0 - R_look_sw)))
    worst_viol_mw = float(np.max(v_vec - (R0 - R_look_mw)))

    use_mw = bool(
        (S_eff >= sharing_threshold and tot_gain_mw >= 1.08 * tot_gain_sw)
        or (S_eff >= 1.18 and worst_viol_mw < worst_viol_sw - 1e-4)
    )
    chosen = e_mw if use_mw else e_sw
    return chosen, {
        "mode": "joint_multi_witness" if use_mw else "single_witness",
        "k_viol": k_v,
        "k_eff": round(k_eff, 3),
        "S_eff": round(S_eff, 3),
        "tot_gain_ratio": round(tot_gain_mw / max(tot_gain_sw, 1e-12), 3),
        "elapsed_ms": 1000.0 * (time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 2. Disentangled World Generator (Separates Alignment, Cost Ratio, and Noise Ratio!)
# ---------------------------------------------------------------------------
def _make_disentangled_world(
    seed: int,
    *,
    k_bind: int,
    alignment_m: int,
    cost_ratio: float,
    noise_ratio: float,
) -> dict[str, Any]:
    """Controlled world varying ONLY ONE physical property at a time:
      - ``alignment_m``: how many orthogonal witness directions each shared probe loads on
      - ``cost_ratio`` : c_shared / c_ded
      - ``noise_ratio``: sigma_shared / sigma_ded
    """
    rng = np.random.default_rng(seed)
    p = 8
    d_act = min(max(k_bind, 2), 6)
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    theta_true = 0.70 * Q[:, 0] + rng.normal(0.0, 0.22, size=p)
    prior_mean = np.zeros(p)
    prior_cov = np.eye(p) * 1.1

    n_roots = 4
    rows = []
    supports: dict[str, list[int]] = {f"R{r}": [] for r in range(n_roots)}
    u0 = Q[:, 0]
    rows.append(u0)
    supports["R0"].append(0)
    for c_i in range(2):
        uc = u0 - 0.14 * Q[:, (c_i % d_act) + 1]
        rows.append(uc)
        supports["R0"].append(len(rows) - 1)
        supports["R1"].append(len(rows) - 1)

    for j in range(k_bind):
        d_dir = Q[:, 1 + (j % d_act)]
        gap = float(rng.uniform(0.30, 0.44))
        cur_f0 = float(np.dot(u0, theta_true))
        proj_d = float(np.dot(d_dir, theta_true))
        alpha_s = (gap + 0.85 * proj_d) / max(cur_f0, 0.35)
        u_riv = (1.0 - alpha_s) * u0 + 0.85 * d_dir
        rows.append(u_riv)
        supports[f"R{1 + (j % (n_roots - 1))}"].append(len(rows) - 1)

    for f_i in range(6):
        uf = 0.50 * u0 + rng.normal(0.0, 0.30, size=p)
        rows.append(uf)
        supports[f"R{f_i % n_roots}"].append(len(rows) - 1)

    U = np.vstack(rows)
    f_true = U @ theta_true
    true_vals = {a: float(np.max(f_true[S])) for a, S in supports.items()}
    opt_true = float(max(true_vals.values()))

    c_ded = 7.5
    sig_ded = 0.25
    phi_list = [Q[:, j].copy() for j in range(p)]
    c_list = [c_ded] * p
    s_list = [sig_ded] * p
    z_list = [0.0] * p

    m_eff = min(max(alignment_m, 1), d_act)
    # Build orthonormal Hadamard-like shared probes spanning m_eff witness directions simultaneously!
    for s_i in range(8):
        if m_eff == 1:
            vec = Q[:, 1 + (s_i % d_act)].copy()
        else:
            idxs = [(s_i + t) % d_act for t in range(m_eff)]
            signs = np.array([1.0 if ((s_i >> t) & 1) == 0 else -1.0 for t in range(m_eff)], dtype=float)
            vec = np.zeros(p, dtype=float)
            for idx_d, sgn in zip(idxs, signs):
                vec += sgn * Q[:, 1 + idx_d]
            vec /= np.linalg.norm(vec)
        phi_list.append(vec)
        c_list.append(float(cost_ratio * c_ded))
        s_list.append(float(noise_ratio * sig_ded))
        z_list.append(0.0)

    for b_i in range(4):
        phi_list.append(Q[:, 1 + (b_i % d_act)].copy())
        c_list.append(1.0)
        s_list.append(0.30)
        z_list.append(0.22)
    for n_i in range(2):
        phi_list.append(Q[:, p - 1 - n_i].copy())
        c_list.append(1.4)
        s_list.append(0.32)
        z_list.append(0.0)

    Phi = np.vstack(phi_list)
    costs = np.asarray(c_list, dtype=float)
    sigmas = np.asarray(s_list, dtype=float)
    zetas = np.asarray(z_list, dtype=float)
    b_true = rng.uniform(-0.75, 0.75, size=len(zetas)) * zetas

    return {
        "seed": seed,
        "U": U,
        "supports": supports,
        "Phi": Phi,
        "sigmas": sigmas,
        "costs": costs,
        "zetas": zetas,
        "theta_true": theta_true,
        "b_true": b_true,
        "prior_mean": prior_mean,
        "prior_cov": prior_cov,
        "true_vals": true_vals,
        "opt_true": opt_true,
    }


def _eval_world_with_adaptive(args: tuple[dict[str, Any], list[str], int, float | None]) -> dict[str, Any]:
    """Evaluate strategies including ``geometry_adaptive`` under identical valid ``anytime_sn`` stopping."""
    world, strategies, seed, fixed_max_budget = args
    Phi = world["Phi"]
    sigmas = world["sigmas"]
    costs = world["costs"]
    zetas = world["zetas"]
    U = world["U"]
    supports = world["supports"]
    E = len(costs)

    delta = 0.10
    eps_cert = 0.14
    max_budget = float(fixed_max_budget) if fixed_max_budget is not None else float(120.0 * np.median(costs))
    max_steps = 400
    top_k = 8
    mu_obs_true = Phi @ world["theta_true"] + world["b_true"]
    rng = np.random.default_rng(seed)
    noise_tape = rng.normal(0.0, 1.0, size=(max_steps + 5, E))

    out: dict[str, Any] = {}
    for strat in strategies:
        t0 = time.perf_counter()
        st = AdaptiveCertificationState(
            Phi, sigmas, costs, zetas, world["prior_mean"], world["prior_cov"],
            delta=delta, beta_weight=3.5, prior_mode="bayesian_exact",
        )
        cum_q = np.zeros(E, dtype=float)
        certified = False
        cert_root = None
        step = 0
        mw_steps = 0
        sw_steps = 0
        while st.total_cost < max_budget and step < max_steps:
            cert = st.certify_dag(U, supports, cert_mode="anytime_sn", eps_cert=eps_cert, top_k=top_k)
            if cert["certified"]:
                certified = True
                cert_root = cert["best_root"]
                break
            eff_r = float(cert.get("eff_radius", 2.0))
            if strat == "geometry_adaptive":
                pick, info = select_next_probe_geometry_adaptive(
                    st, cert, U, supports,
                    radius=eff_r, eps_cert=eps_cert,
                    lookahead_budget=5.0 * float(np.mean(costs)),
                    top_k=top_k, step_idx=step,
                )
                if info["mode"] == "joint_multi_witness":
                    mw_steps += 1
                else:
                    sw_steps += 1
            else:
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
        out[strat] = {
            "certified": certified,
            "false_cert": false_cert,
            "cost": float(st.total_cost if certified else max_budget),
            "actual_cost": float(st.total_cost),
            "max_budget": float(max_budget),
            "cert_cost": float(st.total_cost) if certified else float("inf"),
            "cert_budget_frac": float(st.total_cost / max(max_budget, 1e-12)) if certified else float("inf"),
            "true_regret": true_reg,
            "ms_per_step": 1000.0 * (time.perf_counter() - t0) / max(step, 1),
            "mw_frac": float(mw_steps / max(mw_steps + sw_steps, 1)) if strat == "geometry_adaptive" else None,
        }
    return out


def _compute_budget_completion_curves(
    runs: list[dict[str, Any]],
    strategies: list[str],
    *,
    ref: str = "geometry_adaptive",
) -> dict[str, Any]:
    """Compute strict below-cap expenditure-completion curves (normalized budget
    fraction grid & absolute cost grid) AND matched-certification budget comparisons
    with paired bootstrap 95% CIs!
    """
    frac_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    abs_grid = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0]
    match_targets = [0.20, 0.30, 0.40, 0.50, 0.55]

    by_frac: dict[str, list[float]] = {}
    by_abs: dict[str, list[float]] = {}
    cert_fracs_map: dict[str, np.ndarray] = {}
    cert_costs_map: dict[str, np.ndarray] = {}

    for s in strategies:
        cf = np.array([r[s]["cert_budget_frac"] for r in runs], dtype=float)
        cc = np.array([r[s]["cert_cost"] for r in runs], dtype=float)
        cert_fracs_map[s] = cf
        cert_costs_map[s] = cc
        by_frac[s] = [round(float(np.mean(cf <= f + 1e-12)), 4) for f in frac_grid]
        by_abs[s] = [round(float(np.mean(cc <= b + 1e-9)), 4) for b in abs_grid]

    # Matched-certification budget thresholds: exact quantile of cert_cost / cert_budget_frac
    # at target completion level q (the minimum strict cap at which strategy achieves >= q completion!)
    matched: dict[str, Any] = {}
    n = len(runs)
    rng = np.random.default_rng(7401)
    boot_idx = rng.integers(0, n, size=(2000, n))

    def _threshold_at_q(arr: np.ndarray, q: float) -> float | None:
        fin = np.sort(arr)
        k_req = int(np.ceil(q * len(arr))) - 1
        if k_req < 0:
            return 0.0
        if k_req >= len(fin) or not np.isfinite(fin[k_req]):
            return None
        return float(fin[k_req])

    for q in match_targets:
        q_key = f"cert_{int(round(100 * q))}pct"
        row_q: dict[str, Any] = {"target_cert_rate": q, "budget_frac_required": {}, "abs_cost_required": {}, "paired_ref_saving_at_matched_cert": {}}
        for s in strategies:
            tf = _threshold_at_q(cert_fracs_map[s], q)
            tc = _threshold_at_q(cert_costs_map[s], q)
            row_q["budget_frac_required"][s] = round(tf, 4) if tf is not None else None
            row_q["abs_cost_required"][s] = round(tc, 2) if tc is not None else None

        # Paired bootstrap 95% CI on matched-cert cost saving vs single_witness & joint_multi_witness
        ref_cc = cert_costs_map[ref]
        ref_t = _threshold_at_q(ref_cc, q)
        for comp in ("single_witness", "joint_multi_witness", "max_var", "g_optimal_design"):
            if comp not in strategies or comp == ref:
                continue
            comp_cc = cert_costs_map[comp]
            comp_t = _threshold_at_q(comp_cc, q)
            if ref_t is None or comp_t is None or comp_t <= 1e-12:
                row_q["paired_ref_saving_at_matched_cert"][f"vs_{comp}"] = None
                continue
            pt_sav = 100.0 * (1.0 - ref_t / comp_t)
            b_savs = []
            k_req = int(np.ceil(q * n)) - 1
            for bi in range(boot_idx.shape[0]):
                sub = boot_idx[bi]
                r_s = np.sort(ref_cc[sub])[k_req]
                c_s = np.sort(comp_cc[sub])[k_req]
                if np.isfinite(r_s) and np.isfinite(c_s) and c_s > 1e-12:
                    b_savs.append(100.0 * (1.0 - r_s / c_s))
            if len(b_savs) >= 200:
                lo, hi = np.percentile(b_savs, [2.5, 97.5])
                row_q["paired_ref_saving_at_matched_cert"][f"vs_{comp}"] = {
                    "ref_cost": round(ref_t, 2),
                    "comp_cost": round(comp_t, 2),
                    "saving_pct": round(float(pt_sav), 2),
                    "ci95_lo": round(float(lo), 2),
                    "ci95_hi": round(float(hi), 2),
                    "boot_valid_frac": round(len(b_savs) / float(boot_idx.shape[0]), 3),
                }
            else:
                row_q["paired_ref_saving_at_matched_cert"][f"vs_{comp}"] = {
                    "ref_cost": round(ref_t, 2),
                    "comp_cost": round(comp_t, 2),
                    "saving_pct": round(float(pt_sav), 2),
                    "ci95_lo": None,
                    "ci95_hi": None,
                    "boot_valid_frac": round(len(b_savs) / float(boot_idx.shape[0]), 3),
                }
        matched[q_key] = row_q

    return {
        "budget_frac_grid": frac_grid,
        "completion_by_budget_frac": by_frac,
        "abs_cost_grid": abs_grid,
        "completion_by_abs_cost": by_abs,
        "matched_certification_comparison": matched,
    }


def _summarize_runs(runs: list[dict[str, Any]], strategies: list[str], ref: str = "geometry_adaptive") -> dict[str, Any]:
    by_s: dict[str, Any] = {}
    for s in strategies:
        certs = np.array([r[s]["certified"] for r in runs], dtype=float)
        fcs = np.array([r[s]["false_cert"] for r in runs], dtype=float)
        cs = np.array([r[s]["cost"] for r in runs], dtype=float)
        act_cs = np.array([r[s]["actual_cost"] for r in runs], dtype=float)
        regs = np.array([r[s]["true_regret"] for r in runs], dtype=float)
        ms = np.array([r[s]["ms_per_step"] for r in runs], dtype=float)
        d_s: dict[str, Any] = {
            "n_worlds": len(runs),
            "cert_rate": round(float(np.mean(certs)), 4),
            "false_cert_rate": round(float(np.mean(fcs)), 4),
            "mean_cost": round(float(np.mean(cs)), 2),
            "se_cost": round(float(np.std(cs, ddof=1) / np.sqrt(len(cs))), 2),
            "mean_actual_cost": round(float(np.mean(act_cs)), 2),
            "se_actual_cost": round(float(np.std(act_cs, ddof=1) / np.sqrt(len(act_cs))), 2),
            "mean_true_regret": round(float(np.mean(regs)), 4),
            "se_true_regret": round(float(np.std(regs, ddof=1) / np.sqrt(len(regs))), 4),
            "mean_ms_per_step": round(float(np.mean(ms)), 2),
        }
        if s == "geometry_adaptive":
            mws = [r[s]["mw_frac"] for r in runs if r[s]["mw_frac"] is not None]
            d_s["mean_mw_mode_frac"] = round(float(np.mean(mws)), 4) if mws else 0.0
        by_s[s] = d_s

    paired: dict[str, Any] = {}
    ref_c = np.array([r[ref]["cost"] for r in runs], dtype=float)
    ref_act = np.array([r[ref]["actual_cost"] for r in runs], dtype=float)
    ref_cert = np.array([r[ref]["certified"] for r in runs], dtype=float)
    ref_reg = np.array([r[ref]["true_regret"] for r in runs], dtype=float)
    for s in strategies:
        if s == ref:
            continue
        base_c = np.array([r[s]["cost"] for r in runs], dtype=float)
        base_act = np.array([r[s]["actual_cost"] for r in runs], dtype=float)
        base_cert = np.array([r[s]["certified"] for r in runs], dtype=float)
        base_reg = np.array([r[s]["true_regret"] for r in runs], dtype=float)
        sav, lo, hi = _paired_bootstrap_ci(ref_c, base_c, n_boot=2000, seed=7101)
        cdiff, clo, chi = _paired_bootstrap_diff_ci(ref_c, base_c, scale=1.0, n_boot=2000, seed=7103)
        act_sav, act_lo, act_hi = _paired_bootstrap_ci(ref_act, base_act, n_boot=2000, seed=7104)
        cert_d, cert_lo, cert_hi = _paired_bootstrap_diff_ci(ref_cert, base_cert, scale=100.0, n_boot=2000, seed=7105)
        reg_d, reg_lo, reg_hi = _paired_bootstrap_diff_ci(ref_reg, base_reg, scale=1.0, n_boot=2000, seed=7106)
        paired[f"vs_{s}"] = {
            "cost_saving_pct": round(sav, 2),
            "ci95_lo": round(lo, 2),
            "ci95_hi": round(hi, 2),
            "cost_diff_abs": round(cdiff, 2),
            "cost_diff_ci95_lo": round(clo, 2),
            "cost_diff_ci95_hi": round(chi, 2),
            "actual_cost_saving_pct": round(act_sav, 2),
            "actual_ci95_lo": round(act_lo, 2),
            "actual_ci95_hi": round(act_hi, 2),
            "cert_diff_pp": round(cert_d, 2),
            "cert_diff_ci95_lo": round(cert_lo, 2),
            "cert_diff_ci95_hi": round(cert_hi, 2),
            "regret_diff": round(reg_d, 4),
            "regret_diff_ci95_lo": round(reg_lo, 4),
            "regret_diff_ci95_hi": round(reg_hi, 4),
        }

    # Also include paired JMW vs single_witness for direct 3-way comparison
    paired_jmw_vs_sw: dict[str, Any] = {}
    if "joint_multi_witness" in strategies and "single_witness" in strategies:
        jc = np.array([r["joint_multi_witness"]["cost"] for r in runs], dtype=float)
        sc = np.array([r["single_witness"]["cost"] for r in runs], dtype=float)
        jcert = np.array([r["joint_multi_witness"]["certified"] for r in runs], dtype=float)
        scert = np.array([r["single_witness"]["certified"] for r in runs], dtype=float)
        jreg = np.array([r["joint_multi_witness"]["true_regret"] for r in runs], dtype=float)
        sreg = np.array([r["single_witness"]["true_regret"] for r in runs], dtype=float)
        sav, lo, hi = _paired_bootstrap_ci(jc, sc, n_boot=2000, seed=7111)
        cert_d, cert_lo, cert_hi = _paired_bootstrap_diff_ci(jcert, scert, scale=100.0, n_boot=2000, seed=7112)
        reg_d, reg_lo, reg_hi = _paired_bootstrap_diff_ci(jreg, sreg, scale=1.0, n_boot=2000, seed=7113)
        paired_jmw_vs_sw = {
            "cost_saving_pct": round(sav, 2),
            "ci95_lo": round(lo, 2),
            "ci95_hi": round(hi, 2),
            "cert_diff_pp": round(cert_d, 2),
            "cert_diff_ci95_lo": round(cert_lo, 2),
            "cert_diff_ci95_hi": round(cert_hi, 2),
            "regret_diff": round(reg_d, 4),
            "regret_diff_ci95_lo": round(reg_lo, 4),
            "regret_diff_ci95_hi": round(reg_hi, 4),
        }

    return {
        "by_strategy": by_s,
        "paired_vs_ref": paired,
        "paired_jmw_vs_sw": paired_jmw_vs_sw,
        "expenditure_completion_curves": _compute_budget_completion_curves(runs, strategies, ref=ref),
    }


def run_geometry_adaptive_suite(*, reuse_disentangled: bool = False) -> dict[str, Any]:
    """Run Item 5:
      1. 360 completely fresh held-out worlds across all 6 independent probe-geometry families.
      2. Three disentangled physical factor sweeps (alignment, cost ratio, noise ratio).
    """
    t0 = time.perf_counter()
    n_workers = min(24, os.cpu_count() or 8)

    families = [
        "hadamard_aligned",
        "highly_redundant_menu",
        "sparse_instrument_horizon",
        "random_independent",
        "empirically_calibrated_menu",
        "adverse_geometry",
    ]
    strats_6 = [
        "equal", "max_var", "g_optimal_design",
        "single_witness", "topk_witness", "joint_multi_witness", "geometry_adaptive",
    ]
    emp_corr = _load_empirical_afg_corr_block()
    tasks_a = []
    fam_tags = []
    for fi, fam in enumerate(families):
        for w_i in range(60):
            w_seed = 820000 + fi * 1000 + w_i
            w = generate_independent_geometry_world(fam, seed=w_seed, emp_corr=emp_corr)
            tasks_a.append((w, strats_6, w_seed * 13 + 7, None))
            fam_tags.append(fam)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        runs_a = list(ex.map(_eval_world_with_adaptive, tasks_a))

    by_family: dict[str, Any] = {}
    for fam in families:
        sub = [r for r, tag in zip(runs_a, fam_tags) if tag == fam]
        by_family[fam] = _summarize_runs(sub, strats_6, ref="geometry_adaptive")
    pooled_360 = _summarize_runs(runs_a, strats_6, ref="geometry_adaptive")

    out_path = RESULTS_DIR / "geometry_adaptive.json"
    if reuse_disentangled and out_path.exists():
        prev = json.loads(out_path.read_text())
        disentangled = prev["disentangled_phase_diagrams"]
        n_disentangled = int(prev["protocol"]["n_disentangled_worlds"])
    else:
        # Part B: Three Disentangled Physical Factor Sweeps
        strats_d = ["max_var", "single_witness", "joint_multi_witness", "geometry_adaptive"]
        k_grid = [2, 4, 6]
        n_rep_d = 18
        fixed_cap = 540.0

        align_grid = [1, 2, 3, 4]
        cost_grid = [0.25, 0.50, 0.85, 1.35]
        noise_grid = [0.55, 0.90, 1.30, 1.80]

        tasks_s1, meta_s1 = [], []
        for ai, am in enumerate(align_grid):
            for ki, kb in enumerate(k_grid):
                for r in range(n_rep_d):
                    sd = 840000 + ai * 1000 + ki * 100 + r
                    w = _make_disentangled_world(sd, k_bind=kb, alignment_m=am, cost_ratio=0.60, noise_ratio=1.00)
                    tasks_s1.append((w, strats_d, sd * 13 + 3, fixed_cap))
                    meta_s1.append((ai, ki))

        tasks_s2, meta_s2 = [], []
        for ci, cr in enumerate(cost_grid):
            for ki, kb in enumerate(k_grid):
                for r in range(n_rep_d):
                    sd = 850000 + ci * 1000 + ki * 100 + r
                    w = _make_disentangled_world(sd, k_bind=kb, alignment_m=4, cost_ratio=cr, noise_ratio=1.00)
                    tasks_s2.append((w, strats_d, sd * 13 + 5, fixed_cap))
                    meta_s2.append((ci, ki))

        tasks_s3, meta_s3 = [], []
        for ni, nr in enumerate(noise_grid):
            for ki, kb in enumerate(k_grid):
                for r in range(n_rep_d):
                    sd = 860000 + ni * 1000 + ki * 100 + r
                    w = _make_disentangled_world(sd, k_bind=kb, alignment_m=4, cost_ratio=0.60, noise_ratio=nr)
                    tasks_s3.append((w, strats_d, sd * 13 + 9, fixed_cap))
                    meta_s3.append((ni, ki))

        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            runs_s1 = list(ex.map(_eval_world_with_adaptive, tasks_s1))
            runs_s2 = list(ex.map(_eval_world_with_adaptive, tasks_s2))
            runs_s3 = list(ex.map(_eval_world_with_adaptive, tasks_s3))

        def _pack_sweep(runs_list: list[dict[str, Any]], meta_list: list[tuple[int, int]], x_grid: list[Any], name: str) -> dict[str, Any]:
            mat_mw_vs_sw = np.zeros((len(x_grid), len(k_grid)), dtype=float)
            mat_ga_vs_sw = np.zeros((len(x_grid), len(k_grid)), dtype=float)
            mat_ga_vs_mv = np.zeros((len(x_grid), len(k_grid)), dtype=float)
            mat_ga_mw_frac = np.zeros((len(x_grid), len(k_grid)), dtype=float)
            mat_ga_cert = np.zeros((len(x_grid), len(k_grid)), dtype=float)
            fc_max = 0.0
            for xi in range(len(x_grid)):
                for ki in range(len(k_grid)):
                    sub = [r for r, m in zip(runs_list, meta_list) if m == (xi, ki)]
                    c_sw = np.mean([r["single_witness"]["cost"] for r in sub])
                    c_mw = np.mean([r["joint_multi_witness"]["cost"] for r in sub])
                    c_ga = np.mean([r["geometry_adaptive"]["cost"] for r in sub])
                    c_mv = np.mean([r["max_var"]["cost"] for r in sub])
                    mat_mw_vs_sw[xi, ki] = round(100.0 * (1.0 - c_mw / max(c_sw, 1e-9)), 2)
                    mat_ga_vs_sw[xi, ki] = round(100.0 * (1.0 - c_ga / max(c_sw, 1e-9)), 2)
                    mat_ga_vs_mv[xi, ki] = round(100.0 * (1.0 - c_ga / max(c_mv, 1e-9)), 2)
                    mat_ga_mw_frac[xi, ki] = round(float(np.mean([r["geometry_adaptive"]["mw_frac"] for r in sub])), 3)
                    mat_ga_cert[xi, ki] = round(float(np.mean([r["geometry_adaptive"]["certified"] for r in sub])), 3)
                    for s in strats_d:
                        fc_max = max(fc_max, float(np.mean([r[s]["false_cert"] for r in sub])))
            return {
                "factor_name": name,
                "factor_grid": x_grid,
                "k_bind_grid": k_grid,
                "n_worlds_per_cell": n_rep_d,
                "max_false_cert_rate": round(fc_max, 4),
                "ga_cert_rate": mat_ga_cert.tolist(),
                "mw_saving_vs_sw_pct": mat_mw_vs_sw.tolist(),
                "ga_saving_vs_sw_pct": mat_ga_vs_sw.tolist(),
                "ga_saving_vs_mv_pct": mat_ga_vs_mv.tolist(),
                "ga_mw_activation_frac": mat_ga_mw_frac.tolist(),
            }

        disentangled = {
            "sweep1_alignment_fixed_cost0.60_noise1.00": _pack_sweep(runs_s1, meta_s1, align_grid, "alignment_m"),
            "sweep2_cost_ratio_fixed_align4_noise1.00": _pack_sweep(runs_s2, meta_s2, cost_grid, "cost_ratio"),
            "sweep3_noise_ratio_fixed_align4_cost0.60": _pack_sweep(runs_s3, meta_s3, noise_grid, "noise_ratio"),
        }
        n_disentangled = len(runs_s1) + len(runs_s2) + len(runs_s3)

    out = {
        "protocol": {
            "stopping_certificate": "anytime_sn_exact_bias_augmented",
            "delta": 0.10,
            "n_heldout_worlds_six_families": len(runs_a),
            "n_disentangled_worlds": n_disentangled,
            "paired_bootstrap_resamples": 2000,
            "strict_below_cap_frontier": True,
        },
        "heldout_six_families_360_worlds": {
            "pooled": pooled_360,
            "by_family": by_family,
        },
        "disentangled_phase_diagrams": disentangled,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    import sys
    reuse_d = "--part-a-only" in sys.argv
    res = run_geometry_adaptive_suite(reuse_disentangled=reuse_d)
    print("Pooled 360w paired:", json.dumps(res["heldout_six_families_360_worlds"]["pooled"]["paired_vs_ref"], indent=2))
    print("Pooled JMW vs SW:", json.dumps(res["heldout_six_families_360_worlds"]["pooled"]["paired_jmw_vs_sw"], indent=2))
    print("Matched cert:", json.dumps(res["heldout_six_families_360_worlds"]["pooled"]["expenditure_completion_curves"]["matched_certification_comparison"], indent=2))
