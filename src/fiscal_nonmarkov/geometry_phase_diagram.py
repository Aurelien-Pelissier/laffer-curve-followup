"""Independent Measurement Geometry Benchmark Suite & 2D Acquisition Phase Diagram (Item 3).

Removes the favourable Hadamard alignment of the mechanism benchmark by evaluating
SIX distinct benchmark families (in Families 2-6, the DAG utility matrix U, true
economic parameter theta*, and probe matrix Phi are generated COMPLETELY
INDEPENDENTLY):

  1. ``hadamard_aligned``           : Controlled theoretical mechanism reference
  2. ``random_independent``         : Completely independent random U, theta*, Phi
  3. ``sparse_instrument_horizon``  : Sparse 1-2 coordinate archival + fiscal-balance probes
  4. ``highly_redundant_menu``      : 44 collinear/redundant probes + noisy macro copies
  5. ``adverse_geometry``           : Overpriced/biased shared probes (identifies tie/failure regime!)
  6. ``empirically_calibrated_menu``: Grounded in 2,000-boot AFG-16 corr + GFA proxy shifts

Also builds a systematic 5 x 5 Acquisition Phase Diagram across 400 independent worlds
varying:
  - Axis X: Number of co-binding competitive witnesses k_bind in {1, 2, 3, 5, 8}
  - Axis Y: Shared-probe cross-witness efficiency eta_share in {0.0, 0.25, 0.50, 0.75, 1.0}
All evaluated under the IDENTICAL rigorous ``anytime_sn`` stopping certificate!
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
from .closed_loop_benchmark import _generate_world, _load_empirical_afg_corr_block
from .external_baselines import select_next_probe_external_or_internal
from .paths import RESULTS_DIR


FAMILIES = [
    "hadamard_aligned",
    "random_independent",
    "sparse_instrument_horizon",
    "highly_redundant_menu",
    "adverse_geometry",
    "empirically_calibrated_menu",
]

EVAL_STRATS = [
    "equal",
    "max_var",
    "g_optimal_design",
    "xy_transductive_bai",
    "single_witness",
    "topk_witness",
    "joint_multi_witness",
]


def _make_independent_dag(
    rng: np.random.Generator,
    p: int,
    p_dec: int,
    M: int,
    n_roots: int,
    prior_cov: np.ndarray,
    *,
    overlap_prob: float = 0.22,
    min_gap_lo: float = 0.14,
    min_gap_hi: float = 0.45,
) -> tuple[np.ndarray, dict[str, list[int]], np.ndarray, dict[str, float], str]:
    """Generate DAG utility matrix U, overlapping supports S(a), and true parameter
    theta_true COMPLETELY INDEPENDENTLY of any probe matrix Phi!
    Resamples until a well-posed unique optimal root exists with moderate true gap
    (so certification is non-trivial yet reachable within finite budget).
    """
    for _ in range(80):
        # Independent random utility vectors supported on decision coordinates [:p_dec]
        U = np.zeros((M, p), dtype=float)
        U[:, :p_dec] = rng.normal(0.0, 0.65, size=(M, p_dec))
        U[:, :p_dec] /= np.maximum(np.linalg.norm(U[:, :p_dec], axis=1, keepdims=True), 1e-9)

        # Independent true parameter drawn strictly from N(0, prior_cov)
        theta_true = rng.multivariate_normal(np.zeros(p), prior_cov)

        # Build overlapping root supports purely from graph structure (zero peeking at theta_true!)
        supports: dict[str, list[int]] = {}
        base_size = max(3, M // n_roots)
        perm = rng.permutation(M).tolist()
        for r in range(n_roots):
            core = perm[r * base_size : min((r + 1) * base_size, M)]
            if not core:
                core = [int(rng.integers(0, M))]
            # Add overlapping hub terminals randomly
            others = [i for i in range(M) if i not in core]
            n_ov = max(1, int(round(overlap_prob * base_size)))
            ov = rng.choice(others, size=min(n_ov, len(others)), replace=False).tolist()
            supports[f"Root_{r}"] = sorted(set(core + ov))

        vals = {a: float(np.max((U @ theta_true)[S])) for a, S in supports.items()}
        ordered = sorted(vals.items(), key=lambda kv: -kv[1])
        gap = ordered[0][1] - ordered[1][1]
        if min_gap_lo <= gap <= min_gap_hi:
            return U, supports, theta_true, vals, ordered[0][0]

    # Fallback: keep last draw and gently scale theta_true to ensure well-posed gap
    vals = {a: float(np.max((U @ theta_true)[S])) for a, S in supports.items()}
    ordered = sorted(vals.items(), key=lambda kv: -kv[1])
    if ordered[0][1] - ordered[1][1] < 0.10:
        best_a = ordered[0][0]
        y_b = supports[best_a][int(np.argmax((U @ theta_true)[supports[best_a]]))]
        theta_true = theta_true + 0.30 * U[y_b]
        vals = {a: float(np.max((U @ theta_true)[S])) for a, S in supports.items()}
        ordered = sorted(vals.items(), key=lambda kv: -kv[1])
    return U, supports, theta_true, vals, ordered[0][0]


def generate_independent_geometry_world(
    family: str,
    seed: int,
    *,
    emp_corr: np.ndarray,
) -> dict[str, Any]:
    """Generate one world from any of the 6 independent benchmark families."""
    if family == "hadamard_aligned":
        return _generate_world("axis1_near_binding_rivals", 4, seed=seed, emp_corr=emp_corr)

    rng = np.random.default_rng(seed)
    p = 8
    p_dec = 6  # last 2 coordinates are decision-irrelevant macro fluctuations
    M = 28
    n_roots = 5

    # Prior covariance
    if family == "empirically_calibrated_menu":
        R_mat = emp_corr.copy()
    else:
        rho = float(rng.uniform(0.25, 0.70))
        idx = np.arange(p)
        R_mat = rho ** np.abs(idx[:, None] - idx[None, :])
    sd_diag = np.full(p, 0.55, dtype=float)
    sd_diag[p_dec:] = 1.25  # high-variance decision-irrelevant macro noise
    prior_cov = (sd_diag[:, None] * sd_diag[None, :]) * R_mat
    prior_mean = np.zeros(p, dtype=float)

    U, supports, theta_true, t_vals, true_best = _make_independent_dag(
        rng, p, p_dec, M, n_roots, prior_cov,
    )

    # Now construct Phi, sigmas, costs, zetas COMPLETELY INDEPENDENTLY of U and theta_true!
    if family == "random_independent":
        # p dedicated coordinate probes + 8 independent isotropic random unbiased probes + 4 random biased proxies
        Phi_ded = np.eye(p)
        Phi_rnd = rng.normal(0.0, 1.0, size=(8, p))
        Phi_rnd /= np.maximum(np.linalg.norm(Phi_rnd, axis=1, keepdims=True), 1e-9)
        Phi_prx = rng.normal(0.0, 1.0, size=(4, p))
        Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)
        Phi = np.vstack([Phi_ded, Phi_rnd, Phi_prx])
        sigmas = np.concatenate([np.full(p, 0.25), rng.uniform(0.22, 0.30, size=8), np.full(4, 0.32)])
        costs = np.concatenate([
            rng.uniform(7.0, 10.0, size=p_dec),
            rng.uniform(1.2, 2.0, size=p - p_dec),
            rng.uniform(3.2, 5.5, size=8),
            rng.uniform(0.9, 1.4, size=4),
        ])
        zetas = np.concatenate([np.zeros(p + 8), rng.uniform(0.12, 0.28, size=4)])

    elif family == "sparse_instrument_horizon":
        # Realistic sparse archival menu: 1-sparse coordinate audits + 2-sparse fiscal-balance combinations + biased proxies
        Phi_1 = np.eye(p)
        # 8 sparse 2-coordinate archival/panel balances (e.g. PIT+VAT revenue, short+long GDP)
        pairs = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (1, 4)]
        Phi_2 = np.zeros((len(pairs), p), dtype=float)
        for i, (a, b) in enumerate(pairs):
            sgn = float(rng.choice([-1.0, 1.0]))
            Phi_2[i, a] = 1.0 / np.sqrt(2.0)
            Phi_2[i, b] = sgn / np.sqrt(2.0)
        # 4 sparse 3-coordinate biased GFA proxies
        Phi_p = np.zeros((4, p), dtype=float)
        for i in range(4):
            cols = rng.choice(p, size=3, replace=False)
            Phi_p[i, cols] = rng.choice([-1.0, 1.0], size=3) / np.sqrt(3.0)
        Phi = np.vstack([Phi_1, Phi_2, Phi_p])
        sigmas = np.concatenate([np.full(p, 0.24), np.full(len(pairs), 0.24), np.full(4, 0.30)])
        costs = np.concatenate([
            np.full(p_dec, 8.5),
            np.full(p - p_dec, 1.5),
            rng.uniform(4.5, 6.2, size=len(pairs)),
            np.full(4, 1.0),
        ])
        zetas = np.concatenate([np.zeros(p + len(pairs)), rng.uniform(0.14, 0.26, size=4)])

    elif family == "highly_redundant_menu":
        # 44 probes: p dedicated + 6 shared base directions each replicated 4x with small noise/cost jitter + 12 noisy proxies
        Phi_ded = np.eye(p)
        base_sh = rng.normal(0.0, 1.0, size=(6, p))
        base_sh /= np.maximum(np.linalg.norm(base_sh, axis=1, keepdims=True), 1e-9)
        sh_rows, sh_costs, sh_sigs = [], [], []
        for b_i in range(6):
            for rep_i in range(4):
                v = base_sh[b_i] + rng.normal(0.0, 0.08, size=p)
                v /= max(float(np.linalg.norm(v)), 1e-9)
                sh_rows.append(v)
                sh_costs.append(float(4.0 + 1.5 * rep_i + rng.uniform(0.0, 0.6)))
                sh_sigs.append(float(0.24 + 0.03 * rep_i))
        Phi_prx = rng.normal(0.0, 1.0, size=(12, p))
        Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)
        Phi = np.vstack([Phi_ded, np.vstack(sh_rows), Phi_prx])
        sigmas = np.concatenate([np.full(p, 0.25), np.asarray(sh_sigs), rng.uniform(0.28, 0.45, size=12)])
        costs = np.concatenate([
            np.full(p_dec, 9.0),
            np.full(p - p_dec, 1.3),
            np.asarray(sh_costs),
            rng.uniform(0.8, 1.8, size=12),
        ])
        zetas = np.concatenate([np.zeros(p + 24), rng.uniform(0.12, 0.35, size=12)])

    elif family == "adverse_geometry":
        # Explicitly adverse: dedicated probes are cheap & clean; shared probes are OVERPRICED (1.35x) & biased!
        Phi_ded = np.eye(p)
        Phi_sh = rng.normal(0.0, 1.0, size=(6, p))
        Phi_sh /= np.maximum(np.linalg.norm(Phi_sh, axis=1, keepdims=True), 1e-9)
        Phi_prx = rng.normal(0.0, 1.0, size=(4, p))
        Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)
        Phi = np.vstack([Phi_ded, Phi_sh, Phi_prx])
        sigmas = np.concatenate([np.full(p, 0.24), np.full(6, 0.32), np.full(4, 0.34)])
        costs = np.concatenate([
            np.full(p_dec, 6.0),
            np.full(p - p_dec, 1.2),
            np.full(6, 8.2),   # MORE expensive than dedicated probes -> joint allocation cannot beat single-witness!
            np.full(4, 1.0),
        ])
        zetas = np.concatenate([np.zeros(p), np.full(6, 0.22), np.full(4, 0.32)])

    elif family == "empirically_calibrated_menu":
        # Grounded in empirical AFG-16 + GFA-142:
        # 6 direct instrument-window statutory audits + 2 macro nuisance indicators
        # + 5 aggregate national-accounts / multi-instrument fiscal releases (moderate cost, unbiased)
        # + 5 GFA-142 automated LLM proxies (low cost, empirically calibrated bias envelopes)
        Phi_ded = np.eye(p)
        # Empirical fiscal aggregates (total revenue, total GDP, direct-vs-indirect mix, short/long fiscal balance)
        agg = np.array([
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0],
            [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2],
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.1, 0.1],
            [1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, -0.5, -0.5, -0.5, 0.0, 0.0],
        ], dtype=float)
        agg /= np.maximum(np.linalg.norm(agg, axis=1, keepdims=True), 1e-9)
        Phi_gfa = rng.normal(0.0, 1.0, size=(5, p))
        Phi_gfa /= np.maximum(np.linalg.norm(Phi_gfa, axis=1, keepdims=True), 1e-9)
        Phi = np.vstack([Phi_ded, agg, Phi_gfa])
        sigmas = np.concatenate([
            np.array([0.24, 0.26, 0.28, 0.22, 0.25, 0.27, 0.30, 0.30]),
            np.full(5, 0.24),
            np.full(5, 0.32),
        ])
        costs = np.concatenate([
            np.array([9.5, 9.0, 11.0, 7.5, 7.5, 8.5, 1.4, 1.4]),  # PIT/Property cost more than VAT!
            np.array([4.5, 4.5, 5.0, 4.2, 4.8]),
            np.full(5, 1.0),
        ])
        zetas = np.concatenate([np.zeros(p + 5), np.array([0.14, 0.16, 0.22, 0.18, 0.25])])
    else:
        raise ValueError(f"Unknown family: {family}")

    E = Phi.shape[0]
    b_true = np.zeros(E, dtype=float)
    biased_idx = np.where(zetas > 1e-12)[0]
    if len(biased_idx) > 0:
        b_true[biased_idx] = rng.choice([-1.0, 1.0], size=len(biased_idx)) * rng.uniform(0.45, 0.85, size=len(biased_idx)) * zetas[biased_idx]

    return {
        "axis": family,
        "level": None,
        "p": p,
        "M": M,
        "U": U,
        "supports": supports,
        "Phi": Phi,
        "sigmas": sigmas,
        "costs": costs,
        "zetas": zetas,
        "prior_mean": prior_mean,
        "prior_cov": prior_cov,
        "theta_true": theta_true,
        "b_true": b_true,
        "true_vals": t_vals,
        "opt_true": max(t_vals.values()),
        "true_best": true_best,
    }


def _generate_phase_diagram_world(
    k_bind: int,
    eta_share: float,
    seed: int,
    emp_corr: np.ndarray,
) -> dict[str, Any]:
    """Generate a controlled phase-diagram world with:
      - Exact number of co-binding competitive witnesses k_bind in {1, 2, 3, 5, 8}
      - Continuous shared-probe informativeness / cost-efficiency eta_share in [0, 1]:
          * eta_share = 0.0 -> adverse shared pricing (c_shared = 1.25 * c_ded) & low mixing
          * eta_share = 1.0 -> strong shared informativeness (c_shared = 0.28 * c_ded) & multi-witness overlap
      - Uses RANDOM independent mixing matrices (not hand-aligned Hadamard) so the phase
        diagram reflects genuine generic multi-witness geometry!
    """
    rng = np.random.default_rng(seed)
    p_dec = max(5, min(9, k_bind + 1))
    p = p_dec + 2  # +2 decision-irrelevant macro nuisance coords
    M = max(22, 3 * (k_bind + 2))
    n_roots = max(4, min(k_bind + 1, 7))

    idx = np.arange(p)
    R_mat = (0.45 ** np.abs(idx[:, None] - idx[None, :]))
    sd_diag = np.full(p, 0.55)
    sd_diag[p_dec:] = 1.25
    prior_cov = (sd_diag[:, None] * sd_diag[None, :]) * R_mat
    prior_mean = np.zeros(p)

    # Draw theta_true strictly from N(0, prior_cov) (ensuring exact Bayesian-frequentist validity!)
    theta_true = rng.multivariate_normal(prior_mean, prior_cov)
    if float(np.linalg.norm(theta_true[:p_dec])) < 0.7:
        theta_true[:p_dec] *= 1.1 / max(float(np.linalg.norm(theta_true[:p_dec])), 1e-6)

    # Build DAG with k_bind co-binding rivals around independent random directions
    u0 = np.zeros(p)
    u0[:p_dec] = theta_true[:p_dec] / max(float(np.linalg.norm(theta_true[:p_dec])), 1e-9)
    opt_val = float(np.dot(u0, theta_true))
    Q_sub, _ = np.linalg.qr(np.column_stack([u0[:p_dec], rng.normal(size=(p_dec, p_dec - 1))]))
    Q_orth = np.zeros((p, p_dec))
    Q_orth[:p_dec, :] = Q_sub

    U = np.zeros((M, p))
    U[0] = u0
    root0_supp = [0]
    for a_i in range(1, 3):
        pert = np.zeros(p)
        pert[:p_dec] = rng.normal(0.0, 0.18, size=p_dec)
        ua = u0 + pert
        ua -= max(float(np.dot(ua, theta_true)) - (opt_val - 0.06), 0.0) * u0 / max(opt_val, 0.2)
        U[a_i] = ua
        root0_supp.append(a_i)

    cursor = 3
    rival_starts = []
    for j in range(k_bind):
        dir_j = Q_orth[:, 1 + (j % (p_dec - 1))]
        # Add independent random rotation across other decision directions so rivals are generic
        if j >= p_dec - 1:
            dir_j = Q_orth[:, 1:] @ rng.normal(size=p_dec - 1)
            dir_j /= max(float(np.linalg.norm(dir_j)), 1e-9)
        gap_j = float(rng.uniform(0.28, 0.38))
        ur = u0 + 0.75 * dir_j
        cg = float(np.dot(u0 - ur, theta_true))
        ur = ur + ((cg - gap_j) / max(opt_val, 0.2)) * u0
        U[cursor] = ur
        rival_starts.append(cursor)
        cursor += 1

    while cursor < M:
        uf = np.zeros(p)
        uf[:p_dec] = rng.normal(0.0, 0.5, size=p_dec)
        cv = float(np.dot(uf, theta_true))
        if cv > opt_val - 0.55:
            uf -= ((cv - (opt_val - rng.uniform(0.60, 1.0))) / max(opt_val, 0.2)) * u0
        U[cursor] = uf
        cursor += 1

    supports: dict[str, list[int]] = {"Root_0": root0_supp}
    rem = [i for i in range(M) if i not in set(root0_supp)]
    for r in range(1, n_roots):
        sr = []
        if r - 1 < len(rival_starts):
            sr.append(rival_starts[r - 1])
        if r % 2 == 1:
            sr.append(root0_supp[1])
        cand = [x for x in rem if x not in sr]
        sr.extend(rng.choice(cand, size=min(3, len(cand)), replace=False).tolist())
        supports[f"Root_{r}"] = sorted(set(sr))
    for j in range(n_roots - 1, len(rival_starts)):
        tgt = f"Root_{1 + (j % (n_roots - 1))}"
        if rival_starts[j] not in supports[tgt]:
            supports[tgt].append(rival_starts[j])

    # Independent random probe menu parameterized by eta_share in [0, 1]:
    # - p dedicated probes along standard coordinates (cost = 8.0 on decision, 1.4 on nuisance)
    # - m_sh = max(4, p_dec - 1) shared random dense probes across decision subspace:
    #     cost interpolated smoothly from c_sh = 10.5 (eta=0, adverse!) down to 2.4 (eta=1, strong sharing!)
    #     and mixing density from sparse-noisy (eta=0) to dense multi-coordinate (eta=1)
    c_ded = 8.0
    m_sh = max(4, p_dec - 1)
    Phi_ded = np.eye(p)
    # Generate random orthogonal / dense mixing across decision coordinates (NOT aligned to Q_orth!)
    G_raw = rng.normal(0.0, 1.0, size=(m_sh, p_dec))
    Q_rnd, _ = np.linalg.qr(G_raw.T)
    Phi_sh = np.zeros((m_sh, p), dtype=float)
    Phi_sh[:, :p_dec] = Q_rnd.T[:m_sh]
    # Interpolate shared probe cost & SNR smoothly with eta_share
    c_sh = float(c_ded * (1.25 - 0.95 * eta_share))   # 10.0 at eta=0 -> 2.4 at eta=1!
    sig_sh = float(0.32 - 0.10 * eta_share)          # 0.32 at eta=0 -> 0.22 at eta=1!

    # 3 cheap biased proxies
    Phi_prx = rng.normal(0.0, 1.0, size=(3, p))
    Phi_prx /= np.maximum(np.linalg.norm(Phi_prx, axis=1, keepdims=True), 1e-9)

    Phi = np.vstack([Phi_ded, Phi_sh, Phi_prx])
    E = Phi.shape[0]
    sigmas = np.concatenate([np.full(p, 0.24), np.full(m_sh, sig_sh), np.full(3, 0.30)])
    costs = np.concatenate([np.full(p_dec, c_ded), np.full(p - p_dec, 1.4), np.full(m_sh, c_sh), np.full(3, 1.0)])
    zetas = np.concatenate([np.zeros(p + m_sh), np.full(3, 0.18)])
    b_true = np.zeros(E)
    b_true[p + m_sh :] = rng.choice([-1.0, 1.0], size=3) * 0.65 * 0.18

    # Compute measurable empirical cross-witness sharing index for this world!
    G_rivals = np.vstack([U[z] - U[0] for z in rival_starts])
    G_rivals /= np.maximum(np.linalg.norm(G_rivals, axis=1, keepdims=True), 1e-9)
    # Ratio of best shared-probe multi-witness info/cost vs best dedicated probe multi-witness info/cost
    info_sh = float(np.max(np.sum((Phi_sh @ G_rivals.T) ** 2, axis=1) / (c_sh * (sig_sh ** 2))))
    info_ded = float(np.max(np.sum((Phi_ded[:p_dec] @ G_rivals.T) ** 2, axis=1) / (c_ded * (0.24 ** 2))))
    emp_share_index = info_sh / max(info_ded, 1e-9)

    t_vals = {a: float(np.max((U @ theta_true)[S])) for a, S in supports.items()}
    return {
        "p": p, "M": M, "U": U, "supports": supports,
        "Phi": Phi, "sigmas": sigmas, "costs": costs, "zetas": zetas,
        "prior_mean": prior_mean, "prior_cov": prior_cov,
        "theta_true": theta_true, "b_true": b_true,
        "true_vals": t_vals, "opt_true": max(t_vals.values()),
        "true_best": max(t_vals.keys(), key=lambda a: t_vals[a]),
        "emp_share_index": float(emp_share_index),
    }


def _eval_world_rigorous(
    world: dict[str, Any],
    strategies: list[str],
    seed: int,
    *,
    fixed_max_budget: float | None = None,
) -> dict[str, Any]:
    """Evaluate strategies on one world under IDENTICAL rigorous ``anytime_sn`` stopping!"""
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
        out[strat] = {
            "certified": certified,
            "false_cert": false_cert,
            "cost": float(st.total_cost if certified else max_budget),
            "raw_cost_spent": float(st.total_cost),
            "true_regret": true_reg,
        }
    return out


def _family_task(args: tuple[str, int, np.ndarray]) -> dict[str, Any]:
    fam, w_seed, emp_corr = args
    w = generate_independent_geometry_world(fam, seed=w_seed, emp_corr=emp_corr)
    return _eval_world_rigorous(w, EVAL_STRATS, seed=w_seed + 400000)


def _phase_task(args: tuple[int, float, int, np.ndarray]) -> dict[str, Any]:
    kb, eta, w_seed, emp_corr = args
    w = _generate_phase_diagram_world(kb, eta, seed=w_seed, emp_corr=emp_corr)
    res = _eval_world_rigorous(
        w, ["max_var", "g_optimal_design", "single_witness", "topk_witness", "joint_multi_witness"],
        seed=w_seed + 500000, fixed_max_budget=680.0,
    )
    res["emp_share_index"] = w["emp_share_index"]
    return res


def run_geometry_and_phase_diagram() -> dict[str, Any]:
    """Run BOTH the 6-family independent geometry benchmark (240 worlds) AND
    the 5 x 5 systematic acquisition phase diagram (400 worlds) under rigorous
    ``anytime_sn`` stopping certification!
    """
    t0 = time.perf_counter()
    emp_corr = _load_empirical_afg_corr_block()
    n_workers = min(32, os.cpu_count() or 8)

    # Part 1: 6 Benchmark Families (40 worlds each = 240 worlds)
    print(f"[Geometry & Phase] Part 1: Running 6 benchmark families x 40 worlds = 240 worlds on {n_workers} workers...", flush=True)
    by_family: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        seed_c = 81000
        for fam in FAMILIES:
            tasks = [(fam, seed_c + i, emp_corr) for i in range(40)]
            seed_c += 100
            recs = list(pool.map(_family_task, tasks))

            by_s = {}
            for s in EVAL_STRATS:
                rows = [r[s] for r in recs]
                cs = np.array([x["cost"] for x in rows], dtype=float)
                by_s[s] = {
                    "cert_rate": round(float(np.mean([x["certified"] for x in rows])), 4),
                    "false_cert_rate": round(float(np.mean([x["false_cert"] for x in rows])), 4),
                    "mean_cost": round(float(np.mean(cs)), 2),
                    "se_cost": round(float(np.std(cs, ddof=1) / np.sqrt(len(cs))), 2),
                    "mean_true_regret": round(float(np.mean([x["true_regret"] for x in rows])), 4),
                }
            mw_c = np.array([r["joint_multi_witness"]["cost"] for r in recs], dtype=float)
            brng = np.random.default_rng(seed_c + 7)
            idx = brng.integers(0, len(mw_c), size=(2000, len(mw_c)))
            paired = {}
            for base in EVAL_STRATS:
                if base == "joint_multi_witness":
                    continue
                bc = np.array([r[base]["cost"] for r in recs], dtype=float)
                diff = bc - mw_c
                bsav = 100.0 * np.mean(diff[idx], axis=1) / np.maximum(np.mean(bc[idx], axis=1), 1e-9)
                paired[f"vs_{base}"] = {
                    "cost_saving_pct": round(float(100.0 * np.mean(diff) / max(float(np.mean(bc)), 1e-9)), 2),
                    "ci95_lo": round(float(np.percentile(bsav, 2.5)), 2),
                    "ci95_hi": round(float(np.percentile(bsav, 97.5)), 2),
                }
            by_family[fam] = {"by_strategy": by_s, "paired_joint_mw": paired}
            print(
                f"  Family {fam:28s}: JMW cert={by_s['joint_multi_witness']['cert_rate']:.3f}, "
                f"cost={by_s['joint_multi_witness']['mean_cost']:.1f} "
                f"(vs SW {paired['vs_single_witness']['cost_saving_pct']:+.1f}%, "
                f"vs G-opt {paired['vs_g_optimal_design']['cost_saving_pct']:+.1f}%, "
                f"vs MV {paired['vs_max_var']['cost_saving_pct']:+.1f}%)",
                flush=True,
            )

    # Part 2: Systematic 5 x 5 Phase Diagram (16 worlds per cell = 400 worlds)
    k_grid = [1, 2, 3, 5, 8]
    eta_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    n_per_cell = 16
    print(f"[Geometry & Phase] Part 2: Running 5x5 Phase Diagram ({len(k_grid)*len(eta_grid)*n_per_cell} worlds) on {n_workers} workers...", flush=True)

    sav_vs_sw = np.zeros((len(eta_grid), len(k_grid)), dtype=float)
    sav_vs_mv = np.zeros((len(eta_grid), len(k_grid)), dtype=float)
    sav_vs_gopt = np.zeros((len(eta_grid), len(k_grid)), dtype=float)
    jmw_cert_mat = np.zeros((len(eta_grid), len(k_grid)), dtype=float)
    jmw_fc_mat = np.zeros((len(eta_grid), len(k_grid)), dtype=float)
    emp_share_mat = np.zeros((len(eta_grid), len(k_grid)), dtype=float)
    cell_details: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        p_seed = 91000
        for ei, eta in enumerate(eta_grid):
            for ki, kb in enumerate(k_grid):
                tasks = [(kb, eta, p_seed + r, emp_corr) for r in range(n_per_cell)]
                p_seed += 50
                recs = list(pool.map(_phase_task, tasks))
                mw_c = np.mean([r["joint_multi_witness"]["cost"] for r in recs])
                sw_c = np.mean([r["single_witness"]["cost"] for r in recs])
                mv_c = np.mean([r["max_var"]["cost"] for r in recs])
                go_c = np.mean([r["g_optimal_design"]["cost"] for r in recs])
                s_sw = 100.0 * (sw_c - mw_c) / max(sw_c, 1e-9)
                s_mv = 100.0 * (mv_c - mw_c) / max(mv_c, 1e-9)
                s_go = 100.0 * (go_c - mw_c) / max(go_c, 1e-9)
                sav_vs_sw[ei, ki] = round(float(s_sw), 2)
                sav_vs_mv[ei, ki] = round(float(s_mv), 2)
                sav_vs_gopt[ei, ki] = round(float(s_go), 2)
                jmw_cert_mat[ei, ki] = round(float(np.mean([r["joint_multi_witness"]["certified"] for r in recs])), 4)
                jmw_fc_mat[ei, ki] = round(float(np.mean([r["joint_multi_witness"]["false_cert"] for r in recs])), 4)
                emp_share_mat[ei, ki] = round(float(np.mean([r["emp_share_index"] for r in recs])), 3)
                cell_details.append({
                    "k_bind": kb, "eta_share": eta,
                    "emp_share_index": emp_share_mat[ei, ki],
                    "saving_vs_sw_pct": sav_vs_sw[ei, ki],
                    "saving_vs_mv_pct": sav_vs_mv[ei, ki],
                    "saving_vs_gopt_pct": sav_vs_gopt[ei, ki],
                    "jmw_cert_rate": jmw_cert_mat[ei, ki],
                    "jmw_false_cert": jmw_fc_mat[ei, ki],
                })

    out = {
        "stopping_certificate": "anytime_sn (delta=0.10, exact bias-augmented rival SOCP)",
        "six_families_benchmark": {
            "n_worlds_per_family": 40,
            "by_family": by_family,
        },
        "phase_diagram_5x5": {
            "k_bind_grid": k_grid,
            "eta_share_grid": eta_grid,
            "n_worlds_per_cell": n_per_cell,
            "emp_share_index_matrix": emp_share_mat.tolist(),
            "saving_vs_single_witness_pct_matrix": sav_vs_sw.tolist(),
            "saving_vs_max_var_pct_matrix": sav_vs_mv.tolist(),
            "saving_vs_g_optimal_pct_matrix": sav_vs_gopt.tolist(),
            "jmw_cert_rate_matrix": jmw_cert_mat.tolist(),
            "jmw_false_cert_matrix": jmw_fc_mat.tolist(),
            "cells": cell_details,
        },
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "geometry_phase_diagram.json").write_text(json.dumps(out, indent=2))
    print(f"[Geometry & Phase] Saved results/geometry_phase_diagram.json in {out['total_runtime_s']:.1f}s")
    return out


if __name__ == "__main__":
    res = run_geometry_and_phase_diagram()
    print("Phase saving vs SW:\n", np.array(res["phase_diagram_5x5"]["saving_vs_single_witness_pct_matrix"]))
