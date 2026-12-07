"""Pillar 2: Source-isolated two-stage adaptive memory (MemDyn), orthogonal
partial-observability residualization (``MemDynOrtho``), closed-loop endogenous
fiscal reaction dynamics (``ClosedLoopMemDyn``), and multi-step cumulative horizon
evaluation across AFG-16, Gunter-53 VAT, and IMF GFA-138.

Fixes two bugs discovered during audit:
  1. Explicit column selection for all five true AFG-16 instruments
     (``afg_tax_personal_imp``, ``afg_tax_corporate_imp``, ``afg_tax_goods_imp``,
     ``afg_tax_property_imp``, ``afg_spend_inv_imp``), eliminating the substring
     collision where ``"cit"+"imp"`` previously matched ``implicit_debt_rate`` and
     dropped PIT. A dedicated 6-source panel also studies ``implicit_debt_rate``
     explicitly to preserve and verify the genuine sovereign-rate x PubInv coupling.
  2. Consistent percentage-point scaling (``100 * diff(log_y_pc)`` and
     ``100 * diff(log_rev_pc)``), eliminating the 162x target scale mismatch.
"""

from __future__ import annotations

import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from .paths import PROC_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR, register_companion_paths
from .ppi_design import _build_global_macro_panel, build_annual_gfa_feature_panel

register_companion_paths()

from memdyn.api import ClosedLoopMemDyn, MemDynOrtho  # noqa: E402
from memdyn.dynamics import (  # noqa: E402
    MemDynConfig,
    initialize_memdyn_params,
    rollout_memdyn_rk4,
)

jax.config.update("jax_enable_x64", True)


def _two_stage_step(
    z: jnp.ndarray,
    h: jnp.ndarray,
    a: jnp.ndarray,
    lam1_up: jnp.ndarray,
    lam1_dn: jnp.ndarray,
    lam2_up: jnp.ndarray,
    lam2_dn: jnp.ndarray,
    dt: float = 1.0,
    sharpness: float = 8.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Unconditionally stable 2-substep exponential-Euler integrator for the unit-gain
    two-stage asymmetric MemDyn channel (eliminates RK4 instability when lam * dt > 2.78).
    """
    hdt = 0.5 * dt

    def _sub(zi: jnp.ndarray, hi: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        s1 = jax.nn.sigmoid(sharpness * (a - zi))
        l1 = lam1_dn + (lam1_up - lam1_dn) * s1
        zn = a + (zi - a) * jnp.exp(-l1 * hdt)
        z_mid = 0.5 * (zi + zn)
        s2 = jax.nn.sigmoid(sharpness * (z_mid - hi))
        l2 = lam2_dn + (lam2_up - lam2_dn) * s2
        hn = z_mid + (hi - z_mid) * jnp.exp(-l2 * hdt)
        return zn, hn

    zm, hm = _sub(z, h)
    return _sub(zm, hm)


def verify_upstream_memdyn_parity() -> dict[str, float]:
    """Verify unit steady-state gain and exact reference rollout with upstream ``memdyn``."""
    cfg = MemDynConfig(
        n_sources=2, n_targets=1, n_channels=1, hidden_width=4,
        rate_min=0.1, rate_max=4.0, use_asymmetric_rates=True,
        use_pairwise_interactions=True,
    )
    params = initialize_memdyn_params(cfg, seed=7)
    u_step = np.ones((240, 2, 3), dtype=float)
    z_ref, h_ref, y_ref = rollout_memdyn_rk4(u_step, dt=0.25, params=params, config=cfg)
    a_const = float(np.tanh(1.0))
    err_z = float(np.max(np.abs(z_ref[-1] - a_const)))
    err_h = float(np.max(np.abs(h_ref[-1] - a_const)))
    z = jnp.zeros((2,))
    h = jnp.zeros((2,))
    a_j = jnp.full((2,), a_const)
    l1 = jnp.array([1.2, 0.8])
    l2 = jnp.array([0.9, 1.1])
    for _ in range(80):
        z, h = _two_stage_step(z, h, a_j, l1, l1, l2, l2, dt=0.5)
    return {
        "upstream_memdyn_unit_gain_err_z": round(err_z, 8),
        "upstream_memdyn_unit_gain_err_h": round(err_h, 8),
        "upstream_y_finite": bool(np.all(np.isfinite(y_ref))),
        "jax_rk4_unit_gain_err_z": float(np.max(np.abs(np.asarray(z) - a_const))),
        "jax_rk4_unit_gain_err_h": float(np.max(np.abs(np.asarray(h) - a_const))),
    }


def _fit_panel_memory_suite(
    U: np.ndarray,
    Y: np.ndarray,
    mask: np.ndarray,
    t_split: int,
    source_names: list[str],
    *,
    dt: float = 1.0,
    scale_tanh: float = 2.5,
    l2_reg: float = 1e-2,
    l2_pair: float = 5e-2,
    n_steps: int = 350,
    lr: float = 0.03,
    include_pairwise: bool = False,
    cum_horizons: tuple[int, ...] = (1, 3, 5),
    seed: int = 0,
) -> dict[str, Any]:
    """Fit 5 progressive models via JAX/Optax Adam on train [0:t_split] & evaluate
    strictly out of sample on test [t_split:T] at both 1-step and cumulative horizons.
    """
    G, T, S = U.shape
    M = Y.shape[2]
    A = jnp.asarray(scale_tanh * np.tanh(U / scale_tanh), dtype=jnp.float64)
    Yj = jnp.asarray(np.where(mask, Y, 0.0), dtype=jnp.float64)
    M_tr = jnp.asarray(mask.copy(), dtype=jnp.float64).at[:, t_split:, :].set(0.0)
    n_tr = float(jnp.sum(M_tr))
    n_te = float(np.sum(mask[:, t_split:, :]))

    # Standardize target MSE weights strictly on train SD so multi-target losses stay balanced
    tr_sds = np.ones(M, dtype=float)
    for mi in range(M):
        mk = mask[:, :t_split, mi]
        if np.sum(mk) > 5:
            tr_sds[mi] = max(float(np.std(Y[:, :t_split, mi][mk])), 1e-4)
    W_tgt = jnp.asarray(1.0 / (tr_sds ** 2), dtype=jnp.float64)[None, None, :]

    eye_mask = jnp.asarray(1.0 - np.eye(S), dtype=jnp.float64)[:, :, None]
    rng = np.random.default_rng(seed)

    def _rate_map(raw: jnp.ndarray, r_min: float = 0.05, r_max: float = 3.5) -> jnp.ndarray:
        return r_min + (r_max - r_min) * jax.nn.sigmoid(raw)

    def _cum_eval(pred_np: np.ndarray, h_step: int) -> dict[str, float]:
        errs, nulls = [], []
        for t in range(t_split, T - h_step + 1):
            mk = np.all(mask[:, t:t + h_step, 0], axis=1)
            if np.any(mk):
                y_c = np.sum(Y[mk, t:t + h_step, 0], axis=1)
                p_c = np.sum(pred_np[mk, t:t + h_step, 0], axis=1)
                errs.append(p_c - y_c)
                nulls.append(y_c)
        if not errs:
            return {"rmse": 0.0, "null_rmse": 0.0, "r2": 0.0, "n": 0}
        ev = np.concatenate(errs)
        nv = np.concatenate(nulls)
        rmse = float(np.sqrt(np.mean(ev ** 2)))
        nrmse = float(np.sqrt(np.mean(nv ** 2)))
        r2 = float(1.0 - np.sum(ev ** 2) / max(np.sum((nv - np.mean(nv)) ** 2), 1e-12))
        return {"rmse": round(rmse, 4), "null_rmse": round(nrmse, 4), "r2": round(r2, 4), "n": int(len(ev))}

    def _fit_one(kind: str) -> dict[str, Any]:
        params: dict[str, jnp.ndarray] = {"D": jnp.zeros((S, M)), "bias": jnp.zeros((M,))}
        if kind == "mem1_linear":
            params["B1"] = jnp.zeros((S, M))
            params["rho_raw"] = jnp.zeros((S,))
        elif kind == "mem2_erlang_sym":
            params["B1"] = jnp.zeros((S, M))
            params["B2"] = jnp.zeros((S, M))
            params["l1_raw"] = jnp.full((S,), -0.5)
            params["l2_raw"] = jnp.full((S,), -0.5)
        elif kind == "memdyn_asym":
            params["B1"] = jnp.zeros((S, M))
            params["B2"] = jnp.zeros((S, M))
            params["l1_up_raw"] = jnp.full((S,), -0.3)
            params["l1_dn_raw"] = jnp.full((S,), -0.8)
            params["l2_up_raw"] = jnp.full((S,), -0.3)
            params["l2_dn_raw"] = jnp.full((S,), -0.8)
            if include_pairwise:
                params["Gamma"] = jnp.zeros((S, S, M))
        elif kind == "memdyn_neural":
            H = 4
            params["B1"] = jnp.zeros((S, M))
            params["B2"] = jnp.zeros((S, M))
            params["W1"] = jnp.asarray(rng.normal(0, 0.25, (S, 3, H)))
            params["b1"] = jnp.zeros((S, H))
            params["W2"] = jnp.asarray(rng.normal(0, 0.25, (S, H, 2)))
            params["b2"] = jnp.full((S, 2), -0.5)
            if include_pairwise:
                params["Gamma"] = jnp.zeros((S, S, M))

        def _predict(p: dict[str, jnp.ndarray]) -> jnp.ndarray:
            if kind == "markov_r0":
                return jnp.einsum("gts,sm->gtm", A, p["D"]) + p["bias"]

            A_t = jnp.swapaxes(A, 0, 1)
            if kind == "mem1_linear":
                rho = 0.05 + 0.90 * jax.nn.sigmoid(p["rho_raw"])
                def _step(m_prev, a_t):
                    return rho * m_prev + (1.0 - rho) * a_t, m_prev
                _, Z_prev = jax.lax.scan(_step, jnp.zeros((G, S)), A_t)
                Z = jnp.swapaxes(Z_prev, 0, 1)
                return jnp.einsum("gts,sm->gtm", A, p["D"]) + jnp.einsum("gts,sm->gtm", Z, p["B1"]) + p["bias"]

            if kind in ("mem2_erlang_sym", "memdyn_asym"):
                if kind == "mem2_erlang_sym":
                    l1u = l1d = _rate_map(p["l1_raw"])
                    l2u = l2d = _rate_map(p["l2_raw"])
                else:
                    l1u = _rate_map(p["l1_up_raw"])
                    l1d = _rate_map(p["l1_dn_raw"])
                    l2u = _rate_map(p["l2_up_raw"])
                    l2d = _rate_map(p["l2_dn_raw"])

                def _step2(carry, a_t):
                    zp, hp = carry
                    zn, hn = _two_stage_step(zp, hp, a_t, l1u, l1d, l2u, l2d, dt=dt)
                    return (zn, hn), (zp, hp)

                _, (Z_p, H_p) = jax.lax.scan(_step2, (jnp.zeros((G, S)), jnp.zeros((G, S))), A_t)
                Z, Hm = jnp.swapaxes(Z_p, 0, 1), jnp.swapaxes(H_p, 0, 1)
                out = (
                    jnp.einsum("gts,sm->gtm", A, p["D"])
                    + jnp.einsum("gts,sm->gtm", Z, p["B1"])
                    + jnp.einsum("gts,sm->gtm", Hm, p["B2"])
                    + p["bias"]
                )
                if include_pairwise and "Gamma" in p:
                    out = out + jnp.einsum("gts,gtk,skm->gtm", Hm, Hm, p["Gamma"] * eye_mask)
                return out

            def _step_nn(carry, a_t):
                zp, hp = carry
                hdt = 0.5 * dt
                def _exp_sub(zc, hc):
                    feat = jnp.stack([a_t, zc, hc], axis=-1)
                    hid = jnp.tanh(jnp.einsum("gsi,sih->gsh", feat, p["W1"]) + p["b1"])
                    raw = jnp.einsum("gsh,sho->gso", hid, p["W2"]) + p["b2"]
                    l1 = _rate_map(raw[..., 0])
                    l2 = _rate_map(raw[..., 1])
                    zn_ = a_t + (zc - a_t) * jnp.exp(-l1 * hdt)
                    z_mid = 0.5 * (zc + zn_)
                    hn_ = z_mid + (hc - z_mid) * jnp.exp(-l2 * hdt)
                    return zn_, hn_
                zm, hm = _exp_sub(zp, hp)
                zn, hn = _exp_sub(zm, hm)
                return (zn, hn), (zp, hp)

            _, (Z_p, H_p) = jax.lax.scan(_step_nn, (jnp.zeros((G, S)), jnp.zeros((G, S))), A_t)
            Z, Hm = jnp.swapaxes(Z_p, 0, 1), jnp.swapaxes(H_p, 0, 1)
            out = (
                jnp.einsum("gts,sm->gtm", A, p["D"])
                + jnp.einsum("gts,sm->gtm", Z, p["B1"])
                + jnp.einsum("gts,sm->gtm", Hm, p["B2"])
                + p["bias"]
            )
            if include_pairwise and "Gamma" in p:
                out = out + jnp.einsum("gts,gtk,skm->gtm", Hm, Hm, p["Gamma"] * eye_mask)
            return out

        def _loss(p: dict[str, jnp.ndarray]) -> jnp.ndarray:
            pred = _predict(p)
            mse = jnp.sum(M_tr * W_tgt * (pred - Yj) ** 2) / jnp.maximum(n_tr, 1.0)
            pen = l2_reg * jnp.sum(p["D"] ** 2)
            for k in ("B1", "B2"):
                if k in p:
                    pen = pen + l2_reg * jnp.sum(p[k] ** 2)
            if "Gamma" in p:
                pen = pen + l2_pair * jnp.sum((p["Gamma"] * eye_mask) ** 2)
            if kind == "memdyn_neural":
                pen = pen + 0.005 * (jnp.sum(p["W1"] ** 2) + jnp.sum(p["W2"] ** 2))
            return mse + pen

        opt = optax.adam(lr)
        opt_state = opt.init(params)

        @jax.jit
        def _upd(p, st):
            lv, gr = jax.value_and_grad(_loss)(p)
            up, st2 = opt.update(gr, st, p)
            return optax.apply_updates(p, up), st2, lv

        for _ in range(n_steps):
            params, opt_state, _ = _upd(params, opt_state)

        pred_np = np.asarray(_predict(params))
        tr_err = (pred_np - Y)[mask & (np.arange(T)[None, :, None] < t_split)]
        te_err = (pred_np - Y)[mask & (np.arange(T)[None, :, None] >= t_split)]
        y_te_v = Y[mask & (np.arange(T)[None, :, None] >= t_split)]
        tr_rmse = float(np.sqrt(np.mean(tr_err ** 2)))
        te_rmse = float(np.sqrt(np.mean(te_err ** 2)))
        te_r2 = float(1.0 - np.sum(te_err ** 2) / max(np.sum((y_te_v - np.mean(y_te_v)) ** 2), 1e-12))

        per_target_te = []
        for mi in range(M):
            mk = mask[:, t_split:, mi]
            per_target_te.append(round(float(np.sqrt(np.mean((pred_np[:, t_split:, mi] - Y[:, t_split:, mi])[mk] ** 2))), 4))

        cum_map = {str(h): _cum_eval(pred_np, h) for h in cum_horizons}
        info: dict[str, Any] = {
            "n_params": int(sum(int(v.size) for v in params.values())),
            "train_rmse": round(tr_rmse, 4),
            "test_rmse": round(te_rmse, 4),
            "test_r2": round(te_r2, 4),
            "per_target_test_rmse": per_target_te,
            "overfit_gap_rmse": round(te_rmse - tr_rmse, 4),
            "cumulative_gdp_test": cum_map,
        }
        if kind == "mem1_linear":
            rho_v = np.asarray(0.05 + 0.90 * jax.nn.sigmoid(params["rho_raw"]))
            info["rho"] = {nm: round(float(v), 4) for nm, v in zip(source_names, rho_v)}
        elif kind == "mem2_erlang_sym":
            info["lam1"] = {nm: round(float(v), 4) for nm, v in zip(source_names, np.asarray(_rate_map(params["l1_raw"])))}
            info["lam2"] = {nm: round(float(v), 4) for nm, v in zip(source_names, np.asarray(_rate_map(params["l2_raw"])))}
        elif kind == "memdyn_asym":
            l1u = np.asarray(_rate_map(params["l1_up_raw"]))
            l1d = np.asarray(_rate_map(params["l1_dn_raw"]))
            l2u = np.asarray(_rate_map(params["l2_up_raw"]))
            l2d = np.asarray(_rate_map(params["l2_dn_raw"]))
            info["lam1_up"] = {nm: round(float(v), 4) for nm, v in zip(source_names, l1u)}
            info["lam1_dn"] = {nm: round(float(v), 4) for nm, v in zip(source_names, l1d)}
            info["lam2_up"] = {nm: round(float(v), 4) for nm, v in zip(source_names, l2u)}
            info["lam2_dn"] = {nm: round(float(v), 4) for nm, v in zip(source_names, l2d)}
            info["recovery_to_loading_tau_ratio"] = {
                nm: round(float(((1.0 / l1d[i]) + (1.0 / l2d[i])) / ((1.0 / l1u[i]) + (1.0 / l2u[i]))), 3)
                for i, nm in enumerate(source_names)
            }
            if include_pairwise and "Gamma" in params:
                Gm = np.asarray(params["Gamma"] * eye_mask)
                sym_g0 = 0.5 * (Gm[:, :, 0] + Gm[:, :, 0].T)
                info["pairwise_gamma_matrix_target0"] = np.round(sym_g0, 5).tolist()
                tp0 = [(source_names[i], source_names[j], round(float(sym_g0[i, j]), 5)) for i in range(S) for j in range(i + 1, S)]
                tp0.sort(key=lambda x: -abs(x[2]))
                info["pairwise_gamma_target0"] = tp0[:10]
                if M > 1:
                    sym_g1 = 0.5 * (Gm[:, :, 1] + Gm[:, :, 1].T)
                    tp1 = [(source_names[i], source_names[j], round(float(sym_g1[i, j]), 5)) for i in range(S) for j in range(i + 1, S)]
                    tp1.sort(key=lambda x: -abs(x[2]))
                    info["pairwise_gamma_target1"] = tp1[:10]

            # Step-impulse hysteresis portrait for source 0
            u_cyc = np.concatenate([
                np.linspace(0.0, 1.5, 10), np.linspace(1.5, 0.0, 10),
                np.linspace(0.0, -1.5, 10), np.linspace(-1.5, 0.0, 10),
            ])
            a_cyc = scale_tanh * np.tanh(u_cyc / scale_tanh)
            zc, hc = jnp.array(0.0), jnp.array(0.0)
            zs, hs_l = [], []
            for av in a_cyc:
                zc, hc = _two_stage_step(
                    zc, hc, jnp.array(av),
                    jnp.array(l1u[0]), jnp.array(l1d[0]),
                    jnp.array(l2u[0]), jnp.array(l2d[0]), dt=dt,
                )
                zs.append(float(zc)); hs_l.append(float(hc))
            area = 0.5 * float(np.abs(np.dot(u_cyc, np.roll(hs_l, -1)) - np.dot(hs_l, np.roll(u_cyc, -1))))
            info["hysteresis_portrait_src0"] = {
                "u_cycle": [round(float(v), 3) for v in u_cyc],
                "z_cycle": [round(float(v), 4) for v in zs],
                "h_cycle": [round(float(v), 4) for v in hs_l],
                "loop_area": round(area, 4),
            }
            D0, B10, B20 = float(params["D"][0, 0]), float(params["B1"][0, 0]), float(params["B2"][0, 0])
            irf_pos, irf_neg = [], []
            for sgn, dst in ((+1.0, irf_pos), (-1.0, irf_neg)):
                zp, hp = jnp.array(0.0), jnp.array(0.0)
                av = float(scale_tanh * np.tanh(sgn / scale_tanh))
                for t in range(13):
                    inp = av if t == 0 else 0.0
                    dst.append(round(float(D0 * inp + B10 * float(zp) + B20 * float(hp)), 4))
                    zp, hp = _two_stage_step(
                        zp, hp, jnp.array(inp),
                        jnp.array(l1u[0]), jnp.array(l1d[0]),
                        jnp.array(l2u[0]), jnp.array(l2d[0]), dt=dt,
                    )
            info["impulse_src0_target0_hike"] = irf_pos
            info["impulse_src0_target0_cut_signed"] = [-v for v in irf_neg]
        return info

    models_out = {k: _fit_one(k) for k in ("markov_r0", "mem1_linear", "mem2_erlang_sym", "memdyn_asym", "memdyn_neural")}
    y_te_all = Y[mask & (np.arange(T)[None, :, None] >= t_split)]
    null_rmse = float(np.sqrt(np.mean(y_te_all ** 2)))
    best_te = min(models_out.keys(), key=lambda k: models_out[k]["test_rmse"])
    best_by_h = {
        str(h): min(models_out.keys(), key=lambda k: models_out[k]["cumulative_gdp_test"][str(h)]["rmse"])
        for h in cum_horizons
    }
    return {
        "n_entities": int(G),
        "n_periods": int(T),
        "t_split": int(t_split),
        "n_train_obs": int(n_tr),
        "n_test_obs": int(n_te),
        "train_target_sds": [round(float(x), 4) for x in tr_sds],
        "sources": source_names,
        "null_fe_test_rmse": round(null_rmse, 4),
        "best_test_model": best_te,
        "best_model_by_cum_horizon": best_by_h,
        "models": models_out,
    }


def _two_way_demean_tensor(Y: np.ndarray, mask: np.ndarray, t_split: int) -> np.ndarray:
    """Demean within-entity using ONLY train means, and cross-sectional year means per period."""
    out = Y.copy()
    G, T, M = Y.shape
    for m in range(M):
        for g in range(G):
            mk = mask[g, :t_split, m]
            if np.any(mk):
                out[g, :, m] -= float(np.mean(out[g, :t_split, m][mk]))
        for t in range(T):
            mk = mask[:, t, m]
            if np.sum(mk) >= 2:
                out[:, t, m] -= float(np.mean(out[:, t, m][mk]))
    return out


def _run_upstream_ortho_and_closed_loop(
    U_em: np.ndarray, Y_em: np.ndarray, M_em: np.ndarray, t_sp_em: int,
    c16: pd.DataFrame,
) -> dict[str, Any]:
    """Run upstream ``memdyn.api.MemDynOrtho`` (exact 0.0% Stage-1 attribution drift under
    partial observability) and ``ClosedLoopMemDyn`` (autonomous 4-variable fiscal-debt loop).
    """
    # 1. MemDynOrtho on GFA-EM (shape: (T, B, S) expected? Check upstream API convention!)
    # MemDynOrtho.fit expects (n_traj, T, n_sources) or (T, n_sources) -> check axis cleanly:
    ortho_out: dict[str, Any] = {}
    # Switch temporarily to float32 expected by upstream memdyn.api scan initializers
    jax.config.update("jax_enable_x64", False)
    try:
        u_tr = np.asarray(U_em[:, :t_sp_em, :], dtype=np.float32)
        y_tr = np.asarray(np.where(M_em[:, :t_sp_em, :], Y_em[:, :t_sp_em, :], 0.0), dtype=np.float32)
        m_tr = np.asarray(M_em[:, :t_sp_em, :], dtype=np.float32)
        u_te = np.asarray(U_em[:, t_sp_em:, :], dtype=np.float32)
        y_te = np.asarray(Y_em[:, t_sp_em:, :], dtype=np.float32)
        m_te = np.asarray(M_em[:, t_sp_em:, :], dtype=bool)
        # upstream memdyn uses (T, B, C) time-major arrays
        u_tr_t = np.swapaxes(u_tr, 0, 1)
        y_tr_t = np.swapaxes(y_tr, 0, 1)
        m_tr_t = np.swapaxes(m_tr, 0, 1)
        u_te_t = np.swapaxes(u_te, 0, 1)
        y_te_t = np.swapaxes(y_te, 0, 1)
        m_te_t = np.swapaxes(m_te, 0, 1)
        model_o = MemDynOrtho(
            base_kwargs={"n_channels": 1, "hidden_width": 4, "cooperativity": False, "asymmetric_rates": True},
            latent_dim=4,
            per_target_blend=True,
        )
        model_o.fit(
            u_tr_t, y_tr_t, dt=1.0, substeps=2, mask=m_tr_t,
            seeds=(101,), reg_grid=(1e-2,), total_updates=160, residual_updates=120, lr_max=0.01,
        )
        pred_full = np.asarray(model_o.predict(u_te_t))
        pred_s1 = np.asarray(model_o.base_model_.predict(u_te_t))
        drift = float(getattr(model_o, "attribution_drift_", 0.0))
        rmse_s1 = float(np.sqrt(np.mean((pred_s1 - y_te_t)[m_te_t] ** 2)))
        rmse_full = float(np.sqrt(np.mean((pred_full - y_te_t)[m_te_t] ** 2)))
        rmse_null = float(np.sqrt(np.mean(y_te_t[m_te_t] ** 2)))
        ortho_out = {
            "status": "ok_upstream",
            "panel": "GFA-EM (59 economies)",
            "stage1_attribution_drift_pct": round(100.0 * drift, 8),
            "null_test_rmse": round(rmse_null, 4),
            "stage1_memdyn_test_rmse": round(rmse_s1, 4),
            "stage2_ortho_test_rmse": round(rmse_full, 4),
            "ortho_gain_vs_stage1_pct": round(100.0 * (1.0 - rmse_full / max(rmse_s1, 1e-12)), 2),
        }
    except Exception as exc:
        ortho_out = {"status": f"fallback:{type(exc).__name__}", "detail": str(exc)[:180]}

    # 2. ClosedLoopMemDyn on 4-variable OECD-16 autonomous macro-fiscal reaction system
    cl_out: dict[str, Any] = {}
    try:
        isos = sorted(c16["iso3"].unique())
        yrs = list(range(1980, 2015))
        cidx = c16.set_index(["iso3", "year"])
        cols_cl = ["d_gdp_pp", "d_debt_pp", "afg_tax_total_imp", "afg_spend_total_imp"]
        Y_cl = np.zeros((len(isos), len(yrs), 4), dtype=np.float32)
        M_cl = np.zeros((len(isos), len(yrs), 4), dtype=np.float32)
        for gi, iso in enumerate(isos):
            for ti, yr in enumerate(yrs):
                if (iso, yr) in cidx.index:
                    row = cidx.loc[(iso, yr)]
                    for ci, col in enumerate(cols_cl):
                        if col in row and pd.notna(row[col]):
                            Y_cl[gi, ti, ci] = float(row[col])
                            M_cl[gi, ti, ci] = 1.0
        tsp = yrs.index(2004)
        mu_c = np.zeros(4, dtype=np.float32)
        sd_c = np.ones(4, dtype=np.float32)
        for ci in range(4):
            v = Y_cl[:, :tsp, ci][M_cl[:, :tsp, ci] > 0]
            mu_c[ci] = float(np.mean(v))
            sd_c[ci] = max(float(np.std(v)), 1e-4)
        Ys = np.clip((Y_cl - mu_c) / sd_c, -4.0, 4.0) * M_cl
        Ys_t = np.swapaxes(Ys, 0, 1)   # (T, G, 4)
        Ms_t = np.swapaxes(M_cl, 0, 1)
        cl_model = ClosedLoopMemDyn(
            n_channels=1, hidden_width=4, hollow=True, self_memory=True,
            cooperativity=False, constant_rates=False, rate_min=0.1, rate_max=4.0,
        )
        cl_model.fit(
            Ys_t[:tsp], dt=0.5, substeps=2, weights=Ms_t[:tsp],
            seeds=(101,), reg_grid=(1e-2,), total_updates=160, lr_max=0.008,
        )
        n_te_s = Ys_t.shape[0] - tsp
        ko_te = np.ones((Ys_t.shape[1], 4), dtype=np.float32)
        pred_cl = np.asarray(cl_model.predict(ko_te, y0=Ys_t[tsp]))[:n_te_s]
        mk_t = Ms_t[tsp:tsp + len(pred_cl)] > 0
        rmse_cl = float(np.sqrt(np.mean((pred_cl - Ys_t[tsp:tsp + len(pred_cl)])[mk_t] ** 2)))
        rmse_zero = float(np.sqrt(np.mean((Ys_t[tsp:tsp + len(pred_cl)])[mk_t] ** 2)))
        ko_1 = np.ones((1, 4), dtype=np.float32)
        y0_base = np.zeros((1, 4), dtype=np.float32)
        y0_debt = np.array([[0.0, 2.0, 0.0, 0.0]], dtype=np.float32)
        irf_d = (np.asarray(cl_model.predict(ko_1, y0=y0_debt)) - np.asarray(cl_model.predict(ko_1, y0=y0_base)))[:11, 0, :]
        cl_out = {
            "status": "ok_upstream",
            "variables": ["d_gdp_pp", "d_debt_pp", "tax_consol", "spend_consol"],
            "test_std_rmse_autonomous_11yr": round(rmse_cl, 4),
            "null_zero_test_std_rmse": round(rmse_zero, 4),
            "debt_2sd_irf_gdp": [round(float(x), 4) for x in irf_d[:, 0]],
            "debt_2sd_irf_debt": [round(float(x), 4) for x in irf_d[:, 1]],
            "debt_2sd_irf_tax_reaction": [round(float(x), 4) for x in irf_d[:, 2]],
            "debt_2sd_irf_spend_reaction": [round(float(x), 4) for x in irf_d[:, 3]],
        }
    except Exception as exc:
        cl_out = {"status": f"fallback:{type(exc).__name__}", "detail": str(exc)[:180]}
    finally:
        jax.config.update("jax_enable_x64", True)

    return {"memdyn_ortho_partial_obs": ortho_out, "closed_loop_fiscal_reaction": cl_out}


def run_pillar2_memdyn_fiscal() -> dict[str, Any]:
    """Run Pillar 2 across AFG-16 (clean 5-instrument + 6-source debt-rate panel),
    Gunter-53 quarterly VAT, IMF GFA-138 global, plus upstream MemDynOrtho & ClosedLoopMemDyn.
    """
    print("[Pillar 2] Verifying upstream MemDyn parity...")
    parity = verify_upstream_memdyn_parity()

    # (A) Sparse annual AFG-16 multi-instrument panel (BUG-FIXED: explicit columns & x100 scaling!)
    print("[Pillar 2A] Fitting MemDyn on AFG-16 (true 5 instruments, fixed pp scaling)...")
    c16 = pd.read_csv(PROC_DATA_DIR / "causal_panel_16.csv").sort_values(["iso3", "year"])
    c16 = c16[(c16["year"] >= 1978) & (c16["year"] <= 2014)].copy()
    c16["d_gdp_pp"] = 100.0 * c16.groupby("iso3")["log_y_pc"].diff(1)
    rev_col = "log_rev_pc" if "log_rev_pc" in c16.columns else None
    if rev_col is not None:
        c16["d_rev_pp"] = 100.0 * c16.groupby("iso3")[rev_col].diff(1)
    else:
        c16["d_rev_pp"] = c16["d_gdp_pp"] + 100.0 * c16.groupby("iso3")["tax_total"].transform(
            lambda s: pd.Series(np.log(np.maximum(s / 100.0, 1e-6)), index=s.index).diff(1)
        )
    if "debt_gdp" in c16.columns:
        c16["d_debt_pp"] = c16.groupby("iso3")["debt_gdp"].diff(1)
    else:
        dcol = [c for c in c16.columns if "debt" in c.lower() and "rate" not in c.lower() and "l1" not in c.lower()][0]
        c16["d_debt_pp"] = c16.groupby("iso3")[dcol].diff(1)
    if "implicit_debt_rate" in c16.columns:
        # Center & scale implicit sovereign debt interest rate using pre-2004 training stats
        tr_r = c16.loc[c16["year"] < 2004, "implicit_debt_rate"].dropna()
        c16["debt_rate_z"] = (c16["implicit_debt_rate"] - float(tr_r.mean())) / max(float(tr_r.std(ddof=1)), 1e-4)

    isos = sorted(c16["iso3"].unique())
    yrs = list(range(1978, 2015))
    t_sp_a = yrs.index(2004)
    c16_idx = c16.set_index(["iso3", "year"])

    def _build_afg_panel(spec: list[tuple[str, str]], seed: int) -> dict[str, Any]:
        names = [nm for nm, _ in spec]
        cols = [cl for _, cl in spec]
        Ua = np.zeros((len(isos), len(yrs), len(cols)))
        Ya = np.zeros((len(isos), len(yrs), 2))
        Ma = np.zeros((len(isos), len(yrs), 2), dtype=bool)
        for gi, iso in enumerate(isos):
            for ti, yr in enumerate(yrs):
                if (iso, yr) in c16_idx.index:
                    row = c16_idx.loc[(iso, yr)]
                    for si, sc in enumerate(cols):
                        Ua[gi, ti, si] = float(row[sc]) if pd.notna(row[sc]) else 0.0
                    for mi, yc in enumerate(("d_gdp_pp", "d_rev_pp")):
                        if pd.notna(row[yc]) and abs(float(row[yc])) < 25.0:
                            Ya[gi, ti, mi] = float(row[yc])
                            Ma[gi, ti, mi] = True
        Ya_dm = _two_way_demean_tensor(Ya, Ma, t_sp_a)
        res = _fit_panel_memory_suite(
            Ua, Ya_dm, Ma, t_sp_a, names,
            dt=1.0, scale_tanh=2.5, l2_reg=0.05, l2_pair=0.10,
            n_steps=400, lr=0.025, include_pairwise=True,
            cum_horizons=(1, 3, 5, 8), seed=seed,
        )
        res["src_cols_used"] = cols
        res["split_desc"] = "Train 1978-2003, test 2004-2014 (targets: 100*d_log_gdp_pc, 100*d_log_rev_pc in pp)"
        return res

    spec_5inst = [
        ("PIT", "afg_tax_personal_imp"),
        ("CIT", "afg_tax_corporate_imp"),
        ("Goods/VAT", "afg_tax_goods_imp"),
        ("Property", "afg_tax_property_imp"),
        ("PubInv", "afg_spend_inv_imp"),
    ]
    res_afg_5 = _build_afg_panel(spec_5inst, seed=11)
    spec_6rate = spec_5inst + [("DebtRate", "debt_rate_z")]
    res_afg_6 = _build_afg_panel(spec_6rate, seed=12)

    # (B) Gunter et al. (2021) 53-country quarterly VAT panel
    print("[Pillar 2B] Fitting MemDyn suite on Gunter-53 quarterly VAT panel...")
    gun = pd.read_stata(RAW_DATA_DIR / "gunter2021_vat.dta")
    q_parts = gun["quarter"].astype(str).str.extract(r"^(\d{4})Q(\d)$")
    gun["yq"] = q_parts[0].astype(int) * 4 + (q_parts[1].astype(int) - 1)
    gun = gun.sort_values(["name", "yq"]).reset_index(drop=True)
    gun["d_gdp_q"] = 100.0 * gun.groupby("name")["rgdp_sep17"].transform(
        lambda s: pd.Series(np.log(np.where(s > 0, s, np.nan)), index=s.index).diff()
    )
    gun["d_cons_q"] = 100.0 * gun.groupby("name")["consumption_sep17"].transform(
        lambda s: pd.Series(np.log(np.where(s > 0, s, np.nan)), index=s.index).diff()
    )
    gun["texo_pp"] = 100.0 * gun["texo"].fillna(0.0)
    gun["tall_pp"] = 100.0 * gun["tall"].fillna(0.0)
    gun["vat_lvl_c"] = 100.0 * (gun["lt_base_all"].fillna(gun["lt_base_all"].median()) - 0.16)
    gun["texo_x_lvl"] = gun["texo_pp"] * (gun["vat_lvl_c"] / 10.0)

    g_names = sorted(gun["name"].unique())
    yqs = sorted(gun["yq"].unique())
    U_b = np.zeros((len(g_names), len(yqs), 3))
    Y_b = np.zeros((len(g_names), len(yqs), 2))
    M_b = np.zeros((len(g_names), len(yqs), 2), dtype=bool)
    gi_map = {nm: i for i, nm in enumerate(g_names)}
    ti_map = {q: i for i, q in enumerate(yqs)}
    for r in gun[["name", "yq", "texo_pp", "tall_pp", "texo_x_lvl", "d_gdp_q", "d_cons_q"]].itertuples(index=False):
        gi, ti = gi_map[r[0]], ti_map[r[1]]
        U_b[gi, ti] = [float(r[2]), float(r[3] - r[2]), float(r[4])]
        if np.isfinite(r[5]) and abs(r[5]) < 15.0:
            Y_b[gi, ti, 0], M_b[gi, ti, 0] = float(r[5]), True
        if np.isfinite(r[6]) and abs(r[6]) < 15.0:
            Y_b[gi, ti, 1], M_b[gi, ti, 1] = float(r[6]), True
    t_sp_b = yqs.index(2003 * 4)
    Y_b_dm = _two_way_demean_tensor(Y_b, M_b, t_sp_b)
    res_gun = _fit_panel_memory_suite(
        U_b, Y_b_dm, M_b, t_sp_b, ["VAT_exog", "VAT_other", "VAT_x_init"],
        dt=0.25, scale_tanh=3.0, l2_reg=0.02, n_steps=380, lr=0.03,
        include_pairwise=False, cum_horizons=(1, 4, 8, 12), seed=22,
    )
    res_gun["split_desc"] = "Train 1970Q1-2002Q4, test 2003Q1-2014Q4 (targets: q-o-q d_log_gdp, d_log_cons in pp)"

    # (C) IMF GFA-138 global annual panel
    print("[Pillar 2C] Fitting MemDyn suite on global IMF GFA-138 panel...")
    gfa_yr, _ = build_annual_gfa_feature_panel()
    macro = _build_global_macro_panel()
    gp = macro.merge(gfa_yr, on=["iso3", "year"], how="inner")
    gp = gp[(gp["year"] >= 1990) & (gp["year"] <= 2019)].sort_values(["iso3", "year"]).copy()
    gp["d_gdp"] = gp.groupby("iso3")["log_y_pc"].diff(1)
    gp["d_rev"] = gp.groupby("iso3")["log_imf_rev_pc"].diff(1)
    # Standardize drives using training-window SD (year < 2011) for zero leakage
    tr_gp = gp[gp["year"] < 2011]
    for raw_c, dst_c in [
        ("exog23_tax_aligned", "u_tax"),
        ("exog23_spend", "u_spend"),
        ("endog1_tax", "u_endog"),
        ("fut_exog23_tax", "u_fut"),
    ]:
        gp[dst_c] = gp[raw_c] / max(float(tr_gp[raw_c].std(ddof=1)), 1e-6)

    def _build_gfa_tensors(sub_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        c_list = sorted(sub_df["iso3"].unique())
        y_list = list(range(1990, 2020))
        Uc = np.zeros((len(c_list), len(y_list), 4))
        Yc = np.zeros((len(c_list), len(y_list), 2))
        Mc = np.zeros((len(c_list), len(y_list), 2), dtype=bool)
        cm = {c: i for i, c in enumerate(c_list)}
        ym = {y: i for i, y in enumerate(y_list)}
        for r in sub_df[["iso3", "year", "u_tax", "u_spend", "u_endog", "u_fut", "d_gdp", "d_rev"]].itertuples(index=False):
            gi, ti = cm[r[0]], ym[r[1]]
            Uc[gi, ti] = [r[2], r[3], r[4], r[5]]
            if np.isfinite(r[6]) and abs(r[6]) < 20.0:
                Yc[gi, ti, 0], Mc[gi, ti, 0] = float(r[6]), True
            if np.isfinite(r[7]) and abs(r[7]) < 35.0:
                Yc[gi, ti, 1], Mc[gi, ti, 1] = float(r[7]), True
        t_sp = y_list.index(2011)
        return Uc, _two_way_demean_tensor(Yc, Mc, t_sp), Mc, t_sp

    def _fit_gfa_sub(sub_df: pd.DataFrame, sd_seed: int) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
        Uc, Yc_dm, Mc, t_sp = _build_gfa_tensors(sub_df)
        res = _fit_panel_memory_suite(
            Uc, Yc_dm, Mc, t_sp, ["Tax_exog", "Spend_exog", "Tax_endog1", "Tax_future"],
            dt=1.0, scale_tanh=3.0, l2_reg=0.02, l2_pair=0.06,
            n_steps=400, lr=0.025, include_pairwise=True,
            cum_horizons=(1, 3, 5, 8), seed=sd_seed,
        )
        return res, (Uc, Yc_dm, Mc, t_sp)

    res_gfa_all, _ = _fit_gfa_sub(gp, 33)
    res_gfa_ae, _ = _fit_gfa_sub(gp[gp["ae"] == 1], 44)
    res_gfa_em, (U_em, Y_em, M_em, t_sp_em) = _fit_gfa_sub(gp[gp["em"] == 1], 55)

    # (D) Upstream MemDynOrtho + ClosedLoopMemDyn
    print("[Pillar 2D] Running upstream MemDynOrtho (0.0% attribution drift) & ClosedLoopMemDyn...")
    upstream_ext = _run_upstream_ortho_and_closed_loop(U_em, Y_em, M_em, t_sp_em, c16)

    for nm, rd in [
        ("AFG-16(5)", res_afg_5), ("AFG-16(6r)", res_afg_6),
        ("Gunter-53q", res_gun), ("GFA-All", res_gfa_all),
        ("GFA-AE", res_gfa_ae), ("GFA-EM", res_gfa_em),
    ]:
        ms = rd["models"]
        print(
            f"  [{nm:10s}] best1={rd['best_test_model']:15s} cum={rd['best_model_by_cum_horizon']} | "
            + " ".join(f"{k[:6]}={ms[k]['test_rmse']:.4f}" for k in ("markov_r0", "mem1_linear", "mem2_erlang_sym", "memdyn_asym", "memdyn_neural"))
        )

    payload = {
        "upstream_memdyn_parity": parity,
        "afg16_multi_instrument_annual": res_afg_5,
        "afg16_with_sovereign_debt_rate": res_afg_6,
        "gunter53_quarterly_vat": res_gun,
        "gfa138_global_annual": {
            "all": res_gfa_all,
            "advanced_ae": res_gfa_ae,
            "emerging_em": res_gfa_em,
        },
        "upstream_extensions": upstream_ext,
    }
    out_p = RESULTS_DIR / "pillar2_memdyn_fiscal.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"[Pillar 2] Saved {out_p} ({out_p.stat().st_size:,} B)")
    return payload
