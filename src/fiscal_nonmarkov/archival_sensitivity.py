"""Archival Sensitivity Analysis for Corrected Finite-Archive Certification.

Independently varies three quantities on the corrected, 100%-containment
statutory-hard-bound finite-archive certification procedure across all three
real fiscal transfer regimes (AFG-16 Temporal, AFG-16 Unseen OECD two halves,
Adler-31 OECD -> LAC):

  1. Decision-regret tolerance multiplier: {0.5, 0.75, 1.0, 1.5, 2.0} * eps_0
  2. Ridge regularization lambda:          {0.01, 0.1, 1.0, 10.0}
     (explicitly reporting target estimand shift beta_full(lambda), Gram
      condition number, minimum eigenvalue, and whether optimal root changes!)
  3. Valid hard envelope width multiplier: {1.0, 1.5, 2.0, 4.0} * B_valid
     (maintaining 100.0% valid archive containment throughout!).

Diagnoses quantitatively whether small nonlinear TWFE archival savings stem
from decision tolerance, Gram conditioning, or unobserved-reform envelope width.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from typing import Any

from .paths import RESULTS_DIR
from .rigorous_archival_replay import _run_rigorous_regime, load_three_archival_regimes


def _extract_compact(r: dict[str, Any]) -> dict[str, Any]:
    out_m: dict[str, Any] = {}
    for mk in ("deterministic_bound", "suff_stat_cs", "linear_fixed_gram_cs"):
        if mk not in r["methods"]:
            continue
        bs = r["methods"][mk]["by_strategy"]
        out_m[mk] = {
            s: {
                "dossiers_saved_pct": bs[s]["dossiers_saved_pct"],
                "coding_saved_pct": bs[s]["coding_saved_pct"],
                "cert_rate": bs[s]["cert_rate"],
                "false_cert_rate": bs[s]["false_cert_rate"],
                "suff_stat_miscov_rate": bs[s]["suff_stat_miscov_rate"],
                "loewner_fail_rate": bs[s]["loewner_fail_rate"],
                "agreement_with_full_archive": bs[s]["agreement_with_full_archive"],
            }
            for s in bs
        }
    return {
        "eps_finite": r["eps_finite_apriori"],
        "ridge_lam": r["ridge_lam"],
        "envelope_scale": r["envelope_scale"],
        "envelope_holds_100pct": r["envelope_holds_100pct_all_rows"],
        "full_gram_cond": r["full_gram_cond"],
        "full_gram_min_eig": r["full_gram_min_eig"],
        "target_best_root_finite": r["posthoc_full_archive_target"]["best_root_finite"],
        "target_beta_full": r["posthoc_full_archive_target"]["beta_full"],
        "target_best_root_linear": r["posthoc_full_archive_target"]["best_root_linear_fixed_gram"],
        "target_beta_lin_full": r["posthoc_full_archive_target"]["beta_lin_full"],
        "methods": out_m,
    }


def _pool_compact(c0: dict[str, Any], c1: dict[str, Any]) -> dict[str, Any]:
    pooled_m: dict[str, Any] = {}
    for mk in ("deterministic_bound", "suff_stat_cs", "linear_fixed_gram_cs"):
        pooled_m[mk] = {}
        for s in c0["methods"][mk]:
            a, b = c0["methods"][mk][s], c1["methods"][mk][s]
            pooled_m[mk][s] = {
                "dossiers_saved_pct": round(0.5 * (a["dossiers_saved_pct"] + b["dossiers_saved_pct"]), 2),
                "coding_saved_pct": round(0.5 * (a["coding_saved_pct"] + b["coding_saved_pct"]), 2),
                "cert_rate": round(0.5 * (a["cert_rate"] + b["cert_rate"]), 4),
                "false_cert_rate": round(0.5 * (a["false_cert_rate"] + b["false_cert_rate"]), 4),
                "suff_stat_miscov_rate": round(0.5 * (a["suff_stat_miscov_rate"] + b["suff_stat_miscov_rate"]), 4),
                "loewner_fail_rate": round(0.5 * (a["loewner_fail_rate"] + b["loewner_fail_rate"]), 4),
                "agreement_with_full_archive": round(0.5 * (a["agreement_with_full_archive"] + b["agreement_with_full_archive"]), 4),
            }
    return {
        "eps_finite": c0["eps_finite"],
        "ridge_lam": c0["ridge_lam"],
        "envelope_scale": c0["envelope_scale"],
        "envelope_holds_100pct": bool(c0["envelope_holds_100pct"] and c1["envelope_holds_100pct"]),
        "fold0_gram_cond": c0["full_gram_cond"],
        "fold1_gram_cond": c1["full_gram_cond"],
        "fold0_target_root": c0["target_best_root_finite"],
        "fold1_target_root": c1["target_best_root_finite"],
        "fold0_beta_full": c0["target_beta_full"],
        "fold1_beta_full": c1["target_beta_full"],
        "methods": pooled_m,
    }


def _sens_worker(task: tuple[Any, ...]) -> tuple[str, str, float, dict[str, Any]]:
    sweep_key, reg_key, val, cfg_base, eps_mult, ridge_lam, env_scale, strats, n_reps = task
    cfg = dict(cfg_base)
    cfg["eps_finite"] = float(cfg["eps_finite"]) * float(eps_mult)
    r = _run_rigorous_regime(
        **cfg,
        envelope_mode="statutory_hard",
        envelope_scale=env_scale,
        delta=0.10,
        ridge_lam=ridge_lam,
        n_reps=n_reps,
        strategies=strats,
    )
    return sweep_key, reg_key, float(val), _extract_compact(r)


def run_archival_sensitivity_suite() -> dict[str, Any]:
    """Run independent sensitivity sweeps over (1) tolerance, (2) ridge lambda,
    and (3) valid hard envelope width across all three transfer regimes.
    """
    t0 = time.perf_counter()
    regimes = load_three_archival_regimes()
    strats = ["equal", "max_var", "joint_multi_witness"]
    n_reps = 12

    tol_mults = [0.5, 0.75, 1.0, 1.5, 2.0]
    ridge_vals = [0.01, 0.1, 1.0, 10.0]
    env_mults = [1.0, 1.5, 2.0, 4.0]

    tasks = []
    for reg_key in ("temporal_afg16", "unseen_oecd_fold0", "unseen_oecd_fold1", "cross_region_adler31"):
        cfg = regimes[reg_key]
        for tm in tol_mults:
            tasks.append(("sweep_tolerance", reg_key, tm, cfg, tm, 1.0, 1.0, strats, n_reps))
        for lam in ridge_vals:
            tasks.append(("sweep_ridge_lambda", reg_key, lam, cfg, 1.0, lam, 1.0, strats, n_reps))
        for em in env_mults:
            tasks.append(("sweep_valid_envelope_width", reg_key, em, cfg, 1.0, 1.0, em, strats, n_reps))

    n_workers = min(24, os.cpu_count() or 8)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        flat = list(pool.map(_sens_worker, tasks))

    lookup: dict[tuple[str, str, float], dict[str, Any]] = {}
    for sk, rk, v, comp in flat:
        lookup[(sk, rk, v)] = comp

    def _assemble(reg_label: str, keys: list[str]) -> dict[str, Any]:
        tol_rows = []
        for tm in tol_mults:
            cs = [lookup[("sweep_tolerance", k, float(tm))] for k in keys]
            row = _pool_compact(cs[0], cs[1]) if len(cs) == 2 else dict(cs[0])
            row["tol_mult"] = tm
            tol_rows.append(row)

        ridge_rows = []
        base_roots = None
        for lam in ridge_vals:
            cs = [lookup[("sweep_ridge_lambda", k, float(lam))] for k in keys]
            row = _pool_compact(cs[0], cs[1]) if len(cs) == 2 else dict(cs[0])
            if lam == 1.0:
                base_roots = (row.get("target_best_root_finite"), row.get("fold0_target_root"), row.get("fold1_target_root"))
            ridge_rows.append(row)
        for row in ridge_rows:
            cur_roots = (row.get("target_best_root_finite"), row.get("fold0_target_root"), row.get("fold1_target_root"))
            row["target_root_changed_vs_lam1"] = bool(cur_roots != base_roots)

        env_rows = []
        for em in env_mults:
            cs = [lookup[("sweep_valid_envelope_width", k, float(em))] for k in keys]
            row = _pool_compact(cs[0], cs[1]) if len(cs) == 2 else dict(cs[0])
            env_rows.append(row)

        return {
            "regime": reg_label,
            "sweep_tolerance": tol_rows,
            "sweep_ridge_lambda": ridge_rows,
            "sweep_valid_envelope_width": env_rows,
        }

    out = {
        "protocol": {
            "envelope_mode": "statutory_hard_100pct_valid",
            "delta": 0.10,
            "n_reps_cs": n_reps,
            "tolerance_multipliers": tol_mults,
            "ridge_lambdas": ridge_vals,
            "valid_envelope_multipliers": env_mults,
            "note": "Changing ridge lambda changes the target full-archive estimand beta_full(lambda), reported explicitly in each row.",
        },
        "temporal_afg16": _assemble("AFG-16 Temporal", ["temporal_afg16"]),
        "unseen_oecd_afg16": _assemble("AFG-16 Unseen OECD (2 halves)", ["unseen_oecd_fold0", "unseen_oecd_fold1"]),
        "cross_region_adler31": _assemble("Adler-31 OECD->LAC", ["cross_region_adler31"]),
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }

    out_path = RESULTS_DIR / "archival_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    res = run_archival_sensitivity_suite()
    for rk in ("temporal_afg16", "unseen_oecd_afg16", "cross_region_adler31"):
        print(f"\n=== {rk} ===")
        for sk in ("sweep_tolerance", "sweep_ridge_lambda", "sweep_valid_envelope_width"):
            print(f"  [{sk}]")
            for row in res[rk][sk]:
                tag = row["tol_mult"] if sk == "sweep_tolerance" else (row["ridge_lam"] if sk == "sweep_ridge_lambda" else row["envelope_scale"])
                nl_det = row["methods"]["deterministic_bound"]["joint_multi_witness"]["dossiers_saved_pct"]
                nl_cs = row["methods"]["suff_stat_cs"]["joint_multi_witness"]["dossiers_saved_pct"]
                lin_cs = row["methods"]["linear_fixed_gram_cs"]["joint_multi_witness"]["dossiers_saved_pct"]
                extra = f" root_chg={row['target_root_changed_vs_lam1']} cond={row.get('full_gram_cond', row.get('fold0_gram_cond'))}" if sk == "sweep_ridge_lambda" else ""
                print(f"    val={tag}: NL_det={nl_det}%, NL_cs={nl_cs}%, Lin_cs={lin_cs}%, valid100={row['envelope_holds_100pct']}{extra}")
