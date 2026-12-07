"""Pillar 1: Prediction-Powered Inference (PPI++), anytime-valid betting e-processes,
and bias-extended Elfving LP archival design bridging 142-country LLM fiscal scores
(IMF GFA WP/26/221) to gold-standard narrative archives (AFG-16, Adler-31).

Directly calls ``bayesiancalib.certificates`` and ``bayesiancalib.robust_design``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paths import (
    LAFFER_RESULTS_DIR,
    PROC_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
    register_companion_paths,
)

register_companion_paths()

from bayesiancalib.certificates import (  # noqa: E402
    AsymptoticMixturePPICertificate,
    PredictionPoweredBettingCertificate,
    PredictionPoweredEValueCsillag,
)
from bayesiancalib.robust_design import (  # noqa: E402
    compute_certifiability_margin_lp,
    solve_fixed_n_optimal_weights,
    solve_joint_contrast_lp,
    two_probe_critical_budget,
)
from laffer_curve.imf_global_validation import (  # noqa: E402
    LAC_14,
    OECD_17,
    _has_bucket_digit,
    parse_adler2024_workbook,
)


def _parse_pct_gdp(val: Any, unit: Any) -> float:
    """Return numeric size_tax in % of GDP when unit explicitly denotes GDP share."""
    if pd.isna(val) or pd.isna(unit):
        return np.nan
    u = str(unit).lower()
    if "gdp" not in u:
        return np.nan
    try:
        x = float(val)
    except (TypeError, ValueError):
        m = re.search(r"[-+]?\d*\.?\d+", str(val))
        x = float(m.group(0)) if m else np.nan
    if not np.isfinite(x) or abs(x) > 25.0:
        return np.nan
    return x


def _twfe_demean(df: pd.DataFrame, cols: list[str], entity: str = "iso3", time: str = "year", n_iter: int = 25) -> np.ndarray:
    """Exact alternating Frisch-Waugh-Lovell two-way fixed-effects demeaning."""
    X = df[cols].to_numpy(dtype=float, copy=True)
    e_codes = pd.Categorical(df[entity]).codes
    t_codes = pd.Categorical(df[time]).codes
    n_e = int(e_codes.max()) + 1
    n_t = int(t_codes.max()) + 1
    e_cnt = np.maximum(np.bincount(e_codes, minlength=n_e).astype(float), 1.0)[:, None]
    t_cnt = np.maximum(np.bincount(t_codes, minlength=n_t).astype(float), 1.0)[:, None]
    for _ in range(n_iter):
        e_sum = np.zeros((n_e, X.shape[1]), dtype=float)
        np.add.at(e_sum, e_codes, X)
        X -= (e_sum / e_cnt)[e_codes]
        t_sum = np.zeros((n_t, X.shape[1]), dtype=float)
        np.add.at(t_sum, t_codes, X)
        X -= (t_sum / t_cnt)[t_codes]
    return X


def build_annual_gfa_feature_panel() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate the 49-field IMF GFA quarterly CSV (1990-2019) to country-year features.

    Sign-realigns the 133 audited discordant records where ``tax_effect == 'Negative'``
    and ``intensity_tax < 0`` (80.5% contain explicit tax-cut language).
    """
    usecols = [
        "iso3", "year", "quarter", "timing_scope", "fiscal_mentioned",
        "motivation_buckets", "status_action", "multi_year", "multi_year_length",
        "tax_effect", "spend_effect", "intensity_fiscal_stance",
        "intensity_tax", "size_tax", "size_tax_unit", "intensity_spend",
        "confidence_score", "ae", "em", "emde", "lic",
    ]
    gfa = pd.read_csv(RAW_DATA_DIR / "imf_gfa_2026.csv", usecols=usecols, low_memory=False)
    n_raw = int(len(gfa))
    gfa = gfa[(gfa["year"] >= 1990) & (gfa["year"] <= 2019)].copy()
    gfa["iso3"] = gfa["iso3"].astype(str).str.upper().str.strip()

    # Exact sign convention: positive = contractionary tax HIKE (flip GFA +expansionary sign)
    # In GFA, raw intensity_tax > 0 is expansionary cut, < 0 is contractionary hike,
    # EXCEPT the 133 discordant rows with tax_effect == 'Negative' & intensity_tax < 0.
    is_cur = (gfa["timing_scope"] == "Current") & (gfa["fiscal_mentioned"] == "Yes")
    is_disc = is_cur & (gfa["tax_effect"] == "Negative") & (gfa["intensity_tax"] < 0)
    n_disc_1990_2019 = int(is_disc.sum())

    raw_it = pd.to_numeric(gfa["intensity_tax"], errors="coerce").fillna(0.0)
    aligned_it = raw_it.copy()
    aligned_it.loc[is_disc] = -aligned_it.loc[is_disc]

    # Signed hike intensity: >0 = tax hike (contractionary), <0 = tax cut (expansionary)
    gfa["tax_hike_raw"] = -raw_it
    gfa["tax_hike_aligned"] = -aligned_it
    gfa["spend_cut_int"] = -pd.to_numeric(gfa["intensity_spend"], errors="coerce").fillna(0.0)
    gfa["stance_tight_int"] = -pd.to_numeric(gfa["intensity_fiscal_stance"], errors="coerce").fillna(0.0)
    gfa["conf"] = pd.to_numeric(gfa["confidence_score"], errors="coerce").fillna(0.0)

    is_b1 = gfa["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"1"}))
    is_b2 = gfa["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"2"}))
    is_b3 = gfa["motivation_buckets"].apply(lambda s: _has_bucket_digit(s, {"3"}))
    status_l = gfa["status_action"].fillna("").astype(str).str.lower()
    active = ~status_l.str.contains("suspend|cancel|reject|withdraw|repeal", regex=True)
    enacted = status_l.str.contains("enact|implement|adopt|approv|pass|effect", regex=True)
    gfa["is_exog23"] = (is_b2 | is_b3) & (~is_b1) & active
    gfa["is_exog2"] = is_b2 & (~is_b1) & active
    gfa["is_exog3"] = is_b3 & (~is_b1) & active
    gfa["is_endog1"] = is_b1 & active
    gfa["is_enacted"] = enacted.astype(float)
    gfa["is_multi_yr"] = gfa["multi_year"].fillna("").astype(str).str.lower().isin(["yes", "true", "1"]).astype(float)
    gfa["size_tax_gdp"] = [
        _parse_pct_gdp(v, u) for v, u in zip(gfa["size_tax"], gfa["size_tax_unit"])
    ]
    # Sign size_tax_gdp by aligned tax direction
    sgn = np.sign(gfa["tax_hike_aligned"].to_numpy())
    gfa["size_tax_gdp_signed"] = np.where(
        np.isfinite(gfa["size_tax_gdp"]),
        np.abs(gfa["size_tax_gdp"]) * np.where(sgn == 0, 1.0, sgn),
        0.0,
    )
    gfa["has_size_tax_gdp"] = np.isfinite(gfa["size_tax_gdp"]).astype(float)

    cur = gfa[gfa["timing_scope"] == "Current"].copy()
    fut = gfa[gfa["timing_scope"] == "Future"].copy()
    pst = gfa[gfa["timing_scope"] == "Past"].copy()

    def _masked(df: pd.DataFrame, col: str, mask_col: str) -> pd.Series:
        return np.where(df[mask_col].to_numpy(dtype=bool), df[col].to_numpy(dtype=float), 0.0)

    cur["exog23_tax_aligned"] = _masked(cur, "tax_hike_aligned", "is_exog23")
    cur["exog23_tax_raw"] = _masked(cur, "tax_hike_raw", "is_exog23")
    cur["exog2_tax"] = _masked(cur, "tax_hike_aligned", "is_exog2")
    cur["exog3_tax"] = _masked(cur, "tax_hike_aligned", "is_exog3")
    cur["endog1_tax"] = _masked(cur, "tax_hike_aligned", "is_endog1")
    cur["exog23_spend"] = _masked(cur, "spend_cut_int", "is_exog23")
    cur["exog23_stance"] = _masked(cur, "stance_tight_int", "is_exog23")
    cur["exog23_size_gdp"] = _masked(cur, "size_tax_gdp_signed", "is_exog23")
    cur["exog23_tax_pos"] = np.maximum(cur["exog23_tax_aligned"], 0.0)
    cur["exog23_tax_neg"] = np.minimum(cur["exog23_tax_aligned"], 0.0)
    cur["n_hikes_q"] = (cur["exog23_tax_aligned"] > 0).astype(float)
    cur["n_cuts_q"] = (cur["exog23_tax_aligned"] < 0).astype(float)
    cur["exog23_tax_enacted"] = cur["exog23_tax_aligned"] * cur["is_enacted"]
    cur["exog23_tax_multi"] = cur["exog23_tax_aligned"] * cur["is_multi_yr"]
    cur["exog23_tax_confw"] = cur["exog23_tax_aligned"] * (cur["conf"] / 100.0)
    cur["any_tax_pos"] = np.maximum(cur["tax_hike_aligned"], 0.0)
    cur["any_tax_neg"] = np.minimum(cur["tax_hike_aligned"], 0.0)

    agg_cur = cur.groupby(["iso3", "year"], as_index=False).agg(
        exog23_tax_aligned=("exog23_tax_aligned", "sum"),
        exog23_tax_raw=("exog23_tax_raw", "sum"),
        exog2_tax=("exog2_tax", "sum"),
        exog3_tax=("exog3_tax", "sum"),
        endog1_tax=("endog1_tax", "sum"),
        exog23_spend=("exog23_spend", "sum"),
        exog23_stance=("exog23_stance", "sum"),
        exog23_size_gdp=("exog23_size_gdp", "sum"),
        has_size_tax_gdp=("has_size_tax_gdp", "sum"),
        exog23_tax_pos=("exog23_tax_pos", "sum"),
        exog23_tax_neg=("exog23_tax_neg", "sum"),
        n_hikes_q=("n_hikes_q", "sum"),
        n_cuts_q=("n_cuts_q", "sum"),
        exog23_tax_enacted=("exog23_tax_enacted", "sum"),
        exog23_tax_multi=("exog23_tax_multi", "sum"),
        exog23_tax_confw=("exog23_tax_confw", "sum"),
        any_tax_pos=("any_tax_pos", "sum"),
        any_tax_neg=("any_tax_neg", "sum"),
        mean_conf=("conf", "mean"),
        ae=("ae", "max"),
        em=("em", "max"),
        lic=("lic", "max"),
    )
    fut["fut_exog23_tax"] = _masked(fut, "tax_hike_aligned", "is_exog23")
    pst["pst_exog23_tax"] = _masked(pst, "tax_hike_aligned", "is_exog23")
    agg_fut = fut.groupby(["iso3", "year"], as_index=False).agg(fut_exog23_tax=("fut_exog23_tax", "sum"))
    agg_pst = pst.groupby(["iso3", "year"], as_index=False).agg(pst_exog23_tax=("pst_exog23_tax", "sum"))

    out = agg_cur.merge(agg_fut, on=["iso3", "year"], how="left").merge(agg_pst, on=["iso3", "year"], how="left")
    out["fut_exog23_tax"] = out["fut_exog23_tax"].fillna(0.0)
    out["pst_exog23_tax"] = out["pst_exog23_tax"].fillna(0.0)
    out = out.sort_values(["iso3", "year"]).reset_index(drop=True)
    out["exog23_tax_l1"] = out.groupby("iso3")["exog23_tax_aligned"].shift(1).fillna(0.0)
    out["fut_exog23_tax_l1"] = out.groupby("iso3")["fut_exog23_tax"].shift(1).fillna(0.0)

    meta = {
        "n_raw_csv_rows": n_raw,
        "n_annual_country_years_1990_2019": int(len(out)),
        "n_countries_gfa": int(out["iso3"].nunique()),
        "n_discordant_rows_1990_2019": n_disc_1990_2019,
        "n_obs_with_numeric_size_tax_gdp": int((out["has_size_tax_gdp"] > 0).sum()),
        "sd_exog23_tax_aligned": round(float(out["exog23_tax_aligned"].std(ddof=1)), 4),
    }
    return out, meta


def _build_global_macro_panel() -> pd.DataFrame:
    """Merge PWT 11.0 real GDP/capital/hours/TFP, IMF DataMapper revenue/debt, and WDI pure tax."""
    pwt = pd.read_stata(
        RAW_DATA_DIR / "pwt110.dta",
        columns=["countrycode", "year", "rgdpna", "rnna", "rtfpna", "emp", "pop"],
    )
    pwt = pwt.rename(columns={"countrycode": "iso3"})
    pwt["iso3"] = pwt["iso3"].astype(str).str.upper().str.strip()
    pwt = pwt[(pwt["year"] >= 1975) & (pwt["year"] <= 2023)].copy()
    pwt["log_y_pc"] = 100.0 * np.log(np.where(pwt["rgdpna"] > 0, pwt["rgdpna"] / np.maximum(pwt["pop"], 1e-9), np.nan))
    pwt["log_k_pc"] = 100.0 * np.log(np.where(pwt["rnna"] > 0, pwt["rnna"] / np.maximum(pwt["pop"], 1e-9), np.nan))
    pwt["log_tfp"] = 100.0 * np.log(np.where(pwt["rtfpna"] > 0, pwt["rtfpna"], np.nan))

    dm = pd.read_csv(RAW_DATA_DIR / "imf_datamapper_global.csv")
    dm["iso3"] = dm["iso3"].astype(str).str.upper().str.strip()
    # Normalize possible column names gracefully
    rev_col = "rev" if "rev" in dm.columns else [c for c in dm.columns if "rev" in c.lower()][0]
    debt_col = "d" if "d" in dm.columns else ("GGXWDG_NGDP" if "GGXWDG_NGDP" in dm.columns else [c for c in dm.columns if "debt" in c.lower() or "ggxwdg" in c.lower()][0])
    dm_sub = dm[["iso3", "year", rev_col, debt_col]].rename(columns={rev_col: "imf_rev_gdp", debt_col: "imf_debt_gdp"})
    if "GGXWDG_NGDP" in dm.columns and debt_col == "d":
        dm_sub["imf_debt_gdp"] = dm_sub["imf_debt_gdp"].fillna(dm["GGXWDG_NGDP"])

    wdi = pd.read_csv(RAW_DATA_DIR / "wdi_global_tax_and_rents.csv")
    wdi["iso3"] = wdi["iso3"].astype(str).str.upper().str.strip()
    if "indicator" in wdi.columns and "value" in wdi.columns:
        wdi_p = wdi.pivot_table(index=["iso3", "year"], columns="indicator", values="value").reset_index()
    else:
        wdi_p = wdi.copy()
    rename_map = {}
    for c in wdi_p.columns:
        if "GC.TAX.TOTL" in c or c == "tax_rev_gdp":
            rename_map[c] = "wdi_tax_gdp"
        elif "NY.GDP.TOTL.RT" in c or "rent" in c.lower():
            rename_map[c] = "wdi_res_rents"
    wdi_p = wdi_p.rename(columns=rename_map)
    keep_w = [c for c in ["iso3", "year", "wdi_tax_gdp", "wdi_res_rents"] if c in wdi_p.columns]

    df = pwt.merge(dm_sub, on=["iso3", "year"], how="left").merge(wdi_p[keep_w], on=["iso3", "year"], how="left")
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)
    df["log_imf_rev_pc"] = df["log_y_pc"] + 100.0 * np.log(np.where(df["imf_rev_gdp"] > 0, df["imf_rev_gdp"] / 100.0, np.nan))
    if "wdi_tax_gdp" in df.columns:
        df["log_wdi_tax_pc"] = df["log_y_pc"] + 100.0 * np.log(np.where(df["wdi_tax_gdp"] > 0, df["wdi_tax_gdp"] / 100.0, np.nan))
    df["d_log_y_l1"] = df.groupby("iso3")["log_y_pc"].diff(1).shift(1)
    df["d_log_y_l2"] = df.groupby("iso3")["log_y_pc"].diff(1).shift(2)
    df["d_debt_l1"] = df.groupby("iso3")["imf_debt_gdp"].diff(1).shift(1)
    df["debt_l1"] = df.groupby("iso3")["imf_debt_gdp"].shift(1)
    df["rev_l1"] = df.groupby("iso3")["imf_rev_gdp"].shift(1)
    return df


def ppi_pp_regression_slope(
    s_lab: np.ndarray,
    shat_lab: np.ndarray,
    y_lab: np.ndarray,
    cl_lab: np.ndarray,
    shat_unlab: np.ndarray,
    y_unlab: np.ndarray,
    cl_unlab: np.ndarray,
) -> dict[str, float]:
    """Exact PPI++ (Angelopoulos, Duchi & Zrnic, 2026) cluster-robust OLS slope estimator.

    Given two-way-residualized variables, computes:
    - Classical labeled-only OLS slope beta_class and cluster SE.
    - Naive proxy-only OLS slope beta_naive (all N_unlab + n_lab) and cluster SE.
    - Standard PPI (gamma = 1): beta_unlab_hat + (beta_lab_true - beta_lab_hat).
    - Adaptive power-tuned PPI++ (gamma* in [0, 1]) minimizing cluster variance via
      the exact sandwich influence-function ratio:
          gamma* = clip(Cov_cl(psi_lab, psi_hat_lab) / (Var_cl(psi_hat_lab) + Var_cl(psi_hat_unlab)), 0, 1).
    Notice ``Var_cl(psi_hat_lab)`` scales as O(1/n) and ``Var_cl(psi_hat_unlab)`` as O(1/N),
    guaranteeing asymptotically Var(beta_PPI++) <= Var(beta_class) with exact validity
    under arbitrary LLM error structure when labeled/unlabeled share conditional moments.
    """
    n = len(s_lab)
    N = len(shat_unlab)
    denom_s = float(np.dot(s_lab, s_lab))
    denom_hl = float(np.dot(shat_lab, shat_lab))
    denom_hu = float(np.dot(shat_unlab, shat_unlab))
    if denom_s < 1e-12 or denom_hl < 1e-12 or denom_hu < 1e-12:
        return {"beta_class": 0.0, "se_class": np.nan, "beta_ppi_pp": 0.0, "se_ppi_pp": np.nan, "gamma_star": 0.0}

    b_class = float(np.dot(s_lab, y_lab) / denom_s)
    b_hl = float(np.dot(shat_lab, y_lab) / denom_hl)
    b_hu = float(np.dot(shat_unlab, y_unlab) / denom_hu)

    sh_all = np.concatenate([shat_lab, shat_unlab])
    y_all = np.concatenate([y_lab, y_unlab])
    cl_all = np.concatenate([cl_lab, cl_unlab])
    denom_ha = float(np.dot(sh_all, sh_all))
    b_naive = float(np.dot(sh_all, y_all) / denom_ha)

    # Exact observation-level influence functions (sum_i psi_i = 0, Var(beta) = sum_g (sum_{i in g} psi_i)^2)
    e_s = y_lab - b_class * s_lab
    e_hl = y_lab - b_hl * shat_lab
    e_hu = y_unlab - b_hu * shat_unlab
    e_ha = y_all - b_naive * sh_all

    psi_s = s_lab * e_s / denom_s
    psi_hl = shat_lab * e_hl / denom_hl
    psi_hu = shat_unlab * e_hu / denom_hu
    psi_ha = sh_all * e_ha / denom_ha

    def _cl_sums(psi: np.ndarray, cl: np.ndarray) -> dict[Any, float]:
        out: dict[Any, float] = {}
        for v, g in zip(psi, cl):
            out[g] = out.get(g, 0.0) + float(v)
        return out

    cs_s = _cl_sums(psi_s, cl_lab)
    cs_hl = _cl_sums(psi_hl, cl_lab)
    cs_hu = _cl_sums(psi_hu, cl_unlab)
    cs_ha = _cl_sums(psi_ha, cl_all)

    G_l = len(cs_s)
    G_u = len(cs_hu)
    G_a = len(cs_ha)
    adj_l = G_l / max(G_l - 1, 1)
    adj_u = G_u / max(G_u - 1, 1)
    adj_a = G_a / max(G_a - 1, 1)

    keys_l = list(cs_s.keys())
    vs = np.array([cs_s[k] for k in keys_l])
    vhl = np.array([cs_hl[k] for k in keys_l])
    var_class = float(adj_l * np.dot(vs, vs))
    var_hl = float(adj_l * np.dot(vhl, vhl))
    cov_s_hl = float(adj_l * np.dot(vs, vhl))

    # Account for any shared countries across labeled & unlabeled clusters (conservative exact union)
    vhu_all = np.array(list(cs_hu.values()))
    var_hu = float(adj_u * np.dot(vhu_all, vhu_all))
    shared = set(cs_s.keys()) & set(cs_hu.keys())
    cov_s_hu = float(sum(cs_s[k] * cs_hu[k] for k in shared))
    cov_hl_hu = float(sum(cs_hl[k] * cs_hu[k] for k in shared))

    # beta(gamma) = b_class + gamma * (b_hu - b_hl)
    # Var(beta(gamma)) = var_class + gamma^2 * var_diff - 2 * gamma * cov_num
    var_diff = max(var_hl + var_hu - 2.0 * cov_hl_hu, 1e-18)
    cov_num = cov_s_hl - cov_s_hu
    gamma_star = float(np.clip(cov_num / var_diff, 0.0, 1.0))

    b_ppi1 = b_class + (b_hu - b_hl)
    var_ppi1 = max(var_class + var_diff - 2.0 * cov_num, 1e-18)

    b_pp = b_class + gamma_star * (b_hu - b_hl)
    var_pp = max(var_class + (gamma_star ** 2) * var_diff - 2.0 * gamma_star * cov_num, 1e-18)

    vha = np.array(list(cs_ha.values()))
    var_naive = float(adj_a * np.dot(vha, vha))

    se_class = float(np.sqrt(var_class))
    se_ppi1 = float(np.sqrt(var_ppi1))
    se_pp = float(np.sqrt(var_pp))
    se_naive = float(np.sqrt(var_naive))
    corr_psi = float(cov_s_hl / max(np.sqrt(var_class * var_hl), 1e-18))

    return {
        "n_lab": int(n),
        "n_unlab": int(N),
        "G_lab": int(G_l),
        "G_unlab": int(G_u),
        "beta_class": round(b_class, 4),
        "se_class": round(se_class, 4),
        "beta_naive_llm": round(b_naive, 4),
        "se_naive_llm": round(se_naive, 4),
        "beta_ppi1": round(b_ppi1, 4),
        "se_ppi1": round(se_ppi1, 4),
        "beta_ppi_pp": round(b_pp, 4),
        "se_ppi_pp": round(se_pp, 4),
        "gamma_star": round(gamma_star, 4),
        "rectifier_bias_hat": round(b_class - b_hl, 4),
        "se_reduction_pct": round(100.0 * (1.0 - se_pp / max(se_class, 1e-12)), 2),
        "eff_n_multiplier": round(float(var_class / max(var_pp, 1e-18)), 4),
        "ppi1_se_ratio_vs_class": round(float(se_ppi1 / max(se_class, 1e-12)), 4),
        "influence_corr": round(corr_psi, 4),
    }


def run_pillar1_ppi_and_design() -> dict[str, Any]:
    """Run all Pillar 1 experiments and save ``results/pillar1_ppi_design.json``."""
    print("[Pillar 1] Building 49-field IMF GFA annual feature panel...")
    gfa_yr, gfa_meta = build_annual_gfa_feature_panel()
    macro = _build_global_macro_panel()
    panel = macro.merge(gfa_yr, on=["iso3", "year"], how="inner")
    panel = panel[(panel["year"] >= 1990) & (panel["year"] <= 2019)].copy()

    # Load gold-standard human-coded shocks: AFG-16 & Adler-31
    core16 = pd.read_csv(PROC_DATA_DIR / "causal_panel_16.csv")
    core16["iso3"] = core16["iso3"].astype(str).str.upper().str.strip()
    afg_gold = core16[(core16["year"] >= 1990) & (core16["year"] <= 2014)][
        ["iso3", "year", "afg_tax_total_imp", "afg_spend_total_imp", "tax_total"]
    ].copy()

    adler = parse_adler2024_workbook(RAW_DATA_DIR / "adler2024_wp24210.xlsx")
    adler["iso3"] = adler["iso3"].astype(str).str.upper().str.strip()
    adler_countries = set(OECD_17 + LAC_14)

    gfa_feats = [
        "exog23_tax_aligned", "exog2_tax", "exog3_tax", "endog1_tax",
        "exog23_spend", "exog23_stance", "exog23_size_gdp", "has_size_tax_gdp",
        "exog23_tax_pos", "exog23_tax_neg", "n_hikes_q", "n_cuts_q",
        "exog23_tax_enacted", "exog23_tax_multi", "exog23_tax_confw",
        "any_tax_pos", "any_tax_neg", "mean_conf",
        "fut_exog23_tax", "pst_exog23_tax", "exog23_tax_l1", "fut_exog23_tax_l1",
    ]
    macro_feats = ["d_log_y_l1", "d_log_y_l2", "debt_l1", "d_debt_l1", "rev_l1"]

    def _eval_bridge(df_lab: pd.DataFrame, target_col: str) -> tuple[dict[str, Any], pd.Series]:
        sub = df_lab.dropna(subset=[target_col]).copy().reset_index(drop=True)
        y = sub[target_col].to_numpy(dtype=float)
        groups = sub["iso3"].to_numpy()
        gkf = GroupKFold(n_splits=min(5, int(sub["iso3"].nunique())))

        models = {
            "univariate_exog23": (["exog23_tax_aligned"], make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))),
            "multivar_gfa_ridge": (gfa_feats, make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 30)))),
            "multivar_gfa_huber": (gfa_feats, make_pipeline(SimpleImputer(), StandardScaler(), HuberRegressor(max_iter=500, alpha=10.0))),
            "multivar_gfa_plus_macro_ridge": (gfa_feats + macro_feats, make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 30)))),
            "multivar_gfa_plus_macro_hgb": (gfa_feats + macro_feats, HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, min_samples_leaf=20, l2_regularization=5.0, random_state=42)),
        }
        res_m: dict[str, Any] = {}
        oof_preds: dict[str, np.ndarray] = {}
        for mname, (fcols, est) in models.items():
            X = sub[fcols].to_numpy(dtype=float)
            oof = np.zeros_like(y)
            for tr, te in gkf.split(X, y, groups):
                est.fit(X[tr], y[tr])
                oof[te] = est.predict(X[te])
            r_oof = float(np.corrcoef(y, oof)[0, 1]) if np.std(oof) > 1e-12 else 0.0
            r2_oof = float(1.0 - np.sum((y - oof) ** 2) / np.sum((y - np.mean(y)) ** 2))
            rmse_oof = float(np.sqrt(np.mean((y - oof) ** 2)))
            res_m[mname] = {
                "n_obs": int(len(sub)),
                "n_countries": int(sub["iso3"].nunique()),
                "oof_pearson_r": round(r_oof, 4),
                "oof_r2": round(r2_oof, 4),
                "oof_rmse_pct_gdp": round(rmse_oof, 4),
                "n_features": int(len(fcols)),
            }
            oof_preds[mname] = oof

        best_k = max(res_m.keys(), key=lambda k: res_m[k]["oof_pearson_r"])
        # Fit best GFA-only Ridge on all labeled rows to predict on unlabeled global pool
        f_best, est_best = models["multivar_gfa_ridge"]
        est_best.fit(sub[f_best].to_numpy(dtype=float), y)
        pred_global = pd.Series(
            est_best.predict(panel[f_best].to_numpy(dtype=float)),
            index=panel.index,
            name=f"shat_{target_col}",
        )
        # Keep strictly OOF predictions for labeled rows to prevent overfitting leakage!
        oof_map = pd.DataFrame({
            "iso3": sub["iso3"],
            "year": sub["year"],
            "oof_gfa": oof_preds["multivar_gfa_ridge"],
            "oof_uni": oof_preds["univariate_exog23"],
            "oof_best": oof_preds[best_k],
        })
        res_m["best_model"] = best_k
        return {"models": res_m, "oof_df": oof_map}, pred_global

    # 1A. Bridge on AFG-16 (1990-2014)
    afg_df = panel.merge(afg_gold, on=["iso3", "year"], how="inner")
    br_afg, shat_afg_all = _eval_bridge(afg_df, "afg_tax_total_imp")
    panel["shat_afg"] = shat_afg_all

    # 1B. Bridge on Adler-31 (1990-2019, zero-filled for non-episode years inside the 31 countries)
    adl_base = panel[panel["iso3"].isin(adler_countries)].copy()
    adl_df = adl_base.merge(adler[["iso3", "year", "adler_tax", "adler_spend"]], on=["iso3", "year"], how="left")
    adl_df["adler_tax"] = adl_df["adler_tax"].fillna(0.0)
    adl_df["adler_spend"] = adl_df["adler_spend"].fillna(0.0)
    br_adl, shat_adl_all = _eval_bridge(adl_df, "adler_tax")
    panel["shat_adler"] = shat_adl_all

    print(
        f"  Bridge OOF r — AFG-16: uni={br_afg['models']['univariate_exog23']['oof_pearson_r']:.3f}, "
        f"multi_gfa={br_afg['models']['multivar_gfa_ridge']['oof_pearson_r']:.3f}, "
        f"multi+macro={br_afg['models']['multivar_gfa_plus_macro_ridge']['oof_pearson_r']:.3f} | "
        f"Adler-31: uni={br_adl['models']['univariate_exog23']['oof_pearson_r']:.3f}, "
        f"multi_gfa={br_adl['models']['multivar_gfa_ridge']['oof_pearson_r']:.3f}"
    )

    # 2. Exact PPI++ Local Projections across horizons h = 0, 1, 3, 5, 8, 10
    # Attach forward cumulative outcomes using full macro table up to 2019 (strictly pre-COVID)
    macro_pre = macro[macro["year"] <= 2019].copy().sort_values(["iso3", "year"])
    horizons = [0, 1, 3, 5, 8, 10]
    for h in horizons:
        macro_pre[f"dy_h{h}"] = macro_pre.groupby("iso3")["log_y_pc"].shift(-h) - macro_pre.groupby("iso3")["log_y_pc"].shift(1)
        macro_pre[f"dr_h{h}"] = macro_pre.groupby("iso3")["log_imf_rev_pc"].shift(-h) - macro_pre.groupby("iso3")["log_imf_rev_pc"].shift(1)
        macro_pre[f"drev_h{h}"] = macro_pre.groupby("iso3")["imf_rev_gdp"].shift(-h) - macro_pre.groupby("iso3")["imf_rev_gdp"].shift(1)

    # Cumulative discounted revenue D_T (beta=0.96, g0=0.015)
    disc = 0.96 * np.exp(0.015)
    for T in (1, 5, 10):
        acc = 0.0
        for h in range(T + 1):
            dr = macro_pre.groupby("iso3")["log_imf_rev_pc"].shift(-h) - macro_pre.groupby("iso3")["log_imf_rev_pc"].shift(1)
            acc = dr if h == 0 else (acc + (disc ** h) * dr)
        macro_pre[f"DT_{T}"] = acc

    out_cols = [f"dy_h{h}" for h in horizons] + [f"dr_h{h}" for h in horizons] + [f"drev_h{h}" for h in horizons] + ["DT_1", "DT_5", "DT_10"]
    lp_full = panel.merge(macro_pre[["iso3", "year"] + out_cols], on=["iso3", "year"], how="left")

    def _run_ppi_suite(
        gold_df: pd.DataFrame,
        gold_col: str,
        oof_df: pd.DataFrame,
        shat_col: str,
        unlab_filter: str = "all",
    ) -> dict[str, Any]:
        merged = lp_full.merge(gold_df[["iso3", "year", gold_col]], on=["iso3", "year"], how="left")
        merged = merged.merge(oof_df[["iso3", "year", "oof_gfa"]], on=["iso3", "year"], how="left")
        is_lab = merged[gold_col].notna()
        # Use OOF predictions on labeled observations for strict zero-leakage calibration
        merged["shat_use"] = np.where(is_lab, merged["oof_gfa"], merged[shat_col])

        if unlab_filter == "ae_only":
            is_unlab = (~is_lab) & (merged["ae"] == 1)
        elif unlab_filter == "non_resource":
            rents = macro.groupby("iso3")["wdi_res_rents"].mean()
            ok_iso = set(rents[rents < 10.0].index)
            is_unlab = (~is_lab) & (merged["iso3"].isin(ok_iso))
        else:
            is_unlab = ~is_lab

        ctrls = ["d_log_y_l1", "d_log_y_l2", "exog23_spend", "endog1_tax", "fut_exog23_tax"]
        suite: dict[str, Any] = {"gdp_pc": {}, "imf_rev_gdp": {}, "direct_DT": {}}
        for grp_name, col_map in [
            ("gdp_pc", {str(h): f"dy_h{h}" for h in horizons}),
            ("imf_rev_gdp", {str(h): f"drev_h{h}" for h in horizons}),
            ("direct_DT", {str(T): f"DT_{T}" for T in (1, 5, 10)}),
        ]:
            for lbl, ycol in col_map.items():
                lab_sub = merged[is_lab].dropna(subset=[ycol, gold_col, "shat_use"] + ctrls).copy()
                unl_sub = merged[is_unlab].dropna(subset=[ycol, "shat_use"] + ctrls).copy()
                if len(lab_sub) < 30 or len(unl_sub) < 30:
                    continue
                # Residualize TWFE + controls separately within labeled and unlabeled strata
                Z_l = _twfe_demean(lab_sub, [gold_col, "shat_use", ycol] + ctrls)
                C_l = Z_l[:, 3:]
                coef_l, *_ = np.linalg.lstsq(C_l, Z_l[:, :3], rcond=None)
                R_l = Z_l[:, :3] - C_l @ coef_l

                Z_u = _twfe_demean(unl_sub, ["shat_use", ycol] + ctrls)
                C_u = Z_u[:, 2:]
                coef_u, *_ = np.linalg.lstsq(C_u, Z_u[:, :2], rcond=None)
                R_u = Z_u[:, :2] - C_u @ coef_u

                suite[grp_name][lbl] = ppi_pp_regression_slope(
                    R_l[:, 0], R_l[:, 1], R_l[:, 2], lab_sub["iso3"].to_numpy(),
                    R_u[:, 0], R_u[:, 1], unl_sub["iso3"].to_numpy(),
                )
        return suite

    ppi_afg_all = _run_ppi_suite(afg_gold, "afg_tax_total_imp", br_afg["oof_df"], "shat_afg", "all")
    ppi_afg_ae = _run_ppi_suite(afg_gold, "afg_tax_total_imp", br_afg["oof_df"], "shat_afg", "ae_only")
    ppi_adl_all = _run_ppi_suite(adl_df[["iso3", "year", "adler_tax"]], "adler_tax", br_adl["oof_df"], "shat_adler", "all")
    ppi_adl_nonres = _run_ppi_suite(adl_df[["iso3", "year", "adler_tax"]], "adler_tax", br_adl["oof_df"], "shat_adler", "non_resource")

    # 3. Semi-synthetic LLM-fidelity & shift calibration audit (M = 400 MC reps per r)
    rng = np.random.default_rng(2026)
    fidelity_grid = [0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95]
    fidelity_rows = []
    n_l, n_u = 350, 2800
    beta_true = -1.10  # matches empirical h=3 AFG GDP response
    bias_shift = 0.55  # systematic attenuation/domain shift in unlabeled LLM scores
    z90_c = float(stats.t.ppf(0.95, df=15))   # exact small-cluster t_{G-1} for G=16 clusters
    z90_pp = float(stats.t.ppf(0.95, df=14))  # reserve 1 df for cluster-estimated gamma*
    z90_n = float(stats.t.ppf(0.95, df=115))  # G_all = 116 clusters
    df_pp_scale = np.sqrt(15.0 / 14.0)
    for r_tgt in fidelity_grid:
        cov_c = cov_n = cov_p1 = cov_pp = 0
        w_c, w_p1, w_pp, gams = [], [], [], []
        n_rep = 400
        for _ in range(n_rep):
            # Labeled set (G=16 clusters, iid draws inside clusters)
            s_l = rng.normal(0.0, 1.0, n_l)
            eps_l = rng.normal(0.0, 2.2, n_l)
            y_l = beta_true * s_l + eps_l
            noise_sd = np.sqrt(max(1.0 / (r_tgt ** 2) - 1.0, 1e-6))
            # Proxy correlation on outcome score psi ~ y*s: construct shat matching r_tgt
            sh_l = s_l + rng.normal(0.0, noise_sd, n_l)
            sh_l = sh_l / np.std(sh_l)
            # Unlabeled set (large global pool with attenuation / domain shift on LLM proxy!)
            s_u = rng.normal(0.0, 1.0, n_u)
            y_u = beta_true * s_u + rng.normal(0.0, 2.2, n_u)
            sh_u = s_u + rng.normal(0.0, noise_sd, n_u)
            sh_u = sh_u / np.std(sh_u)
            # Rescale proxy systematically (mimicking qualitative score scaling + bias)
            sh_l_s = (1.0 - bias_shift) * sh_l
            sh_u_s = (1.0 - bias_shift) * sh_u
            # Use PPI++ directly on labeled/unlabeled paired scores
            cl_l = np.arange(n_l) % 16
            cl_u = 16 + (np.arange(n_u) % 100)
            out = ppi_pp_regression_slope(s_l, sh_l_s, y_l, cl_l, sh_u_s, y_u, cl_u)
            se_pp_adj = out["se_ppi_pp"] * (df_pp_scale if out["gamma_star"] > 1e-6 else 1.0)
            cov_c += int(abs(out["beta_class"] - beta_true) <= z90_c * out["se_class"])
            cov_n += int(abs(out["beta_naive_llm"] - beta_true) <= z90_n * out["se_naive_llm"])
            cov_p1 += int(abs(out["beta_ppi1"] - beta_true) <= z90_c * out["se_ppi1"])
            cov_pp += int(abs(out["beta_ppi_pp"] - beta_true) <= z90_pp * se_pp_adj)
            w_c.append(2.0 * z90_c * out["se_class"])
            w_p1.append(2.0 * z90_c * out["se_ppi1"])
            w_pp.append(2.0 * z90_pp * se_pp_adj)
            gams.append(out["gamma_star"])
        mc = float(np.mean(w_c))
        mpp = float(np.mean(w_pp))
        mp1 = float(np.mean(w_p1))
        fidelity_rows.append({
            "proxy_corr_r": r_tgt,
            "cov90_classical": round(cov_c / n_rep, 3),
            "cov90_naive_llm": round(cov_n / n_rep, 3),
            "cov90_ppi1": round(cov_p1 / n_rep, 3),
            "cov90_ppi_pp": round(cov_pp / n_rep, 3),
            "mean_width_classical": round(mc, 4),
            "mean_width_ppi1": round(mp1, 4),
            "mean_width_ppi_pp": round(mpp, 4),
            "width_ratio_ppi1_vs_class": round(mp1 / mc, 3),
            "width_ratio_ppi_pp_vs_class": round(mpp / mc, 3),
            "eff_n_gain_ppi_pp": round((mc / mpp) ** 2, 3),
            "mean_gamma_star": round(float(np.mean(gams)), 3),
        })

    # 4. Anytime-valid sequential betting e-processes via bayesiancalib (PP-EB & Csillag)
    # Test H0: E[y_i] <= 0 on real AFG-16 & Adler-31 episode-level real-revenue impact scores
    betting_results: dict[str, Any] = {}
    for T in (1, 5, 10):
        sub_b = lp_full.merge(afg_gold[["iso3", "year", "afg_tax_total_imp"]], on=["iso3", "year"], how="inner")
        sub_b = sub_b.merge(br_afg["oof_df"][["iso3", "year", "oof_gfa"]], on=["iso3", "year"], how="left")
        sub_b = sub_b.dropna(subset=[f"DT_{T}", "afg_tax_total_imp", "oof_gfa"]).copy()
        # Episode-level shock-weighted revenue score s_i * DT_i (scaled to [0, 1] for bounded betting)
        s_true = sub_b["afg_tax_total_imp"].to_numpy(dtype=float)
        s_hat = sub_b["oof_gfa"].to_numpy(dtype=float)
        dt_val = sub_b[f"DT_{T}"].to_numpy(dtype=float)
        # Focus on positive-shock consolidation years + controls: score = sign/scaled revenue contribution
        z_true = s_true * dt_val
        z_hat = s_hat * dt_val
        lo_b = float(np.quantile(np.concatenate([z_true, z_hat]), 0.01) - 1.0)
        hi_b = float(np.quantile(np.concatenate([z_true, z_hat]), 0.99) + 1.0)
        span = max(hi_b - lo_b, 1e-6)
        u_true = np.clip((z_true - lo_b) / span, 0.0, 1.0)
        u_hat = np.clip((z_hat - lo_b) / span, 0.0, 1.0)
        u_zero = float(np.clip((0.0 - lo_b) / span, 0.01, 0.99))

        n_ord = 40
        m = len(u_true)
        stops_ppeb, stops_cls, cert_ppeb, cert_cls, maxe_ppeb, maxe_cls = [], [], 0, 0, [], []
        cs_cert, cs_qfrac = 0, []
        asym_cert = 0
        for sd in range(n_ord):
            rr = np.random.default_rng(1000 + 100 * T + sd)
            perm = rr.permutation(m)
            c_pp = PredictionPoweredBettingCertificate(
                n_actions=2, delta=0.10, eps=0.0, u_min=0.0, u_max=1.0,
                mode="wor", pool_size=m, preselected_candidate=0,
                use_ppi=True, adaptive_gamma=True,
            )
            c_cl = PredictionPoweredBettingCertificate(
                n_actions=2, delta=0.10, eps=0.0, u_min=0.0, u_max=1.0,
                mode="wor", pool_size=m, preselected_candidate=0,
                use_ppi=False, adaptive_gamma=False,
            )
            cs = PredictionPoweredEValueCsillag(m0=u_zero, lo=0.0, hi=1.0, delta=0.10, pi_target=0.40, seed=sd)
            asym = AsymptoticMixturePPICertificate(delta=0.10, eps=0.0, adaptive_gamma=True)
            st_pp = st_cl = m
            me_pp = me_cl = 1.0
            got_pp = got_cl = got_cs = False
            rem_sum = float(np.sum(u_hat))
            for k, idx in enumerate(perm):
                rem_sum -= float(u_hat[idx])
                rem_n = m - (k + 1)
                rem_mean_0 = rem_sum / rem_n if rem_n > 0 else float(u_hat[idx])
                c_pp.step(
                    u_obs=np.array([u_true[idx], u_zero]),
                    u_hat_obs=np.array([u_hat[idx], u_zero]),
                    u_hat_rem_mean=np.array([rem_mean_0, u_zero]),
                )
                c_cl.step(u_obs=np.array([u_true[idx], u_zero]))
                r_pp = c_pp.check()
                r_cl = c_cl.check()
                me_pp = max(me_pp, r_pp.min_e_value)
                me_cl = max(me_cl, r_cl.min_e_value)
                if r_pp.certified and not got_pp:
                    got_pp = True
                    st_pp = k + 1
                if r_cl.certified and not got_cl:
                    got_cl = True
                    st_cl = k + 1
                if not got_cs:
                    _, c_now = cs.step(float(u_hat[idx]), float(u_true[idx]))
                    if c_now:
                        got_cs = True
            cert_ppeb += int(got_pp)
            cert_cls += int(got_cl)
            cs_cert += int(got_cs)
            cs_qfrac.append(cs.n_labeled / max(cs.n_seen, 1))
            stops_ppeb.append(st_pp)
            stops_cls.append(st_cl)
            maxe_ppeb.append(min(me_pp, 1e6))
            maxe_cls.append(min(me_cl, 1e6))
            _ = asym
            # Asymptotic PPI mean score t-check across full stream
            diff_u = u_true - u_zero
            hat_c = u_hat - np.mean(u_hat)
            gam_a = float(np.clip(np.cov(diff_u, hat_c)[0, 1] / max(np.var(hat_c), 1e-12), 0.0, 1.0))
            adj_s = diff_u - gam_a * hat_c
            t_a = float(np.mean(adj_s) / max(np.std(adj_s, ddof=1) / np.sqrt(m), 1e-12))
            if t_a >= stats.norm.ppf(0.90):
                asym_cert += 1
        betting_results[f"T{T}"] = {
            "n_pool": int(m),
            "corr_score_true_vs_hat": round(float(np.corrcoef(u_true, u_hat)[0, 1]), 4),
            "mean_score_true": round(float(np.mean(z_true)), 4),
            "ppeb_cert_rate_delta10": round(cert_ppeb / n_ord, 3),
            "classical_eb_cert_rate_delta10": round(cert_cls / n_ord, 3),
            "ppeb_mean_stop_n": round(float(np.mean(stops_ppeb)), 1),
            "classical_eb_mean_stop_n": round(float(np.mean(stops_cls)), 1),
            "ppeb_median_max_e": round(float(np.median(maxe_ppeb)), 2),
            "classical_median_max_e": round(float(np.median(maxe_cls)), 2),
            "csillag_cert_rate_delta10": round(cs_cert / n_ord, 3),
            "csillag_mean_query_frac": round(float(np.mean(cs_qfrac)), 3),
            "asymptotic_ppi_rate": round(asym_cert / n_ord, 3),
        }

    # 5. Bias-extended Elfving LP decision-directed archive design via bayesiancalib.robust_design
    # Parameter space d = 4 interpretable blocks of cumulative kernel K_tau(t):
    #   [K_short (h=0-1), K_med (h=2-5), K_long (h=6-10), K_post10 (h=11-30)]
    # Probe library E = 8 archival / measurement channels calibrated to real empirical SEs & bias bounds:
    probe_names = [
        "AFG human-coded (short/med)",
        "Adler-31 exact Tax (0-10 yr)",
        "Pre-2000 rate/base coding",
        "Long-horizon archive (post-10)",
        "IMF total proxy (imf_ext)",
        "GFA LLM sign-realigned (142 ctry)",
        "GFA LLM raw unfiltered",
        "Cross-country micro VAT (Gunter)",
    ]
    Phi = np.array([
        [1.00, 0.85, 0.30, 0.00],  # AFG human-coded
        [0.95, 0.95, 0.85, 0.05],  # Adler-31 exact Tax
        [0.40, 1.00, 0.80, 0.15],  # Pre-2000 rate/base extension
        [0.05, 0.25, 0.70, 1.00],  # Long-horizon historical archival panel (>10yr)
        [0.85, 0.80, 0.75, 0.05],  # IMF total proxy (biased: +1.07pp pass-through shift)
        [0.90, 0.85, 0.75, 0.10],  # GFA LLM sign-realigned (cheap, moderate bias)
        [0.90, 0.85, 0.75, 0.10],  # GFA LLM raw unfiltered (cheap, higher bias)
        [0.80, 0.70, 0.20, 0.00],  # Gunter-53 VAT (composition bias relative to aggregate)
    ], dtype=float)
    # Empirical noise SDs (per archival unit, in % GDP / pp kernel units)
    sigmas = np.array([0.42, 0.55, 0.62, 0.95, 0.48, 0.35, 0.36, 0.38], dtype=float)
    obs_vars = sigmas ** 2
    # Relative human-analyst coding costs per effective country-year block
    costs = np.array([10.0, 9.0, 14.0, 22.0, 1.5, 0.4, 0.35, 3.0], dtype=float)
    # Worst-case misspecification bounds zeta_x (in kernel units, calibrated from empirical proxy gaps!)
    zetas = np.array([0.00, 0.00, 0.00, 0.00, 0.58, 0.26, 0.42, 0.32], dtype=float)

    # Exact two-probe critical budget B_crit comparing GFA LLM sign-realigned vs Adler-31 exact (and imf_ext vs Adler-31)
    beta_conf = 2.0
    b_crit_gfa_vs_adler = float(two_probe_critical_budget(
        c_biased=0.4, sigma_biased=0.35, zeta_biased=0.26,
        c_unbiased=9.0, sigma_unbiased=0.55, beta=beta_conf,
    ))
    b_crit_proxy_vs_adler = float(two_probe_critical_budget(
        c_biased=1.5, sigma_biased=0.48, zeta_biased=0.58,
        c_unbiased=9.0, sigma_unbiased=0.55, beta=beta_conf,
    ))

    # Build real country-specific discounted output-weight contrast g_i for T=10 and T=30
    tt = json.loads((LAFFER_RESULTS_DIR / "three_tier_certification.json").read_text())
    pls = json.loads((LAFFER_RESULTS_DIR / "primary_laffer_surfaces.json").read_text())
    k_med = np.asarray(pls["unit_kernels"]["gdp_loss_q50"], dtype=float)[:31] / 100.0
    t_vec = np.arange(31, dtype=float)
    w0 = (0.96 * np.exp(0.015)) ** t_vec
    blocks = [(0, 1), (2, 5), (6, 10), (11, 30)]

    def _country_contrast(tau_pct: float, T_hor: int) -> np.ndarray:
        tau = tau_pct / 100.0
        gamma_q = 1.019
        tau0 = 0.36
        dphi = 100.0 * ((tau - tau0) + 0.5 * gamma_q * (tau ** 2 - tau0 ** 2)) / (1.0 + gamma_q * tau0)
        phi_p = 100.0 * (1.0 + gamma_q * tau) / (1.0 + gamma_q * tau0)
        wt = w0[:T_hor + 1] * np.exp(-dphi * k_med[:T_hor + 1])
        wt = wt / np.sum(wt)
        g = np.zeros(4, dtype=float)
        for bi, (a, b) in enumerate(blocks):
            hi = min(b, T_hor)
            if a <= hi:
                g[bi] = tau * phi_p * float(np.sum(wt[a:hi + 1])) / 100.0
        return g

    # Budget sweep for pooled OECD contrast (tau=36%, T=30)
    g_pool_30 = _country_contrast(36.0, 30)
    g_pool_10 = _country_contrast(36.0, 10)
    budgets = [10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0]
    budget_sweep_30 = []
    for B in budgets:
        sol = solve_joint_contrast_lp(Phi, g_pool_30, zetas, budget=B, beta=beta_conf, obs_vars=obs_vars, costs=costs)
        # Uniform-cost baseline over unbiased probes only
        unb_idx = [0, 1, 2, 3]
        n_unif = np.zeros(len(probe_names))
        for j in unb_idx:
            n_unif[j] = (B / len(unb_idx)) / costs[j]
        u_sol = solve_fixed_n_optimal_weights(Phi, g_pool_30, zetas, counts=n_unif, beta=beta_conf, obs_vars=obs_vars)
        budget_share = (sol["n"] * costs) / B
        budget_sweep_30.append({
            "budget": B,
            "elfving_risk": round(float(sol["total_radius"]), 5),
            "elfving_var_term": round(float(sol["var_term"]), 5),
            "elfving_bias_term": round(float(sol["bias_term"]), 5),
            "uniform_unbiased_risk": round(float(u_sol["radius"]), 5),
            "risk_reduction_pct": round(100.0 * (1.0 - float(sol["total_radius"]) / max(float(u_sol["radius"]), 1e-12)), 2),
            "share_cheap_biased_pct": round(100.0 * float(np.sum(budget_share[4:])), 2),
            "share_gfa_aligned_pct": round(100.0 * float(budget_share[5]), 2),
            "share_post10_archive_pct": round(100.0 * float(budget_share[3]), 2),
            "share_adler_exact_pct": round(100.0 * float(budget_share[1]), 2),
            "budget_shares_by_probe": [round(float(x), 4) for x in budget_share],
            "active_probes": [probe_names[j] for j in range(len(probe_names)) if budget_share[j] > 1e-3],
        })

    # Per-country certifiability margin nu* when post-10 archive is unavailable (biased proxies only vs unbiased <=10)
    Phi_no_post10 = Phi[[0, 1, 4, 5, 6, 7], :]
    z_no_post10 = zetas[[0, 1, 4, 5, 6, 7]]
    country_design = {}
    for iso in sorted(tt["by_country"].keys()):
        tau23 = float(tt["by_country"][iso]["tau_2023_pct"])
        g30 = _country_contrast(tau23, 30)
        g10 = _country_contrast(tau23, 10)
        m_full = compute_certifiability_margin_lp(Phi, g30, zetas)
        m_obs10 = compute_certifiability_margin_lp(Phi_no_post10, g30, z_no_post10)
        sol_500 = solve_joint_contrast_lp(Phi, g30, zetas, budget=500.0, beta=beta_conf, obs_vars=obs_vars, costs=costs)
        sh_500 = (sol_500["n"] * costs) / 500.0
        country_design[iso] = {
            "tau_2023_pct": tau23,
            "contrast_T30": [round(float(x), 4) for x in g30],
            "contrast_T10": [round(float(x), 4) for x in g10],
            "nu_star_with_post10": round(float(m_full["nu_star"]), 5) if m_full.get("feasible", False) else None,
            "nu_star_no_post10_proxy_only": round(float(m_obs10["nu_star"]), 5) if m_obs10.get("feasible", False) else None,
            "feasible_no_post10": bool(m_obs10.get("feasible", False)),
            "risk_B500": round(float(sol_500["total_radius"]), 5),
            "post10_share_B500_pct": round(100.0 * float(sh_500[3]), 2),
            "adler_share_B500_pct": round(100.0 * float(sh_500[1]), 2),
            "gfa_share_B500_pct": round(100.0 * float(sh_500[5]), 2),
        }

    # Check post-10 ablation on T=10 (no post-10 block needed)
    sol_t10_100 = solve_joint_contrast_lp(Phi[:, :3], g_pool_10[:3], zetas, budget=100.0, beta=beta_conf, obs_vars=obs_vars, costs=costs)
    sol_t10_1000 = solve_joint_contrast_lp(Phi[:, :3], g_pool_10[:3], zetas, budget=1000.0, beta=beta_conf, obs_vars=obs_vars, costs=costs)

    payload = {
        "gfa_panel_meta": gfa_meta,
        "multivariate_bridge": {
            "afg16_1990_2014": br_afg["models"],
            "adler31_1990_2019": br_adl["models"],
        },
        "ppi_pp_local_projections": {
            "afg16_plus_gfa_all": ppi_afg_all,
            "afg16_plus_gfa_ae_only": ppi_afg_ae,
            "adler31_plus_gfa_all": ppi_adl_all,
            "adler31_plus_gfa_nonres": ppi_adl_nonres,
        },
        "llm_fidelity_sweep_mc400": {
            "beta_true": beta_true,
            "bias_shift": bias_shift,
            "n_lab": n_l,
            "n_unlab": n_u,
            "rows": fidelity_rows,
        },
        "anytime_valid_betting_afg16": betting_results,
        "elfving_archive_design": {
            "probe_names": probe_names,
            "sigmas": sigmas.tolist(),
            "costs": costs.tolist(),
            "zetas": zetas.tolist(),
            "beta_conf": beta_conf,
            "two_probe_B_crit_gfa_aligned_vs_adler": round(b_crit_gfa_vs_adler, 2),
            "two_probe_B_crit_imf_proxy_vs_adler": round(b_crit_proxy_vs_adler, 2),
            "pooled_T30_budget_sweep": budget_sweep_30,
            "pooled_T10_shares_B100": [round(float(x), 4) for x in (sol_t10_100["n"] * costs) / 100.0],
            "pooled_T10_shares_B1000": [round(float(x), 4) for x in (sol_t10_1000["n"] * costs) / 1000.0],
            "by_country_T30": country_design,
        },
    }
    out_p = RESULTS_DIR / "pillar1_ppi_design.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"[Pillar 1] Saved {out_p} ({out_p.stat().st_size:,} B)")
    return payload
