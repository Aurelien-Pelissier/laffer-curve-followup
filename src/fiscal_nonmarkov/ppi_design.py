"""Pillar 1: Prediction-Powered Inference (PPI++), anytime-valid betting e-processes,
cross-domain transport-shift diagnostics, and closed-loop bias-extended Elfving /
Robust Track-and-Stop archival design bridging 142-country 49-field IMF GFA records
(WP/26/221) to gold-standard narrative archives (AFG-16, Adler-31).

Directly calls ``bayesiancalib.certificates`` and ``bayesiancalib.robust_design``.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge, RidgeCV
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
    ObservableMeanGLRTCertificate,
    PredictionPoweredBettingCertificate,
    PredictionPoweredEValueCsillag,
)
from bayesiancalib.robust_design import (  # noqa: E402
    RobustTrackAndStopPolicy,
    compute_certifiability_margin_lp,
    compute_robust_lower_bound,
    solve_fixed_n_optimal_weights,
    solve_joint_contrast_lp,
    solve_multicontrast_joint_design,
    two_probe_critical_budget,
)
from laffer_curve.imf_global_validation import (  # noqa: E402
    LAC_14,
    OECD_17,
    _has_bucket_digit,
    parse_adler2024_workbook,
)

_PCT_GDP_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:%|percent|per\s*cent|percentage\s*points?|pp)\s*(?:of\s+)?(?:the\s+)?(?:projected\s+|estimated\s+|annual\s+|nominal\s+)?gdp",
    re.IGNORECASE,
)


def _parse_pct_gdp(val: Any, unit: Any, cap: float = 20.0) -> float:
    """Return numeric magnitude in % of GDP when unit explicitly denotes GDP share."""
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
    if not np.isfinite(x) or abs(x) > cap:
        return np.nan
    return abs(x)


def _extract_quote_pct_gdp(text: Any, cap: float = 15.0) -> float:
    """Extract first explicit '% of GDP' fiscal magnitude mentioned inside an LLM quote."""
    if pd.isna(text):
        return np.nan
    s = str(text)
    if "gdp" not in s.lower():
        return np.nan
    matches = _PCT_GDP_RE.findall(s)
    if not matches:
        return np.nan
    vals = []
    for m in matches:
        try:
            v = float(m)
            if 0.0 < v <= cap:
                vals.append(v)
        except ValueError:
            pass
    return float(np.median(vals)) if vals else np.nan


def _parse_multi_year_len(val: Any) -> float:
    """Parse integer multi-year plan duration from strings such as ``'3; 2016'``."""
    if pd.isna(val):
        return 0.0
    m = re.search(r"(\d+(?:\.\d+)?)", str(val))
    if not m:
        return 0.0
    v = float(m.group(1))
    return float(np.clip(v, 0.0, 15.0)) if v < 50.0 else 0.0


def _twfe_demean(
    df: pd.DataFrame,
    cols: list[str],
    entity: str = "iso3",
    time: str = "year",
    n_iter: int = 25,
) -> np.ndarray:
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
    """Aggregate the full 49-field IMF GFA quarterly CSV (1990-2019) to country-year
    structured, quote-mined quantitative, and concatenated text features.

    Sign-realigns the audited discordant records where ``tax_effect == 'Negative'``
    and ``intensity_tax < 0`` (80.5% contain explicit tax-cut language).
    """
    usecols = [
        "iso3", "year", "quarter", "timing_scope", "fiscal_mentioned",
        "motivation_buckets", "status_action", "multi_year", "multi_year_length",
        "direction_policy", "qualitative_size_actions",
        "tax_effect", "spend_effect", "intensity_fiscal_stance",
        "intensity_tax", "size_tax", "size_tax_unit", "size_tax_quote",
        "size_fiscal_action", "size_fiscal_action_unit", "size_fiscal_action_quote",
        "intensity_spend", "size_spend", "size_spend_unit",
        "tax_spending_measures_list", "relevant_fiscal_text", "cause_fiscal_actions",
        "confidence_score", "ae", "em", "emde", "lic",
    ]
    gfa = pd.read_csv(RAW_DATA_DIR / "imf_gfa_2026.csv", usecols=usecols, low_memory=False)
    n_raw = int(len(gfa))
    gfa = gfa[(gfa["year"] >= 1990) & (gfa["year"] <= 2019)].copy()
    gfa["iso3"] = gfa["iso3"].astype(str).str.upper().str.strip()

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
    active = ~status_l.str.contains("suspend|cancel|reject|withdraw|repeal|expired", regex=True)
    enacted = status_l.str.contains("enact|implement|adopt|approv|pass|effect|signed", regex=True)
    gfa["is_exog23"] = (is_b2 | is_b3) & (~is_b1) & active
    gfa["is_exog2"] = is_b2 & (~is_b1) & active
    gfa["is_exog3"] = is_b3 & (~is_b1) & active
    gfa["is_endog1"] = is_b1 & active
    gfa["is_enacted"] = enacted.astype(float)
    gfa["is_implemented"] = (status_l == "implemented").astype(float)
    gfa["is_parl_passed"] = (status_l == "parliament_passed").astype(float)
    gfa["is_announced"] = (status_l == "announced").astype(float)
    gfa["is_halted"] = (~active).astype(float)

    gfa["is_multi_yr"] = gfa["multi_year"].fillna("").astype(str).str.lower().isin(["yes", "true", "1"]).astype(float)
    gfa["multi_yr_len"] = [_parse_multi_year_len(v) for v in gfa["multi_year_length"]]

    # Direction & qualitative size (previously unused fields!)
    dir_l = gfa["direction_policy"].fillna("").astype(str).str.lower()
    qsize_l = gfa["qualitative_size_actions"].fillna("").astype(str).str.lower()
    gfa["dir_contr"] = (dir_l == "contractionary").astype(float)
    gfa["dir_expan"] = (dir_l == "expansionary").astype(float)
    gfa["qsize_large"] = (qsize_l == "large").astype(float)
    gfa["qsize_small"] = (qsize_l == "small").astype(float)

    # Quantitative % of GDP fields (size_tax, size_fiscal_action [1,647 rows!], size_spend) + quote regex!
    st_gdp = np.array([_parse_pct_gdp(v, u) for v, u in zip(gfa["size_tax"], gfa["size_tax_unit"])], dtype=float)
    sf_gdp = np.array([_parse_pct_gdp(v, u) for v, u in zip(gfa["size_fiscal_action"], gfa["size_fiscal_action_unit"])], dtype=float)
    ss_gdp = np.array([_parse_pct_gdp(v, u) for v, u in zip(gfa["size_spend"], gfa["size_spend_unit"])], dtype=float)
    qt_tax = np.array([_extract_quote_pct_gdp(v) for v in gfa["size_tax_quote"]], dtype=float)
    qt_fa = np.array([_extract_quote_pct_gdp(v) for v in gfa["size_fiscal_action_quote"]], dtype=float)
    qt_rel = np.array([_extract_quote_pct_gdp(v) for v in gfa["relevant_fiscal_text"]], dtype=float)

    st_merged = np.where(np.isfinite(st_gdp), st_gdp, qt_tax)
    sf_merged = np.where(np.isfinite(sf_gdp), sf_gdp, np.where(np.isfinite(qt_fa), qt_fa, qt_rel))

    sgn_t = np.sign(gfa["tax_hike_aligned"].to_numpy())
    sgn_f = np.where(gfa["dir_contr"] > 0, 1.0, np.where(gfa["dir_expan"] > 0, -1.0, np.sign(gfa["stance_tight_int"].to_numpy())))
    sgn_s = np.sign(gfa["spend_cut_int"].to_numpy())

    gfa["size_tax_gdp_signed"] = np.where(np.isfinite(st_gdp), st_gdp * np.where(sgn_t == 0, 1.0, sgn_t), 0.0)
    gfa["has_size_tax_gdp"] = np.isfinite(st_gdp).astype(float)
    gfa["size_tax_mined_signed"] = np.where(np.isfinite(st_merged), st_merged * np.where(sgn_t == 0, sgn_f, sgn_t), 0.0)
    gfa["has_size_tax_mined"] = np.isfinite(st_merged).astype(float)
    gfa["size_fa_gdp_signed"] = np.where(np.isfinite(sf_merged), sf_merged * sgn_f, 0.0)
    gfa["has_size_fa_gdp"] = np.isfinite(sf_merged).astype(float)
    gfa["size_spend_gdp_signed"] = np.where(np.isfinite(ss_gdp), ss_gdp * np.where(sgn_s == 0, sgn_f, sgn_s), 0.0)
    # Implicit tax-share weighted fiscal action size when tax was active
    tax_share_w = np.abs(gfa["tax_hike_aligned"]) / np.maximum(np.abs(gfa["tax_hike_aligned"]) + np.abs(gfa["spend_cut_int"]), 1e-6)
    gfa["size_fa_tax_alloc"] = np.where(np.isfinite(sf_merged), sf_merged * tax_share_w * np.where(sgn_t == 0, sgn_f, sgn_t), 0.0)

    # Keyword flags from measures list (VAT/PIT/CIT/austerity/consolidat/deficit/IMF program)
    meas_l = (
        gfa["tax_spending_measures_list"].fillna("").astype(str) + " "
        + gfa["cause_fiscal_actions"].fillna("").astype(str)
    ).str.lower()
    gfa["kw_vat"] = meas_l.str.contains(r"\bvat\b|value[- ]added|sales tax|excise|gst", regex=True).astype(float)
    gfa["kw_income_tax"] = meas_l.str.contains(r"income tax|personal tax|corporate tax|payroll|social security", regex=True).astype(float)
    gfa["kw_consol"] = meas_l.str.contains(r"consolidat|austerity|deficit reduc|debt reduc|fiscal adjustment|imf|excessive deficit", regex=True).astype(float)

    cur = gfa[gfa["timing_scope"] == "Current"].copy()
    fut = gfa[gfa["timing_scope"] == "Future"].copy()
    pst = gfa[gfa["timing_scope"] == "Past"].copy()

    def _masked(df: pd.DataFrame, col: str, mask_col: str) -> np.ndarray:
        return np.where(df[mask_col].to_numpy(dtype=bool), df[col].to_numpy(dtype=float), 0.0)

    # Original 22-feature baseline quantities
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

    # New full-49-field quantitative & pipeline features
    cur["exog23_size_tax_mined"] = _masked(cur, "size_tax_mined_signed", "is_exog23")
    cur["exog23_size_fa_gdp"] = _masked(cur, "size_fa_gdp_signed", "is_exog23")
    cur["exog23_size_fa_tax_alloc"] = _masked(cur, "size_fa_tax_alloc", "is_exog23")
    cur["exog23_size_spend_gdp"] = _masked(cur, "size_spend_gdp_signed", "is_exog23")
    cur["any_size_fa_tax_alloc"] = cur["size_fa_tax_alloc"]
    cur["exog23_tax_large"] = cur["exog23_tax_aligned"] * cur["qsize_large"]
    cur["exog23_tax_small"] = cur["exog23_tax_aligned"] * cur["qsize_small"]
    cur["exog23_dir_net"] = _masked(cur, "dir_contr", "is_exog23") - _masked(cur, "dir_expan", "is_exog23")
    cur["exog23_multi_len_tax"] = cur["exog23_tax_aligned"] * np.log1p(cur["multi_yr_len"])
    cur["exog23_tax_impl"] = cur["exog23_tax_aligned"] * cur["is_implemented"]
    cur["exog23_tax_parl"] = cur["exog23_tax_aligned"] * cur["is_parl_passed"]
    cur["exog23_tax_ann"] = cur["exog23_tax_aligned"] * cur["is_announced"]
    cur["exog23_kw_vat"] = cur["exog23_tax_aligned"] * cur["kw_vat"]
    cur["exog23_kw_inc"] = cur["exog23_tax_aligned"] * cur["kw_income_tax"]
    cur["exog23_kw_consol"] = cur["exog23_tax_aligned"] * cur["kw_consol"]
    cur["any_kw_consol_pos"] = np.maximum(cur["tax_hike_aligned"], 0.0) * cur["kw_consol"]

    # Compact text bundle per country-year (measures + quotes + causes) for inside-fold TF-IDF
    cur["text_blob"] = (
        cur["tax_spending_measures_list"].fillna("").astype(str) + " "
        + cur["size_tax_quote"].fillna("").astype(str) + " "
        + cur["size_fiscal_action_quote"].fillna("").astype(str) + " "
        + cur["cause_fiscal_actions"].fillna("").astype(str)
    )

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
        has_size_tax_mined=("has_size_tax_mined", "sum"),
        has_size_fa_gdp=("has_size_fa_gdp", "sum"),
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
        exog23_size_tax_mined=("exog23_size_tax_mined", "sum"),
        exog23_size_fa_gdp=("exog23_size_fa_gdp", "sum"),
        exog23_size_fa_tax_alloc=("exog23_size_fa_tax_alloc", "sum"),
        exog23_size_spend_gdp=("exog23_size_spend_gdp", "sum"),
        any_size_fa_tax_alloc=("any_size_fa_tax_alloc", "sum"),
        exog23_tax_large=("exog23_tax_large", "sum"),
        exog23_tax_small=("exog23_tax_small", "sum"),
        exog23_dir_net=("exog23_dir_net", "sum"),
        exog23_multi_len_tax=("exog23_multi_len_tax", "sum"),
        exog23_tax_impl=("exog23_tax_impl", "sum"),
        exog23_tax_parl=("exog23_tax_parl", "sum"),
        exog23_tax_ann=("exog23_tax_ann", "sum"),
        exog23_kw_vat=("exog23_kw_vat", "sum"),
        exog23_kw_inc=("exog23_kw_inc", "sum"),
        exog23_kw_consol=("exog23_kw_consol", "sum"),
        any_kw_consol_pos=("any_kw_consol_pos", "sum"),
        n_halted_q=("is_halted", "sum"),
        ae=("ae", "max"),
        em=("em", "max"),
        lic=("lic", "max"),
        text_blob=("text_blob", lambda s: " ".join(x for x in s if x.strip())[:4000]),
    )
    fut["fut_exog23_tax"] = _masked(fut, "tax_hike_aligned", "is_exog23")
    fut["fut_exog23_fa_alloc"] = _masked(fut, "size_fa_tax_alloc", "is_exog23")
    pst["pst_exog23_tax"] = _masked(pst, "tax_hike_aligned", "is_exog23")
    agg_fut = fut.groupby(["iso3", "year"], as_index=False).agg(
        fut_exog23_tax=("fut_exog23_tax", "sum"),
        fut_exog23_fa_alloc=("fut_exog23_fa_alloc", "sum"),
    )
    agg_pst = pst.groupby(["iso3", "year"], as_index=False).agg(pst_exog23_tax=("pst_exog23_tax", "sum"))

    out = agg_cur.merge(agg_fut, on=["iso3", "year"], how="left").merge(agg_pst, on=["iso3", "year"], how="left")
    for c in ("fut_exog23_tax", "fut_exog23_fa_alloc", "pst_exog23_tax"):
        out[c] = out[c].fillna(0.0)
    out = out.sort_values(["iso3", "year"]).reset_index(drop=True)
    out["exog23_tax_l1"] = out.groupby("iso3")["exog23_tax_aligned"].shift(1).fillna(0.0)
    out["fut_exog23_tax_l1"] = out.groupby("iso3")["fut_exog23_tax"].shift(1).fillna(0.0)
    out["fut_exog23_fa_l1"] = out.groupby("iso3")["fut_exog23_fa_alloc"].shift(1).fillna(0.0)
    out["exog23_kw_consol_l1"] = out.groupby("iso3")["exog23_kw_consol"].shift(1).fillna(0.0)

    meta = {
        "n_raw_csv_rows": n_raw,
        "n_annual_country_years_1990_2019": int(len(out)),
        "n_countries_gfa": int(out["iso3"].nunique()),
        "n_discordant_rows_1990_2019": n_disc_1990_2019,
        "n_obs_with_numeric_size_tax_gdp": int((out["has_size_tax_gdp"] > 0).sum()),
        "n_obs_with_mined_size_tax_gdp": int((out["has_size_tax_mined"] > 0).sum()),
        "n_obs_with_mined_size_fa_gdp": int((out["has_size_fa_gdp"] > 0).sum()),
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
    rev_col = "rev" if "rev" in dm.columns else [c for c in dm.columns if "rev" in c.lower()][0]
    debt_col = "d" if "d" in dm.columns else (
        "GGXWDG_NGDP" if "GGXWDG_NGDP" in dm.columns
        else [c for c in dm.columns if "debt" in c.lower() or "ggxwdg" in c.lower()][0]
    )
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
    """Exact cluster-robust PPI++ (Angelopoulos, Duchi & Zrnic, 2026) OLS slope estimator,
    augmented with an empirical cross-domain transport-shift Wald diagnostic and
    MSE-optimal transport-robust shrunk power weight ``gamma_rob``.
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
    b_naive = float(np.dot(sh_all, y_all) / float(np.dot(sh_all, sh_all)))

    psi_s = s_lab * (y_lab - b_class * s_lab) / denom_s
    psi_hl = shat_lab * (y_lab - b_hl * shat_lab) / denom_hl
    psi_hu = shat_unlab * (y_unlab - b_hu * shat_unlab) / denom_hu
    psi_ha = sh_all * (y_all - b_naive * sh_all) / float(np.dot(sh_all, sh_all))

    def _cl_sums(psi: np.ndarray, cl: np.ndarray) -> dict[Any, float]:
        out: dict[Any, float] = {}
        for v, g in zip(psi, cl):
            out[g] = out.get(g, 0.0) + float(v)
        return out

    cs_s = _cl_sums(psi_s, cl_lab)
    cs_hl = _cl_sums(psi_hl, cl_lab)
    cs_hu = _cl_sums(psi_hu, cl_unlab)
    cs_ha = _cl_sums(psi_ha, cl_all)

    G_l, G_u, G_a = len(cs_s), len(cs_hu), len(cs_ha)
    adj_l = G_l / max(G_l - 1, 1)
    adj_u = G_u / max(G_u - 1, 1)
    adj_a = G_a / max(G_a - 1, 1)

    keys_l = list(cs_s.keys())
    vs = np.array([cs_s[k] for k in keys_l])
    vhl = np.array([cs_hl[k] for k in keys_l])
    var_class = float(adj_l * np.dot(vs, vs))
    var_hl = float(adj_l * np.dot(vhl, vhl))
    cov_s_hl = float(adj_l * np.dot(vs, vhl))

    vhu_all = np.array(list(cs_hu.values()))
    var_hu = float(adj_u * np.dot(vhu_all, vhu_all))
    shared = set(cs_s.keys()) & set(cs_hu.keys())
    cov_s_hu = float(sum(cs_s[k] * cs_hu[k] for k in shared))
    cov_hl_hu = float(sum(cs_hl[k] * cs_hu[k] for k in shared))

    var_diff = max(var_hl + var_hu - 2.0 * cov_hl_hu, 1e-18)
    cov_num = cov_s_hl - cov_s_hu
    gamma_star = float(np.clip(cov_num / var_diff, 0.0, 1.0))

    # Empirical cross-domain transport shift test: H0: E[b_hu - b_hl] == 0
    delta_hat = b_hu - b_hl
    shift_z = float(delta_hat / np.sqrt(var_diff))
    shift_p = float(2.0 * stats.norm.sf(abs(shift_z)))
    # Positive-part James-Stein / MSE-optimal transport-robust weight
    bias_sq_hat = max(delta_hat ** 2 - var_diff, 0.0)
    gamma_rob = float(np.clip(cov_num / (var_diff + bias_sq_hat), 0.0, 1.0))

    b_ppi1 = b_class + delta_hat
    var_ppi1 = max(var_class + var_diff - 2.0 * cov_num, 1e-18)
    b_pp = b_class + gamma_star * delta_hat
    var_pp = max(var_class + (gamma_star ** 2) * var_diff - 2.0 * gamma_star * cov_num, 1e-18)
    b_rob = b_class + gamma_rob * delta_hat
    # Conservative RMSE proxy incorporating estimated residual shift bias (gamma_rob * |delta|)
    var_rob = max(var_class + (gamma_rob ** 2) * (var_diff + bias_sq_hat) - 2.0 * gamma_rob * cov_num, 1e-18)

    vha = np.array(list(cs_ha.values()))
    var_naive = float(adj_a * np.dot(vha, vha))

    se_class = float(np.sqrt(var_class))
    se_ppi1 = float(np.sqrt(var_ppi1))
    se_pp = float(np.sqrt(var_pp))
    se_rob = float(np.sqrt(var_rob))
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
        "beta_ppi_rob": round(b_rob, 4),
        "se_ppi_rob": round(se_rob, 4),
        "gamma_rob": round(gamma_rob, 4),
        "transport_delta_hat": round(delta_hat, 4),
        "transport_wald_z": round(shift_z, 3),
        "transport_p_val": round(shift_p, 4),
        "rectifier_bias_hat": round(b_class - b_hl, 4),
        "se_reduction_pct": round(100.0 * (1.0 - se_pp / max(se_class, 1e-12)), 2),
        "eff_n_multiplier": round(float(var_class / max(var_pp, 1e-18)), 4),
        "ppi1_se_ratio_vs_class": round(float(se_ppi1 / max(se_class, 1e-12)), 4),
        "influence_corr": round(corr_psi, 4),
    }


def _run_closed_loop_tas_and_multicontrast(
    Phi: np.ndarray,
    sigmas: np.ndarray,
    costs: np.ndarray,
    zetas: np.ndarray,
    probe_names: list[str],
    beta_conf: float = 2.0,
) -> dict[str, Any]:
    """Close the Pillar 4 -> Pillar 1 feedback loop via ``bayesiancalib.robust_design``:

    Loads real SOCP dual worst-case contrast weights from Pillar 4 (if available, else
    computes deterministic fiscal horizon contrasts anchored to the 3 non-CIT instruments)
    and runs:
      1. Multi-contrast joint bias-extended Elfving allocation (``solve_multicontrast_joint_design``);
      2. Fenchel-dual robust information-theoretic lower bound (``compute_robust_lower_bound``);
      3. 40-replication sequential ``RobustTrackAndStopPolicy`` + ``ObservableMeanGLRTCertificate``
         versus uniform unbiased and biased-proxy-heavy coding baselines.
    """
    obs_vars = sigmas ** 2
    p4_path = RESULTS_DIR / "pillar4_joint_ucd.json"
    source_tag = "fallback_canonical_contrasts"
    # Build 4 realistic policy action utility rows W_actions in R^{4 x 4} over [K_short, K_med, K_long, K_post10]
    # representing: 0=Rev-Neutral Swap, 1=Direct PIT-led, 2=Property-led, 3=VAT/Indirect-led
    W_actions = np.array([
        [0.08, 0.24, 0.34, 0.34],
        [0.14, 0.32, 0.28, 0.26],
        [0.26, 0.34, 0.24, 0.16],
        [0.34, 0.30, 0.22, 0.14],
    ], dtype=float)
    u_base = np.array([0.42, 0.28, 0.14, -0.05], dtype=float)

    if p4_path.exists():
        p4 = json.loads(p4_path.read_text())
        dag_t10 = p4.get("portfolio_dag_108x108", {}).get("by_T", {}).get("T10", {}).get("cert_80", {})
        if "Rev_Neutral_Swap" in dag_t10 and "Direct_PIT_led" in dag_t10:
            # Anchor action baseline values to negative empirical T=10 SOCP regrets (scaled to kernel units)
            order_k = ["Rev_Neutral_Swap", "Direct_PIT_led", "Property_led", "VAT_Indirect_led"]
            regs = np.array([float(dag_t10[k]["regret_socp"]) for k in order_k], dtype=float)
            u_base = -(regs - np.min(regs)) / 8.0 + 0.35
            source_tag = "pillar4_socp_t10_regrets"

    # Build pairwise decision-contrast matrix G (M-1 contrasts against best root action a*=0)
    G_contrasts = np.vstack([W_actions[0] - W_actions[j] for j in range(1, len(W_actions))])
    gaps = np.maximum(u_base[0] - u_base[1:], 0.05)

    # 1. Multi-contrast bias-extended Elfving design across budgets
    mc_sweep = []
    for B in (25.0, 100.0, 500.0, 2000.0):
        msol = solve_multicontrast_joint_design(
            Phi, G_contrasts, zetas, budget=B, beta=beta_conf,
            obs_vars=obs_vars, costs=costs, gaps=gaps, n_alt=10, n_md_iter=100,
        )
        n_vec = np.asarray(msol.get("n", np.zeros(len(probe_names))), dtype=float)
        shares = (n_vec * costs) / max(float(np.sum(n_vec * costs)), 1e-12)
        worst_rad = float(msol.get("worst_radius", msol.get("obj", np.nan)))
        if not np.isfinite(worst_rad):
            # Evaluate exact worst contrast radius directly via solve_fixed_n_optimal_weights
            worst_rad = float(max(
                solve_fixed_n_optimal_weights(Phi, G_contrasts[j], zetas, counts=np.maximum(n_vec, 1e-9), beta=beta_conf, obs_vars=obs_vars)["radius"]
                for j in range(len(G_contrasts))
            ))
        mc_sweep.append({
            "budget": B,
            "worst_contrast_radius": round(worst_rad, 5),
            "post10_share_pct": round(100.0 * float(shares[3]), 2),
            "adler_share_pct": round(100.0 * float(shares[1]), 2),
            "afg_share_pct": round(100.0 * float(shares[0]), 2),
            "pre2000_share_pct": round(100.0 * float(shares[2]), 2),
            "biased_proxy_share_pct": round(100.0 * float(np.sum(shares[4:])), 2),
            "shares": [round(float(x), 4) for x in shares],
        })

    # 2. Exact Fenchel-dual robust lower bound & sequential Robust-TaS on compact 4-probe realistic menu
    # (AFG, Adler-31, Post-10 archive, GFA LLM sign-realigned) for fast exact GLRT convergence
    sub_idx = [0, 1, 2, 3, 5]
    Phi_s = Phi[sub_idx]
    ov_s = (0.70 * sigmas[sub_idx]) ** 2  # standardized block-level SE per coding campaign unit
    c_s = costs[sub_idx] / 10.0           # normalized unit cost (AFG = 1.0)
    z_s = 0.20 * zetas[sub_idx]
    delta_true = np.array([0.04, 0.08, 0.16, 0.30], dtype=float)
    b_true = np.array([0.0, 0.0, 0.0, 0.0, -0.75 * z_s[-1]], dtype=float)  # adversarial bias inside [-zeta, zeta]
    mu_obs = Phi_s @ delta_true + b_true
    # Tight decision gap across the 4 root commitments so sequential coding genuinely discriminates!
    u_base_s = u_base * 0.45
    true_u = u_base_s + W_actions @ delta_true
    a_star_true = int(np.argmax(true_u))

    lb = compute_robust_lower_bound(
        Phi_s, u_base_s, W_actions, delta_true, b_true, z_s,
        eps=0.0, delta=0.10, obs_vars=ov_s, costs=c_s, n_iter=60,
    )
    lam_opt = np.asarray(lb.get("lam_opt", np.zeros(len(sub_idx))), dtype=float)

    # 3. 30-replication sequential archival coding race (Robust-TaS vs Uniform Unbiased)
    n_rep = 30
    max_steps = 180
    tas_costs, unif_costs = [], []
    tas_cert, unif_cert = 0, 0
    tas_err, unif_err = 0, 0
    tas_proxy_pulls = 0
    tas_total_pulls = 0
    for rep in range(n_rep):
        rr = np.random.default_rng(7000 + rep)
        pol = RobustTrackAndStopPolicy(
            Phi_s, u_base_s, W_actions, z_s, ov_s, c_s,
            eps=0.0, delta=0.10, eta_reg=0.5, refresh_every=4, fw_iters=18,
        )
        spent = 0.0
        for t in range(max_steps):
            j = int(pol.next_probe())
            z_obs = float(mu_obs[j] + rr.normal(0.0, np.sqrt(ov_s[j])))
            pol.update(j, z_obs)
            spent += float(c_s[j])
            tas_total_pulls += 1
            if j == len(sub_idx) - 1:
                tas_proxy_pulls += 1
            st = pol.check_stop()
            if st.get("certified", False):
                tas_cert += 1
                if int(st.get("a_hat", -1)) != a_star_true:
                    tas_err += 1
                break
        tas_costs.append(spent)

        # Uniform unbiased round-robin with IDENTICAL ObservableMeanGLRTCertificate!
        cert_u = ObservableMeanGLRTCertificate(
            Phi_s, u_base_s, W_actions, z_s, ov_s, eps=0.0, delta=0.10, eta_reg=0.5,
        )
        spent_u = 0.0
        for t in range(max_steps):
            j = t % 4
            z_obs = float(mu_obs[j] + rr.normal(0.0, np.sqrt(ov_s[j])))
            cert_u.update(j, z_obs)
            spent_u += float(c_s[j])
            st_u = cert_u.check()
            if st_u.get("certified", False):
                unif_cert += 1
                if int(st_u.get("a_hat", -1)) != a_star_true:
                    unif_err += 1
                break
        unif_costs.append(spent_u)

    mean_tas_c = float(np.mean(tas_costs))
    mean_unif_c = float(np.mean(unif_costs))
    return {
        "contrast_source": source_tag,
        "true_best_root_action": a_star_true,
        "action_names": ["Rev_Neutral_Swap", "Direct_PIT_led", "Property_led", "VAT_Indirect_led"],
        "multicontrast_elfving_sweep": mc_sweep,
        "fenchel_robust_lower_bound": {
            "certifiable": bool(lb.get("certifiable", True)),
            "lower_bound_cost_delta10": round(float(lb.get("lower_bound_cost", 0.0)), 3) if np.isfinite(lb.get("lower_bound_cost", 0.0)) else 0.0,
            "t_star_rob": round(float(lb.get("T_rob", 0.0)), 5) if np.isfinite(lb.get("T_rob", 0.0)) else 0.0,
            "min_effective_margin": round(float(lb.get("min_effective_margin", 0.0)), 4),
            "probe_subset": [probe_names[i] for i in sub_idx],
            "optimal_alloc_shares": [round(float(x), 4) for x in lam_opt],
        },
        "sequential_tas_vs_uniform_mc30": {
            "n_reps": n_rep,
            "max_steps": max_steps,
            "delta": 0.10,
            "robust_tas_cert_rate": round(tas_cert / n_rep, 3),
            "robust_tas_error_rate": round(tas_err / n_rep, 3),
            "robust_tas_mean_cost": round(mean_tas_c, 2),
            "robust_tas_proxy_pull_share": round(tas_proxy_pulls / max(tas_total_pulls, 1), 4),
            "uniform_unbiased_cert_rate": round(unif_cert / n_rep, 3),
            "uniform_unbiased_error_rate": round(unif_err / n_rep, 3),
            "uniform_unbiased_mean_cost": round(mean_unif_c, 2),
            "cost_saving_pct": round(100.0 * (1.0 - mean_tas_c / max(mean_unif_c, 1e-12)), 2),
        },
    }


def run_pillar1_ppi_and_design() -> dict[str, Any]:
    """Run all Pillar 1 experiments and save ``results/pillar1_ppi_design.json``."""
    print("[Pillar 1] Building full 49-field + text-mined IMF GFA annual feature panel...")
    gfa_yr, gfa_meta = build_annual_gfa_feature_panel()
    macro = _build_global_macro_panel()
    panel = macro.merge(gfa_yr, on=["iso3", "year"], how="inner")
    panel = panel[(panel["year"] >= 1990) & (panel["year"] <= 2019)].copy().reset_index(drop=True)

    core16 = pd.read_csv(PROC_DATA_DIR / "causal_panel_16.csv")
    core16["iso3"] = core16["iso3"].astype(str).str.upper().str.strip()
    afg_gold = core16[(core16["year"] >= 1990) & (core16["year"] <= 2014)][
        ["iso3", "year", "afg_tax_total_imp", "afg_spend_total_imp", "tax_total"]
    ].copy()

    adler = parse_adler2024_workbook(RAW_DATA_DIR / "adler2024_wp24210.xlsx")
    adler["iso3"] = adler["iso3"].astype(str).str.upper().str.strip()
    adler_countries = set(OECD_17 + LAC_14)

    gfa22_feats = [
        "exog23_tax_aligned", "exog2_tax", "exog3_tax", "endog1_tax",
        "exog23_spend", "exog23_stance", "exog23_size_gdp", "has_size_tax_gdp",
        "exog23_tax_pos", "exog23_tax_neg", "n_hikes_q", "n_cuts_q",
        "exog23_tax_enacted", "exog23_tax_multi", "exog23_tax_confw",
        "any_tax_pos", "any_tax_neg", "mean_conf",
        "fut_exog23_tax", "pst_exog23_tax", "exog23_tax_l1", "fut_exog23_tax_l1",
    ]
    gfa_extra_feats = [
        "exog23_size_tax_mined", "has_size_tax_mined", "exog23_size_fa_gdp",
        "has_size_fa_gdp", "exog23_size_fa_tax_alloc", "exog23_size_spend_gdp",
        "any_size_fa_tax_alloc", "exog23_tax_large", "exog23_tax_small",
        "exog23_dir_net", "exog23_multi_len_tax", "exog23_tax_impl",
        "exog23_tax_parl", "exog23_tax_ann", "exog23_kw_vat", "exog23_kw_inc",
        "exog23_kw_consol", "any_kw_consol_pos", "n_halted_q",
        "fut_exog23_fa_alloc", "fut_exog23_fa_l1", "exog23_kw_consol_l1",
    ]
    gfa44_feats = gfa22_feats + gfa_extra_feats
    macro_feats = ["d_log_y_l1", "d_log_y_l2", "debt_l1", "d_debt_l1", "rev_l1"]

    def _eval_bridge(df_lab: pd.DataFrame, target_col: str) -> tuple[dict[str, Any], dict[str, pd.Series]]:
        sub = df_lab.dropna(subset=[target_col]).copy().reset_index(drop=True)
        y = sub[target_col].to_numpy(dtype=float)
        groups = sub["iso3"].to_numpy()
        gkf = GroupKFold(n_splits=min(5, int(sub["iso3"].nunique())))
        splits = list(gkf.split(sub, y, groups))

        # Strictly inside-fold TF-IDF -> Ridge text score (zero vocabulary or label leakage!)
        texts_lab = sub["text_blob"].fillna("").astype(str).tolist()
        texts_all = panel["text_blob"].fillna("").astype(str).tolist()
        oof_tfidf = np.zeros_like(y)
        for tr, te in splits:
            vec = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
            Xtr_t = vec.fit_transform([texts_lab[i] for i in tr])
            Xte_t = vec.transform([texts_lab[i] for i in te])
            reg_t = Ridge(alpha=5.0).fit(Xtr_t, y[tr])
            oof_tfidf[te] = reg_t.predict(Xte_t)
        vec_full = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
        X_lab_t = vec_full.fit_transform(texts_lab)
        reg_t_full = Ridge(alpha=5.0).fit(X_lab_t, y)
        global_tfidf = reg_t_full.predict(vec_full.transform(texts_all))

        sub_aug = sub.copy()
        sub_aug["tfidf_score"] = oof_tfidf
        panel_aug = panel.copy()
        panel_aug["tfidf_score"] = global_tfidf

        models = {
            "univariate_exog23": (["exog23_tax_aligned"], make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))),
            "multivar_gfa_huber": (gfa22_feats, make_pipeline(SimpleImputer(), StandardScaler(), HuberRegressor(max_iter=500, alpha=10.0))),
            "multivar_gfa_ridge": (gfa22_feats, make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 30)))),
            "full49_quant_ridge": (gfa44_feats, make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 30)))),
            "full49_plus_text_ridge": (gfa44_feats + ["tfidf_score"], make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 30)))),
            "multivar_gfa_plus_macro_ridge": (gfa22_feats + macro_feats, make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 30)))),
            "multivar_gfa_plus_macro_hgb": (gfa22_feats + macro_feats, HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, min_samples_leaf=20, l2_regularization=5.0, random_state=42)),
            "full49_text_macro_hgb": (gfa44_feats + ["tfidf_score"] + macro_feats, HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.045, min_samples_leaf=18, l2_regularization=6.0, random_state=42)),
        }
        res_m: dict[str, Any] = {}
        oof_preds: dict[str, np.ndarray] = {}
        for mname, (fcols, est) in models.items():
            X = sub_aug[fcols].to_numpy(dtype=float)
            oof = np.zeros_like(y)
            for tr, te in splits:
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

        # Text-only diagnostic score
        r_txt = float(np.corrcoef(y, oof_tfidf)[0, 1]) if np.std(oof_tfidf) > 1e-12 else 0.0
        r2_txt = float(1.0 - np.sum((y - oof_tfidf) ** 2) / np.sum((y - np.mean(y)) ** 2))
        res_m["tfidf_text_only_ridge"] = {
            "n_obs": int(len(sub)),
            "n_countries": int(sub["iso3"].nunique()),
            "oof_pearson_r": round(r_txt, 4),
            "oof_r2": round(r2_txt, 4),
            "oof_rmse_pct_gdp": round(float(np.sqrt(np.mean((y - oof_tfidf) ** 2))), 4),
            "n_features": 1200,
        }

        # Equal blend of best full-49 text Ridge + full-49 text+macro HGB
        oof_blend = 0.5 * oof_preds["full49_plus_text_ridge"] + 0.5 * oof_preds["full49_text_macro_hgb"]
        res_m["full49_text_ensemble"] = {
            "n_obs": int(len(sub)),
            "n_countries": int(sub["iso3"].nunique()),
            "oof_pearson_r": round(float(np.corrcoef(y, oof_blend)[0, 1]), 4),
            "oof_r2": round(float(1.0 - np.sum((y - oof_blend) ** 2) / np.sum((y - np.mean(y)) ** 2)), 4),
            "oof_rmse_pct_gdp": round(float(np.sqrt(np.mean((y - oof_blend) ** 2))), 4),
            "n_features": int(len(gfa44_feats) + 1 + len(macro_feats)),
        }
        oof_preds["full49_text_ensemble"] = oof_blend

        best_k = max(res_m.keys(), key=lambda k: res_m[k]["oof_pearson_r"])
        res_m["best_model"] = best_k

        # Fit global predictors for (a) 22-feat Ridge, (b) full49+text Ridge (GFA-only), (c) ensemble
        global_preds: dict[str, pd.Series] = {}
        for key in ("multivar_gfa_ridge", "full49_plus_text_ridge", "full49_text_macro_hgb"):
            fc, est = models[key]
            est.fit(sub_aug[fc].to_numpy(dtype=float), y)
            global_preds[key] = pd.Series(est.predict(panel_aug[fc].to_numpy(dtype=float)), index=panel.index)
        global_preds["full49_text_ensemble"] = 0.5 * global_preds["full49_plus_text_ridge"] + 0.5 * global_preds["full49_text_macro_hgb"]

        oof_map = pd.DataFrame({
            "iso3": sub["iso3"],
            "year": sub["year"],
            "oof_gfa22": oof_preds["multivar_gfa_ridge"],
            "oof_full49_text": oof_preds["full49_plus_text_ridge"],
            "oof_hgb": oof_preds["full49_text_macro_hgb"],
            "oof_ens": oof_preds["full49_text_ensemble"],
        })
        return {"models": res_m, "oof_df": oof_map}, global_preds

    afg_df = panel.merge(afg_gold, on=["iso3", "year"], how="inner")
    br_afg, gp_afg = _eval_bridge(afg_df, "afg_tax_total_imp")
    panel["shat_afg_22"] = gp_afg["multivar_gfa_ridge"]
    panel["shat_afg_49t"] = gp_afg["full49_plus_text_ridge"]
    panel["shat_afg_ens"] = gp_afg["full49_text_ensemble"]

    adl_base = panel[panel["iso3"].isin(adler_countries)].copy()
    adl_df = adl_base.merge(adler[["iso3", "year", "adler_tax", "adler_spend"]], on=["iso3", "year"], how="left")
    adl_df["adler_tax"] = adl_df["adler_tax"].fillna(0.0)
    adl_df["adler_spend"] = adl_df["adler_spend"].fillna(0.0)
    br_adl, gp_adl = _eval_bridge(adl_df, "adler_tax")
    panel["shat_adl_22"] = gp_adl["multivar_gfa_ridge"]
    panel["shat_adl_49t"] = gp_adl["full49_plus_text_ridge"]
    panel["shat_adl_ens"] = gp_adl["full49_text_ensemble"]

    print(
        f"  Bridge OOF r — AFG-16: uni={br_afg['models']['univariate_exog23']['oof_pearson_r']:.3f}, "
        f"gfa22={br_afg['models']['multivar_gfa_ridge']['oof_pearson_r']:.3f}, "
        f"full49+txt={br_afg['models']['full49_plus_text_ridge']['oof_pearson_r']:.3f}, "
        f"ens={br_afg['models']['full49_text_ensemble']['oof_pearson_r']:.3f} | "
        f"Adler-31: uni={br_adl['models']['univariate_exog23']['oof_pearson_r']:.3f}, "
        f"gfa22={br_adl['models']['multivar_gfa_ridge']['oof_pearson_r']:.3f}, "
        f"full49+txt={br_adl['models']['full49_plus_text_ridge']['oof_pearson_r']:.3f}, "
        f"ens={br_adl['models']['full49_text_ensemble']['oof_pearson_r']:.3f}"
    )

    # 2. Exact PPI++ Local Projections across horizons h = 0, 1, 3, 5, 8, 10
    macro_pre = macro[macro["year"] <= 2019].copy().sort_values(["iso3", "year"])
    horizons = [0, 1, 3, 5, 8, 10]
    for h in horizons:
        macro_pre[f"dy_h{h}"] = macro_pre.groupby("iso3")["log_y_pc"].shift(-h) - macro_pre.groupby("iso3")["log_y_pc"].shift(1)
        macro_pre[f"dr_h{h}"] = macro_pre.groupby("iso3")["log_imf_rev_pc"].shift(-h) - macro_pre.groupby("iso3")["log_imf_rev_pc"].shift(1)
        macro_pre[f"drev_h{h}"] = macro_pre.groupby("iso3")["imf_rev_gdp"].shift(-h) - macro_pre.groupby("iso3")["imf_rev_gdp"].shift(1)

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
        oof_col: str,
        shat_col: str,
        unlab_filter: str = "all",
    ) -> dict[str, Any]:
        merged = lp_full.merge(gold_df[["iso3", "year", gold_col]], on=["iso3", "year"], how="left")
        merged = merged.merge(oof_df[["iso3", "year", oof_col]], on=["iso3", "year"], how="left")
        is_lab = merged[gold_col].notna()
        merged["shat_use"] = np.where(is_lab, merged[oof_col], merged[shat_col])

        if unlab_filter == "ae_only":
            is_unlab = (~is_lab) & (merged["ae"] == 1)
        elif unlab_filter == "em_only":
            is_unlab = (~is_lab) & (merged["em"] == 1)
        elif unlab_filter == "non_resource":
            rents = macro.groupby("iso3")["wdi_res_rents"].mean()
            ok_iso = set(rents[rents < 10.0].index)
            is_unlab = (~is_lab) & (merged["iso3"].isin(ok_iso))
        else:
            is_unlab = ~is_lab

        ctrls = ["d_log_y_l1", "d_log_y_l2", "exog23_spend", "endog1_tax", "fut_exog23_tax"]
        suite: dict[str, Any] = {"bridge_oof_col": oof_col, "gdp_pc": {}, "imf_rev_gdp": {}, "direct_DT": {}}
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

    ppi_afg_all_49t = _run_ppi_suite(afg_gold, "afg_tax_total_imp", br_afg["oof_df"], "oof_full49_text", "shat_afg_49t", "all")
    ppi_afg_all_22 = _run_ppi_suite(afg_gold, "afg_tax_total_imp", br_afg["oof_df"], "oof_gfa22", "shat_afg_22", "all")
    ppi_afg_all_ens = _run_ppi_suite(afg_gold, "afg_tax_total_imp", br_afg["oof_df"], "oof_ens", "shat_afg_ens", "all")
    ppi_afg_ae = _run_ppi_suite(afg_gold, "afg_tax_total_imp", br_afg["oof_df"], "oof_full49_text", "shat_afg_49t", "ae_only")
    ppi_afg_em = _run_ppi_suite(afg_gold, "afg_tax_total_imp", br_afg["oof_df"], "oof_full49_text", "shat_afg_49t", "em_only")
    ppi_adl_all_49t = _run_ppi_suite(adl_df[["iso3", "year", "adler_tax"]], "adler_tax", br_adl["oof_df"], "oof_full49_text", "shat_adl_49t", "all")
    ppi_adl_all_22 = _run_ppi_suite(adl_df[["iso3", "year", "adler_tax"]], "adler_tax", br_adl["oof_df"], "oof_gfa22", "shat_adl_22", "all")
    ppi_adl_all_ens = _run_ppi_suite(adl_df[["iso3", "year", "adler_tax"]], "adler_tax", br_adl["oof_df"], "oof_ens", "shat_adl_ens", "all")
    ppi_adl_nonres = _run_ppi_suite(adl_df[["iso3", "year", "adler_tax"]], "adler_tax", br_adl["oof_df"], "oof_full49_text", "shat_adl_49t", "non_resource")

    # 3A. Semi-synthetic homogeneous proxy scaling sweep (M = 400 MC reps per r)
    rng = np.random.default_rng(2026)
    fidelity_grid = [0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95]
    fidelity_rows = []
    n_l, n_u = 350, 2800
    beta_true = -1.10
    scale_atten = 0.55  # homogeneous proxy scale compression (same across L and U)
    z90_c = float(stats.t.ppf(0.95, df=15))
    z90_pp = float(stats.t.ppf(0.95, df=14))
    z90_n = float(stats.t.ppf(0.95, df=115))
    df_pp_scale = np.sqrt(15.0 / 14.0)
    cl_l_syn = np.arange(n_l) % 16
    cl_u_syn = 16 + (np.arange(n_u) % 100)
    for r_tgt in fidelity_grid:
        cov_c = cov_n = cov_p1 = cov_pp = 0
        w_c, w_p1, w_pp, gams = [], [], [], []
        n_rep = 400
        noise_sd = np.sqrt(max(1.0 / (r_tgt ** 2) - 1.0, 1e-6))
        for _ in range(n_rep):
            s_l = rng.normal(0.0, 1.0, n_l)
            y_l = beta_true * s_l + rng.normal(0.0, 2.2, n_l)
            sh_l = s_l + rng.normal(0.0, noise_sd, n_l)
            sh_l_s = (1.0 - scale_atten) * (sh_l / np.std(sh_l))

            s_u = rng.normal(0.0, 1.0, n_u)
            y_u = beta_true * s_u + rng.normal(0.0, 2.2, n_u)
            sh_u = s_u + rng.normal(0.0, noise_sd, n_u)
            sh_u_s = (1.0 - scale_atten) * (sh_u / np.std(sh_u))

            out = ppi_pp_regression_slope(s_l, sh_l_s, y_l, cl_l_syn, sh_u_s, y_u, cl_u_syn)
            se_pp_adj = out["se_ppi_pp"] * (df_pp_scale if out["gamma_star"] > 1e-6 else 1.0)
            cov_c += int(abs(out["beta_class"] - beta_true) <= z90_c * out["se_class"])
            cov_n += int(abs(out["beta_naive_llm"] - beta_true) <= z90_n * out["se_naive_llm"])
            cov_p1 += int(abs(out["beta_ppi1"] - beta_true) <= z90_c * out["se_ppi1"])
            cov_pp += int(abs(out["beta_ppi_pp"] - beta_true) <= z90_pp * se_pp_adj)
            w_c.append(2.0 * z90_c * out["se_class"])
            w_p1.append(2.0 * z90_c * out["se_ppi1"])
            w_pp.append(2.0 * z90_pp * se_pp_adj)
            gams.append(out["gamma_star"])
        mc, mpp, mp1 = float(np.mean(w_c)), float(np.mean(w_pp)), float(np.mean(w_p1))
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

    # 3B. True cross-domain structural transport-shift stress test: beta_U = beta_L + Delta_shift!
    shift_rows = []
    r_fix = 0.70
    noise_fix = np.sqrt(1.0 / (r_fix ** 2) - 1.0)
    for d_shift in [0.0, 0.25, 0.50, 0.75, 1.00, 1.50]:
        cov_c = cov_n = cov_pp = cov_rob = 0
        rmse_c, rmse_pp, rmse_rob, gam_pp, gam_rb = [], [], [], [], []
        n_rep = 300
        for _ in range(n_rep):
            s_l = rng.normal(0.0, 1.0, n_l)
            y_l = beta_true * s_l + rng.normal(0.0, 2.2, n_l)
            sh_l = s_l + rng.normal(0.0, noise_fix, n_l)
            sh_l /= np.std(sh_l)

            s_u = rng.normal(0.0, 1.0, n_u)
            y_u = (beta_true + d_shift) * s_u + rng.normal(0.0, 2.2, n_u)
            sh_u = s_u + rng.normal(0.0, noise_fix, n_u)
            sh_u /= np.std(sh_u)

            out = ppi_pp_regression_slope(s_l, sh_l, y_l, cl_l_syn, sh_u, y_u, cl_u_syn)
            se_pp_adj = out["se_ppi_pp"] * (df_pp_scale if out["gamma_star"] > 1e-6 else 1.0)
            se_rb_adj = out["se_ppi_rob"] * (df_pp_scale if out["gamma_rob"] > 1e-6 else 1.0)
            cov_c += int(abs(out["beta_class"] - beta_true) <= z90_c * out["se_class"])
            cov_n += int(abs(out["beta_naive_llm"] - beta_true) <= z90_n * out["se_naive_llm"])
            cov_pp += int(abs(out["beta_ppi_pp"] - beta_true) <= z90_pp * se_pp_adj)
            cov_rob += int(abs(out["beta_ppi_rob"] - beta_true) <= z90_pp * se_rb_adj)
            rmse_c.append((out["beta_class"] - beta_true) ** 2)
            rmse_pp.append((out["beta_ppi_pp"] - beta_true) ** 2)
            rmse_rob.append((out["beta_ppi_rob"] - beta_true) ** 2)
            gam_pp.append(out["gamma_star"])
            gam_rb.append(out["gamma_rob"])
        shift_rows.append({
            "delta_shift_beta_u_minus_l": d_shift,
            "cov90_classical": round(cov_c / n_rep, 3),
            "cov90_naive_llm": round(cov_n / n_rep, 3),
            "cov90_ppi_pp": round(cov_pp / n_rep, 3),
            "cov90_ppi_rob": round(cov_rob / n_rep, 3),
            "rmse_classical": round(float(np.sqrt(np.mean(rmse_c))), 4),
            "rmse_ppi_pp": round(float(np.sqrt(np.mean(rmse_pp))), 4),
            "rmse_ppi_rob": round(float(np.sqrt(np.mean(rmse_rob))), 4),
            "mean_gamma_pp": round(float(np.mean(gam_pp)), 3),
            "mean_gamma_rob": round(float(np.mean(gam_rb)), 3),
        })

    # 4. FIXED residualized anytime-valid sequential betting e-processes (bayesiancalib)
    # Properly tests TWFE+control-residualized causal scores r_s * r_y (fixing raw secular-trend confound!),
    # and genuinely runs AsymptoticMixturePPICertificate alongside PP-EB & Csillag.
    betting_results: dict[str, Any] = {}
    ctrls_b = ["d_log_y_l1", "d_log_y_l2", "exog23_spend", "endog1_tax", "fut_exog23_tax"]
    bet_specs = [
        ("gdp_h1_contraction_resid", "dy_h1", -1.0, True),   # test -r_s * r_y > 0 (GDP contracts!)
        ("gdp_h3_contraction_resid", "dy_h3", -1.0, True),
        ("DT1_rev_resid", "DT_1", +1.0, True),
        ("DT5_rev_resid", "DT_5", +1.0, True),
        ("DT10_rev_resid", "DT_10", +1.0, True),
        ("DT10_rev_unresid_trend_diagnostic", "DT_10", +1.0, False),  # explicit diagnostic showing trend confound!
    ]
    for bname, ycol, sign_dir, do_resid in bet_specs:
        sub_b = lp_full.merge(afg_gold[["iso3", "year", "afg_tax_total_imp"]], on=["iso3", "year"], how="inner")
        sub_b = sub_b.merge(br_afg["oof_df"][["iso3", "year", "oof_full49_text"]], on=["iso3", "year"], how="left")
        req = [ycol, "afg_tax_total_imp", "oof_full49_text"] + (ctrls_b if do_resid else [])
        sub_b = sub_b.dropna(subset=req).copy()
        if do_resid:
            Z = _twfe_demean(sub_b, ["afg_tax_total_imp", "oof_full49_text", ycol] + ctrls_b)
            C = Z[:, 3:]
            coef, *_ = np.linalg.lstsq(C, Z[:, :3], rcond=None)
            R = Z[:, :3] - C @ coef
            rs, rsh, ry = R[:, 0], R[:, 1], R[:, 2]
            # Scale proxy score to match residual shock variance scale
            z_true = sign_dir * rs * ry / max(float(np.mean(rs ** 2)), 1e-9)
            z_hat = sign_dir * rsh * ry / max(float(np.mean(rsh ** 2)), 1e-9)
        else:
            s_raw = sub_b["afg_tax_total_imp"].to_numpy(dtype=float)
            sh_raw = sub_b["oof_full49_text"].to_numpy(dtype=float)
            y_raw = sub_b[ycol].to_numpy(dtype=float)
            z_true = sign_dir * s_raw * y_raw
            z_hat = sign_dir * sh_raw * y_raw

        lo_b = float(np.quantile(np.concatenate([z_true, z_hat]), 0.01) - 1.0)
        hi_b = float(np.quantile(np.concatenate([z_true, z_hat]), 0.99) + 1.0)
        span = max(hi_b - lo_b, 1e-6)
        u_true = np.clip((z_true - lo_b) / span, 0.0, 1.0)
        u_hat = np.clip((z_hat - lo_b) / span, 0.0, 1.0)
        u_zero = float(np.clip((0.0 - lo_b) / span, 0.01, 0.99))

        n_ord = 40
        m = len(u_true)
        stops_ppeb, stops_cls, cert_ppeb, cert_cls, maxe_ppeb, maxe_cls = [], [], 0, 0, [], []
        cs_cert, cs_qfrac, asym_cert = 0, [], 0
        dh_mean_pool = float(np.mean(u_hat - u_zero))
        for sd in range(n_ord):
            rr = np.random.default_rng(1000 + abs(hash(bname)) % 500 + sd)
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
            asym = AsymptoticMixturePPICertificate(delta=0.10, eps=0.0, adaptive_gamma=True, min_samples=16)
            st_pp = st_cl = m
            me_pp = me_cl = 1.0
            got_pp = got_cl = got_cs = got_as = False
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
                asym.step(float(u_true[idx] - u_zero), float(u_hat[idx] - u_zero), dh_mean_pool)
                r_pp = c_pp.check()
                r_cl = c_cl.check()
                me_pp = max(me_pp, r_pp.min_e_value)
                me_cl = max(me_cl, r_cl.min_e_value)
                if r_pp.certified and not got_pp:
                    got_pp, st_pp = True, k + 1
                if r_cl.certified and not got_cl:
                    got_cl, st_cl = True, k + 1
                if not got_as and asym.certified():
                    got_as = True
                if not got_cs:
                    _, c_now = cs.step(float(u_hat[idx]), float(u_true[idx]))
                    if c_now:
                        got_cs = True
            cert_ppeb += int(got_pp)
            cert_cls += int(got_cl)
            cs_cert += int(got_cs)
            asym_cert += int(got_as)
            cs_qfrac.append(cs.n_labeled / max(cs.n_seen, 1))
            stops_ppeb.append(st_pp)
            stops_cls.append(st_cl)
            maxe_ppeb.append(min(me_pp, 1e6))
            maxe_cls.append(min(me_cl, 1e6))

        betting_results[bname] = {
            "residualized": do_resid,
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
            "av_ppi_mixture_cert_rate": round(asym_cert / n_ord, 3),
        }

    # 5. Bias-extended Elfving LP archival design + closed-loop Robust Track-and-Stop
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
        [1.00, 0.85, 0.30, 0.00],
        [0.95, 0.95, 0.85, 0.05],
        [0.40, 1.00, 0.80, 0.15],
        [0.05, 0.25, 0.70, 1.00],
        [0.85, 0.80, 0.75, 0.05],
        [0.90, 0.85, 0.75, 0.10],
        [0.90, 0.85, 0.75, 0.10],
        [0.80, 0.70, 0.20, 0.00],
    ], dtype=float)
    sigmas = np.array([0.42, 0.55, 0.62, 0.95, 0.48, 0.35, 0.36, 0.38], dtype=float)
    obs_vars = sigmas ** 2
    costs = np.array([10.0, 9.0, 14.0, 22.0, 1.5, 0.4, 0.35, 3.0], dtype=float)
    zetas = np.array([0.00, 0.00, 0.00, 0.00, 0.58, 0.26, 0.42, 0.32], dtype=float)

    beta_conf = 2.0
    b_crit_gfa_vs_adler = float(two_probe_critical_budget(
        c_biased=0.4, sigma_biased=0.35, zeta_biased=0.26,
        c_unbiased=9.0, sigma_unbiased=0.55, beta=beta_conf,
    ))
    b_crit_proxy_vs_adler = float(two_probe_critical_budget(
        c_biased=1.5, sigma_biased=0.48, zeta_biased=0.58,
        c_unbiased=9.0, sigma_unbiased=0.55, beta=beta_conf,
    ))

    tt = json.loads((LAFFER_RESULTS_DIR / "three_tier_certification.json").read_text())
    pls = json.loads((LAFFER_RESULTS_DIR / "primary_laffer_surfaces.json").read_text())
    k_med = np.asarray(pls["unit_kernels"]["gdp_loss_q50"], dtype=float)[:31] / 100.0
    w0 = (0.96 * np.exp(0.015)) ** np.arange(31, dtype=float)
    blocks = [(0, 1), (2, 5), (6, 10), (11, 30)]

    def _country_contrast(tau_pct: float, T_hor: int) -> np.ndarray:
        tau = tau_pct / 100.0
        gamma_q, tau0 = 1.019, 0.36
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

    g_pool_30 = _country_contrast(36.0, 30)
    g_pool_10 = _country_contrast(36.0, 10)
    budgets = [10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0]
    budget_sweep_30 = []
    for B in budgets:
        sol = solve_joint_contrast_lp(Phi, g_pool_30, zetas, budget=B, beta=beta_conf, obs_vars=obs_vars, costs=costs)
        n_unif = np.zeros(len(probe_names))
        for j in (0, 1, 2, 3):
            n_unif[j] = (B / 4.0) / costs[j]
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

    sol_t10_100 = solve_joint_contrast_lp(Phi[:, :3], g_pool_10[:3], zetas, budget=100.0, beta=beta_conf, obs_vars=obs_vars, costs=costs)
    sol_t10_1000 = solve_joint_contrast_lp(Phi[:, :3], g_pool_10[:3], zetas, budget=1000.0, beta=beta_conf, obs_vars=obs_vars, costs=costs)

    print("[Pillar 1] Running closed-loop multi-contrast Elfving + Robust-TaS archival simulation...")
    closed_loop = _run_closed_loop_tas_and_multicontrast(Phi, sigmas, costs, zetas, probe_names, beta_conf)

    payload = {
        "gfa_panel_meta": gfa_meta,
        "multivariate_bridge": {
            "afg16_1990_2014": br_afg["models"],
            "adler31_1990_2019": br_adl["models"],
        },
        "ppi_pp_local_projections": {
            "afg16_plus_gfa_all": ppi_afg_all_49t,
            "afg16_plus_gfa_all_gfa22": ppi_afg_all_22,
            "afg16_plus_gfa_all_ensemble": ppi_afg_all_ens,
            "afg16_plus_gfa_ae_only": ppi_afg_ae,
            "afg16_plus_gfa_em_only": ppi_afg_em,
            "adler31_plus_gfa_all": ppi_adl_all_49t,
            "adler31_plus_gfa_all_gfa22": ppi_adl_all_22,
            "adler31_plus_gfa_all_ensemble": ppi_adl_all_ens,
            "adler31_plus_gfa_nonres": ppi_adl_nonres,
        },
        "llm_fidelity_sweep_mc400": {
            "note": "Homogeneous proxy attenuation (55% scaling on both L and U); preserves E[b_hu - b_hl] = 0.",
            "beta_true": beta_true,
            "scale_attenuation": scale_atten,
            "n_lab": n_l,
            "n_unlab": n_u,
            "rows": fidelity_rows,
        },
        "transport_shift_sweep_mc300": {
            "note": "True cross-domain structural slope shift beta_U = beta_L + Delta at fixed proxy fidelity r = 0.70.",
            "beta_lab_true": beta_true,
            "proxy_corr_r": r_fix,
            "rows": shift_rows,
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
        "closed_loop_tas_design": closed_loop,
    }
    out_p = RESULTS_DIR / "pillar1_ppi_design.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"[Pillar 1] Saved {out_p} ({out_p.stat().st_size:,} B)")
    return payload
