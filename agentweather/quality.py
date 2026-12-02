"""Data-readiness checks run BEFORE training.

Two kinds of check live here:

* `source_agreement` - do the independent providers report the same number for the same hour?
  The pipeline prefers Open-Meteo, so a disagreement is invisible in the feature table; it only
  shows up as a silently wrong target. This is what caught OpenWeather PM2.5 reading ~5x high.
* `check_feature_table` - is the table shaped the way the training code assumes (hourly grid,
  no duplicate hours, no NaN in the model columns, targets present except the newest 24 h,
  no constant columns, no target column accidentally used as a feature)?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features.engineering import FEATURE_COLS, TARGET_COLS

# Pairs that should agree. om_pm25 vs ow_pm25 is the important one: they overlap on most hours,
# unlike the aq_* station columns which only exist for live rows.
AGREEMENT_PAIRS = [
    ("ow_pm25", "om_pm25"),
    ("ow_precip", "om_precip"),
    ("ow_temp", "om_temp"),
    ("ow_humidity", "om_humidity"),
    ("ow_wind_speed", "om_wind_speed"),
    ("aq_aqi", "om_aqi"),
]
# A pair is flagged when the ratio of the two providers' medians strays further than this from
# 1.0. 0.25 catches a ~5x scale error while tolerating normal sensor disagreement.
AGREEMENT_TOLERANCE = 0.25
MIN_OVERLAP = 24


def source_agreement(raw: pd.DataFrame, pairs=AGREEMENT_PAIRS,
                     min_overlap: int = MIN_OVERLAP) -> pd.DataFrame:
    """Compare providers on the hours where both report.

    Returns one row per pair with n, correlation, mean difference, MAE and the ratio of the two
    medians. A ratio far from 1.0 means the providers are on different scales, not just noisy.
    """
    rows = []
    for a, b in pairs:
        if a not in raw.columns or b not in raw.columns:
            rows.append({"pair": f"{a} vs {b}", "n": 0, "note": "column missing"})
            continue
        d = raw[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(d) < min_overlap:
            rows.append({"pair": f"{a} vs {b}", "n": len(d), "note": "not enough overlap"})
            continue
        ma, mb = float(d[a].median()), float(d[b].median())
        ratio = ma / mb if mb else np.nan
        rows.append({
            "pair": f"{a} vs {b}",
            "n": len(d),
            "corr": round(float(d[a].corr(d[b])), 3),
            "mean_diff": round(float((d[a] - d[b]).mean()), 3),
            "mae": round(float((d[a] - d[b]).abs().mean()), 3),
            "median_ratio": round(ratio, 3) if ratio == ratio else np.nan,
            "flag": bool(ratio == ratio and abs(ratio - 1.0) > AGREEMENT_TOLERANCE),
        })
    return pd.DataFrame(rows)


def check_feature_table(feats: pd.DataFrame, horizon: int = C.HORIZON) -> pd.DataFrame:
    """Run every structural assumption the training code makes. Returns (check, ok, detail) rows."""
    out: list[dict] = []

    def add(check: str, ok: bool, detail: str = "") -> None:
        out.append({"check": check, "ok": bool(ok), "detail": detail})

    if feats is None or feats.empty:
        add("table_not_empty", False, "feature table is empty - did the store read fail?")
        return pd.DataFrame(out)
    add("table_not_empty", True, f"{len(feats)} rows")

    if "ts" not in feats.columns:
        add("has_ts", False, "no 'ts' column")
        return pd.DataFrame(out)
    ts = pd.to_datetime(feats["ts"])
    add("has_ts", True, f"{ts.min()} -> {ts.max()}")

    dup = int(ts.duplicated().sum())
    add("no_duplicate_hours", dup == 0, f"{dup} duplicate timestamps")

    gaps = ts.sort_values().diff().dropna()
    n_gaps = int((gaps != pd.Timedelta(hours=1)).sum())
    add("hourly_grid", n_gaps == 0, f"{n_gaps} non-hourly steps")

    missing = [c for c in FEATURE_COLS if c not in feats.columns]
    add("feature_columns_present", not missing, ", ".join(missing))

    # The derived lags are legitimately NaN at the start of the series; only report NaNs that
    # occur between the first and last valid value of a column.
    d = feats.sort_values("ts").reset_index(drop=True)
    interior = []
    for c in FEATURE_COLS:
        if c not in d.columns:
            continue
        s = d[c]
        valid = s.notna().to_numpy()
        if not valid.any():
            interior.append(c)
        elif s.isna().to_numpy()[valid.argmax(): len(valid) - valid[::-1].argmax()].any():
            interior.append(c)
    add("no_interior_nan_in_features", not interior, ", ".join(interior))

    missing_t = [c for c in TARGET_COLS if c not in feats.columns]
    add("target_columns_present", not missing_t, ", ".join(missing_t))

    if all(c in feats.columns for c in TARGET_COLS):
        d = feats.sort_values("ts")
        tail_ok = d[TARGET_COLS].tail(horizon).isna().all().all()
        add("newest_rows_are_forecast_only", tail_ok, f"last {horizon} rows must have NaN targets")
        older = d[TARGET_COLS].iloc[:-horizon] if len(d) > horizon else d[TARGET_COLS]
        add("targets_present_for_history", not older.isna().any().any(),
            "history rows must all have targets")

    if "n_imputed" in feats.columns:
        n_imp = int((feats["n_imputed"] > 0).sum())
        add("imputed_hours_known", True, f"{n_imp} hours imputed ({n_imp / len(feats):.2%})")

    const = [c for c in FEATURE_COLS if c in feats.columns and feats[c].nunique(dropna=True) <= 1]
    add("no_constant_features", not const, ", ".join(const))

    leaked = [c for c in FEATURE_COLS if c.startswith("target_")]
    add("no_target_as_feature", not leaked, ", ".join(leaked))

    return pd.DataFrame(out)


def readiness_report(feats: pd.DataFrame, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """check_feature_table plus the provider agreement table, for one call in the notebook."""
    parts = [check_feature_table(feats)]
    if raw is not None and not raw.empty:
        parts.append(source_agreement(raw))
    return pd.concat(parts, ignore_index=True)


def assert_ready(feats: pd.DataFrame) -> None:
    """Raise on any failed structural check - call this at the top of the training run."""
    report = check_feature_table(feats)
    failed = report[~report["ok"]]
    if not failed.empty:
        detail = "\n".join(f"  - {r.check}: {r.detail}" for r in failed.itertuples())
        raise ValueError(f"Feature table is not training-ready:\n{detail}")
