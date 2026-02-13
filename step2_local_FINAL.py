# step2_local_merge_exog.py
# Step2 (v3.x) - Build lag features + merge simulated exogenous features (weather/holiday)
#
# Why this file?
# - You already generated:
#     result_data/weather_daily_city.csv
#     result_data/calendar_cn.csv
#     result_data/exog_daily_city.csv
# - But your current Step2 didn't merge them, so Step5 --use_exog couldn't actually use exog columns.
#
# Inputs:
#   result_data/crowd_daily_cn_with_global.csv
#   result_data/poi_metrics_recent.csv (optional, for is_eligible)
#   result_data/exog_daily_city.csv    (optional, weather+calendar merged)
#
# Outputs (same as your pipeline expects):
#   result_data/local_features_all_pois.csv
#   result_data/local_features_model_ready.csv
#   result_data/local_features_train_obs.csv
#
# Usage:
#   python step2_local_merge_exog.py --train_use_eligible_only --ready_use_eligible_only --merge_exog
#   (then) python step5_corr_filtered_regression_EXOG.py --use_exog

from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
from typing import List, Optional

IN_PATH = os.path.join("result_data", "crowd_daily_cn_with_global.csv")
METRICS_PATH = os.path.join("result_data", "poi_metrics_recent.csv")
EXOG_PATH = os.path.join("result_data", "exog_daily_city.csv")

OUT_ALL = os.path.join("result_data", "local_features_all_pois.csv")
OUT_READY = os.path.join("result_data", "local_features_model_ready.csv")
OUT_TRAIN = os.path.join("result_data", "local_features_train_obs.csv")


def pick_first_existing(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "datetime" in d.columns:
        d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    elif "date" in d.columns:
        d["datetime"] = pd.to_datetime(d["date"], errors="coerce")
    else:
        raise ValueError("Input must have datetime or date column.")
    d = d.dropna(subset=["datetime"]).copy()
    d["date"] = d["datetime"].dt.strftime("%Y-%m-%d")
    return d


def add_group_lags(df: pd.DataFrame, group_col: str, col: str, lags: List[int], prefix: str) -> pd.DataFrame:
    d = df.copy()
    for k in lags:
        d[f"{prefix}_lag_{k}"] = d.groupby(group_col)[col].shift(k)
    return d


def merge_metrics(df: pd.DataFrame, metrics_path: str, min_recent_days: int) -> pd.DataFrame:
    d = df.copy()
    if os.path.exists(metrics_path):
        m = pd.read_csv(metrics_path)
        if "poi_id" in m.columns:
            d = d.merge(m, on="poi_id", how="left")
        # prefer refined eligibility if exists
        if "is_eligible_refined" in d.columns:
            d["is_eligible"] = pd.to_numeric(d["is_eligible_refined"], errors="coerce").fillna(0).astype(int)
        elif "is_eligible" in d.columns:
            d["is_eligible"] = pd.to_numeric(d["is_eligible"], errors="coerce").fillna(0).astype(int)
        else:
            if "n_obs_recent" in d.columns:
                d["is_eligible"] = (pd.to_numeric(d["n_obs_recent"], errors="coerce").fillna(0) >= min_recent_days).astype(int)
            else:
                d["is_eligible"] = 1
    else:
        d["is_eligible"] = 1
    return d


def merge_exog(df: pd.DataFrame, exog_path: str) -> pd.DataFrame:
    d = df.copy()
    if (not os.path.exists(exog_path)) or ("city" not in d.columns):
        return d

    ex = pd.read_csv(exog_path)
    # normalize date
    if "date" not in ex.columns:
        raise ValueError("exog_daily_city.csv must contain date column.")
    ex["date"] = pd.to_datetime(ex["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.strftime("%Y-%m-%d")

    # merge on (city, date)
    common_cols = [c for c in ex.columns if c not in ("city", "date")]
    d = d.merge(ex[["city", "date"] + common_cols], on=["city", "date"], how="left")

    # add calendar derived columns if missing
    dt = pd.to_datetime(d["date"], errors="coerce")
    if "dow" not in d.columns:
        d["dow"] = dt.dt.dayofweek
    if "month" not in d.columns:
        d["month"] = dt.dt.month

    # cyclic encoding
    if "dow_sin" not in d.columns:
        d["dow_sin"] = np.sin(2 * np.pi * d["dow"] / 7.0)
    if "dow_cos" not in d.columns:
        d["dow_cos"] = np.cos(2 * np.pi * d["dow"] / 7.0)
    if "month_sin" not in d.columns:
        d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12.0)
    if "month_cos" not in d.columns:
        d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12.0)

    # ensure numeric for common exog
    numeric_like = [
        "is_weekend","is_holiday","is_holiday_window","is_adjusted_workday",
        "temp_mean","temp_max","temp_min","precip_sum","wind_max","is_forecast",
        "dow","month","dow_sin","dow_cos","month_sin","month_cos"
    ]
    for c in numeric_like:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")

    merged_cols = [c for c in numeric_like if c in common_cols or c in d.columns]
    print(f"[Step2] merged exog: {len(common_cols)} cols (example: {common_cols[:6]})")
    return d

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["dt_date"] = pd.to_datetime(d["date"], errors="coerce")
    if "dow" not in d.columns:
        d["dow"] = d["dt_date"].dt.dayofweek
    if "month" not in d.columns:
        d["month"] = d["dt_date"].dt.month
    if "is_weekend" not in d.columns:
        d["is_weekend"] = (pd.to_numeric(d["dow"], errors="coerce").fillna(-1).astype(int) >= 5).astype(int)

    # cyclic encodings
    if "dow_sin" not in d.columns or "dow_cos" not in d.columns:
        dow = pd.to_numeric(d["dow"], errors="coerce").fillna(0.0)
        d["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        d["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    if "month_sin" not in d.columns or "month_cos" not in d.columns:
        m = pd.to_numeric(d["month"], errors="coerce").fillna(1.0)
        d["month_sin"] = np.sin(2 * np.pi * (m - 1) / 12.0)
        d["month_cos"] = np.cos(2 * np.pi * (m - 1) / 12.0)

    for col in ["is_holiday", "is_adjusted_workday", "is_holiday_window", "is_weekend"]:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0).astype(int)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", type=str, default=IN_PATH)
    ap.add_argument("--metrics_path", type=str, default=METRICS_PATH)
    ap.add_argument("--exog_path", type=str, default=EXOG_PATH)
    ap.add_argument("--out_all", type=str, default=OUT_ALL)
    ap.add_argument("--out_ready", type=str, default=OUT_READY)
    ap.add_argument("--out_train", type=str, default=OUT_TRAIN)

    ap.add_argument("--lags", type=str, default="1,7")
    ap.add_argument("--min_recent_days", type=int, default=8)
    ap.add_argument("--train_use_eligible_only", action="store_true")
    ap.add_argument("--ready_use_eligible_only", action="store_true")
    ap.add_argument("--merge_exog", action="store_true", help="Merge exog_daily_city.csv if exists.")
    ap.add_argument("--crowd_zero_as_missing", action="store_true")

    args = ap.parse_args()
    lags = [int(x.strip()) for x in args.lags.split(",") if x.strip()]

    if not os.path.exists(args.in_path):
        raise FileNotFoundError(f"Missing input: {args.in_path}. Run Step1 first.")

    df = pd.read_csv(args.in_path)
    df = ensure_datetime(df)

    # ensure id cols
    if "poi_id" not in df.columns:
        raise ValueError("Missing poi_id in Step1 output.")
    if "poi_name" not in df.columns:
        df["poi_name"] = df["poi_id"].astype(str)
    if "city" not in df.columns:
        df["city"] = ""

    # target columns
    y_true_col = pick_first_existing(df, ["crowd_index", "y_true"])
    y_fill_col = pick_first_existing(df, ["crowd_index_filled", "crowd_index", "y_true"])
    if y_true_col is None or y_fill_col is None:
        raise ValueError("Cannot find crowd_index columns in Step1 output.")

    df["y_true"] = pd.to_numeric(df[y_true_col], errors="coerce")
    df["y_filled"] = pd.to_numeric(df[y_fill_col], errors="coerce")

    if args.crowd_zero_as_missing:
        df.loc[df["y_true"] == 0, "y_true"] = np.nan

    df["is_obs"] = df["y_true"].notna().astype(int)

    # baseline columns
    g_med = pick_first_existing(df, ["global_crowd_median", "global_median", "global_crowd_mean"])
    if g_med is None:
        raise ValueError("Missing global baseline column (global_crowd_median) in Step1 output.")
    df[g_med] = pd.to_numeric(df[g_med], errors="coerce")

    # compute relative on filled series (for stable lags)
    if "local_minus_global_median" not in df.columns:
        df["local_minus_global_median"] = df["y_filled"] - df[g_med]
    else:
        df["local_minus_global_median"] = pd.to_numeric(df["local_minus_global_median"], errors="coerce")

    # eligibility
    df = merge_metrics(df, args.metrics_path, args.min_recent_days)

    # exog merge
    if args.merge_exog:
        df = merge_exog(df, args.exog_path)

    # sort for lags
    df = df.sort_values(["poi_id", "datetime"]).reset_index(drop=True)

    # lags
    df = add_group_lags(df, "poi_id", "y_filled", lags, "crowd_index")
    df = add_group_lags(df, "poi_id", g_med, lags, "global_crowd_median")
    df = add_group_lags(df, "poi_id", "local_minus_global_median", lags, "local_minus_global_median")

    # Optional: eligible-only for ALL/READY
    if args.ready_use_eligible_only:
        before = len(df)
        df = df[df["is_eligible"] == 1].copy()
        print(f"[Step2] ALL/READY eligible-only: {before:,} -> {len(df):,}")

    os.makedirs(os.path.dirname(args.out_all), exist_ok=True)
    df.to_csv(args.out_all, index=False, encoding="utf-8-sig")

    feat_cols = []
    for k in lags:
        feat_cols += [
            f"crowd_index_lag_{k}",
            f"global_crowd_median_lag_{k}",
            f"local_minus_global_median_lag_{k}",
        ]

    ready = df.dropna(subset=feat_cols).copy()
    ready.to_csv(args.out_ready, index=False, encoding="utf-8-sig")

    train = ready[ready["is_obs"] == 1].dropna(subset=["y_true"]).copy()
    if args.train_use_eligible_only:
        train = train[train["is_eligible"] == 1].copy()
    train.to_csv(args.out_train, index=False, encoding="utf-8-sig")

    print(f"Saved ALL:   {args.out_all}  rows={len(df):,}")
    print(f"Saved READY: {args.out_ready} rows={len(ready):,}")
    print(f"Saved TRAIN: {args.out_train} rows={len(train):,}")
    print("Done.")


if __name__ == "__main__":
    main()
