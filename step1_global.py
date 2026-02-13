# step1_global.py (Top100 strong-guard version)
from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
from typing import Tuple

IN_PATH = os.path.join("result_data", "crowd_daily_top100_recent_filled.csv")
OUT_GLOBAL = os.path.join("result_data", "daily_global_cn.csv")
OUT_MERGED = os.path.join("result_data", "crowd_daily_cn_with_global.csv")


def _ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    if "datetime" not in df.columns:
        if "date" in df.columns:
            df["datetime"] = pd.to_datetime(df["date"], errors="coerce")
        else:
            raise ValueError("Input missing both `datetime` and `date`.")
    else:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    return df


def build_obs_agg(df: pd.DataFrame, crowd_zero_as_missing: bool) -> pd.DataFrame:
    if "is_obs" not in df.columns:
        df["is_obs"] = df.get("in_top100", 1)

    obs = df[df["is_obs"].astype(int) == 1].copy()
    if crowd_zero_as_missing:
        obs.loc[obs["crowd_index"] <= 0, "crowd_index"] = np.nan
    obs = obs.dropna(subset=["crowd_index", "city", "datetime"]).copy()

    return (
        obs.groupby(["city", "datetime"], as_index=False)
           .agg(
               global_crowd_median_raw=("crowd_index", "median"),
               global_crowd_mean_raw=("crowd_index", "mean"),
               global_crowd_count=("crowd_index", "count"),
           )
    )


def build_city_fallbacks(df: pd.DataFrame, crowd_zero_as_missing: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "is_obs" not in df.columns:
        df["is_obs"] = df.get("in_top100", 1)

    obs = df[df["is_obs"].astype(int) == 1].copy()
    if crowd_zero_as_missing:
        obs.loc[obs["crowd_index"] <= 0, "crowd_index"] = np.nan
    obs = obs.dropna(subset=["crowd_index", "city", "datetime"]).copy()
    obs["dow"] = pd.to_datetime(obs["datetime"]).dt.dayofweek

    city_fb = obs.groupby("city", as_index=False).agg(
        city_obs_median=("crowd_index", "median"),
        city_obs_mean=("crowd_index", "mean"),
    )
    city_dow_fb = obs.groupby(["city", "dow"], as_index=False).agg(
        city_dow_median=("crowd_index", "median"),
        city_dow_mean=("crowd_index", "mean"),
    )
    return city_fb, city_dow_fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", default=IN_PATH)
    ap.add_argument("--out_global", default=OUT_GLOBAL)
    ap.add_argument("--out_merged", default=OUT_MERGED)

    ap.add_argument("--global_min_count", type=int, default=3)
    ap.add_argument("--ffill_limit", type=int, default=7)
    ap.add_argument("--use_city_dow_fallback", action="store_true")
    ap.add_argument("--no_city_fallback", action="store_true")
    ap.add_argument("--crowd_zero_as_missing", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.in_path):
        raise FileNotFoundError(f"Missing input: {args.in_path}")

    df_poi = pd.read_csv(args.in_path)
    df_poi = _ensure_datetime(df_poi)
    df_poi = df_poi.dropna(subset=["city", "datetime"]).copy()

    if "is_obs" not in df_poi.columns:
        df_poi["is_obs"] = df_poi.get("in_top100", 1)
    df_poi["is_obs"] = df_poi["is_obs"].astype(int)

    # Guard prints
    print(f"[Step1] Input rows={len(df_poi):,}, POIs={df_poi.get('poi_id', pd.Series([])).nunique():,}, "
          f"cities={df_poi['city'].nunique():,}, days={df_poi['datetime'].nunique():,}")

    # Build full city-day grid (DO NOT touch df_poi)
    grid_city_day = (
        df_poi[["city", "datetime"]]
        .drop_duplicates()
        .sort_values(["city", "datetime"])
        .reset_index(drop=True)
    )
    grid_city_day["dow"] = pd.to_datetime(grid_city_day["datetime"]).dt.dayofweek

    # OBS aggregation
    g_obs = build_obs_agg(df_poi, crowd_zero_as_missing=args.crowd_zero_as_missing)

    # Align onto full grid
    g = grid_city_day.merge(g_obs, on=["city", "datetime"], how="left")
    g["global_crowd_count"] = g["global_crowd_count"].fillna(0).astype(int)

    g["global_is_reliable"] = g["global_crowd_count"] >= int(args.global_min_count)
    g["median_reliable"] = g["global_crowd_median_raw"].where(g["global_is_reliable"], np.nan)
    g["mean_reliable"] = g["global_crowd_mean_raw"].where(g["global_is_reliable"], np.nan)

    g = g.sort_values(["city", "datetime"]).reset_index(drop=True)
    g["median_ffill"] = g.groupby("city")["median_reliable"].ffill(limit=int(args.ffill_limit))
    g["mean_ffill"] = g.groupby("city")["mean_reliable"].ffill(limit=int(args.ffill_limit))

    if (not args.no_city_fallback) or args.use_city_dow_fallback:
        city_fb, city_dow_fb = build_city_fallbacks(df_poi, crowd_zero_as_missing=args.crowd_zero_as_missing)
        if args.use_city_dow_fallback:
            g = g.merge(city_dow_fb, on=["city", "dow"], how="left")
        else:
            g["city_dow_median"] = np.nan
            g["city_dow_mean"] = np.nan
        if not args.no_city_fallback:
            g = g.merge(city_fb, on="city", how="left")
        else:
            g["city_obs_median"] = np.nan
            g["city_obs_mean"] = np.nan
    else:
        g["city_dow_median"] = np.nan
        g["city_dow_mean"] = np.nan
        g["city_obs_median"] = np.nan
        g["city_obs_mean"] = np.nan

    g["global_fill_method"] = "nan"
    g["global_crowd_median"] = g["global_crowd_median_raw"].where(g["global_is_reliable"], np.nan)
    g["global_crowd_mean"] = g["global_crowd_mean_raw"].where(g["global_is_reliable"], np.nan)
    g.loc[g["global_is_reliable"] & g["global_crowd_median_raw"].notna(), "global_fill_method"] = "obs"

    m_ffill = g["global_crowd_median"].isna() & g["median_ffill"].notna()
    g.loc[m_ffill, "global_crowd_median"] = g.loc[m_ffill, "median_ffill"]
    g.loc[m_ffill, "global_fill_method"] = "ffill"

    if args.use_city_dow_fallback:
        m_dow = g["global_crowd_median"].isna() & g["city_dow_median"].notna()
        g.loc[m_dow, "global_crowd_median"] = g.loc[m_dow, "city_dow_median"]
        g.loc[m_dow, "global_fill_method"] = "city_dow_median"

    if not args.no_city_fallback:
        m_city = g["global_crowd_median"].isna() & g["city_obs_median"].notna()
        g.loc[m_city, "global_crowd_median"] = g.loc[m_city, "city_obs_median"]
        g.loc[m_city, "global_fill_method"] = "city_median"

    g = g.drop(columns=["median_reliable", "mean_reliable", "median_ffill", "mean_ffill"], errors="ignore")

    # Merge back to POI panel (this MUST keep row count)
    merged = df_poi.merge(g, on=["city", "datetime"], how="left")

    # Hard guard: should NEVER shrink
    assert len(merged) == len(df_poi), f"[Step1] BUG: merged rows {len(merged)} != input rows {len(df_poi)}"

    merged["local_minus_global_median"] = merged["crowd_index"] - merged["global_crowd_median"]

    g.to_csv(args.out_global, index=False, encoding="utf-8-sig")
    merged.to_csv(args.out_merged, index=False, encoding="utf-8-sig")

    print(f"Saved: {args.out_global}")
    print(f"Saved: {args.out_merged}")
    print(f"[Step1] merged rows={len(merged):,}, POIs={merged['poi_id'].nunique():,}")
    print(merged["global_fill_method"].value_counts(dropna=False).head(10).to_string())


if __name__ == "__main__":
    main()
