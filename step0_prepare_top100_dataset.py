# step0_prepare_top100_dataset.py
# Top100 daily ranking dataset -> recent-window panel + is_obs/in_top100 + cautious fills
#
# + NEW: calendar_cn.csv (holiday / adjusted workday / window features)
#
# Inputs:  data/cn_flow_2021_2025.xlsx
# Outputs:
#   result_data/poi_dim.csv
#   result_data/crowd_daily_top100_recent_filled.csv
#   result_data/poi_metrics_recent.csv
#   result_data/calendar_cn.csv   (NEW)

import argparse
import hashlib
import os
import re
from typing import Optional, Tuple

import numpy as np
import pandas as pd


CN_COLS = {
    "poi_name": "景区名称",
    "center": "中心坐标",
    "tags": "标签",
    "boundary": "边界",
    "ext_area": "拓展区域",
    "province": "省份",
    "city": "城市",
    "district": "区县",
    "road_congestion": "周边路网拥堵指数",
    "road_cong_vs_normal": "拥堵指数较平日",
    "crowd_index": "客流指数",
    "crowd_vs_normal": "客流指数较平日",
    "date": "日期",
    "rank": "当日排名",
}


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _clean_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def _parse_center(center_str: str) -> Tuple[Optional[float], Optional[float]]:
    s = _clean_text(center_str)
    if not s:
        return None, None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) >= 2:
        try:
            lon = float(parts[0])
            lat = float(parts[1])
            return lon, lat
        except Exception:
            pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(nums) >= 2:
        try:
            lon = float(nums[0])
            lat = float(nums[1])
            return lon, lat
        except Exception:
            return None, None
    return None, None


def _to_numeric(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.replace({"-": np.nan, "—": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(s, errors="coerce")


def _safe_slug(text: str, max_len: int = 40) -> str:
    t = _clean_text(text)
    if not t:
        return "unknown"
    t = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "_", t)
    t = re.sub(r"_+", "_", t).strip("_")
    if not t:
        t = "unknown"
    if len(t) > max_len:
        t = t[:max_len]
    return t


def _poi_id(poi_name: str, city: str, mode: str = "name_city") -> str:
    name = _clean_text(poi_name)
    c = _clean_text(city)
    if mode == "name_only":
        base = name
    else:
        base = f"{name}_{c}" if c else name
    prefix = _safe_slug(base, max_len=40)
    h = hashlib.md5(base.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{h}"


def _compute_max_gap_days(obs_dates: pd.Series) -> int:
    if obs_dates.empty:
        return 0
    d = obs_dates.sort_values().dropna().unique()
    if len(d) <= 1:
        return 0
    gaps = []
    for i in range(1, len(d)):
        gap = (pd.Timestamp(d[i]) - pd.Timestamp(d[i - 1])).days - 1
        gaps.append(max(gap, 0))
    return int(max(gaps)) if gaps else 0


# ---------------- NEW: calendar features ----------------
def build_calendar_cn(
    all_dates: pd.DatetimeIndex,
    source: str = "auto",          # auto / file / none
    calendar_file: str = "data/calendar_cn.csv",
    window: int = 3,               # holiday window size: pre/post days
) -> pd.DataFrame:
    """
    Return columns:
      date, is_holiday, is_adjusted_workday, holiday_name, is_holiday_window
    """
    df = pd.DataFrame({"date": pd.to_datetime(all_dates)})
    df["is_holiday"] = 0
    df["is_adjusted_workday"] = 0
    df["holiday_name"] = ""
    df["is_holiday_window"] = 0

    if source == "none":
        return df

    # 1) auto: try chinese_calendar first
    if source == "auto":
        try:
            from chinese_calendar import is_holiday, is_workday, get_holiday_detail  # type: ignore
            # chinese_calendar: holiday/workday are for China mainland
            hol = []
            adj = []
            name = []
            for d in df["date"]:
                d2 = d.date()
                hol.append(1 if is_holiday(d2) else 0)
                # adjusted workday: workday but weekend or marked working day
                # chinese_calendar's is_workday includes adjusted workdays
                # We'll define adjusted_workday: is_workday==True and weekday>=5 OR holiday_detail indicates working day.
                w = 1 if is_workday(d2) else 0
                is_adj = 1 if (w == 1 and d.weekday() >= 5) else 0
                adj.append(is_adj)

                # holiday name
                detail = get_holiday_detail(d2)
                # detail: (is_holiday_bool, holiday_name)
                if detail and detail[0]:
                    name.append(str(detail[1]) if detail[1] else "")
                else:
                    name.append("")
            df["is_holiday"] = hol
            df["is_adjusted_workday"] = adj
            df["holiday_name"] = name
        except Exception:
            # fallback to file
            source = "file"

    # 2) file mode
    if source == "file":
        if not os.path.exists(calendar_file):
            raise FileNotFoundError(
                f"[Step0] calendar file not found: {calendar_file}\n"
                f"Options:\n"
                f"  - pip install chinese-calendar  (recommended)\n"
                f"  - or provide {calendar_file} with columns: date,is_holiday,is_adjusted_workday,holiday_name\n"
            )
        cal = pd.read_csv(calendar_file)
        if "date" not in cal.columns:
            raise ValueError("calendar_cn.csv must contain column 'date'")
        cal["date"] = pd.to_datetime(cal["date"], errors="coerce")
        cal = cal.dropna(subset=["date"]).copy()
        for c in ["is_holiday", "is_adjusted_workday", "holiday_name"]:
            if c not in cal.columns:
                cal[c] = 0 if c != "holiday_name" else ""
        cal["is_holiday"] = cal["is_holiday"].fillna(0).astype(int)
        cal["is_adjusted_workday"] = cal["is_adjusted_workday"].fillna(0).astype(int)
        cal["holiday_name"] = cal["holiday_name"].fillna("").astype(str)

        df = df.merge(
            cal[["date", "is_holiday", "is_adjusted_workday", "holiday_name"]],
            on="date", how="left", suffixes=("", "_file")
        )
        # fill blanks if missing
        for c in ["is_holiday", "is_adjusted_workday"]:
            df[c] = df[c].fillna(0).astype(int)
        df["holiday_name"] = df["holiday_name"].fillna("").astype(str)

    # holiday window: within +/- window days of any holiday day
    hol_idx = df.index[df["is_holiday"] == 1].tolist()
    win = np.zeros(len(df), dtype=int)
    for i in hol_idx:
        lo = max(0, i - window)
        hi = min(len(df) - 1, i + window)
        win[lo:hi + 1] = 1
    df["is_holiday_window"] = win.astype(int)
    return df
# -------------------------------------------------------


def build_poi_dim(df_obs: pd.DataFrame) -> pd.DataFrame:
    dim_cols = [
        "poi_id", "poi_name", "province", "city", "district",
        "lon", "lat", "tags", "boundary_raw", "ext_area_raw"
    ]
    df = df_obs.copy()
    df["_lon_ok"] = df["lon"].notna().astype(int)
    df["_lat_ok"] = df["lat"].notna().astype(int)
    df = df.sort_values(["poi_id", "_lon_ok", "_lat_ok"], ascending=[True, False, False])

    dim = (
        df.groupby("poi_id", as_index=False)
          .agg({
              "poi_name": "first",
              "province": "first",
              "city": "first",
              "district": "first",
              "lon": "first",
              "lat": "first",
              "tags": "first",
              "boundary_raw": "first",
              "ext_area_raw": "first",
          })
    )
    dim = dim[dim_cols].copy()
    dim["city"] = dim["city"].fillna("").astype(str)
    dim["province"] = dim["province"].fillna("").astype(str)
    dim["district"] = dim["district"].fillna("").astype(str)
    return dim


def make_recent_panel(
    df_obs: pd.DataFrame,
    poi_dim: pd.DataFrame,
    recent_days: int,
    min_recent_days: int,
    grid_scope: str,
    local_ffill_limit: int,
    calendar_df: pd.DataFrame,      # NEW
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_obs = df_obs.copy()

    end_date = df_obs["date"].max()
    start_date = end_date - pd.Timedelta(days=recent_days - 1)
    all_dates = pd.date_range(start_date, end_date, freq="D")

    obs_recent = df_obs[(df_obs["date"] >= start_date) & (df_obs["date"] <= end_date)].copy()

    n_days = len(all_dates)
    g = obs_recent.groupby("poi_id", as_index=False)
    metrics = g.agg(
        n_obs_recent=("in_top100", "sum"),
        crowd_mean=("crowd_index", "mean"),
        crowd_std=("crowd_index", "std"),
        rank_mean=("rank", "mean"),
    )
    metrics["obs_ratio"] = metrics["n_obs_recent"] / float(n_days)
    metrics["missing_ratio"] = 1.0 - metrics["obs_ratio"]

    max_gaps = (
        obs_recent.groupby("poi_id")["date"]
        .apply(_compute_max_gap_days)
        .reset_index(name="max_gap_days")
    )
    metrics = metrics.merge(max_gaps, on="poi_id", how="left")
    metrics["is_eligible"] = metrics["n_obs_recent"] >= int(min_recent_days)

    if grid_scope == "eligible_only":
        poi_list = metrics.loc[metrics["is_eligible"], "poi_id"].tolist()
    elif grid_scope == "has_recent_obs":
        poi_list = metrics.loc[metrics["n_obs_recent"] > 0, "poi_id"].tolist()
    else:
        poi_list = metrics["poi_id"].tolist()

    grid = pd.MultiIndex.from_product([poi_list, all_dates], names=["poi_id", "date"]).to_frame(index=False)

    poi_static = poi_dim.copy()
    poi_static = poi_static[poi_static["poi_id"].isin(poi_list)].copy()
    grid = grid.merge(poi_static, on="poi_id", how="left")

    daily_cols = [
        "poi_id", "date",
        "road_congestion", "road_cong_vs_normal",
        "crowd_index", "crowd_vs_normal",
        "rank", "in_top100",
    ]
    obs_recent_small = obs_recent[daily_cols].copy()
    panel = grid.merge(obs_recent_small, on=["poi_id", "date"], how="left")

    panel["in_top100"] = panel["in_top100"].fillna(0).astype(int)
    panel["is_obs"] = panel["in_top100"].astype(int)

    panel["dow"] = panel["date"].dt.dayofweek.astype(int)
    panel["is_weekend"] = panel["dow"].isin([5, 6]).astype(int)

    # NEW: merge calendar features (date-level)
    cal = calendar_df.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    panel = panel.merge(cal, on="date", how="left")
    for c in ["is_holiday", "is_adjusted_workday", "is_holiday_window"]:
        if c in panel.columns:
            panel[c] = panel[c].fillna(0).astype(int)
    if "holiday_name" in panel.columns:
        panel["holiday_name"] = panel["holiday_name"].fillna("").astype(str)

    panel = panel.sort_values(["poi_id", "date"]).reset_index(drop=True)
    last_obs_date = panel["date"].where(panel["is_obs"] == 1)
    panel["last_obs_date"] = last_obs_date.groupby(panel["poi_id"]).ffill()
    panel["days_since_last_obs"] = (panel["date"] - panel["last_obs_date"]).dt.days
    panel.loc[panel["last_obs_date"].isna(), "days_since_last_obs"] = np.nan
    panel = panel.drop(columns=["last_obs_date"])

    def _ffill_limit(s: pd.Series) -> pd.Series:
        return s.ffill(limit=int(local_ffill_limit)) if int(local_ffill_limit) > 0 else s

    panel["crowd_index_filled"] = panel.groupby("poi_id")["crowd_index"].transform(_ffill_limit)
    panel["road_congestion_filled"] = panel.groupby("poi_id")["road_congestion"].transform(_ffill_limit)

    return panel, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_path", default="data/cn_flow_2021_2025.xlsx", help="Path to the raw xlsx")
    ap.add_argument("--out_dir", default="result_data", help="Output directory")
    ap.add_argument("--poi_id_mode", choices=["name_city", "name_only"], default="name_city")
    ap.add_argument("--recent_days", type=int, default=180)
    ap.add_argument("--min_recent_days", type=int, default=8)
    ap.add_argument("--grid_scope", choices=["all", "eligible_only", "has_recent_obs"], default="eligible_only")
    ap.add_argument("--local_ffill_limit", type=int, default=2, help="ffill limit for filled series (for lags)")
    ap.add_argument("--crowd_zero_as_missing", action="store_true", help="Treat crowd_index<=0 as missing")

    # NEW: calendar options
    ap.add_argument("--calendar_source", choices=["auto", "file", "none"], default="auto")
    ap.add_argument("--calendar_file", default="data/calendar_cn.csv")
    ap.add_argument("--holiday_window", type=int, default=3)

    args = ap.parse_args()

    _ensure_dir(args.out_dir)

    df = pd.read_excel(args.raw_path, engine="openpyxl")
    missing = [v for v in CN_COLS.values() if v not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in xlsx: {missing}")

    df = df.rename(columns={v: k for k, v in CN_COLS.items()})

    df["poi_name"] = df["poi_name"].map(_clean_text)
    df["city"] = df["city"].map(_clean_text)
    df["province"] = df["province"].map(_clean_text)
    df["district"] = df["district"].map(_clean_text)
    df["tags"] = df["tags"].map(_clean_text)
    df["boundary_raw"] = df["boundary"].map(_clean_text)
    df["ext_area_raw"] = df["ext_area"].map(_clean_text)

    lon_lat = df["center"].map(_parse_center)
    df["lon"] = [x[0] for x in lon_lat]
    df["lat"] = [x[1] for x in lon_lat]

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().mean() > 0.05:
        df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y/%m/%d", errors="coerce")

    for c in ["road_congestion", "road_cong_vs_normal", "crowd_index", "crowd_vs_normal", "rank"]:
        df[c] = _to_numeric(df[c])

    if args.crowd_zero_as_missing:
        df.loc[df["crowd_index"] <= 0, "crowd_index"] = np.nan

    df["poi_id"] = [
        _poi_id(n, c, mode=args.poi_id_mode) for n, c in zip(df["poi_name"].values, df["city"].values)
    ]
    df["in_top100"] = 1

    df = df.sort_values(["poi_id", "date", "rank"], ascending=[True, True, True])
    df = df.drop_duplicates(subset=["poi_id", "date"], keep="first")

    obs_keep = [
        "poi_id", "date",
        "poi_name", "province", "city", "district",
        "lon", "lat", "tags",
        "boundary_raw", "ext_area_raw",
        "road_congestion", "road_cong_vs_normal",
        "crowd_index", "crowd_vs_normal",
        "rank", "in_top100",
    ]
    df_obs = df[obs_keep].copy()

    poi_dim = build_poi_dim(df_obs)

    # NEW: build calendar for recent window range first
    end_date = df_obs["date"].max()
    start_date = end_date - pd.Timedelta(days=args.recent_days - 1)
    all_dates = pd.date_range(start_date, end_date, freq="D")
    cal = build_calendar_cn(
        all_dates=all_dates,
        source=args.calendar_source,
        calendar_file=args.calendar_file,
        window=int(args.holiday_window),
    )

    panel, metrics = make_recent_panel(
        df_obs=df_obs,
        poi_dim=poi_dim,
        recent_days=args.recent_days,
        min_recent_days=args.min_recent_days,
        grid_scope=args.grid_scope,
        local_ffill_limit=args.local_ffill_limit,
        calendar_df=cal,
    )

    if "rank" in panel.columns:
        panel["rank"] = pd.to_numeric(panel["rank"], errors="coerce")

    out_dim = os.path.join(args.out_dir, "poi_dim.csv")
    out_panel = os.path.join(args.out_dir, "crowd_daily_top100_recent_filled.csv")
    out_metrics = os.path.join(args.out_dir, "poi_metrics_recent.csv")
    out_cal = os.path.join(args.out_dir, "calendar_cn.csv")  # NEW

    poi_dim.to_csv(out_dim, index=False, encoding="utf-8-sig")
    panel.to_csv(out_panel, index=False, encoding="utf-8-sig")
    metrics.to_csv(out_metrics, index=False, encoding="utf-8-sig")
    cal.to_csv(out_cal, index=False, encoding="utf-8-sig")

    print("=== Step0 Top100 DONE ===")
    print(f"Raw obs rows: {len(df_obs):,}")
    print(f"POIs in dim: {poi_dim['poi_id'].nunique():,}")
    print(f"Panel range: {panel['date'].min().date()} -> {panel['date'].max().date()}  (days={panel['date'].nunique()})")
    print(f"Panel rows: {len(panel):,}")
    print(f"Observed ratio (overall): {panel['is_obs'].mean():.4f}")
    print(f"Saved: {out_dim}")
    print(f"Saved: {out_panel}")
    print(f"Saved: {out_metrics}")
    print(f"Saved: {out_cal}")


if __name__ == "__main__":
    main()
