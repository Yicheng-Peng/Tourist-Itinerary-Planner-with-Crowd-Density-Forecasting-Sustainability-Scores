# step0_5_external_features.py
# v3.x - Step0.5: External features (SIMULATION mode supported)
#
# Goal:
#   You said you have NO real weather/holiday data for now.
#   This script generates reproducible *fake* weather + holiday features so you can:
#     Step2 merge them -> Step5 learn their effects.
#
# Inputs:
#   result_data/crowd_daily_cn_with_global.csv   (preferred; has city+date range)
#   OR result_data/crowd_daily_top100_recent_filled.csv
#
# Outputs:
#   result_data/weather_daily_city.csv     (city-level daily weather, with is_forecast)
#   result_data/calendar_cn.csv            (date-level holiday/calendar flags; will overwrite/add columns)
#   result_data/exog_daily_city.csv        (weather + calendar merged; per city per day)
#
# Usage:
#   python step0_5_external_features.py --simulate --horizon 7 --seed 42

from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd

PANEL_A = os.path.join("result_data", "crowd_daily_cn_with_global.csv")
PANEL_B = os.path.join("result_data", "crowd_daily_top100_recent_filled.csv")

OUT_WEATHER = os.path.join("result_data", "weather_daily_city.csv")
OUT_CAL = os.path.join("result_data", "calendar_cn.csv")
OUT_EXOG = os.path.join("result_data", "exog_daily_city.csv")


def _load_panel() -> pd.DataFrame:
    if os.path.exists(PANEL_A):
        df = pd.read_csv(PANEL_A)
        # normalize date
        if "date" not in df.columns:
            if "datetime" in df.columns:
                df["date"] = pd.to_datetime(df["datetime"], errors="coerce").dt.date.astype(str)
        return df
    if os.path.exists(PANEL_B):
        return pd.read_csv(PANEL_B)
    raise FileNotFoundError("No panel found. Run Step0 and Step1 first.")


def _date_range(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
    elif "datetime" in df.columns:
        d = pd.to_datetime(df["datetime"], errors="coerce")
    else:
        raise ValueError("Panel must contain date or datetime.")
    d = d.dropna()
    return d.min().normalize(), d.max().normalize()


def _cities(df: pd.DataFrame) -> list[str]:
    if "city" not in df.columns:
        return [""]
    cs = df["city"].dropna().astype(str).str.strip()
    cs = sorted([c for c in cs.unique().tolist() if c != ""])
    return cs if cs else [""]


def _build_calendar(start: pd.Timestamp, end: pd.Timestamp, holiday_window: int, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame({"date": dates})
    cal["dow"] = cal["date"].dt.dayofweek
    cal["is_weekend"] = (cal["dow"] >= 5).astype(int)

    # Simulated holidays (reproducible):
    # - A few "major" dates we hardcode for realism (can be empty)
    major = set([
        "2024-10-01", "2024-10-02", "2024-10-03",  # National Day window
        "2025-01-01",                              # New Year
    ])
    cal["is_holiday"] = cal["date"].dt.strftime("%Y-%m-%d").isin(major).astype(int)

    # plus some random holidays (~3% of days) to simulate local events
    mask_rand = rng.random(len(cal)) < 0.03
    cal.loc[mask_rand, "is_holiday"] = 1

    # name (dummy)
    cal["holiday_name"] = np.where(cal["is_holiday"] == 1, "SimHoliday", "")

    # adjusted workday (rare)
    cal["is_adjusted_workday"] = 0
    mask_adj = (cal["is_holiday"] == 0) & (rng.random(len(cal)) < 0.01)
    cal.loc[mask_adj, "is_adjusted_workday"] = 1

    # holiday window
    cal["is_holiday_window"] = 0
    if holiday_window > 0:
        idx = np.where(cal["is_holiday"].values == 1)[0]
        for i in idx:
            lo = max(0, i - holiday_window)
            hi = min(len(cal) - 1, i + holiday_window)
            cal.loc[lo:hi, "is_holiday_window"] = 1

    return cal


def _build_weather(cities: list[str], start: pd.Timestamp, end: pd.Timestamp, horizon: int, rng: np.random.Generator) -> pd.DataFrame:
    # generate history + small future horizon (marked as is_forecast)
    dates = pd.date_range(start, end + pd.Timedelta(days=horizon), freq="D")
    rows = []
    for c in cities:
        # city-specific baseline
        base_temp = rng.normal(18, 5)  # average baseline
        amp = rng.uniform(6, 12)       # seasonal amplitude
        phase = rng.uniform(0, 2*np.pi)
        # precipitation tendency
        rain_scale = rng.uniform(2, 10)

        for d in dates:
            day_idx = (d - dates[0]).days
            # seasonal temp curve + noise
            temp_mean = base_temp + amp * np.sin(2*np.pi * day_idx/365 + phase) + rng.normal(0, 1.5)
            temp_max = temp_mean + rng.uniform(3, 6)
            temp_min = temp_mean - rng.uniform(3, 6)

            # precip: mostly 0 with occasional spikes
            if rng.random() < 0.7:
                precip = 0.0
            else:
                precip = float(rng.gamma(shape=1.5, scale=rain_scale/3))
            wind_max = float(max(0.0, rng.normal(6, 2)))

            rows.append({
                "city": c,
                "date": d,
                "temp_mean": float(temp_mean),
                "temp_max": float(temp_max),
                "temp_min": float(temp_min),
                "precip_sum": float(precip),
                "wind_max": float(wind_max),
                "is_forecast": int(d > end),
            })
    w = pd.DataFrame(rows)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="Generate fake weather/holiday data (reproducible).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizon", type=int, default=7, help="Extra days after panel end for forecast rows.")
    ap.add_argument("--holiday_window", type=int, default=3)
    args = ap.parse_args()

    if not args.simulate:
        raise SystemExit("This project version uses SIMULATION only. Please run with --simulate.")

    panel = _load_panel()
    start, end = _date_range(panel)
    cities = _cities(panel)

    rng = np.random.default_rng(int(args.seed))

    cal = _build_calendar(start, end + pd.Timedelta(days=args.horizon), int(args.holiday_window), rng)
    weather = _build_weather(cities, start, end, int(args.horizon), rng)

    # save
    os.makedirs("result_data", exist_ok=True)
    weather.to_csv(OUT_WEATHER, index=False, encoding="utf-8-sig")
    cal.to_csv(OUT_CAL, index=False, encoding="utf-8-sig")

    # exog merge (city+date)
    exog = weather.merge(cal, on="date", how="left")
    exog.to_csv(OUT_EXOG, index=False, encoding="utf-8-sig")

    print("=== Step0.5 SIM DONE ===")
    print(f"Panel range: {start.date()} -> {end.date()}  | cities={len(cities)}")
    print(f"Saved: {OUT_WEATHER}")
    print(f"Saved: {OUT_CAL}")
    print(f"Saved: {OUT_EXOG}")

if __name__ == "__main__":
    main()
