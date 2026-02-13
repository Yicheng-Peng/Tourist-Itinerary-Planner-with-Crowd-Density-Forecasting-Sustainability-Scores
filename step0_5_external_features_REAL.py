"""
Step 0.5 REAL: External Features — Real Weather API + Chinese Calendar
建议3: 对接公开气象API替换模拟数据

使用 Open-Meteo Archive API (完全免费, 无需API Key)
  https://archive-api.open-meteo.com/v1/archive
  https://api.open-meteo.com/v1/forecast  (未来7天)

Inputs:
  result_data/crowd_daily_cn_with_global.csv  (preferred)
  OR result_data/crowd_daily_top100_recent_filled.csv

Outputs (与 SIM 版格式完全一致, 可无缝替换):
  result_data/weather_daily_city.csv
  result_data/calendar_cn.csv
  result_data/exog_daily_city.csv

Usage:
  python step0_5_external_features_REAL.py --horizon 7
  python step0_5_external_features_REAL.py --horizon 7 --fallback_sim
    (若API失败则自动fallback到模拟数据)

Prerequisites:
  pip install requests
"""

from __future__ import annotations

import argparse
import os
import time
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

# ==================== 路径 ====================
PANEL_A = os.path.join("result_data", "crowd_daily_cn_with_global.csv")
PANEL_B = os.path.join("result_data", "crowd_daily_top100_recent_filled.csv")

OUT_WEATHER = os.path.join("result_data", "weather_daily_city.csv")
OUT_CAL = os.path.join("result_data", "calendar_cn.csv")
OUT_EXOG = os.path.join("result_data", "exog_daily_city.csv")

# Open-Meteo endpoints
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# ==================== 中国主要城市坐标 ====================
# 覆盖92个典型旅游城市; 缺失城市用省会近似

CITY_COORDS: dict[str, tuple[float, float]] = {
    # 直辖市
    "北京市": (39.9042, 116.4074), "上海市": (31.2304, 121.4737),
    "天津市": (39.0842, 117.2009), "重庆市": (29.5630, 106.5516),
    # 省会 & 副省级
    "广州市": (23.1291, 113.2644), "深圳市": (22.5431, 114.0579),
    "成都市": (30.5728, 104.0668), "杭州市": (30.2741, 120.1551),
    "武汉市": (30.5928, 114.3055), "南京市": (32.0603, 118.7969),
    "西安市": (34.3416, 108.9398), "长沙市": (28.2282, 112.9388),
    "郑州市": (34.7466, 113.6254), "济南市": (36.6512, 116.9972),
    "青岛市": (36.0671, 120.3826), "大连市": (38.9140, 121.6147),
    "沈阳市": (41.8057, 123.4315), "哈尔滨市": (45.8038, 126.5340),
    "昆明市": (25.0389, 102.7183), "福州市": (26.0745, 119.2965),
    "厦门市": (24.4798, 118.0894), "合肥市": (31.8206, 117.2272),
    "南宁市": (22.8170, 108.3665), "贵阳市": (26.6470, 106.6302),
    "太原市": (37.8706, 112.5489), "石家庄市": (38.0428, 114.5149),
    "兰州市": (36.0611, 103.8343), "西宁市": (36.6171, 101.7782),
    "呼和浩特市": (40.8414, 111.7500), "银川市": (38.4872, 106.2309),
    "乌鲁木齐市": (43.8256, 87.6168), "拉萨市": (29.6500, 91.1000),
    "海口市": (20.0174, 110.3492), "南昌市": (28.6820, 115.8579),
    "长春市": (43.8171, 125.3235),
    # 重要旅游城市
    "苏州市": (31.2990, 120.5853), "无锡市": (31.4912, 120.3119),
    "宁波市": (29.8683, 121.5440), "佛山市": (23.0218, 113.1218),
    "东莞市": (23.0430, 113.7633), "珠海市": (22.2710, 113.5767),
    "三亚市": (18.2528, 109.5120), "桂林市": (25.2736, 110.2907),
    "丽江市": (26.8721, 100.2299), "黄山市": (29.7147, 118.3376),
    "洛阳市": (34.6197, 112.4540), "秦皇岛市": (39.9354, 119.5977),
    "烟台市": (37.5382, 121.3914), "威海市": (37.5128, 122.1147),
    "泉州市": (24.8741, 118.6753), "温州市": (28.0006, 120.6721),
    "绍兴市": (30.0028, 120.5802), "嘉兴市": (30.7522, 120.7500),
    "镇江市": (32.1886, 119.4250), "扬州市": (32.3944, 119.4128),
    "常州市": (31.8106, 119.9740), "徐州市": (34.2044, 117.2843),
    "连云港市": (34.5967, 119.2222), "盐城市": (33.3478, 120.1614),
    "泰州市": (32.4551, 119.9230), "淮安市": (33.6065, 119.0153),
    "宿迁市": (33.9633, 118.2752), "南通市": (31.9800, 120.8943),
    "湖州市": (30.8727, 120.0934), "金华市": (29.0789, 119.6495),
    "台州市": (28.6014, 121.4209), "舟山市": (29.9853, 122.1073),
    "衢州市": (28.9353, 118.8590), "漳州市": (24.5128, 117.6471),
    "龙岩市": (25.0988, 117.0173), "三明市": (26.2635, 117.6389),
    "莆田市": (25.4310, 119.0077), "宜昌市": (30.6918, 111.2864),
    "襄阳市": (32.0420, 112.1441), "岳阳市": (29.3572, 113.1290),
    "张家界市": (29.1170, 110.4792), "衡阳市": (26.8930, 112.5720),
    "遵义市": (27.7256, 106.9271), "大理白族自治州": (25.6065, 100.2676),
    "丽江": (26.8721, 100.2299), "西双版纳傣族自治州": (22.0075, 100.7971),
    "迪庆藏族自治州": (27.8190, 99.7026), "保山市": (25.1120, 99.1671),
    "延边朝鲜族自治州": (42.8917, 129.5093), "恩施土家族苗族自治州": (30.2720, 109.4884),
    "黔南布依族苗族自治州": (26.2582, 107.5224),
    "甘孜藏族自治州": (30.0500, 101.9628), "阿坝藏族羌族自治州": (31.8990, 102.2214),
    "凉山彝族自治州": (27.8816, 102.2695),
    "湘西土家族苗族自治州": (28.3142, 109.7389),
    "红河哈尼族彝族自治州": (23.3636, 103.3752),
    "文山壮族苗族自治州": (23.3695, 104.2440),
    # 简写兼容
    "北京": (39.9042, 116.4074), "上海": (31.2304, 121.4737),
    "广州": (23.1291, 113.2644), "深圳": (22.5431, 114.0579),
    "重庆": (29.5630, 106.5516), "成都": (30.5728, 104.0668),
    "杭州": (30.2741, 120.1551), "南京": (32.0603, 118.7969),
    "武汉": (30.5928, 114.3055), "西安": (34.3416, 108.9398),
    "昆明": (25.0389, 102.7183), "三亚": (18.2528, 109.5120),
    "大理": (25.6065, 100.2676), "桂林": (25.2736, 110.2907),
}


def _lookup_coords(city: str) -> tuple[float, float] | None:
    """模糊匹配城市坐标"""
    if city in CITY_COORDS:
        return CITY_COORDS[city]
    # 去掉常见后缀再查
    for suffix in ["白族自治州", "藏族自治州", "回族自治州", "自治州", "自治区", "地区", "市", "区", "县"]:
        stripped = city.replace(suffix, "")
        if stripped in CITY_COORDS:
            return CITY_COORDS[stripped]
        if stripped + "市" in CITY_COORDS:
            return CITY_COORDS[stripped + "市"]
    # 检查是否包含某个已知城市名
    for known, coords in CITY_COORDS.items():
        if known.replace("市", "") in city or city in known:
            return coords
    return None


# ==================== 中国法定节假日 ====================

HOLIDAYS_CN = {
    # 2024
    "2024-01-01": "元旦", "2024-02-10": "春节", "2024-02-11": "春节",
    "2024-02-12": "春节", "2024-02-13": "春节", "2024-02-14": "春节",
    "2024-02-15": "春节", "2024-02-16": "春节", "2024-02-17": "春节",
    "2024-04-04": "清明节", "2024-04-05": "清明节", "2024-04-06": "清明节",
    "2024-05-01": "劳动节", "2024-05-02": "劳动节", "2024-05-03": "劳动节",
    "2024-05-04": "劳动节", "2024-05-05": "劳动节",
    "2024-06-08": "端午节", "2024-06-09": "端午节", "2024-06-10": "端午节",
    "2024-09-15": "中秋节", "2024-09-16": "中秋节", "2024-09-17": "中秋节",
    "2024-10-01": "国庆节", "2024-10-02": "国庆节", "2024-10-03": "国庆节",
    "2024-10-04": "国庆节", "2024-10-05": "国庆节", "2024-10-06": "国庆节",
    "2024-10-07": "国庆节",
    # 2025
    "2025-01-01": "元旦",
    "2025-01-28": "春节", "2025-01-29": "春节", "2025-01-30": "春节",
    "2025-01-31": "春节", "2025-02-01": "春节", "2025-02-02": "春节",
    "2025-02-03": "春节", "2025-02-04": "春节",
    "2025-04-04": "清明节", "2025-04-05": "清明节", "2025-04-06": "清明节",
    "2025-05-01": "劳动节", "2025-05-02": "劳动节", "2025-05-03": "劳动节",
    "2025-05-04": "劳动节", "2025-05-05": "劳动节",
    "2025-05-31": "端午节", "2025-06-01": "端午节", "2025-06-02": "端午节",
    "2025-10-01": "国庆节", "2025-10-02": "国庆节", "2025-10-03": "国庆节",
    "2025-10-04": "国庆节", "2025-10-05": "国庆节", "2025-10-06": "国庆节",
    "2025-10-07": "国庆节",
    # 2026 (部分; 预测horizon可能用到)
    "2026-01-01": "元旦",
    "2026-02-17": "春节", "2026-02-18": "春节", "2026-02-19": "春节",
    "2026-02-20": "春节", "2026-02-21": "春节", "2026-02-22": "春节",
    "2026-02-23": "春节",
}

# 调休工作日 (周末补班)
ADJUSTED_WORKDAYS = {
    "2024-02-04", "2024-02-18", "2024-04-07", "2024-04-28",
    "2024-05-11", "2024-09-14", "2024-09-29", "2024-10-12",
    "2025-01-26", "2025-02-08", "2025-04-27", "2025-09-28", "2025-10-11",
}


# ==================== API 请求 ====================

def fetch_weather_openmeteo(lat: float, lon: float,
                            start_date: str, end_date: str,
                            forecast_end: str | None = None) -> pd.DataFrame | None:
    """
    从 Open-Meteo 获取历史+预报天气
    """
    if not HAS_REQUESTS:
        return None

    rows = []

    # 历史数据
    params_hist = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,wind_speed_10m_max",
        "timezone": "Asia/Shanghai",
    }
    try:
        resp = requests.get(ARCHIVE_URL, params=params_hist, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            daily = data.get("daily", {})
            dates = daily.get("time", [])
            for i, d in enumerate(dates):
                rows.append({
                    "date": d,
                    "temp_max": daily["temperature_2m_max"][i],
                    "temp_min": daily["temperature_2m_min"][i],
                    "temp_mean": daily["temperature_2m_mean"][i],
                    "precip_sum": daily["precipitation_sum"][i],
                    "wind_max": daily["wind_speed_10m_max"][i],
                    "is_forecast": 0,
                })
        else:
            print(f"    ⚠ Archive API returned {resp.status_code}")
            return None
    except Exception as e:
        print(f"    ⚠ Archive API error: {e}")
        return None

    # 未来预报
    if forecast_end:
        params_fc = {
            "latitude": lat, "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,apparent_temperature_max,precipitation_sum,wind_speed_10m_max",
            "timezone": "Asia/Shanghai",
            "forecast_days": 16,
        }
        try:
            resp = requests.get(FORECAST_URL, params=params_fc, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                daily = data.get("daily", {})
                dates = daily.get("time", [])
                existing_dates = {r["date"] for r in rows}
                for i, d in enumerate(dates):
                    if d not in existing_dates and d <= forecast_end:
                        rows.append({
                            "date": d,
                            "temp_max": daily["temperature_2m_max"][i],
                            "temp_min": daily["temperature_2m_min"][i],
                            "temp_mean": (daily["temperature_2m_max"][i] + daily["temperature_2m_min"][i]) / 2.0,
                            "precip_sum": daily["precipitation_sum"][i],
                            "wind_max": daily["wind_speed_10m_max"][i],
                            "is_forecast": 1,
                        })
        except Exception as e:
            print(f"    ⚠ Forecast API error: {e}")

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    # 填充 None 为 NaN
    for c in ["temp_max", "temp_min", "temp_mean", "precip_sum", "wind_max"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


# ==================== 模拟回退 (与 SIM 版一致) ====================

def _sim_weather_city(start, end, rng) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    base_temp = rng.normal(18, 5)
    amp = rng.uniform(6, 12)
    phase = rng.uniform(0, 2 * np.pi)
    rain_scale = rng.uniform(2, 10)
    rows = []
    for d in dates:
        day_idx = (d - dates[0]).days
        temp_mean = base_temp + amp * np.sin(2 * np.pi * day_idx / 365 + phase) + rng.normal(0, 1.5)
        rows.append({
            "date": d,
            "temp_mean": float(temp_mean),
            "temp_max": float(temp_mean + rng.uniform(3, 6)),
            "temp_min": float(temp_mean - rng.uniform(3, 6)),
            "precip_sum": 0.0 if rng.random() < 0.7 else float(rng.gamma(1.5, rain_scale / 3)),
            "wind_max": float(max(0.0, rng.normal(6, 2))),
            "is_forecast": 0,
        })
    return pd.DataFrame(rows)


# ==================== 日历构建 ====================

def build_calendar(start: pd.Timestamp, end: pd.Timestamp, holiday_window: int = 3) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame({"date": dates})
    cal["dow"] = cal["date"].dt.dayofweek
    cal["is_weekend"] = (cal["dow"] >= 5).astype(int)

    cal["date_str"] = cal["date"].dt.strftime("%Y-%m-%d")
    cal["is_holiday"] = cal["date_str"].isin(HOLIDAYS_CN).astype(int)
    cal["holiday_name"] = cal["date_str"].map(HOLIDAYS_CN).fillna("")
    cal["is_adjusted_workday"] = cal["date_str"].isin(ADJUSTED_WORKDAYS).astype(int)

    # holiday window
    cal["is_holiday_window"] = 0
    if holiday_window > 0:
        idx = np.where(cal["is_holiday"].values == 1)[0]
        for i in idx:
            lo = max(0, i - holiday_window)
            hi = min(len(cal) - 1, i + holiday_window)
            cal.iloc[lo:hi + 1, cal.columns.get_loc("is_holiday_window")] = 1

    cal = cal.drop(columns=["date_str"])
    return cal


# ==================== 面板加载 ====================

def _load_panel():
    for p in [PANEL_A, PANEL_B]:
        if os.path.exists(p):
            df = pd.read_csv(p)
            if "date" not in df.columns and "datetime" in df.columns:
                df["date"] = pd.to_datetime(df["datetime"], errors="coerce").dt.strftime("%Y-%m-%d")
            return df
    raise FileNotFoundError("No panel found. Run Step0 and Step1 first.")


def _date_range(df):
    col = "date" if "date" in df.columns else "datetime"
    d = pd.to_datetime(df[col], errors="coerce").dropna()
    return d.min().normalize(), d.max().normalize()


def _cities(df):
    if "city" not in df.columns:
        return [""]
    cs = df["city"].dropna().astype(str).str.strip()
    return sorted([c for c in cs.unique().tolist() if c])


# ==================== 主流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--holiday_window", type=int, default=3)
    ap.add_argument("--fallback_sim", action="store_true",
                    help="Fall back to simulation if API fails.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for simulation fallback.")
    ap.add_argument("--delay", type=float, default=0.3,
                    help="Delay between API calls (seconds) to respect rate limits.")
    args = ap.parse_args()

    if not HAS_REQUESTS:
        print("⚠ `requests` not installed. pip install requests")
        if not args.fallback_sim:
            raise SystemExit("Cannot proceed without requests. Use --fallback_sim or install requests.")
        print("→ Falling back to full simulation mode.")

    panel = _load_panel()
    start, end = _date_range(panel)
    cities = _cities(panel)
    forecast_end = end + pd.Timedelta(days=args.horizon)

    print("=" * 60)
    print("Step 0.5 REAL: External Features (Weather API + CN Calendar)")
    print("=" * 60)
    print(f"Panel range: {start.date()} → {end.date()}")
    print(f"Forecast horizon: +{args.horizon} days → {forecast_end.date()}")
    print(f"Cities: {len(cities)}")

    rng = np.random.default_rng(args.seed)

    # ---- Weather ----
    all_weather = []
    api_ok = 0
    api_fail = 0

    for i, city in enumerate(cities):
        coords = _lookup_coords(city)
        weather_df = None

        if coords and HAS_REQUESTS:
            lat, lon = coords
            print(f"  [{i+1}/{len(cities)}] {city} ({lat:.2f}, {lon:.2f}) ... ", end="", flush=True)
            weather_df = fetch_weather_openmeteo(
                lat, lon,
                start.strftime("%Y-%m-%d"),
                end.strftime("%Y-%m-%d"),
                forecast_end.strftime("%Y-%m-%d"),
            )
            if weather_df is not None:
                weather_df["city"] = city
                all_weather.append(weather_df)
                api_ok += 1
                print(f"✓ {len(weather_df)} days")
            else:
                print("✗ API fail", end="")
                api_fail += 1
            time.sleep(args.delay)
        else:
            api_fail += 1

        # Fallback: simulate
        if weather_df is None and args.fallback_sim:
            if coords is None:
                print(f"  [{i+1}/{len(cities)}] {city} (no coords) → simulated")
            else:
                print(" → simulated")
            sim = _sim_weather_city(start, forecast_end, rng)
            sim["city"] = city
            all_weather.append(sim)
        elif weather_df is None and not args.fallback_sim:
            if coords is None:
                print(f"  [{i+1}/{len(cities)}] {city} — skipped (no coords, no fallback)")

    if not all_weather:
        raise RuntimeError("No weather data obtained. Use --fallback_sim to enable simulation fallback.")

    weather = pd.concat(all_weather, ignore_index=True)
    weather["date"] = pd.to_datetime(weather["date"])

    print(f"\n  Weather summary: {api_ok} cities via API, {api_fail} fallback/skipped")
    print(f"  Total rows: {len(weather):,}")

    # ---- Calendar ----
    cal = build_calendar(start, forecast_end, holiday_window=args.holiday_window)
    n_holidays = cal["is_holiday"].sum()
    n_adjusted = cal["is_adjusted_workday"].sum()
    print(f"  Calendar: {len(cal)} days, {n_holidays} holidays, {n_adjusted} adjusted workdays")

    # ---- Save ----
    os.makedirs("result_data", exist_ok=True)
    weather.to_csv(OUT_WEATHER, index=False, encoding="utf-8-sig")
    cal.to_csv(OUT_CAL, index=False, encoding="utf-8-sig")

    exog = weather.merge(cal, on="date", how="left")
    exog.to_csv(OUT_EXOG, index=False, encoding="utf-8-sig")

    print(f"\n  Saved: {OUT_WEATHER}")
    print(f"  Saved: {OUT_CAL}")
    print(f"  Saved: {OUT_EXOG}")

    # ---- 质量报告 ----
    print("\n" + "=" * 60)
    print("Data Quality Report")
    print("=" * 60)
    for c in ["temp_mean", "temp_max", "temp_min", "precip_sum", "wind_max"]:
        vals = weather[c].dropna()
        print(f"  {c:15s}: mean={vals.mean():.1f}  std={vals.std():.1f}  "
              f"min={vals.min():.1f}  max={vals.max():.1f}  "
              f"missing={weather[c].isna().sum()}")

    print(f"\n  API coverage: {api_ok}/{len(cities)} cities ({api_ok/max(len(cities),1)*100:.1f}%)")
    if api_ok > 0:
        print("  → Real weather data successfully integrated!")
    if api_fail > 0 and args.fallback_sim:
        print(f"  → {api_fail} cities used simulation fallback")

    print("\n✅ Step 0.5 REAL Done!")


if __name__ == "__main__":
    main()
