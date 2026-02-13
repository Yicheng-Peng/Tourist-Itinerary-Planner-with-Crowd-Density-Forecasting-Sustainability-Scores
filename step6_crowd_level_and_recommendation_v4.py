"""
Step 6 v4: Crowd Level Classification + User Preference-Aware Recommendation
新增功能（建议4）：
  - 用户偏好模块：出行人数、出行方式、出行时长、兴趣类型
  - 偏好加权推荐算法
  - 行程约束过滤

使用方式（兼容旧版，无偏好参数时行为与v3完全一致）：
  python step6_crowd_level_and_recommendation_v4.py --eligible_only
  python step6_crowd_level_and_recommendation_v4.py --eligible_only \
      --travel_party family --transport public --duration full_day \
      --interest natural --interest cultural
"""

from __future__ import annotations

import os
import argparse
import json
import numpy as np
import pandas as pd

PRED_PATH = os.path.join("result_data", "step5_predictions.csv")
METRICS_PATH = os.path.join("result_data", "step5_metrics.csv")
ELIGIBLE_PATH = os.path.join("result_data", "eligible_pois.csv")
POI_DIM_PATH = os.path.join("result_data", "poi_dim.csv")
SUS_PATH = os.path.join("result_data", "pois_with_sustainability.csv")

OUT_THRESH = os.path.join("result_data", "step6_thresholds.csv")
OUT_STATUS = os.path.join("result_data", "step6_poi_status_latest.csv")
OUT_RECO = os.path.join("result_data", "step6_recommendation_latest.csv")
OUT_PREF = os.path.join("result_data", "step6_user_preference_config.json")

Q_LOW = 0.33
Q_HIGH = 0.67
MIN_YTRUE_GLOBAL = 50
MIN_YTRUE_FOR_POI_THRESH = 20

# ==================== 用户偏好模块 ====================

# 兴趣类型 -> POI category 映射
INTEREST_CATEGORY_MAP = {
    "natural": ["自然保护区", "森林公园", "国家公园", "山岳", "海滨", "湖泊",
                "海滩", "湿地", "植物园", "动物园", "公园", "园林"],
    "cultural": ["博物馆", "纪念馆", "美术馆", "展览馆", "寺庙",
                 "古迹", "历史", "遗址", "故居"],
    "historical": ["古镇", "古城", "古街", "街区"],
    "leisure": ["游乐", "乐园", "主题公园", "影视城", "商业", "购物", "商场"],
    "all": [],  # 不过滤
}

# 出行方式 -> 碳排放权重调整 + 距离偏好
TRANSPORT_PROFILES = {
    "public": {
        "description": "Public Transport (bus/subway)",
        "max_inter_poi_km": 50,
        "emission_factor": 0.065,  # avg of bus+subway
        "compactness_weight": 0.3,
    },
    "driving": {
        "description": "Private Car / Taxi",
        "max_inter_poi_km": 200,
        "emission_factor": 0.192,
        "compactness_weight": 0.1,
    },
    "mixed": {
        "description": "Mixed Transport",
        "max_inter_poi_km": 100,
        "emission_factor": 0.10,
        "compactness_weight": 0.2,
    },
}

# 出行人数 -> 推荐数量偏好
PARTY_PROFILES = {
    "solo": {"top_n": 3, "prefer_quiet": True, "crowd_weight": 0.7},
    "couple": {"top_n": 4, "prefer_quiet": False, "crowd_weight": 0.6},
    "family": {"top_n": 3, "prefer_quiet": False, "crowd_weight": 0.5,
               "prefer_categories": ["公园", "动物园", "植物园", "湖泊", "海滨", "乐园", "主题公园"]},
    "group": {"top_n": 5, "prefer_quiet": False, "crowd_weight": 0.5},
}

# 出行时长 -> POI数量约束
DURATION_PROFILES = {
    "half_day": {"max_pois_per_day": 2, "max_distance_km": 30},
    "full_day": {"max_pois_per_day": 4, "max_distance_km": 80},
    "multi_day": {"max_pois_per_day": 5, "max_distance_km": 200},
}


class UserPreference:
    """用户偏好对象"""

    def __init__(self, travel_party="solo", transport="mixed",
                 duration="full_day", interests=None):
        self.travel_party = travel_party if travel_party in PARTY_PROFILES else "solo"
        self.transport = transport if transport in TRANSPORT_PROFILES else "mixed"
        self.duration = duration if duration in DURATION_PROFILES else "full_day"
        self.interests = interests if interests else ["all"]

        self.party_profile = PARTY_PROFILES[self.travel_party]
        self.transport_profile = TRANSPORT_PROFILES[self.transport]
        self.duration_profile = DURATION_PROFILES[self.duration]

    @property
    def crowd_weight(self):
        return self.party_profile["crowd_weight"]

    @property
    def eco_weight(self):
        return 1.0 - self.crowd_weight

    @property
    def top_n(self):
        return min(self.party_profile["top_n"], self.duration_profile["max_pois_per_day"])

    @property
    def preferred_categories(self):
        """获取用户偏好对应的POI类别集合"""
        cats = set()
        for interest in self.interests:
            if interest in INTEREST_CATEGORY_MAP:
                cats.update(INTEREST_CATEGORY_MAP[interest])
        return cats if cats else None  # None = 不过滤

    def category_boost(self, category):
        """计算类别偏好加权因子 (1.0 = 无偏好, 1.3 = 偏好匹配)"""
        if not category or pd.isna(category):
            return 1.0
        cat = str(category).strip()

        # 兴趣类型匹配
        preferred = self.preferred_categories
        if preferred and cat in preferred:
            return 1.3

        # 家庭出行偏好
        family_cats = self.party_profile.get("prefer_categories", [])
        if family_cats and cat in family_cats:
            return 1.2

        return 1.0

    def to_dict(self):
        return {
            "travel_party": self.travel_party,
            "transport": self.transport,
            "duration": self.duration,
            "interests": self.interests,
            "crowd_weight": self.crowd_weight,
            "eco_weight": self.eco_weight,
            "top_n_per_day": self.top_n,
            "max_distance_km": self.duration_profile["max_distance_km"],
        }


# ==================== 原有功能（保持兼容） ====================

def level_from_value(x, q33, q67):
    if pd.isna(x) or pd.isna(q33) or pd.isna(q67):
        return "Unknown"
    if x <= q33:
        return "Low"
    if x <= q67:
        return "Medium"
    return "High"


def confidence_from_r2(r2):
    if pd.isna(r2):
        return "Unknown"
    if r2 < 0:
        return "Low (bad fit)"
    if r2 < 0.3:
        return "Medium (weak model)"
    return "High"


def reco_text(level_abs):
    if level_abs == "Low":
        return "Recommended (lowest crowd among options)"
    if level_abs == "Medium":
        return "Acceptable (moderate crowd among options)"
    if level_abs == "High":
        return "Avoid if possible (high crowd among options)"
    return "Insufficient data"


def pick_row_at_or_before(g, dt):
    g = g.sort_values("datetime")
    le = g[g["datetime"] <= dt]
    if len(le) == 0:
        return g.iloc[0]
    return le.iloc[-1]


def _infer_poi_key_cols(df):
    if "poi_id" in df.columns:
        return "poi_id"
    if "poi_key" in df.columns:
        return "poi_key"
    raise ValueError("Missing poi_id/poi_key column.")


def load_eligible_keys(pred):
    if not os.path.exists(ELIGIBLE_PATH):
        return None
    m = pd.read_csv(ELIGIBLE_PATH)
    if m.empty:
        return None
    if "poi_id" in m.columns:
        return set(m["poi_id"].astype(str).tolist())
    if "poi_key" in m.columns:
        return set(m["poi_key"].astype(str).tolist())
    return set(m.iloc[:, 0].astype(str).tolist())


def load_poi_dim():
    if not os.path.exists(POI_DIM_PATH):
        return None
    try:
        return pd.read_csv(POI_DIM_PATH)
    except Exception:
        return None


def load_sustainability():
    if not os.path.exists(SUS_PATH):
        return None
    try:
        return pd.read_csv(SUS_PATH)
    except Exception:
        return None


def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


# ==================== 偏好感知推荐算法 ====================

def compute_preference_score(row, user_pref: UserPreference):
    """
    计算偏好加权推荐分数
    Score = crowd_weight * CrowdAvoidance + eco_weight * EcoScore * CategoryBoost

    其中：
    - CrowdAvoidance = 1 - CrowdNorm (越不拥挤分越高)
    - EcoScore = eco_score / 100
    - CategoryBoost = 用户兴趣匹配加权
    """
    # 基础分（crowd avoidance）
    crowd_norm = row.get("crowd_norm", 0.5)
    crowd_avoid = 1.0 - crowd_norm

    # 生态分
    eco = row.get("eco_score", 70) / 100.0

    # 类别偏好加权
    cat_boost = user_pref.category_boost(row.get("category", None))

    # 综合分
    score = user_pref.crowd_weight * crowd_avoid + user_pref.eco_weight * eco * cat_boost

    return min(score, 1.0)


def filter_by_preference(status_df, user_pref: UserPreference):
    """
    根据用户偏好过滤POI
    - 兴趣类型过滤
    - 安静偏好过滤（solo可选）
    """
    df = status_df.copy()

    # 兴趣类型过滤（仅当指定了非 "all" 的兴趣时）
    preferred = user_pref.preferred_categories
    if preferred and "category" in df.columns:
        interest_mask = df["category"].isin(preferred)
        # 如果过滤后太少（<5），保留所有
        if interest_mask.sum() >= 5:
            df = df[interest_mask].copy()
            print(f"  [Pref] Interest filter: {len(status_df)} -> {len(df)} POIs")

    # solo quiet preference: 排除 High crowd
    if user_pref.party_profile.get("prefer_quiet", False):
        quiet_mask = df["crowd_level_absolute"] != "High"
        if quiet_mask.sum() >= 3:
            df = df[quiet_mask].copy()
            print(f"  [Pref] Quiet filter (solo): excluded High crowd POIs")

    return df


# ==================== 主流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eligible_only", action="store_true")
    ap.add_argument("--min_y_pred", type=float, default=1e-6)

    # 用户偏好参数（建议4）
    ap.add_argument("--travel_party", type=str, default="solo",
                    choices=["solo", "couple", "family", "group"],
                    help="Travel party type: solo/couple/family/group")
    ap.add_argument("--transport", type=str, default="mixed",
                    choices=["public", "driving", "mixed"],
                    help="Transport mode: public/driving/mixed")
    ap.add_argument("--duration", type=str, default="full_day",
                    choices=["half_day", "full_day", "multi_day"],
                    help="Trip duration: half_day/full_day/multi_day")
    ap.add_argument("--interest", type=str, action="append", default=None,
                    help="Interest types (can repeat): natural/cultural/historical/leisure/all")

    args = ap.parse_args()

    interests = args.interest if args.interest else ["all"]
    user_pref = UserPreference(
        travel_party=args.travel_party,
        transport=args.transport,
        duration=args.duration,
        interests=interests,
    )

    print("=" * 60)
    print("Step 6 v4: Crowd Classification + Preference-Aware Recommendation")
    print("=" * 60)
    print(f"\n  User Preferences:")
    print(f"    Party:     {user_pref.travel_party} (crowd_w={user_pref.crowd_weight:.1f}, eco_w={user_pref.eco_weight:.1f})")
    print(f"    Transport: {user_pref.transport} ({user_pref.transport_profile['description']})")
    print(f"    Duration:  {user_pref.duration} (max {user_pref.top_n} POIs/day)")
    print(f"    Interests: {interests}")

    # Save preference config
    with open(OUT_PREF, "w", encoding="utf-8") as f:
        json.dump(user_pref.to_dict(), f, indent=2, ensure_ascii=False)

    if not os.path.exists(PRED_PATH):
        raise FileNotFoundError("Missing step5_predictions.csv")
    if not os.path.exists(METRICS_PATH):
        raise FileNotFoundError("Missing step5_metrics.csv")

    pred = pd.read_csv(PRED_PATH)
    pred["datetime"] = pd.to_datetime(pred.get("datetime", pd.NaT), errors="coerce")
    pred = pred.dropna(subset=["datetime"]).copy()

    key_col = _infer_poi_key_cols(pred)
    pred[key_col] = pred[key_col].astype(str)
    if "poi_name" not in pred.columns:
        pred["poi_name"] = pred[key_col]
    if "city" not in pred.columns:
        pred["city"] = ""
    if "y_true" not in pred.columns:
        pred["y_true"] = np.nan

    # eligibility filter
    if args.eligible_only:
        eligible_keys = load_eligible_keys(pred)
        if eligible_keys is None:
            raise FileNotFoundError("eligible_only but eligible_pois.csv not found")
        before = pred[key_col].nunique()
        pred = pred[pred[key_col].isin(eligible_keys)].copy()
        print(f"\n  Eligible filter: {before} -> {pred[key_col].nunique()} POIs")

    # metrics
    metrics = pd.read_csv(METRICS_PATH)
    metrics_poi = metrics[metrics["group"].astype(str).str.startswith("POI::", na=False)].copy()
    metrics_poi["poi_id"] = metrics_poi["group"].str.replace("^POI::", "", regex=True)
    join_key = "poi_id"
    keep_cols = [c for c in ["R2_test", "RMSE_test", "MAE_test", "status"] if c in metrics_poi.columns]
    metrics_keep = metrics_poi[[join_key] + keep_cols].drop_duplicates(subset=[join_key])

    # sustainability data (for category + eco_score)
    sus_df = load_sustainability()

    # === Thresholds (same as v3) ===
    ytrue_all = pred["y_true"].dropna()
    if len(ytrue_all) < MIN_YTRUE_GLOBAL:
        global_q33_rel = float(ytrue_all.quantile(Q_LOW)) if len(ytrue_all) else np.nan
        global_q67_rel = float(ytrue_all.quantile(Q_HIGH)) if len(ytrue_all) else np.nan
    else:
        global_q33_rel = float(ytrue_all.quantile(Q_LOW))
        global_q67_rel = float(ytrue_all.quantile(Q_HIGH))

    thresh_rows = [{"threshold_type": "relative_global_fallback", "poi_id": "__ALL__",
                    "q33": global_q33_rel, "q67": global_q67_rel}]

    poi_thresh = []
    for poi_key, g in pred.groupby(key_col):
        poi_name = g["poi_name"].dropna().iloc[0] if g["poi_name"].notna().any() else str(poi_key)
        ytrue = g["y_true"].dropna()
        if len(ytrue) >= MIN_YTRUE_FOR_POI_THRESH:
            q33 = float(ytrue.quantile(Q_LOW))
            q67 = float(ytrue.quantile(Q_HIGH))
        else:
            q33, q67 = global_q33_rel, global_q67_rel
        poi_thresh.append({"threshold_type": "relative_within_poi", "poi_id": str(poi_key),
                           "poi_name": poi_name, "q33": q33, "q67": q67})

    thresh_df = pd.DataFrame(thresh_rows + poi_thresh)

    # anchor date
    latest_per_poi = pred.groupby(key_col)["datetime"].max().reset_index(name="latest_dt")
    anchor_date = pd.to_datetime(latest_per_poi["latest_dt"].min())

    # === Build status rows ===
    poi_dim = load_poi_dim()
    status_rows = []
    for poi_key, g in pred.groupby(key_col):
        row = pick_row_at_or_before(g, anchor_date)
        t = thresh_df[(thresh_df["threshold_type"] == "relative_within_poi") &
                      (thresh_df["poi_id"].astype(str) == str(poi_key))]
        if len(t) == 0:
            q33_rel, q67_rel = global_q33_rel, global_q67_rel
        else:
            q33_rel = float(t.iloc[0]["q33"]) if pd.notna(t.iloc[0]["q33"]) else np.nan
            q67_rel = float(t.iloc[0]["q67"]) if pd.notna(t.iloc[0]["q67"]) else np.nan

        yhat_raw = float(row["y_pred"]) if pd.notna(row.get("y_pred", np.nan)) else np.nan
        yhat_eff = yhat_raw if (pd.notna(yhat_raw) and yhat_raw > args.min_y_pred) else np.nan
        lvl_rel = level_from_value(yhat_raw, q33_rel, q67_rel)

        out = {
            "anchor_date": str(anchor_date.date()), "datetime": row["datetime"],
            "poi_id": str(poi_key), "poi_name": row.get("poi_name", str(poi_key)),
            "city": row.get("city", ""),
            "y_pred": yhat_raw, "y_pred_effective": yhat_eff,
            "is_valid_pred": int(pd.notna(yhat_eff)),
            "q33_relative": q33_rel, "q67_relative": q67_rel,
            "crowd_level_relative": lvl_rel,
        }

        # metrics
        hit = metrics_keep[metrics_keep[join_key].astype(str) == str(poi_key)]
        if len(hit) > 0:
            h0 = hit.iloc[0]
            for c in ["R2_test", "MAE_test", "RMSE_test"]:
                if c in hit.columns and pd.notna(h0.get(c)):
                    out[c] = float(h0[c])
            if "status" in hit.columns and pd.notna(h0.get("status")):
                out["model_status"] = str(h0["status"])
        out["confidence"] = confidence_from_r2(out.get("R2_test", np.nan))

        # enrich with poi_dim
        if poi_dim is not None and "poi_id" in poi_dim.columns:
            mhit = poi_dim[poi_dim["poi_id"].astype(str) == str(poi_key)]
            if len(mhit) > 0:
                for col in ["province", "district", "tags", "lat", "lon"]:
                    if col in mhit.columns and col not in out:
                        out[col] = mhit.iloc[0][col]

        # enrich with sustainability (category, eco_score)
        if sus_df is not None and "poi_id" in sus_df.columns:
            shit = sus_df[sus_df["poi_id"].astype(str) == str(poi_key)]
            if len(shit) > 0:
                for col in ["category", "eco_score"]:
                    if col in shit.columns and col not in out:
                        out[col] = shit.iloc[0][col]

        status_rows.append(out)

    status_df = pd.DataFrame(status_rows)

    # === ABS thresholds ===
    yhat_all = status_df["y_pred_effective"].dropna()
    if len(yhat_all) >= 2:
        q33_abs = float(yhat_all.quantile(Q_LOW))
        q67_abs = float(yhat_all.quantile(Q_HIGH))
    else:
        q33_abs, q67_abs = np.nan, np.nan

    status_df["q33_absolute"] = q33_abs
    status_df["q67_absolute"] = q67_abs
    status_df["crowd_level_absolute"] = status_df["y_pred_effective"].apply(
        lambda x: level_from_value(x, q33_abs, q67_abs))
    status_df["recommendation"] = status_df["crowd_level_absolute"].apply(reco_text)

    # === 偏好加权推荐（建议4核心） ===
    valid_df = status_df[status_df["is_valid_pred"] == 1].copy()

    # crowd_norm
    max_crowd = valid_df["y_pred_effective"].max()
    if pd.notna(max_crowd) and max_crowd > 0:
        valid_df["crowd_norm"] = valid_df["y_pred_effective"] / max_crowd
    else:
        valid_df["crowd_norm"] = 0.5

    # eco_score fallback
    if "eco_score" not in valid_df.columns:
        valid_df["eco_score"] = 70.0
    valid_df["eco_score"] = pd.to_numeric(valid_df["eco_score"], errors="coerce").fillna(70.0)

    # 偏好过滤
    filtered_df = filter_by_preference(valid_df, user_pref)

    # 偏好加权得分
    filtered_df["preference_score"] = filtered_df.apply(
        lambda r: compute_preference_score(r, user_pref), axis=1)

    # 排序
    filtered_df = filtered_df.sort_values("preference_score", ascending=False).copy()

    # 添加偏好信息列
    filtered_df["user_party"] = user_pref.travel_party
    filtered_df["user_transport"] = user_pref.transport
    filtered_df["user_duration"] = user_pref.duration
    filtered_df["user_interests"] = ",".join(user_pref.interests)

    # === Save outputs ===
    thresh_df.to_csv(OUT_THRESH, index=False, encoding="utf-8-sig")
    status_df.to_csv(OUT_STATUS, index=False, encoding="utf-8-sig")
    filtered_df.to_csv(OUT_RECO, index=False, encoding="utf-8-sig")

    print(f"\nSaved: {OUT_THRESH}")
    print(f"Saved: {OUT_STATUS}")
    print(f"Saved: {OUT_RECO}")
    print(f"Saved: {OUT_PREF}")

    # === Display recommendations ===
    top_n = user_pref.top_n
    show_cols = [c for c in [
        "poi_name", "city", "category", "y_pred_effective",
        "crowd_level_absolute", "eco_score", "preference_score",
        "confidence", "recommendation"
    ] if c in filtered_df.columns]

    print(f"\n{'='*70}")
    print(f"Top {top_n} Preference-Aware Recommendations")
    print(f"  Party={user_pref.travel_party} | Transport={user_pref.transport} "
          f"| Duration={user_pref.duration} | Interests={interests}")
    print(f"  Weights: Crowd={user_pref.crowd_weight:.0%} / Eco={user_pref.eco_weight:.0%}")
    print(f"{'='*70}")
    print(filtered_df[show_cols].head(top_n * 2).to_string(index=False))


if __name__ == "__main__":
    main()
