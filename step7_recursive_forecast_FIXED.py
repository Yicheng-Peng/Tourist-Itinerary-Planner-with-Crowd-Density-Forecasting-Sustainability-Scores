"""
Step 7: 递归预测与智能行程推荐 - 强力修复版
修改：
1. 使用Ridge预测作为0值POI的fallback
2. 优化1：平滑预测增长
3. 优化2：增强周末效应
4. 集成用户偏好（preference patch applied）
"""

import pickle
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ==================== 配置 ====================
DATA_DIR = Path('result_data')
MODEL_DIR = Path('models')
OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

# 优化参数
MAX_DAILY_GROWTH = 1.30
WEEKEND_BOOST = 1.20
MIN_PREDICTION = 0.01

# ==================== 偏好配置 ====================
INTEREST_CATEGORY_MAP = {
    "natural": ["自然保护区", "森林公园", "国家公园", "山岳", "海滨", "湖泊",
                "海滩", "湿地", "植物园", "动物园", "公园", "园林"],
    "cultural": ["博物馆", "纪念馆", "美术馆", "展览馆", "寺庙",
                 "古迹", "历史", "遗址", "故居"],
    "historical": ["古镇", "古城", "古街", "街区"],
    "leisure": ["游乐", "乐园", "主题公园", "影视城", "商业", "购物", "商场"],
    "all": [],
}

PARTY_CROWD_WEIGHTS = {
    "solo": 0.7, "couple": 0.6, "family": 0.5, "group": 0.5
}

DURATION_MAX_POIS = {
    "half_day": 2, "full_day": 4, "multi_day": 5
}

# ==================== LSTM模型定义 ====================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out.squeeze()

class LSTMModelOptimized(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModelOptimized, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc1 = nn.Linear(hidden_size, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]

        out = self.fc1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout1(out)

        out = self.fc2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout2(out)

        out = self.fc3(out)
        return out.squeeze()

# ==================== 模型加载 ====================
def load_lstm_model():
    """加载LSTM模型"""

    optimized_model_path = MODEL_DIR / 'lstm_model_optimized.pth'
    optimized_results_path = MODEL_DIR / 'lstm_results_optimized.pkl'
    optimized_scaler_path = MODEL_DIR / 'lstm_scaler_optimized.pkl'

    if optimized_model_path.exists() and optimized_results_path.exists():
        try:
            print("✔ 找到优化版LSTM模型，正在加载...")

            with open(optimized_results_path, 'rb') as f:
                results = pickle.load(f)

            feature_cols = results['feature_cols']

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = LSTMModelOptimized(
                input_size=len(feature_cols),
                hidden_size=64,
                num_layers=2,
                dropout=0.2
            ).to(device)

            model.load_state_dict(torch.load(optimized_model_path, map_location=device))
            model.eval()

            with open(optimized_scaler_path, 'rb') as f:
                scaler = pickle.load(f)

            print("✔ 优化版LSTM模型加载成功")
            return model, scaler, feature_cols, device

        except Exception as e:
            print(f"⚠️ 优化版模型加载失败: {e}")
            print("  正在尝试加载标准版模型...")

    try:
        with open(MODEL_DIR / 'lstm_results.pkl', 'rb') as f:
            results = pickle.load(f)

        feature_cols = results['feature_cols']

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = LSTMModel(
            input_size=len(feature_cols),
            hidden_size=64,
            num_layers=2
        ).to(device)

        model.load_state_dict(torch.load(MODEL_DIR / 'lstm_model.pth', map_location=device))
        model.eval()

        with open(MODEL_DIR / 'lstm_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)

        print("✔ 标准版LSTM模型加载成功")
        return model, scaler, feature_cols, device

    except Exception as e:
        print(f"⚠️ 模型加载失败: {e}")
        return None, None, None, None

def load_ridge_predictions():
    """加载Ridge模型预测结果"""
    try:
        predictions = pd.read_csv(DATA_DIR / 'step5_predictions.csv')
        predictions['datetime'] = pd.to_datetime(predictions['datetime'])
        print("✔ Loaded Ridge predictions as fallback")
        return predictions
    except Exception as e:
        print(f"⚠️ No Ridge fallback available: {e}")
        return None

# ==================== 时间特征生成器 ====================
def generate_time_features(date, exog_df=None, city=None):
    features = {}

    features['dow'] = date.dayofweek
    features['month'] = date.month
    features['is_weekend'] = int(date.dayofweek >= 5)

    features['dow_sin'] = np.sin(2 * np.pi * features['dow'] / 7.0)
    features['dow_cos'] = np.cos(2 * np.pi * features['dow'] / 7.0)
    features['month_sin'] = np.sin(2 * np.pi * (features['month'] - 1) / 12.0)
    features['month_cos'] = np.cos(2 * np.pi * (features['month'] - 1) / 12.0)

    if exog_df is not None and city is not None:
        date_str = date.strftime('%Y-%m-%d')
        exog_row = exog_df[(exog_df['date'] == date_str) & (exog_df['city'] == city)]

        if len(exog_row) > 0:
            exog_row = exog_row.iloc[0]
            for col in ['is_holiday', 'is_holiday_window', 'is_adjusted_workday',
                       'temp_mean', 'temp_max', 'temp_min', 'precip_sum', 'wind_max']:
                if col in exog_row:
                    features[col] = exog_row[col]
        else:
            features['is_holiday'] = 0
            features['is_holiday_window'] = 0
            features['is_adjusted_workday'] = 0

    return features

def update_features_with_time(features_dict, date, exog_df=None, city=None):
    time_features = generate_time_features(date, exog_df, city)

    for key, value in time_features.items():
        if key in features_dict:
            features_dict[key] = value

    return features_dict

# ==================== LSTM递归预测（强力修复版） ====================
def lstm_forecast_recursive(model, scaler, feature_cols, device, train_df, poi_id,
                            start_date, days=7, exog_df=None,
                            ridge_fallback=None,
                            enable_growth_limit=True, enable_weekend_boost=True):
    """
    LSTM递归预测 - 使用Ridge作为0值fallback
    """

    poi_data = train_df[train_df['poi_id'] == poi_id].sort_values('datetime')

    if len(poi_data) == 0:
        return None

    # 获取POI信息
    last_row = poi_data.iloc[-1]
    poi_name = last_row.get('poi_name', poi_id)
    city = last_row.get('city', '')

    # 🆕 获取Ridge fallback基准值
    fallback_value = 0.15  # 默认fallback
    if ridge_fallback is not None:
        ridge_poi = ridge_fallback[ridge_fallback['poi_id'] == poi_id]
        if len(ridge_poi) > 0:
            fallback_value = ridge_poi['y_pred'].mean()
            if fallback_value <= 0 or pd.isna(fallback_value):
                fallback_value = 0.15

    # 初始化特征
    current_features = {}
    for col in feature_cols:
        if col in last_row.index:
            val = last_row[col]
            current_features[col] = val if pd.notna(val) else 0.0
        else:
            current_features[col] = 0.0

    # 🆕 确保初始lag特征有值
    if current_features.get('crowd_index_lag_1', 0) <= 0:
        current_features['crowd_index_lag_1'] = fallback_value
    if current_features.get('crowd_index_lag_7', 0) <= 0:
        current_features['crowd_index_lag_7'] = fallback_value

    predictions = []
    used_fallback = False

    for i in range(days):
        future_date = start_date + timedelta(days=i)

        # 1️⃣ 更新时间特征
        current_features = update_features_with_time(
            current_features, future_date, exog_df, city
        )

        # 2️⃣ 构建特征向量
        feature_vector = np.array([current_features.get(col, 0.0) for col in feature_cols],
                                   dtype=np.float32)

        # 3️⃣ 标准化
        X_scaled = scaler.transform(feature_vector.reshape(1, -1))
        X_tensor = torch.FloatTensor(X_scaled).unsqueeze(1).to(device)

        # 4️⃣ 预测
        with torch.no_grad():
            y_pred = model(X_tensor).item()

        # 🆕 强力0值修复：使用Ridge fallback
        if y_pred <= 0.001:  # 几乎为0
            y_pred = fallback_value * np.random.uniform(0.9, 1.1)
            used_fallback = True
        else:
            y_pred = max(MIN_PREDICTION, y_pred)

        # 🔧 优化1：平滑增长
        if enable_growth_limit and i > 0:
            prev_pred = predictions[-1]['y_pred']
            if prev_pred > 0:
                max_increase = prev_pred * MAX_DAILY_GROWTH
                if y_pred > max_increase:
                    y_pred = max_increase

        # 🔧 优化2：周末加成
        if enable_weekend_boost and future_date.dayofweek >= 5:
            y_pred *= WEEKEND_BOOST

        predictions.append({
            'poi_id': poi_id,
            'poi_name': poi_name,
            'city': city,
            'datetime': future_date,
            'y_pred': y_pred,
            'model_source': 'lstm_recursive' + ('_with_fallback' if used_fallback else ''),
            'dow': future_date.dayofweek,
            'is_weekend': int(future_date.dayofweek >= 5)
        })

        # 5️⃣ 更新lag特征
        if 'crowd_index_lag_7' in current_features:
            if 'crowd_index_lag_1' in current_features:
                current_features['crowd_index_lag_7'] = current_features['crowd_index_lag_1']

        if 'crowd_index_lag_1' in current_features:
            current_features['crowd_index_lag_1'] = y_pred

        if 'local_minus_global_median_lag_1' in current_features:
            global_median = current_features.get('global_crowd_median_lag_1', y_pred * 0.8)
            current_features['local_minus_global_median_lag_1'] = y_pred - global_median

    if used_fallback:
        print(f"  ℹ️  [{poi_name}] Used Ridge fallback (base={fallback_value:.3f})")

    return pd.DataFrame(predictions)

# ==================== Ridge预测 ====================
def simple_forecast_fixed(base_predictions, start_date, days=7, exog_df=None):
    base_predictions = base_predictions[base_predictions['y_pred'] > 0]

    if len(base_predictions) == 0:
        return None

    latest = base_predictions.sort_values('datetime').groupby('poi_id').tail(1)

    future_dates = pd.date_range(start=start_date, periods=days, freq='D')

    future_rows = []
    for _, row in latest.iterrows():
        poi_id = row['poi_id']
        base_pred = row['y_pred']
        city = row.get('city', '')

        for future_date in future_dates:
            dow = future_date.dayofweek
            weekend_factor = 1.15 if dow >= 5 else 1.0

            holiday_factor = 1.0
            if exog_df is not None and city:
                date_str = future_date.strftime('%Y-%m-%d')
                exog_row = exog_df[(exog_df['date'] == date_str) & (exog_df['city'] == city)]
                if len(exog_row) > 0 and exog_row.iloc[0].get('is_holiday', 0) == 1:
                    holiday_factor = 1.3

            noise_factor = np.random.normal(1.0, 0.05)

            adjusted_pred = base_pred * weekend_factor * holiday_factor * noise_factor
            adjusted_pred = max(0.01, adjusted_pred)

            future_rows.append({
                'poi_id': poi_id,
                'poi_name': row.get('poi_name', poi_id),
                'city': city,
                'datetime': future_date,
                'y_pred': adjusted_pred,
                'model_source': 'ridge_extended',
                'dow': dow,
                'is_weekend': int(dow >= 5)
            })

    return pd.DataFrame(future_rows)

# ==================== 推荐系统（偏好感知版） ====================
def generate_recommendations(forecast_df, sustainability_df=None, top_n=10,
                             travel_party="solo", transport="mixed",
                             duration="full_day", interests=None):
    """
    偏好感知推荐（集成 preference patch）
    """
    interests = interests or ["all"]
    crowd_w = PARTY_CROWD_WEIGHTS.get(travel_party, 0.6)
    eco_w = 1.0 - crowd_w
    max_pois = min(top_n, DURATION_MAX_POIS.get(duration, 4))

    # 获取偏好类别
    preferred_cats = set()
    for interest in interests:
        if interest in INTEREST_CATEGORY_MAP:
            preferred_cats.update(INTEREST_CATEGORY_MAP[interest])

    daily_recs = {}

    for date in sorted(forecast_df['datetime'].unique()):
        group = forecast_df[forecast_df['datetime'] == date].copy()

        # merge sustainability
        if sustainability_df is not None and 'poi_id' in sustainability_df.columns:
            sus_cols = ['poi_id'] + [c for c in ['eco_score', 'category', 'poi_name']
                                     if c in sustainability_df.columns]
            group = group.merge(
                sustainability_df[sus_cols].drop_duplicates('poi_id'),
                on='poi_id', how='left', suffixes=('', '_sus')
            )
            if 'eco_score' not in group.columns:
                group['eco_score'] = 70
            group['eco_score'] = pd.to_numeric(group['eco_score'], errors='coerce').fillna(70)

            if 'poi_name_sus' in group.columns:
                group['poi_name'] = group['poi_name'].fillna(group['poi_name_sus'])

        else:
            group['eco_score'] = 70
            group['category'] = 'Unknown'

        # 兴趣过滤
        if preferred_cats and 'category' in group.columns:
            interest_mask = group['category'].isin(preferred_cats)
            if interest_mask.sum() >= 3:
                group = group[interest_mask].copy()

        # 计算偏好得分
        if group['y_pred'].max() > 0:
            group['crowd_norm'] = group['y_pred'] / group['y_pred'].max()
        else:
            group['crowd_norm'] = 0.5

        group['eco_norm'] = group['eco_score'] / 100.0

        # 类别加权
        def cat_boost(cat):
            if pd.isna(cat):
                return 1.0
            if preferred_cats and str(cat) in preferred_cats:
                return 1.3
            return 1.0

        group['cat_boost'] = group.get('category', pd.Series('Unknown')).apply(cat_boost)

        # 偏好加权得分
        group['preference_score'] = (
            crowd_w * (1 - group['crowd_norm']) +
            eco_w * group['eco_norm'] * group['cat_boost']
        ).clip(upper=1.0)

        # 兼容旧版 overall_score
        group['overall_score'] = group['preference_score']

        group = group.sort_values('preference_score', ascending=False)
        recs = group.head(max_pois).copy()
        recs['rank'] = range(1, len(recs) + 1)
        daily_recs[date] = recs

    return daily_recs

def print_recommendations(daily_recs, max_days=3):
    print("\n" + "="*70)
    print("📅 Smart Itinerary Recommendations")
    print("="*70)

    for date, recs in sorted(daily_recs.items())[:max_days]:
        dow_name = ['Monday', 'Tuesday', 'Wednesday', 'Thursday',
                    'Friday', 'Saturday', 'Sunday'][date.dayofweek]

        print(f"\n🗓  {date.strftime('%Y-%m-%d')} ({dow_name})")
        print("-" * 70)

        for _, row in recs.head(5).iterrows():
            rank = row['rank']
            poi_name = row['poi_name']
            city = row.get('city', 'N/A')
            crowd = row['y_pred']

            if 'eco_score' in row and pd.notna(row['eco_score']):
                eco = row['eco_score']
                score = row['overall_score']
                print(f"  {rank}. {poi_name} ({city})")
                print(f"     Crowd: {crowd:.3f} | Eco: {eco:.0f}/100 | Score: {score:.3f}")
            else:
                print(f"  {rank}. {poi_name} ({city}) - Crowd: {crowd:.3f}")

        if 'eco_score' in recs.columns:
            avg_eco = recs['eco_score'].mean()
            print(f"\n  📊 Average Eco Score: {avg_eco:.1f}/100")

    print("\n" + "="*70)

# ==================== 主流程 ====================
def main(start_date='2026-02-10', days=7, use_lstm=False,
         enable_growth_limit=True, enable_weekend_boost=True,
         travel_party='solo', transport='mixed', duration='full_day', interests=None):
    print("="*70)
    print("Step 7: Recursive Forecasting (FIXED - Ridge Fallback + Preferences)")
    print("="*70)

    if enable_growth_limit or enable_weekend_boost:
        print("\n🆕 Optimizations Enabled:")
        if enable_growth_limit:
            print(f"  ✔ Growth Limit: Max {(MAX_DAILY_GROWTH-1)*100:.0f}% per day")
        if enable_weekend_boost:
            print(f"  ✔ Weekend Boost: +{(WEEKEND_BOOST-1)*100:.0f}% on weekends")
        print(f"  ✔ Zero-Value Protection: Using Ridge fallback")

    print(f"\n🎯 User Preferences:")
    print(f"  Travel Party: {travel_party}")
    print(f"  Transport: {transport}")
    print(f"  Duration: {duration}")
    print(f"  Interests: {interests or ['all']}")

    start_date = pd.Timestamp(start_date)

    # 1. 加载POI列表
    print("\n[1/6] Loading POI list...")
    try:
        eligible = pd.read_csv(DATA_DIR / 'eligible_pois.csv')
        poi_list = eligible['poi_id'].tolist()
        print(f"✔ Loaded {len(poi_list)} eligible POIs")
    except:
        poi_list = None

    # 2. 加载Ridge fallback
    print("\n[2/6] Loading Ridge fallback...")
    ridge_fallback = load_ridge_predictions()

    # 3. 加载外部特征
    print("\n[3/6] Loading external features...")
    try:
        exog_df = pd.read_csv(DATA_DIR / 'exog_daily_city.csv')
        exog_df['date'] = pd.to_datetime(exog_df['date']).dt.strftime('%Y-%m-%d')
        print(f"✔ Loaded external features: {len(exog_df):,} rows")
    except:
        exog_df = None

    # 4. 生成预测
    print(f"\n[4/6] Generating forecasts...")
    print(f"  Period: {start_date.date()} to {(start_date + timedelta(days=days-1)).date()}")
    print(f"  Method: {'LSTM with Ridge fallback' if use_lstm else 'Ridge'}")

    forecast_df = None

    if use_lstm:
        model, scaler, feature_cols, device = load_lstm_model()
        if model is not None:
            try:
                train_df = pd.read_csv(DATA_DIR / 'local_features_train_obs.csv')
                train_df['datetime'] = pd.to_datetime(train_df['datetime'])

                if poi_list:
                    train_df = train_df[train_df['poi_id'].isin(poi_list)]

                all_forecasts = []
                total_pois = len(poi_list) if poi_list else min(50, train_df['poi_id'].nunique())
                print(f"\n  Forecasting {total_pois} POIs with recursive update...")

                poi_subset = poi_list if poi_list else train_df['poi_id'].unique()[:total_pois]

                for i, poi_id in enumerate(poi_subset, 1):
                    poi_forecast = lstm_forecast_recursive(
                        model, scaler, feature_cols, device, train_df, poi_id,
                        start_date, days, exog_df,
                        ridge_fallback=ridge_fallback,
                        enable_growth_limit=enable_growth_limit,
                        enable_weekend_boost=enable_weekend_boost
                    )
                    if poi_forecast is not None:
                        all_forecasts.append(poi_forecast)

                    if i % 10 == 0:
                        print(f"  [{i}/{total_pois}] completed")

                if all_forecasts:
                    forecast_df = pd.concat(all_forecasts, ignore_index=True)
                    print(f"\n✔ Generated {len(forecast_df):,} predictions with LSTM")

                    # 统计fallback使用情况
                    fallback_count = forecast_df['model_source'].str.contains('fallback').sum()
                    if fallback_count > 0:
                        print(f"  ℹ️  Used Ridge fallback for {fallback_count}/{len(forecast_df)} predictions ({fallback_count/len(forecast_df)*100:.1f}%)")

                    sample_poi = forecast_df.groupby('poi_id').first().iloc[0]
                    print(f"  Sample POI range: "
                          f"{forecast_df[forecast_df['poi_id']==sample_poi.name]['y_pred'].min():.3f} - "
                          f"{forecast_df[forecast_df['poi_id']==sample_poi.name]['y_pred'].max():.3f}")
            except Exception as e:
                print(f"  ⚠️ LSTM forecast failed: {e}")
                import traceback
                traceback.print_exc()

    if forecast_df is None:
        print("  Using Ridge predictions...")
        if ridge_fallback is not None:
            if poi_list:
                ridge_fallback = ridge_fallback[ridge_fallback['poi_id'].isin(poi_list)]

            forecast_df = simple_forecast_fixed(ridge_fallback, start_date, days, exog_df)
            if forecast_df is not None:
                print(f"✔ Generated {len(forecast_df):,} predictions with Ridge")

    if forecast_df is None:
        print("✗ Failed to generate forecasts")
        return

    # 5. 加载sustainability
    print("\n[5/6] Loading sustainability scores...")
    try:
        sustainability = pd.read_csv(DATA_DIR / 'pois_with_sustainability.csv')
        print(f"✔ Loaded eco scores for {len(sustainability)} POIs")
    except:
        sustainability = None

    # 6. 生成推荐（偏好感知版）
    print("\n[6/6] Generating preference-aware recommendations...")
    daily_recs = generate_recommendations(
        forecast_df, sustainability, top_n=10,
        travel_party=travel_party,
        transport=transport,
        duration=duration,
        interests=interests or ['all']
    )

    # 保存结果
    output_file = OUTPUT_DIR / f'forecast_{start_date.strftime("%Y-%m-%d")}.csv'
    forecast_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n✔ Forecasts saved to: {output_file}")

    all_recs = pd.concat([df.assign(date=date) for date, df in daily_recs.items()])
    recs_file = OUTPUT_DIR / f'recommendations_{start_date.strftime("%Y-%m-%d")}.csv'
    all_recs.to_csv(recs_file, index=False, encoding='utf-8-sig')
    print(f"✔ Recommendations saved to: {recs_file}")

    # 打印推荐
    print_recommendations(daily_recs)

    # 统计时间变化
    print("\n" + "="*70)
    print("📈 Prediction Variability Analysis")
    print("="*70)

    for poi_id in forecast_df['poi_id'].unique()[:3]:
        poi_preds = forecast_df[forecast_df['poi_id'] == poi_id].sort_values('datetime')
        poi_name = poi_preds.iloc[0]['poi_name']
        print(f"\n{poi_name}:")
        for _, row in poi_preds.iterrows():
            dow = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][row['dow']]
            weekend_marker = " 🎉" if row['is_weekend'] else ""
            print(f"  {row['datetime'].strftime('%Y-%m-%d')} ({dow}): {row['y_pred']:.3f}{weekend_marker}")

    print("\n✅ Step 7 completed successfully!")

    return forecast_df, daily_recs

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--start_date', type=str, default='2026-02-10')
    parser.add_argument('--days', type=int, default=7)
    parser.add_argument('--use_lstm', action='store_true')
    parser.add_argument('--disable_growth_limit', action='store_true')
    parser.add_argument('--disable_weekend_boost', action='store_true')
    parser.add_argument('--travel_party', type=str, default='solo',
                        choices=['solo', 'couple', 'family', 'group'])
    parser.add_argument('--transport', type=str, default='mixed',
                        choices=['public', 'driving', 'mixed'])
    parser.add_argument('--duration', type=str, default='full_day',
                        choices=['half_day', 'full_day', 'multi_day'])
    parser.add_argument('--interest', type=str, action='append', default=None)
    args = parser.parse_args()

    main(args.start_date, args.days, args.use_lstm,
         enable_growth_limit=not args.disable_growth_limit,
         enable_weekend_boost=not args.disable_weekend_boost,
         travel_party=args.travel_party,
         transport=args.transport,
         duration=args.duration,
         interests=args.interest or ['all'])