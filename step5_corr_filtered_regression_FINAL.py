# step5_corr_filtered_regression.py
# v3.x - Step5: Corr-filtered Ridge regression (NO leakage, lag-only by default)
# + Optional EXOG (weather/holiday) features if you pass --use_exog.
#
# Inputs:
#   result_data/local_features_train_obs.csv
#   result_data/local_features_model_ready.csv
# Outputs:
#   result_data/step5_selected_features.csv
#   result_data/step5_metrics.csv
#   result_data/step5_predictions.csv

from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TRAIN_PATH = os.path.join("result_data", "local_features_train_obs.csv")
READY_PATH = os.path.join("result_data", "local_features_model_ready.csv")

OUT_FEATURES = os.path.join("result_data", "step5_selected_features.csv")
OUT_METRICS = os.path.join("result_data", "step5_metrics.csv")
OUT_PREDS = os.path.join("result_data", "step5_predictions.csv")

TEST_RATIO = 0.2
RIDGE_ALPHA = 1.0
CORR_THRESHOLD = 0.95
MIN_FEATURES = 2
MIN_OBS_ROWS_PER_POI = 30
PRED_CLIP_LOW = 0.0

R2_BAD = 0.0
R2_WEAK = 0.3


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def time_split(df: pd.DataFrame, test_ratio: float):
    df = df.sort_values("datetime").reset_index(drop=True)
    n = len(df)
    cut = int(np.floor(n * (1 - test_ratio)))
    train = df.iloc[:cut].copy()
    test = df.iloc[cut:].copy()
    return train, test


def candidate_features(df: pd.DataFrame, use_exog: bool) -> list[str]:
    # lag-only (default)
    allowed_prefixes = [
        "crowd_index_lag_",
        "global_crowd_median_lag_",
        "local_minus_global_median_lag_",
    ]
    feats = []
    for c in df.columns:
        if any(c.startswith(p) for p in allowed_prefixes):
            feats.append(c)

    if use_exog:
        # same-day exogenous features (holiday known; weather can be "forecast")
        exog_cols = [
            # calendar
            "is_weekend", "is_holiday", "is_holiday_window", "is_adjusted_workday",
            "dow", "month",
            "dow_sin", "dow_cos", "month_sin", "month_cos",
            # weather
            "temp_mean", "temp_max", "temp_min",
            "precip_sum", "wind_max",
        ]
        for c in exog_cols:
            if c in df.columns:
                feats.append(c)

    return sorted(set(feats))


def corr_filter(df_train: pd.DataFrame, features: list[str], threshold: float, min_keep: int) -> list[str]:
    if len(features) <= min_keep:
        return features
    X = df_train[features].copy()
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    to_drop = set()
    for col in upper.columns:
        if any(upper[col] > threshold):
            # drop the column with higher average correlation
            to_drop.add(col)

    kept = [f for f in features if f not in to_drop]
    if len(kept) < min_keep:
        kept = features[:min_keep]
    return kept


def fit_eval_predict(train_df: pd.DataFrame, ready_df: pd.DataFrame, features: list[str], alpha: float, test_ratio: float):
    # drop NaNs in features
    train_df = train_df.dropna(subset=features + ["y_true"]).copy()
    ready_df = ready_df.dropna(subset=features).copy()

    tr, te = time_split(train_df, test_ratio)
    X_tr, y_tr = tr[features].values, tr["y_true"].values
    X_te, y_te = te[features].values, te["y_true"].values

    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_tr, y_tr)

    yhat_tr = model.predict(X_tr)
    yhat_te = model.predict(X_te)

    metrics = {
        "n_rows": len(train_df),
        "n_train": len(tr),
        "n_test": len(te),
        "n_features_before": len(features),
        "n_features_after": len(features),
        "features_after": "|".join(features),
        "MAE_test": float(mean_absolute_error(y_te, yhat_te)),
        "RMSE_test": rmse(y_te, yhat_te),
        "R2_test": float(r2_score(y_te, yhat_te)),
        "MAE_train": float(mean_absolute_error(y_tr, yhat_tr)),
        "RMSE_train": rmse(y_tr, yhat_tr),
        "R2_train": float(r2_score(y_tr, yhat_tr)),
    }

    # predict on ready
    yhat_ready = model.predict(ready_df[features].values)
    yhat_ready = np.clip(yhat_ready, PRED_CLIP_LOW, None)
    return metrics, yhat_ready


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", type=str, default=TRAIN_PATH)
    ap.add_argument("--ready_path", type=str, default=READY_PATH)
    ap.add_argument("--use_exog", action="store_true", help="Include simulated weather/holiday features if present.")
    ap.add_argument("--test_ratio", type=float, default=TEST_RATIO)
    ap.add_argument("--alpha", type=float, default=RIDGE_ALPHA)
    ap.add_argument("--corr_threshold", type=float, default=CORR_THRESHOLD)
    ap.add_argument("--min_obs_rows_per_poi", type=int, default=MIN_OBS_ROWS_PER_POI)
    args = ap.parse_args()

    if not os.path.exists(args.train_path) or not os.path.exists(args.ready_path):
        raise FileNotFoundError("Missing Step2 outputs. Run step2_local.py first.")

    train_all = pd.read_csv(args.train_path)
    ready_all = pd.read_csv(args.ready_path)

    train_all["datetime"] = pd.to_datetime(train_all["datetime"], errors="coerce")
    ready_all["datetime"] = pd.to_datetime(ready_all["datetime"], errors="coerce")

    # Candidate feature set (depends on columns exist)
    feats0 = candidate_features(train_all, use_exog=bool(args.use_exog))
    if len(feats0) < MIN_FEATURES:
        raise ValueError(f"Too few features. Found={len(feats0)}. Check Step2 output columns.")

    # Corr filter on pooled training
    feats = corr_filter(train_all, feats0, threshold=float(args.corr_threshold), min_keep=MIN_FEATURES)

    # Pooled ALL-POIS model (always)
    pooled_metrics, pooled_pred = fit_eval_predict(
        train_all, ready_all, feats, alpha=float(args.alpha), test_ratio=float(args.test_ratio)
    )
    pooled_metrics.update({
        "group": "ALL_POIS_LAG_ONLY" if not args.use_exog else "ALL_POIS_LAG_EXOG",
        "status": "ok",
        "ridge_alpha": float(args.alpha),
        "corr_threshold": float(args.corr_threshold),
    })

    metrics_rows = [pooled_metrics]

    # Build predictions df
    preds = ready_all[["datetime", "poi_id", "poi_name", "city"]].copy()
    preds["y_pred"] = pooled_pred
    preds["model_source"] = pooled_metrics["group"]
    # y_true might exist in ready (observed)
    if "y_true" in ready_all.columns:
        preds["y_true"] = ready_all["y_true"].values
    else:
        preds["y_true"] = np.nan

    # Per-POI models if enough rows, else fallback
    for poi_id, g in train_all.groupby("poi_id"):
        g = g.sort_values("datetime").copy()
        if len(g) < int(args.min_obs_rows_per_poi):
            # fallback row in metrics
            metrics_rows.append({
                "group": f"POI::{poi_id}",
                "status": "fallback_all_pois",
                "n_rows": int(len(g)),
                "n_train": np.nan,
                "n_test": np.nan,
                "n_features_before": np.nan,
                "n_features_after": len(feats),
                "features_after": "|".join(feats),
                "MAE_test": pooled_metrics["MAE_test"],
                "RMSE_test": pooled_metrics["RMSE_test"],
                "R2_test": pooled_metrics["R2_test"],
                "MAE_train": pooled_metrics["MAE_train"],
                "RMSE_train": pooled_metrics["RMSE_train"],
                "R2_train": pooled_metrics["R2_train"],
                "ridge_alpha": np.nan,
                "corr_threshold": np.nan,
                "fallback_from": pooled_metrics["group"],
                "eval_source": "pooled_model_metrics",
            })
            # label preds
            mask = preds["poi_id"].astype(str).eq(str(poi_id))
            preds.loc[mask, "model_source"] = "fallback_all_pois"
            continue

        # fit POI model
        g_ready = ready_all[ready_all["poi_id"].astype(str).eq(str(poi_id))].copy()
        if len(g_ready) == 0:
            continue
        m, yhat_ready = fit_eval_predict(g, g_ready, feats, alpha=float(args.alpha), test_ratio=float(args.test_ratio))
        m.update({
            "group": f"POI::{poi_id}",
            "status": "ok",
            "ridge_alpha": float(args.alpha),
            "corr_threshold": float(args.corr_threshold),
        })
        metrics_rows.append(m)

        # write predictions
        mask = preds["poi_id"].astype(str).eq(str(poi_id))
        preds.loc[mask, "y_pred"] = yhat_ready
        preds.loc[mask, "model_source"] = "poi_model"

    # Save
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUT_METRICS, index=False, encoding="utf-8-sig")

    sel = pd.DataFrame([{"selected_features": "|".join(feats)}])
    sel.to_csv(OUT_FEATURES, index=False, encoding="utf-8-sig")

    preds.to_csv(OUT_PREDS, index=False, encoding="utf-8-sig")

    print(f"[Step5] use_exog={bool(args.use_exog)}")
    print(f"Saved metrics: {OUT_METRICS}")
    print(f"Saved selected features: {OUT_FEATURES}")
    print(f"Saved predictions: {OUT_PREDS}")
    print(f"[Step5] Predictions rows: {len(preds):,} | POIs: {preds['poi_id'].nunique()}")

if __name__ == "__main__":
    main()
