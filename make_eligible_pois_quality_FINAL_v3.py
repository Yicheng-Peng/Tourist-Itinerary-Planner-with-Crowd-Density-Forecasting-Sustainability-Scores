# make_eligible_pois_quality_FINAL_v3.py
# v3: target_n selection + optional preference for nonzero latest prediction
#
# Inputs:
#   result_data/step5_metrics.csv
#   result_data/step5_predictions.csv (optional; used to prefer nonzero y_pred if --prefer_nonzero_latest)
#
# Output:
#   result_data/eligible_pois.csv

from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd

METRICS_PATH = os.path.join("result_data", "step5_metrics.csv")
PRED_PATH = os.path.join("result_data", "step5_predictions.csv")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_rows", type=int, default=15)
    ap.add_argument("--min_r2", type=float, default=0.0)
    ap.add_argument("--include_fallback", action="store_true",
                    help="Allow fallback models (ALL_POIS) to be counted if your Step5 marks them.")
    ap.add_argument("--exclude_fallback", action="store_true")
    ap.add_argument("--target_n", type=int, default=15)
    ap.add_argument("--out", type=str, default=os.path.join("result_data", "eligible_pois.csv"))
    ap.add_argument("--prefer_nonzero_latest", action="store_true",
                    help="Prefer POIs whose latest y_pred > min_y_pred (two-pass selection).")
    ap.add_argument("--min_y_pred", type=float, default=1e-6)
    args = ap.parse_args()

    if not os.path.exists(METRICS_PATH):
        raise FileNotFoundError("Missing step5_metrics.csv. Run Step5 first.")

    m = pd.read_csv(METRICS_PATH)
    if "group" not in m.columns:
        raise ValueError("step5_metrics.csv missing 'group' column.")
    m = m[m["group"].astype(str).str.startswith("POI::", na=False)].copy()
    m["poi_id"] = m["group"].astype(str).str.replace("^POI::", "", regex=True)

    # Some Step5 versions have these columns; handle gracefully
    if "n_rows" not in m.columns:
        # try to infer from train size columns
        for cand in ["n_obs", "n_train", "n"]:
            if cand in m.columns:
                m["n_rows"] = m[cand]
                break
    if "n_rows" not in m.columns:
        m["n_rows"] = np.nan

    # model source
    if "model_source" not in m.columns:
        # Try status column
        if "status" in m.columns:
            m["model_source"] = m["status"].astype(str)
        else:
            m["model_source"] = "poi_model"

    # Filter by quality
    mm = m.copy()
    mm["R2_test"] = pd.to_numeric(mm.get("R2_test", np.nan), errors="coerce")
    mm["n_rows"] = pd.to_numeric(mm.get("n_rows", np.nan), errors="coerce")

    mm = mm[(mm["n_rows"].fillna(0) >= args.min_rows) & (mm["R2_test"].fillna(-999) >= args.min_r2)].copy()

    if args.exclude_fallback:
        mm = mm[~mm["model_source"].astype(str).str.contains("fallback|ALL_POIS", case=False, na=False)].copy()
    if not args.include_fallback:
        # Default behaviour: keep poi_model first; fallback can still be picked if needed later
        pass

    if mm.empty:
        raise ValueError("No POIs pass the current min_rows/min_r2 filters. Loosen thresholds.")

    # Score: encourage more data + better fit
    mm["score"] = (mm["R2_test"].clip(lower=-1, upper=1) + 1.0) * np.log1p(mm["n_rows"].fillna(0))
    mm = mm.sort_values("score", ascending=False).copy()

    # Optional preference: latest y_pred > min_y_pred
    nonzero_set = None
    if args.prefer_nonzero_latest and os.path.exists(PRED_PATH):
        pred = pd.read_csv(PRED_PATH)
        key_col = "poi_id" if "poi_id" in pred.columns else ("poi_key" if "poi_key" in pred.columns else None)
        if key_col is not None and "y_pred" in pred.columns and "datetime" in pred.columns:
            pred["datetime"] = pd.to_datetime(pred["datetime"], errors="coerce")
            pred = pred.dropna(subset=["datetime"]).copy()
            pred[key_col] = pred[key_col].astype(str)
            pred["y_pred"] = pd.to_numeric(pred["y_pred"], errors="coerce")
            last = pred.sort_values("datetime").groupby(key_col).tail(1)
            nonzero_set = set(last[last["y_pred"] > float(args.min_y_pred)][key_col].astype(str).tolist())

    selected = []
    used = set()

    def pick_from(df: pd.DataFrame):
        nonlocal selected, used
        for _, r in df.iterrows():
            pid = str(r["poi_id"])
            if pid in used:
                continue
            selected.append(r)
            used.add(pid)
            if len(selected) >= args.target_n:
                break

    if nonzero_set is not None:
        # pass1: prefer nonzero
        pick_from(mm[mm["poi_id"].astype(str).isin(nonzero_set)])
        # pass2: fill remaining
        if len(selected) < args.target_n:
            pick_from(mm)

    else:
        pick_from(mm)

    out = pd.DataFrame(selected)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"Saved: {args.out}")
    print(f"Qualified POIs: {len(out)} (min_rows={args.min_rows}, min_r2={args.min_r2})")
    print("Top 10 by score:")
    show = [c for c in ["poi_id", "model_source", "n_rows", "R2_test", "score"] if c in out.columns]
    print(out[show].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
