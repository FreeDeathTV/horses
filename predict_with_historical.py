"""
Predict Top-3 probabilities using the historical-trained model.

⚠️  DATA LEAKAGE WARNING  ⚠️
============================
This script supports TWO prediction modes matching the training modes:

1. PURE mode (default): Uses model trained WITHOUT market/odds features.
   At inference, NO SP-derived features are created.
   This is the REAL model for finding edge vs the market.

2. MARKET mode: Uses model trained WITH SP/implied_prob/sp_rank.
   At inference, creates SP-derived features from available data.
   Use ONLY as a calibration baseline.

Train/predict mode MUST match. A pure model cannot use market features
and vice versa.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path for src imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_cleaner import clean_raw_csv
from src.feature_engineer import engineer_features

# Feature definitions — MUST match train_from_historical.py exactly
PURE_FEATURES = [
    # ⚠️ CRITICAL: RPR/TS/OR in the CSV are POST-RACE updated values.
    # Including ANY rating-derived feature leaks the outcome.
    # Pure model uses ONLY pre-race signals.
    "field_inverse",
    "draw_numeric",
    "draw_normalised",
    "age_numeric",
    "lbs_diff_from_min",
    "jockey_top3_rate",
    "trainer_top3_rate",
    "course_suitability",
    "distance_suitability",
    "going_suitability",
    "days_since_run",
    "fresh_horse",
    "absent_horse",
]

MARKET_FEATURES = [
    "implied_prob",
    "or_norm",
    "rpr_norm",
    "ts_norm",
    "or_rank_in_race",
    "rpr_rank_in_race",
    "ts_rank_in_race",
    "sp_rank_in_race",
    "or_diff_from_top",
    "rpr_diff_from_top",
    "ts_diff_from_top",
    "field_inverse",
    "draw_numeric",
    "age_numeric",
    "lbs_diff_from_min",
    "jockey_top3_rate",
    "trainer_top3_rate",
    "course_suitability",
    "distance_suitability",
    "going_suitability",
]


def load_model(model_path="models/historical_gbm_pure.pkl"):
    with open(model_path, "rb") as f:
        payload = pickle.load(f)
    return payload["model"], payload.get("features"), payload.get("mode", "pure")


def extract_features_for_prediction(df, mode="pure"):
    """
    Extract features from raw racecard DataFrame matching the training mode.

    Parameters
    ----------
    mode : str
        'pure' — no market/odds features (default)
        'market' — includes SP-derived features if available
    """
    # Ensure required columns exist
    race_groups = df.groupby("race_id")

    # Numeric ratings
    df["or_numeric"] = pd.to_numeric(df.get("ofr", 0), errors="coerce")
    df["rpr_numeric"] = pd.to_numeric(df.get("rpr", 0), errors="coerce")
    df["ts_numeric"] = pd.to_numeric(df.get("ts", 0), errors="coerce")
    df["age_numeric"] = pd.to_numeric(df.get("age", 0), errors="coerce")
    df["draw_numeric"] = pd.to_numeric(df.get("draw", 0), errors="coerce")

    # Race-relative features
    df["max_or_in_race"] = race_groups["or_numeric"].transform("max")
    df["or_diff_from_top"] = df["or_numeric"] - df["max_or_in_race"]
    df["or_rank_in_race"] = race_groups["or_numeric"].rank(ascending=False, method="min")

    df["max_rpr_in_race"] = race_groups["rpr_numeric"].transform("max")
    df["rpr_diff_from_top"] = df["rpr_numeric"] - df["max_rpr_in_race"]
    df["rpr_rank_in_race"] = race_groups["rpr_numeric"].rank(ascending=False, method="min")

    df["max_ts_in_race"] = race_groups["ts_numeric"].transform("max")
    df["ts_diff_from_top"] = df["ts_numeric"] - df["max_ts_in_race"]
    df["ts_rank_in_race"] = race_groups["ts_numeric"].rank(ascending=False, method="min")

    # Normalized ratings
    df["or_norm"] = race_groups["or_numeric"].transform(
        lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0.5
    )
    df["rpr_norm"] = race_groups["rpr_numeric"].transform(
        lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0.5
    )
    df["ts_norm"] = race_groups["ts_numeric"].transform(
        lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0.5
    )

    # Field size
    df["field_size"] = race_groups["horse_name"].transform("count")
    df["field_inverse"] = 1.0 / df["field_size"]

    # Weight
    df["lbs_diff_from_min"] = race_groups["lbs"].transform(lambda x: x - x.min())
    
    # Draw normalisation
    df["draw_normalised"] = df["draw_numeric"] / df["field_size"]
    
    # Days since run buckets
    df["fresh_horse"] = (df["days_since_run"] < 30).astype(float)
    df["absent_horse"] = (df["days_since_run"] > 90).astype(float)

    # Use computed jockey/trainer features from pipeline
    df["jockey_top3_rate"] = df.get("jockey_win_rate", 0.25).fillna(0.25)
    df["trainer_top3_rate"] = df.get("trainer_win_rate", 0.25).fillna(0.25)

    # Suitability features from pipeline
    df["course_suitability"] = df.get("course_suitability", 0.3).fillna(0.3)
    df["distance_suitability"] = df.get("distance_suitability", 0.3).fillna(0.3)
    df["going_suitability"] = df.get("going_suitability", 0.3).fillna(0.3)

    # Market-derived features (ONLY in market mode)
    if mode == "market":
        # If SP available in raw data, use it; otherwise use market_proxy_score
        if "sp_decimal" in df.columns and df["sp_decimal"].notna().any():
            df["implied_prob"] = 1.0 / df["sp_decimal"]
            df["implied_prob"] = df["implied_prob"].clip(upper=1.0)
            df["sp_rank_in_race"] = race_groups["sp_decimal"].rank(ascending=False, method="min")
        elif "market_proxy_score" in df.columns:
            # Use market proxy as fallback
            df["implied_prob"] = df["market_proxy_score"].fillna(0.3)
            df["sp_rank_in_race"] = race_groups["market_proxy_score"].rank(ascending=False, method="min")
        else:
            df["implied_prob"] = 0.3  # neutral
            df["sp_rank_in_race"] = df["field_size"] / 2  # neutral
    else:
        # Pure mode: explicitly do NOT create market features
        # These columns should not exist in pure mode, but ensure they don't
        pass

    if mode == "pure":
        feature_names = PURE_FEATURES
    elif mode == "market":
        feature_names = MARKET_FEATURES
    else:
        raise ValueError(f"mode must be 'pure' or 'market', got '{mode}'")

    return df, feature_names


def predict_racecard(raw_csv_path, model_path="models/historical_gbm_pure.pkl", mode=None):
    """Load raw CSV, engineer features, predict Top-3 probabilities."""
    model_payload, expected_features, model_mode = load_model(model_path)

    # Auto-detect mode from model if not specified
    if mode is None:
        mode = model_mode
        if mode is None:
            mode = "pure"  # fallback for legacy models

    print(f"\n{'='*60}")
    print(f"PREDICTION MODE: {mode.upper()}")
    print(f"Model file: {model_path}")
    print(f"{'='*60}")

    if mode != model_mode:
        print(f"⚠️  WARNING: Requested mode '{mode}' but model was trained in '{model_mode}' mode")
        print("    Results may be unreliable — use matching modes for valid predictions")

    clf = model_payload["clf"]

    # Clean and engineer
    df = clean_raw_csv(Path(raw_csv_path))
    df = engineer_features(df)

    # Extract prediction features
    df, feature_names = extract_features_for_prediction(df, mode=mode)

    # Ensure all expected features exist
    for feat in expected_features if expected_features else feature_names:
        if feat not in df.columns:
            df[feat] = 0.0

    X = df[expected_features if expected_features else feature_names].fillna(0).to_numpy(dtype=np.float32)

    # Predict
    raw_scores = clf.predict_proba(X)[:, 1]

    # Temperature scaled softmax normalisation per race (fixes probability calibration)
    TEMPERATURE = 1.05
    race_groups = df.groupby("race_id")
    
    def normalise_race(scores):
        exp = np.exp(scores / TEMPERATURE)
        return exp / exp.sum()
    
    df["raw_score"] = raw_scores
    df["top3_probability"] = race_groups["raw_score"].transform(normalise_race)
    
    df["predicted_rank"] = df.groupby("race_id")["top3_probability"].rank(ascending=False, method="min").astype(int)
    
    # Value bet detection if odds are available
    if "sp_decimal" in df.columns:
        df["implied_market_prob"] = 1.0 / df["sp_decimal"]
        df["value_edge"] = df["top3_probability"] - df["implied_market_prob"]
        df["value_bet"] = df["value_edge"] > 0.03

    # Compute edge vs market if market data available
    if "implied_prob" in df.columns and mode == "pure":
        # Pure model predicting on racecard with market data
        df["edge"] = df["top3_probability"] - df["implied_prob"]
        df["value_bet"] = df["edge"] > 0.05
        print(f"\nValue bets identified: {df['value_bet'].sum()}")
        print(f"Mean edge: {df['edge'].mean():+.4f}")

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Raw racecard CSV path")
    parser.add_argument("--output", default="predictions.parquet")
    parser.add_argument("--model", default="models/historical_gbm_pure.pkl")
    parser.add_argument("--mode", choices=["pure", "market"], default=None,
                        help="Prediction mode (auto-detected from model if not specified)")
    args = parser.parse_args()

    df = predict_racecard(args.input, args.model, mode=args.mode)

    # Save
    df.to_parquet(args.output, index=False)
    print(f"\nWrote {len(df)} predictions to {args.output}")

    # Preview top picks per race
    print("\nTop picks per race:")
    top = df.loc[df.groupby("race_id")["top3_probability"].idxmax()]
    preview_cols = ["race_id", "horse_name", "top3_probability", "predicted_rank"]
    if "edge" in top.columns:
        preview_cols.append("edge")
    if "value_bet" in top.columns:
        preview_cols.append("value_bet")
    print(top[preview_cols].head(20).to_string(index=False))

