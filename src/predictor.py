"""
Enhanced Predictor

Uses the full rich feature set for predictions.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from trainer import RICH_FEATURES, prepare_features


def load_model(path: Path) -> dict:
    """Load the pickled dict produced by trainer.py."""
    return pickle.loads(path.read_bytes())


def predict(model_payload: dict, X: np.ndarray) -> np.ndarray:
    """Return probability of top-3 finish."""
    clf = model_payload["clf"]
    if "scaler" in model_payload:
        X = model_payload["scaler"].transform(X)
    return clf.predict_proba(X)[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Top-3 probabilities (rich features)")
    parser.add_argument("--data", type=Path, required=True, help="Input racecard .parquet")
    parser.add_argument("--model", type=Path, default=Path("models/racing_lgbm.pkl"), help="Trained .pkl")
    parser.add_argument("--out", type=Path, default=Path("predictions.parquet"))
    args = parser.parse_args()

    print(f"Loading model from {args.model} ...")
    model_payload = load_model(args.model)

    print(f"Reading racecard from {args.data} ...")
    df = pd.read_parquet(args.data)

    # Build features
    X, feature_names = prepare_features(df)
    print(f"Features: {X.shape[1]} (using {len(feature_names)} features)")

    # Predict
    probs = predict(model_payload, X)

    # Attach to original DataFrame
    out_df = df.copy()
    out_df["model_probability"] = probs

    # Rank each race
    if "race_id" in out_df.columns:
        out_df["predicted_rank"] = out_df.groupby("race_id")["model_probability"].rank(
            ascending=False, method="min"
        ).astype(int)

    out_df.to_parquet(args.out, index=False)
    print(f"Wrote {len(out_df):,} rows with predictions to {args.out.resolve()}")

    # Quick preview of top picks per race
    if "race_id" in out_df.columns:
        print("\nTop pick per race:")
        top = out_df.loc[out_df.groupby("race_id")["model_probability"].idxmax()]
        preview_cols = ["race_id", "course", "off_time", "horse_name", "model_probability", "predicted_rank"]
        available_cols = [c for c in preview_cols if c in top.columns]
        print(top[available_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
