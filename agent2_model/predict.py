"""
Agent 2 — Predictor

Loads a trained model and outputs P(top3 | features) for new racecards.

Usage
-----
    python predict.py --data ../data/processed/racecard.parquet --model model.pkl --out predictions.parquet
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent1_feature_extractor"))
from extractor import FEATURE_NAMES, build_feature_matrix


def load_model(path: Path) -> dict:
    """Load the pickled dict produced by train.py."""
    return pickle.loads(path.read_bytes())


def predict(model_payload: dict, X: np.ndarray) -> np.ndarray:
    """Return probability of top-3 finish."""
    clf = model_payload["clf"]
    if "scaler" in model_payload:
        X = model_payload["scaler"].transform(X)
    return clf.predict_proba(X)[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Top-3 probabilities")
    parser.add_argument("--data", type=Path, required=True, help="Input racecard .parquet")
    parser.add_argument("--model", type=Path, default=Path("model.pkl"), help="Trained .pkl")
    parser.add_argument("--out", type=Path, default=Path("predictions.parquet"))
    args = parser.parse_args()

    print(f"Loading model from {args.model} ...")
    model_payload = load_model(args.model)

    print(f"Reading racecard from {args.data} ...")
    df = pd.read_parquet(args.data)

    # Build features
    X = build_feature_matrix(df)

    # Predict
    probs = predict(model_payload, X)

    # Attach to original DataFrame
    out_df = df.copy()
    out_df["top3_probability"] = probs
    out_df["model_features"] = [dict(zip(FEATURE_NAMES, row)) for row in X]

    # Rank each race
    if "race_id" in out_df.columns:
        out_df["predicted_rank"] = out_df.groupby("race_id")["top3_probability"].rank(
            ascending=False, method="min"
        ).astype(int)

    out_df.to_parquet(args.out, index=False)
    print(f"Wrote {len(out_df):,} rows with predictions to {args.out.resolve()}")

    # Quick preview of top picks per race
    if "race_id" in out_df.columns:
        print("\nTop pick per race:")
        top = out_df.loc[out_df.groupby("race_id")["top3_probability"].idxmax()]
        print(top[["race_id", "horse_name", "top3_probability"]].to_string(index=False))


if __name__ == "__main__":
    main()

