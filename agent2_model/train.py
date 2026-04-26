"""
Agent 2 — Model Trainer

Trains a lightweight binary classifier that predicts P(top3 | features).

Usage
-----
    python train.py --data ../data/processed/train.parquet --model model.pkl
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Ensure we can import the feature extractor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent1_feature_extractor"))
from extractor import FEATURE_NAMES, build_feature_matrix


def load_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load parquet and return (X, y). Only keeps rows with valid targets."""
    df = pd.read_parquet(path)
    # Support both 'top3_finish' (original) and 'is_top3' (pipeline output)
    if "top3_finish" in df.columns:
        target_col = "top3_finish"
    elif "is_top3" in df.columns:
        target_col = "is_top3"
    else:
        raise KeyError("No target column found (expected 'top3_finish' or 'is_top3')")
    
    # Filter rows with valid targets
    mask = df[target_col].notna()
    df_valid = df[mask]
    print(f"  Filtered to {len(df_valid)} rows with valid targets out of {len(df)} total")
    
    X = build_feature_matrix(df_valid)
    y = df_valid[target_col].to_numpy(dtype=np.int32)
    return X, y


def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Return a dict of key metrics."""
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Top-3 predictor")
    parser.add_argument("--data", type=Path, required=True, help="Path to train .parquet")
    parser.add_argument("--model", type=Path, default=Path("model.pkl"), help="Output .pkl")
    parser.add_argument(
        "--model-type",
        choices=["logreg", "gbm", "rf", "mlp"],
        default="gbm",
        help="Classifier flavour",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading data from {args.data} ...")
    X, y = load_data(args.data)
    print(f"Samples: {len(y):,} | Top-3 rate: {y.mean():.2%}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # Optional scaling (used by logreg / mlp)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    if args.model_type == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_train_s, y_train)
        val_prob = clf.predict_proba(X_val_s)[:, 1]
        fitted = {"clf": clf, "scaler": scaler}

    elif args.model_type == "gbm":
        clf = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=args.seed,
        )
        clf.fit(X_train, y_train)
        val_prob = clf.predict_proba(X_val)[:, 1]
        fitted = {"clf": clf}

    elif args.model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=args.seed,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        val_prob = clf.predict_proba(X_val)[:, 1]
        fitted = {"clf": clf}

    elif args.model_type == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=args.seed,
        )
        clf.fit(X_train_s, y_train)
        val_prob = clf.predict_proba(X_val_s)[:, 1]
        fitted = {"clf": clf, "scaler": scaler}

    else:
        raise ValueError(args.model_type)

    metrics = evaluate(y_val, val_prob)
    print("\nValidation metrics:")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")

    # Feature importance / coefficients
    print("\nFeature signals:")
    if hasattr(clf, "feature_importances_"):
        for name, imp in sorted(
            zip(FEATURE_NAMES, clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        ):
            print(f"  {name:20s}: {imp:.4f}")
    elif hasattr(clf, "coef_"):
        for name, coef in zip(FEATURE_NAMES, clf.coef_[0]):
            print(f"  {name:20s}: {coef:+.4f}")
    else:
        print("  (not available for this model)")

    # Save
    out_path = args.model
    out_path.write_bytes(pickle.dumps(fitted))
    print(f"\nModel saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()

