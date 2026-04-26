"""
Enhanced Trainer

Uses the full rich feature set from the pipeline for model training.

Data Leakage Control
--------------------
--pure flag (default=True) removes market_proxy_score and market_proxy_rank
from the feature set. These are pre-race signals but strongly correlate with
market wisdom. Removing them forces the model to find independent edge.
"""

import argparse
import json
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
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Add src to path for evaluator import
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluator import evaluate_betting_model, print_betting_report


# Rich feature set from the pipeline
RICH_FEATURES_ALL = [
    # Race-relative ratings
    "rpr_rank_in_race",
    "ts_rank_in_race",
    "or_rank_in_race",
    "rpr_diff_from_top",
    "ts_diff_from_top",
    "or_diff_from_top",
    # Normalized ratings
    "rpr_norm",
    "ts_norm",
    "ofr_norm",
    # Form features
    "form_trajectory_score",
    "consistency_score",
    "wins_last_5",
    "top3_rate_last_5",
    "avg_finish_last_3",
    "std_finish_last_5",
    # Jockey/trainer
    "jockey_win_rate",
    "trainer_win_rate",
    "jockey_win_rate_last14",
    "trainer_win_rate_last14",
    "trainer_profit_last14",
    # Physical
    "lbs_diff_from_min",
    "age_diff_from_min",
    "draw_rank_in_race",
    # Text
    "text_sentiment",
    "text_going_score",
    "text_pace_flag",
    # Market
    "market_proxy_score",
    "market_proxy_rank",
    # Suitability
    "course_suitability",
    "going_suitability",
    "distance_suitability",
    # Layoff
    "layoff_sharp",
    "layoff_ideal",
    "layoff_okay",
    "layoff_fitness_risk",
    # Other
    "wind_surgery_flag",
    "headgear_change_flag",
]

RICH_FEATURES_PURE = [f for f in RICH_FEATURES_ALL if f not in ("market_proxy_score", "market_proxy_rank")]


def prepare_features(df: pd.DataFrame, pure: bool = True) -> tuple[np.ndarray, list[str]]:
    """Extract feature matrix from DataFrame, handling missing values."""
    features = []
    feature_names = []
    feature_list = RICH_FEATURES_PURE if pure else RICH_FEATURES_ALL

    for feat in feature_list:
        if feat in df.columns:
            features.append(df[feat].fillna(0).to_numpy())
            feature_names.append(feat)
        else:
            print(f"  Warning: feature '{feat}' not found, skipping")

    X = np.column_stack(features)
    return X, feature_names


def load_data(path: Path, pure: bool = True) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load parquet and return (X, y, feature_names)."""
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

    X, feature_names = prepare_features(df_valid, pure=pure)
    y = df_valid[target_col].to_numpy(dtype=np.int32)

    return X, y, feature_names


def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Return a dict of key metrics."""
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Top-3 predictor (rich features)")
    parser.add_argument("--data", type=Path, required=True, help="Path to train .parquet")
    parser.add_argument("--model", type=Path, default=Path("models/racing_lgbm.pkl"), help="Output .pkl")
    parser.add_argument(
        "--model-type",
        choices=["logreg", "gbm", "rf", "mlp"],
        default="gbm",
        help="Classifier flavour",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", type=int, default=5, help="Cross-validation folds (0 to disable)")
    parser.add_argument(
        "--pure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pure mode: exclude market_proxy features (default: True)",
    )
    args = parser.parse_args()

    mode_label = "pure" if args.pure else "market"
    print(f"\n{'='*60}")
    print(f"TRAINING MODE: {mode_label.upper()}")
    print(f"{'='*60}")
    if args.pure:
        print("  → Pure mode: excluding market_proxy_score, market_proxy_rank")
        print("  → Expected AUC: 0.60–0.70 (healthy betting model)")
    else:
        print("  → Market mode: including market_proxy features")
        print("  → This allows the model to learn market-correlated signals")
        print("  → Use as baseline only — not for finding edge")

    print(f"\nLoading data from {args.data} ...")
    X, y, feature_names = load_data(args.data, pure=args.pure)
    print(f"Samples: {len(y):,} | Features: {X.shape[1]} | Top-3 rate: {y.mean():.2%}")

    # Cross-validation
    if args.cv > 1 and len(y) >= 20:
        print(f"\nRunning {args.cv}-fold cross-validation...")
        cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)

        if args.model_type == "logreg":
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X)
            clf = LogisticRegression(max_iter=1000, class_weight="balanced")
            scores = cross_val_score(clf, X_s, y, cv=cv, scoring="roc_auc")
        else:
            clf = GradientBoostingClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.1, random_state=args.seed
            )
            scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")

        print(f"  CV AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # Train/test split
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
        fitted = {"clf": clf, "scaler": scaler, "features": feature_names, "pure": args.pure}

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
        fitted = {"clf": clf, "features": feature_names, "pure": args.pure}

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
        fitted = {"clf": clf, "features": feature_names, "pure": args.pure}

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
        fitted = {"clf": clf, "scaler": scaler, "features": feature_names, "pure": args.pure}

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
            zip(feature_names, clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        ):
            print(f"  {name:30s}: {imp:.4f}")
    elif hasattr(clf, "coef_"):
        for name, coef in zip(feature_names, clf.coef_[0]):
            print(f"  {name:30s}: {coef:+.4f}")
    else:
        print("  (not available for this model)")

    # Save
    out_path = args.model.with_stem(f"{args.model.stem}_{mode_label}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pickle.dumps(fitted))
    print(f"\nModel saved to {out_path.resolve()}")

    # Save metrics
    metrics_path = out_path.with_suffix(".metrics.json")
    metrics["model_type"] = args.model_type
    metrics["n_samples"] = len(y)
    metrics["n_features"] = X.shape[1]
    metrics["top3_rate"] = float(y.mean())
    metrics["mode"] = mode_label
    metrics["pure"] = args.pure
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
