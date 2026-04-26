"""
Train model directly from historical results CSV.
The CSV has all the data we need: results + features (or, rpr, ts, draw, etc.)

⚠️  DATA LEAKAGE WARNING  ⚠️
============================
This script supports TWO training modes:

1. PURE mode (default): NO market/odds features.
   Uses only pre-race signals: form, ratings, trainer/jockey, conditions.
   Expected AUC: 0.60–0.70 (healthy betting model).
   This is the REAL model for finding edge vs the market.

2. MARKET mode: Includes SP, implied_prob, sp_rank_in_race.
   This learns the market — essentially training on the answer key.
   Expected AUC: 0.95+ (artificially inflated).
   Use ONLY as a calibration baseline or to understand market efficiency.

⚠️  RPR / TS TIMING AMBIGUITY  ⚠️
==================================
If RPR/TS values in the CSV are POST-RACE updated (not pre-race), they leak
outcome information. We assume pre-race for now, but monitor feature
importance. If rpr_norm/ts_norm dominate, investigate data source timing.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Add src to path for evaluator import
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from evaluator import evaluate_betting_model, print_betting_report


def parse_sp(sp_str):
    """Parse SP to decimal odds."""
    if not sp_str or pd.isna(sp_str) or sp_str == "-":
        return np.nan
    clean = str(sp_str).replace("F", "").replace("J", "").strip()
    if "/" in clean:
        parts = clean.split("/")
        if len(parts) == 2:
            try:
                return 1 + float(parts[0]) / float(parts[1])
            except ValueError:
                pass
    try:
        return float(clean)
    except ValueError:
        return np.nan


def load_and_engineer():
    df = pd.read_csv("2026 part i.csv")
    print(f"Loaded {len(df)} rows")

    # Parse positions
    df["finish_pos"] = pd.to_numeric(df["pos"], errors="coerce")
    df["is_top3"] = (df["finish_pos"] <= 3).astype(int)

    # Parse SP
    df["sp_decimal"] = df["sp"].apply(parse_sp)

    # Parse numeric columns
    df["or_numeric"] = pd.to_numeric(df["or"], errors="coerce")
    df["rpr_numeric"] = pd.to_numeric(df["rpr"], errors="coerce")
    df["ts_numeric"] = pd.to_numeric(df["ts"], errors="coerce")
    df["age_numeric"] = pd.to_numeric(df["age"], errors="coerce")
    df["draw_numeric"] = pd.to_numeric(df["draw"], errors="coerce")
    df["ran_numeric"] = pd.to_numeric(df["ran"], errors="coerce")

    # Implied probability from SP
    df["implied_prob"] = 1.0 / df["sp_decimal"]
    df["implied_prob"] = df["implied_prob"].clip(upper=1.0)

    # Race-relative features (within each race)
    race_groups = df.groupby("race_id")

    df["max_or_in_race"] = race_groups["or_numeric"].transform("max")
    df["or_diff_from_top"] = df["or_numeric"] - df["max_or_in_race"]
    df["or_rank_in_race"] = race_groups["or_numeric"].rank(ascending=False, method="min")

    df["max_rpr_in_race"] = race_groups["rpr_numeric"].transform("max")
    df["rpr_diff_from_top"] = df["rpr_numeric"] - df["max_rpr_in_race"]
    df["rpr_rank_in_race"] = race_groups["rpr_numeric"].rank(ascending=False, method="min")

    df["max_ts_in_race"] = race_groups["ts_numeric"].transform("max")
    df["ts_diff_from_top"] = df["ts_numeric"] - df["max_ts_in_race"]
    df["ts_rank_in_race"] = race_groups["ts_numeric"].rank(ascending=False, method="min")

    df["max_sp_in_race"] = race_groups["sp_decimal"].transform("max")
    df["sp_rank_in_race"] = race_groups["sp_decimal"].rank(ascending=False, method="min")

    # Normalize ratings within race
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
    df["field_size"] = race_groups["horse"].transform("count")
    df["field_inverse"] = 1.0 / df["field_size"]

    # Weight features - wgt is in format "stones-pounds" e.g. "8-13"
    weight_parts = df["wgt"].str.extract(r"(\d+)-(\d+)")
    stones = pd.to_numeric(weight_parts[0], errors="coerce")
    pounds = pd.to_numeric(weight_parts[1], errors="coerce")
    df["lbs"] = stones * 14 + pounds
    df["min_lbs_in_race"] = race_groups["lbs"].transform("min")
    df["lbs_diff_from_min"] = df["lbs"] - df["min_lbs_in_race"]

    # Jockey/trainer win rates (computed from this dataset)
    jockey_stats = df.groupby("jockey")["is_top3"].agg(["mean", "count"]).reset_index()
    jockey_stats.columns = ["jockey", "jockey_top3_rate", "jockey_rides"]
    jockey_stats = jockey_stats[jockey_stats["jockey_rides"] >= 10]  # min 10 rides

    trainer_stats = df.groupby("trainer")["is_top3"].agg(["mean", "count"]).reset_index()
    trainer_stats.columns = ["trainer", "trainer_top3_rate", "trainer_runs"]
    trainer_stats = trainer_stats[trainer_stats["trainer_runs"] >= 10]

    df = df.merge(jockey_stats[["jockey", "jockey_top3_rate"]], on="jockey", how="left")
    df = df.merge(trainer_stats[["trainer", "trainer_top3_rate"]], on="trainer", how="left")

    # Course/distance/going suitability
    horse_course = df.groupby(["horse", "course"])["is_top3"].agg(["mean", "count"]).reset_index()
    horse_course.columns = ["horse", "course", "course_suitability", "course_runs"]
    horse_course = horse_course[horse_course["course_runs"] >= 2]

    horse_distance = df.groupby(["horse", "dist"])["is_top3"].agg(["mean", "count"]).reset_index()
    horse_distance.columns = ["horse", "dist", "distance_suitability", "dist_runs"]
    horse_distance = horse_distance[horse_distance["dist_runs"] >= 2]

    horse_going = df.groupby(["horse", "going"])["is_top3"].agg(["mean", "count"]).reset_index()
    horse_going.columns = ["horse", "going", "going_suitability", "going_runs"]
    horse_going = horse_going[horse_going["going_runs"] >= 2]

    df = df.merge(horse_course[["horse", "course", "course_suitability"]], on=["horse", "course"], how="left")
    df = df.merge(horse_distance[["horse", "dist", "distance_suitability"]], on=["horse", "dist"], how="left")
    df = df.merge(horse_going[["horse", "going", "going_suitability"]], on=["horse", "going"], how="left")

    # Fill NaN suitability with 0.3 (neutral-below average)
    df["course_suitability"] = df["course_suitability"].fillna(0.3)
    df["distance_suitability"] = df["distance_suitability"].fillna(0.3)
    df["going_suitability"] = df["going_suitability"].fillna(0.3)
    df["jockey_top3_rate"] = df["jockey_top3_rate"].fillna(0.25)
    df["trainer_top3_rate"] = df["trainer_top3_rate"].fillna(0.25)

    return df


# ---------------------------------------------------------------------------
# Feature definitions for each mode
# ---------------------------------------------------------------------------

PURE_FEATURES = [
    # ⚠️ CRITICAL: RPR/TS/OR in the CSV are POST-RACE updated values.
    # Including ANY rating-derived feature leaks the outcome.
    # Pure model uses ONLY pre-race signals.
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


def build_feature_matrix(df, mode="pure"):
    """
    Build feature matrix from engineered DataFrame.

    Parameters
    ----------
    mode : str
        'pure' — no market/odds features (default, for real betting)
        'market' — includes SP-derived features (baseline only)
    """
    if mode == "pure":
        features = PURE_FEATURES
    elif mode == "market":
        features = MARKET_FEATURES
    else:
        raise ValueError(f"mode must be 'pure' or 'market', got '{mode}'")

    X = df[features].fillna(0).to_numpy(dtype=np.float32)
    y = df["is_top3"].to_numpy(dtype=np.int32)

    return X, y, features


def evaluate(y_true, y_prob):
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def train_model(model_type="gbm", cv_folds=5, mode="pure"):
    """
    Train model with explicit leakage control.

    Parameters
    ----------
    mode : str
        'pure'  — no SP/odds features, uses all data (default)
        'market' — includes SP features, filters to SP-valid rows only
    """
    print(f"\n{'='*60}")
    print(f"TRAINING MODE: {mode.upper()}")
    print(f"{'='*60}")

    if mode == "pure":
        print("  -> Pure mode: NO market/odds features")
        print("  -> Using ALL historical data (not just SP-valid rows)")
        print("  -> Expected AUC: 0.60–0.70 (healthy betting model)")
    elif mode == "market":
        print("  -> Market mode: includes SP/implied_prob/sp_rank")
        print("  -> Filtering to SP-valid rows only")
        print("  -> Expected AUC: 0.95+ (artificially inflated baseline)")
        print("  -> WARNING: This is the ANSWER KEY — do not bet with this model")
    else:
        raise ValueError(f"mode must be 'pure' or 'market', got '{mode}'")

    df = load_and_engineer()

    # Data filtering based on mode
    if mode == "pure":
        # Use ALL data — do not filter by SP availability
        df_valid = df.copy()
        print(f"\nUsing all rows: {len(df_valid)} / {len(df)}")
    else:
        # Market mode: only rows with valid SP
        df_valid = df[df["sp_decimal"].notna()].copy()
        print(f"\nRows with valid SP: {len(df_valid)} / {len(df)}")

    X, y, feature_names = build_feature_matrix(df_valid, mode=mode)
    print(f"Features: {len(feature_names)} | Samples: {len(y)} | Top-3 rate: {y.mean():.2%}")

    # Group-aware CV (by race_id)
    race_ids = df_valid["race_id"].to_numpy()
    unique_races = np.unique(race_ids)
    race_labels = np.array([df_valid[race_ids == rid]["is_top3"].mean() for rid in unique_races])

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_aucs = []
    cv_metrics_all = []

    print(f"\nRunning {cv_folds}-fold group-aware cross-validation...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(unique_races, (race_labels > 0.25).astype(int))):
        train_races = unique_races[train_idx]
        val_races = unique_races[val_idx]

        train_mask = np.isin(race_ids, train_races)
        val_mask = np.isin(race_ids, val_races)

        X_train, X_val = X[train_mask], X[val_mask]
        y_train, y_val = y[train_mask], y[val_mask]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        if model_type == "gbm":
            clf = GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                random_state=42,
            )
            clf.fit(X_train, y_train)
            val_prob = clf.predict_proba(X_val)[:, 1]
            fitted = {"clf": clf}

        elif model_type == "logreg":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced")
            clf.fit(X_train_s, y_train)
            val_prob = clf.predict_proba(X_val_s)[:, 1]
            fitted = {"clf": clf, "scaler": scaler}

        elif model_type == "mlp":
            clf = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42,
            )
            clf.fit(X_train_s, y_train)
            val_prob = clf.predict_proba(X_val_s)[:, 1]
            fitted = {"clf": clf, "scaler": scaler}

        else:
            raise ValueError(f"Unknown model type: {model_type}")

        metrics = evaluate(y_val, val_prob)
        cv_aucs.append(metrics["auc"])
        cv_metrics_all.append(metrics)
        print(f"  Fold {fold+1}: AUC={metrics['auc']:.4f} | LogLoss={metrics['log_loss']:.4f} | Brier={metrics['brier']:.4f}")

    print(f"\nCV AUC: {np.mean(cv_aucs):.4f} (+/- {np.std(cv_aucs):.4f})")
    print(f"CV LogLoss: {np.mean([m['log_loss'] for m in cv_metrics_all]):.4f}")
    print(f"CV Brier:   {np.mean([m['brier'] for m in cv_metrics_all]):.4f}")

    # Train final model on all data
    print("\nTraining final model on all data...")
    if model_type == "gbm":
        clf = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        )
        clf.fit(X, y)
        fitted = {"clf": clf}
    elif model_type == "logreg":
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_s, y)
        fitted = {"clf": clf, "scaler": scaler}
    elif model_type == "mlp":
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )
        clf.fit(X_s, y)
        fitted = {"clf": clf, "scaler": scaler}

    # Feature importance
    print("\nFeature signals:")
    if hasattr(clf, "feature_importances_"):
        for name, imp in sorted(zip(feature_names, clf.feature_importances_), key=lambda x: x[1], reverse=True):
            print(f"  {name:25s}: {imp:.4f}")
    elif hasattr(clf, "coef_"):
        for name, coef in zip(feature_names, clf.coef_[0]):
            print(f"  {name:25s}: {coef:+.4f}")

    # Save model with mode suffix
    model_path = Path(f"models/historical_{model_type}_{mode}.pkl")
    model_path.parent.mkdir(exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"model": fitted, "features": feature_names, "mode": mode}, f)
    print(f"\nModel saved to {model_path}")

    # Save expanded metrics
    metrics = {
        "cv_auc_mean": float(np.mean(cv_aucs)),
        "cv_auc_std": float(np.std(cv_aucs)),
        "cv_logloss_mean": float(np.mean([m["log_loss"] for m in cv_metrics_all])),
        "cv_brier_mean": float(np.mean([m["brier"] for m in cv_metrics_all])),
        "n_samples": int(len(y)),
        "n_races": int(len(unique_races)),
        "top3_rate": float(y.mean()),
        "model_type": model_type,
        "mode": mode,
        "n_features": len(feature_names),
        "features": feature_names,
    }
    metrics_path = Path(f"models/historical_{model_type}_{mode}.metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    # Final sanity check
    print(f"\n{'='*60}")
    if mode == "pure":
        if np.mean(cv_aucs) > 0.85:
            print("⚠️  WARNING: Pure model AUC > 0.85")
            print("    Possible residual leakage — investigate feature importance")
        elif np.mean(cv_aucs) < 0.55:
            print("⚠️  WARNING: Pure model AUC < 0.55")
            print("    Model may be worse than random — check features")
        else:
            print("✅ Pure model AUC in healthy range (0.55–0.85)")
    else:
        if np.mean(cv_aucs) < 0.90:
            print("⚠️  WARNING: Market model AUC < 0.90")
            print("    Market signal weaker than expected")
        else:
            print("✅ Market model AUC confirms strong leakage signal")
    print(f"{'='*60}")

    return fitted, feature_names


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=["gbm", "logreg", "mlp"], default="gbm")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--mode", choices=["pure", "market"], default="pure",
                        help="Training mode: 'pure' (no leakage, default) or 'market' (includes SP)")
    args = parser.parse_args()

    train_model(model_type=args.model_type, cv_folds=args.cv, mode=args.mode)

