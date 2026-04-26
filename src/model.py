"""
Scoring Engine - Dual Architecture

1. HeuristicModel  ->  Improved rule-based scoring (fallback / debug / explainability)
2. MLModel         ->  LightGBM trained model (main engine when data available)

Philosophy
----------
- Heuristic model is fully inspectable and requires zero training data
- ML model learns from actual results and should outperform heuristic
- Both output relative within-race probabilities via softmax
- When ML model is untrained, fall back to heuristic automatically

Data Leakage Control
--------------------
Two feature sets are defined:
- ML_FEATURES_PURE: no market/odds signals (for real betting)
- ML_FEATURES_MARKET: includes market proxy (for baseline only)
"""

import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

from normalizer import race_softmax


# ---------------------------------------------------------------------------
# Feature columns - PURE (no market leakage)
# ---------------------------------------------------------------------------
ML_FEATURES_PURE = [
    "rpr_norm",
    "ts_norm",
    "ofr_norm",
    "rpr_rank_in_race",
    "ts_rank_in_race",
    "or_rank_in_race",
    "rpr_diff_from_top",
    "ts_diff_from_top",
    "or_diff_from_top",
    "form_trajectory_score",
    "form_peak_indicator",
    "last_run_position",
    "consistency_score",
    "wins_last_5",
    "top3_rate_last_5",
    "avg_finish_last_3",
    "recent_form_trend",
    "jockey_win_rate",
    "trainer_win_rate",
    "jockey_win_rate_last14",
    "trainer_win_rate_last14",
    "trainer_profit_last14",
    "jockey_profit_last14",
    "course_suitability",
    "going_suitability",
    "distance_suitability",
    "lbs_diff_from_min",
    "age_diff_from_min",
    "draw_rank_in_race",
    "text_sentiment",
    "text_going_score",
    "non_completions_last_5",
    "total_runs_parsed",
    "wind_surgery_flag",
    "headgear_change_flag",
    "is_mare",
    "is_filly",
    "layoff_sharp",
    "layoff_ideal",
    "layoff_okay",
    "layoff_fitness_risk",
]

# ---------------------------------------------------------------------------
# Feature columns - MARKET (includes market proxy for baseline)
# ---------------------------------------------------------------------------
ML_FEATURES_MARKET = ML_FEATURES_PURE + ["market_proxy_score"]

# Default to pure features
ML_FEATURES = ML_FEATURES_PURE


# ===========================================================================
# HEURISTIC MODEL
# ===========================================================================

HEURISTIC_WEIGHTS = {
    "form": 0.30,
    "form_trajectory": 0.15,
    "ratings": 0.10,
    "jockey_trainer": 0.10,
    "consistency": 0.15,
    "suitability": 0.10,
    "market_proxy": 0.05,
    "pace_advantage": 0.05,
}


class HeuristicModel:
    """
    Explicit rule-based scoring engine.
    No training required. Fully inspectable.
    """

    def __init__(self, weights: Optional[dict] = None, temperature: float = 0.6):
        self.weights = weights or HEURISTIC_WEIGHTS.copy()
        self.temperature = temperature

    def compute_score(self, df: pd.DataFrame) -> pd.Series:
        score = pd.Series(0.0, index=df.index)
        used = []

        # Signal 1: Form momentum (wins + top3 + recency)
        form = pd.Series(0.0, index=df.index)
        if "wins_last_5" in df.columns:
            form += df["wins_last_5"].fillna(0) * 0.35
        if "top3_rate_last_5" in df.columns:
            form += df["top3_rate_last_5"].fillna(0) * 0.35
        if "avg_finish_last_3" in df.columns:
            form += (1.0 / df["avg_finish_last_3"].clip(lower=1.0)) * 0.30
        if form.abs().sum() > 0:
            score += form.clip(0, 1) * self.weights["form"]
            used.append("form")

        # Signal 2: Form trajectory (improving horses)
        if "form_trajectory_score" in df.columns:
            traj = df["form_trajectory_score"].fillna(0.3)
            score += traj * self.weights["form_trajectory"]
            used.append("trajectory")

        # Signal 3: Ratings (race-normalized, but downweighted for handicaps)
        ratings = pd.Series(0.0, index=df.index)
        for col in ["rpr_norm", "ts_norm", "ofr_norm"]:
            if col in df.columns:
                ratings += df[col].fillna(0.5)
        n_ratings = sum(1 for c in ["rpr_norm", "ts_norm", "ofr_norm"] if c in df.columns)
        if n_ratings > 0 and ratings.abs().sum() > 0:
            score += (ratings / n_ratings) * self.weights["ratings"]
            used.append("ratings")

        # Signal 4: Jockey / trainer
        jt = pd.Series(0.0, index=df.index)
        if "jockey_win_rate" in df.columns:
            jt += df["jockey_win_rate"].fillna(0) * 0.5
        if "trainer_win_rate" in df.columns:
            jt += df["trainer_win_rate"].fillna(0) * 0.5
        if jt.abs().sum() > 0:
            score += jt.clip(0, 1) * self.weights["jockey_trainer"]
            used.append("jockey_trainer")

        # Signal 5: Consistency
        if "consistency_score" in df.columns:
            score += df["consistency_score"].fillna(0.3) * self.weights["consistency"]
            used.append("consistency")

        # Signal 6: Suitability
        suit = pd.Series(0.0, index=df.index)
        for col in ["distance_suitability", "course_suitability", "going_suitability"]:
            if col in df.columns:
                suit += df[col].fillna(0)
        n_suit = sum(1 for c in ["distance_suitability", "course_suitability", "going_suitability"] if c in df.columns)
        if n_suit > 0 and suit.abs().sum() > 0:
            score += (suit / n_suit) * self.weights["suitability"]
            used.append("suitability")

        # Signal 7: Market proxy
        if "market_proxy_score" in df.columns:
            score += df["market_proxy_score"].fillna(0.3) * self.weights["market_proxy"]
            used.append("market_proxy")

        # Signal 8: Pace advantage
        if "hold_up_advantage" in df.columns:
            pace = df["hold_up_advantage"].fillna(0).astype(float)
            score += pace * self.weights["pace_advantage"]
            used.append("pace")

        return score

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["model_score"] = self.compute_score(df)
        df["model_probability"] = race_softmax(
            df["model_score"], df["race_id"], temperature=self.temperature
        )
        df["predicted_rank"] = (
            df.groupby("race_id")["model_probability"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
        return df


# ===========================================================================
# ML MODEL (LightGBM)
# ===========================================================================

class MLModel:
    """
    LightGBM-based predictive model.
    Requires training data with actual finish positions.
    """

    def __init__(self, model_path: Optional[Path] = None, mode: str = "pure"):
        self.model = None
        self.mode = mode
        self.feature_cols = ML_FEATURES_PURE if mode == "pure" else ML_FEATURES_MARKET
        if model_path and model_path.exists():
            self.load(model_path)

    def is_trained(self) -> bool:
        return self.model is not None

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and fill feature matrix."""
        X = pd.DataFrame(index=df.index)
        for col in self.feature_cols:
            if col in df.columns:
                X[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                X[col] = 0.0
        return X.fillna(0.0)

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "is_winner",
        val_frac: float = 0.2,
        seed: int = 42,
    ) -> dict:
        """
        Train LightGBM classifier.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain target_col and all feature_cols.
        target_col : str
            Binary target (e.g. 'is_winner', 'is_top3').
        val_frac : float
            Fraction of races (not rows) held out for validation.
        seed : int

        Returns
        -------
        dict of validation metrics.
        """
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("lightgbm is required for MLModel. Install: pip install lightgbm")

        # Filter to rows with valid targets only
        df_valid = df.dropna(subset=[target_col]).copy()
        if len(df_valid) == 0:
            raise ValueError(f"No valid rows found for target column '{target_col}'")

        # Time-based split: sort by date, hold out last val_frac of races
        df_valid = df_valid.sort_values(["date", "race_id"])
        unique_races = df_valid["race_id"].unique()
        n_val = max(1, int(len(unique_races) * val_frac))
        val_races = unique_races[-n_val:]

        train_mask = ~df_valid["race_id"].isin(val_races)
        val_mask = df_valid["race_id"].isin(val_races)

        X_train = self._prepare_features(df_valid[train_mask])
        y_train = df_valid.loc[train_mask, target_col].astype(int)
        X_val = self._prepare_features(df_valid[val_mask])
        y_val = df_valid.loc[val_mask, target_col].astype(int)

        self.model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        # Validation metrics
        val_prob = self.model.predict_proba(X_val)[:, 1]
        metrics = {
            "auc": float(roc_auc_score(y_val, val_prob)),
            "log_loss": float(log_loss(y_val, val_prob)),
            "brier": float(brier_score_loss(y_val, val_prob)),
            "n_train": int(train_mask.sum()),
            "n_val": int(val_mask.sum()),
        }
        return metrics

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add model_score, model_probability, predicted_rank columns."""
        if not self.is_trained():
            raise RuntimeError("MLModel is not trained. Call .fit() first.")

        df = df.copy()
        X = self._prepare_features(df)
        df["model_score"] = self.model.predict_proba(X)[:, 1]
        df["model_probability"] = race_softmax(
            df["model_score"], df["race_id"], temperature=0.6
        )
        df["predicted_rank"] = (
            df.groupby("race_id")["model_probability"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
        return df

    def feature_importance(self) -> pd.DataFrame:
        if not self.is_trained():
            raise RuntimeError("Model not trained.")
        imp = self.model.feature_importances_
        return pd.DataFrame({
            "feature": self.feature_cols,
            "importance": imp,
        }).sort_values("importance", ascending=False)

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps({
            "model": self.model,
            "features": self.feature_cols,
            "mode": self.mode,
        }))

    def load(self, path: Path) -> None:
        payload = pickle.loads(path.read_bytes())
        self.model = payload["model"]
        self.feature_cols = payload.get("features", ML_FEATURES_PURE)
        self.mode = payload.get("mode", "pure")


# ===========================================================================
# UNIFIED INTERFACE
# ===========================================================================

class ScoringEngine:
    """
    Unified interface that uses ML model when available,
    falls back to heuristic otherwise.
    """

    def __init__(self, model_path: Optional[Path] = None):
        self.heuristic = HeuristicModel()
        self.ml = MLModel(model_path)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.ml.is_trained():
            return self.ml.predict(df)
        return self.heuristic.predict(df)

    def fit(self, df: pd.DataFrame, target_col: str = "is_winner") -> dict:
        return self.ml.fit(df, target_col=target_col)

    def save(self, path: Path) -> None:
        self.ml.save(path)


# ---------------------------------------------------------------------------
# Edge computation helpers
# ---------------------------------------------------------------------------

def compute_edge(df: pd.DataFrame, prob_col: str = "model_probability", implied_col: str = "implied_prob") -> pd.Series:
    """
    Compute edge = model_probability - implied_probability.
    Positive edge means model thinks horse is more likely than market suggests.
    """
    if prob_col not in df.columns or implied_col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return df[prob_col] - df[implied_col]


def flag_value_bets(df: pd.DataFrame, threshold: float = 0.05, prob_col: str = "model_probability", implied_col: str = "implied_prob") -> pd.DataFrame:
    """
    Add 'edge' and 'value_bet' columns to DataFrame.
    """
    df = df.copy()
    df["edge"] = compute_edge(df, prob_col=prob_col, implied_col=implied_col)
    df["value_bet"] = df["edge"] > threshold
    return df


# ---------------------------------------------------------------------------
# Convenience functions for pipeline
# ---------------------------------------------------------------------------

def score_racecard(df: pd.DataFrame, model_path: Optional[Path] = None) -> pd.DataFrame:
    """One-shot scoring with auto fallback."""
    engine = ScoringEngine(model_path=model_path)
    return engine.predict(df)


if __name__ == "__main__":
    # Heuristic sanity check
    df = pd.DataFrame({
        "race_id": ["A", "A", "A", "B", "B"],
        "horse_name": ["H1", "H2", "H3", "H4", "H5"],
        "wins_last_5": [0.4, 0.2, 0.0, 0.6, 0.2],
        "top3_rate_last_5": [0.8, 0.4, 0.2, 0.8, 0.4],
        "avg_finish_last_3": [2.0, 4.0, 6.0, 1.5, 3.5],
        "form_trajectory_score": [0.8, 0.4, 0.2, 0.9, 0.5],
        "consistency_score": [0.7, 0.5, 0.3, 0.8, 0.4],
        "rpr_norm": [1.0, 0.6, 0.3, 0.9, 0.5],
        "jockey_win_rate": [0.20, 0.10, 0.05, 0.25, 0.15],
        "trainer_win_rate": [0.18, 0.12, 0.08, 0.22, 0.14],
        "market_proxy_score": [0.7, 0.4, 0.2, 0.8, 0.5],
        "hold_up_advantage": [0, 1, 0, 0, 0],
    })
    engine = ScoringEngine()
    out = engine.predict(df)
    print(out[["race_id", "horse_name", "model_score", "model_probability", "predicted_rank"]])
