"""
Normalizer

Handles feature scaling and race-level normalization.
Converts raw feature scores into relative probabilities within each race.

This is explicitly NOT machine learning — it is deterministic normalization
that respects the relative nature of horse racing.
"""

import numpy as np
import pandas as pd


def min_max_scale(series: pd.Series) -> pd.Series:
    """Scale series to [0, 1] range."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(0.5, index=series.index)
    return (series - min_val) / (max_val - min_val)


def zscore_scale(series: pd.Series) -> pd.Series:
    """Z-score normalization."""
    mean = series.mean()
    std = series.std()
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=series.index)
    return (series - mean) / std


def race_softmax(scores: pd.Series, race_ids: pd.Series, temperature: float = 1.0) -> pd.Series:
    """
    Apply softmax within each race to convert scores to relative probabilities.

    Parameters
    ----------
    scores : pd.Series
        Raw composite scores (higher = better).
    race_ids : pd.Series
        Race identifier for grouping.
    temperature : float
        Lower = more confident/peaked distribution. Higher = more uniform.

    Returns
    -------
    pd.Series of probabilities that sum to 1.0 within each race.
    """
    def _softmax(group: pd.Series) -> pd.Series:
        # Subtract max for numerical stability
        centered = (group - group.max()) / temperature
        exp_scores = np.exp(centered)
        return exp_scores / exp_scores.sum()

    return scores.groupby(race_ids).transform(_softmax)


def rank_within_race(series: pd.Series, race_ids: pd.Series, ascending: bool = False) -> pd.Series:
    """Rank values within each race."""
    method = "min"
    return series.groupby(race_ids).rank(ascending=ascending, method=method)


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply race-level normalization to key continuous features.
    Racing is relative — a 'good' RPR in a weak race is different from
    the same RPR in a strong race.
    """
    df = df.copy()
    race_ids = df["race_id"]

    # Normalize ratings within race
    for col in ["rpr", "ts", "ofr"]:
        if col in df.columns:
            df[f"{col}_norm"] = df.groupby(race_ids)[col].transform(
                lambda x: min_max_scale(x) if x.notna().sum() > 1 else pd.Series(0.5, index=x.index)
            )
            df[f"{col}_rank"] = rank_within_race(df[col], race_ids, ascending=False).fillna(99).astype(int)

    # Normalize jockey / trainer within race
    for col in ["jockey_win_rate", "trainer_win_rate"]:
        if col in df.columns:
            df[f"{col}_norm"] = df.groupby(race_ids)[col].transform(
                lambda x: min_max_scale(x) if x.notna().sum() > 1 else pd.Series(0.5, index=x.index)
            )

    # Weight and age differentials are already relative in feature_engineer,
    # but we can also normalize them for the model
    for col in ["lbs_diff_from_min", "age_diff_from_min"]:
        if col in df.columns:
            df[f"{col}_norm"] = df.groupby(race_ids)[col].transform(
                lambda x: min_max_scale(x) if x.notna().sum() > 1 else pd.Series(0.5, index=x.index)
            )

    return df


def calibrate_probabilities(probs: pd.Series, race_ids: pd.Series, method: str = "min_max") -> pd.Series:
    """
    Apply a simple calibration step to probabilities.
    Without real training data this is heuristic only.
    """
    if method == "min_max":
        return probs.groupby(race_ids).transform(min_max_scale)
    elif method == "softmax":
        return race_softmax(probs, race_ids, temperature=1.0)
    return probs


if __name__ == "__main__":
    # Simple sanity check
    df = pd.DataFrame({
        "race_id": ["A", "A", "A", "B", "B"],
        "rpr": [150, 140, 130, 160, 155],
        "jockey_win_rate": [0.20, 0.15, 0.10, 0.25, 0.22],
    })
    df = normalize_features(df)
    print(df[["race_id", "rpr", "rpr_norm", "rpr_rank", "jockey_win_rate_norm"]])

