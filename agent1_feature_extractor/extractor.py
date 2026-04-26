"""
Agent 1 — Feature Extractor

Converts raw racecard + historical data into a consistent, normalised
7-element numeric feature vector per horse.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

SCHEMA_PATH = Path(__file__).with_name("schema.json")
with open(SCHEMA_PATH, "r") as f:
    SCHEMA = json.load(f)

FEATURE_NAMES = list(SCHEMA["properties"].keys())


def compute_implied_probability(odds_decimal: float) -> float:
    """Convert decimal odds to implied probability (clamped to [0, 1])."""
    if odds_decimal <= 1.0:
        return 0.0
    return min(1.0, 1.0 / odds_decimal)


def compute_form(
    avg_finish_last_3: float,
    wins_last_5: float,
    top3_rate_last_5: float,
) -> float:
    """
    Collapse recent-performance signals into a single momentum score.

    form = (1 / avg_finish_last_3) * 0.5 +
           wins_last_5 * 0.25 +
           top3_rate_last_5 * 0.25
    """
    if avg_finish_last_3 <= 0:
        part_finish = 0.0
    else:
        part_finish = (1.0 / avg_finish_last_3) * 0.5

    part_wins = wins_last_5 * 0.25
    part_top3 = top3_rate_last_5 * 0.25
    return part_finish + part_wins + part_top3


def compute_consistency(std_finish_last_5: float) -> float:
    """Higher = more reliable."""
    return 1.0 / (1.0 + std_finish_last_5)


def compute_distance(avg_finish_same_distance: float) -> float:
    """Suitability for today's distance."""
    if avg_finish_same_distance <= 0:
        return 0.0
    return 1.0 / avg_finish_same_distance


def compute_jockey(
    jockey_win_rate: float,
    jockey_top3_rate: float,
) -> float:
    """Combined jockey strength."""
    return jockey_win_rate * 0.6 + jockey_top3_rate * 0.4


def compute_field(num_horses_in_race: int) -> float:
    """Inversely proportional to field size."""
    if num_horses_in_race <= 0:
        return 0.0
    return 1.0 / num_horses_in_race


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def extract_features(
    *,
    odds_decimal: float,
    avg_finish_last_3: float,
    wins_last_5: float,
    top3_rate_last_5: float,
    std_finish_last_5: float,
    avg_finish_same_distance: float,
    jockey_win_rate: float,
    jockey_top3_rate: float,
    trainer_win_rate: float,
    num_horses_in_race: int,
) -> Dict[str, float]:
    """
    Build the canonical 7-feature vector from raw signals.

    Returns a dict that conforms to schema.json.
    """
    return {
        "implied_probability": compute_implied_probability(odds_decimal),
        "form": compute_form(avg_finish_last_3, wins_last_5, top3_rate_last_5),
        "consistency": compute_consistency(std_finish_last_5),
        "distance": compute_distance(avg_finish_same_distance),
        "jockey": compute_jockey(jockey_win_rate, jockey_top3_rate),
        "trainer_win_rate": trainer_win_rate,
        "field": compute_field(num_horses_in_race),
    }


def extract_features_from_row(row: pd.Series) -> pd.Series:
    """Row-wise helper forDataFrame.apply(..., axis=1)."""
    feats = extract_features(
        odds_decimal=row["odds_decimal"],
        avg_finish_last_3=row["avg_finish_last_3"],
        wins_last_5=row["wins_last_5"],
        top3_rate_last_5=row["top3_rate_last_5"],
        std_finish_last_5=row["std_finish_last_5"],
        avg_finish_same_distance=row["avg_finish_same_distance"],
        jockey_win_rate=row["jockey_win_rate"],
        jockey_top3_rate=row["jockey_top3_rate"],
        trainer_win_rate=row["trainer_win_rate"],
        num_horses_in_race=row["num_horses_in_race"],
    )
    return pd.Series(feats)


# Default values for missing columns — used when building from
# imperfect / incomplete upstream data.
COLUMN_DEFAULTS = {
    "odds_decimal": 10.0,
    "avg_finish_last_3": 6.0,
    "wins_last_5": 0.0,
    "top3_rate_last_5": 0.0,
    "std_finish_last_5": 3.0,
    "avg_finish_same_distance": 6.0,
    "jockey_win_rate": 0.0,
    "jockey_top3_rate": 0.0,
    "trainer_win_rate": 0.0,
    "num_horses_in_race": 12,
}


def build_feature_matrix(df: pd.DataFrame, fill_missing: bool = True) -> np.ndarray:
    """
    Given a raw DataFrame, return a NumPy matrix of shape (n_horses, 7)
    ready for Agent 2.

    Parameters
    ----------
    df : pd.DataFrame
        Input data. Must contain most of the required columns.
    fill_missing : bool
        If True, silently fill missing columns with sensible defaults.
        If False, raise ValueError on missing columns.
    """
    required = list(COLUMN_DEFAULTS.keys())
    missing = set(required) - set(df.columns)

    if missing and not fill_missing:
        raise ValueError(f"Missing raw columns: {missing}")

    df = df.copy()
    for col in missing:
        df[col] = COLUMN_DEFAULTS[col]

    feature_df = df.apply(extract_features_from_row, axis=1)
    return feature_df[FEATURE_NAMES].to_numpy(dtype=np.float32)


if __name__ == "__main__":
    # Small sanity check
    feats = extract_features(
        odds_decimal=5.0,
        avg_finish_last_3=3.5,
        wins_last_5=0.2,
        top3_rate_last_5=0.4,
        std_finish_last_5=2.1,
        avg_finish_same_distance=4.0,
        jockey_win_rate=0.15,
        jockey_top3_rate=0.35,
        trainer_win_rate=0.12,
        num_horses_in_race=12,
    )
    print("Extracted features:")
    for k, v in feats.items():
        print(f"  {k}: {v:.4f}")

