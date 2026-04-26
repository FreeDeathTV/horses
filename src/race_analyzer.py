"""
Race Analyzer

Provides race-level insights that create edge:
- Pace profile (front-runners vs closers)
- Value detection (strong signals + weak public perception)
- Race setup advantage

This is where domain knowledge converts features into actionable intelligence.
"""

import pandas as pd


def detect_pace_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify front-runners and hold-up horses from text pace flags.
    Infer likely race pace and which running styles will be advantaged.
    """
    df = df.copy()

    # Individual pace flags (from text_processor)
    df["is_front_runner"] = (df.get("text_pace_flag", 0) == 1).astype(int)
    df["is_hold_up"] = (df.get("text_pace_flag", 0) == -1).astype(int)
    df["is_mid_division"] = (df.get("text_pace_flag", 0) == 0).astype(int)

    # Race-level pace counts
    race_groups = df.groupby("race_id")
    df["race_front_runners"] = race_groups["is_front_runner"].transform("sum")
    df["race_hold_ups"] = race_groups["is_hold_up"].transform("sum")
    df["race_mid_divisions"] = race_groups["is_mid_division"].transform("sum")

    # Strong pace likely when 3+ front-runners declared
    df["strong_pace_likely"] = (df["race_front_runners"] >= 3).astype(int)

    # Tactical advantage: hold-up horses benefit from strong pace
    df["hold_up_advantage"] = df["is_hold_up"] * df["strong_pace_likely"]

    # Tactical risk: front-runners in a race with many other front-runners
    # (burn each other out)
    df["front_runner_risk"] = (
        df["is_front_runner"] * (df["race_front_runners"] - 1).clip(lower=0)
    )

    return df


def detect_value_horses(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag horses that are 'overlooked' — strong model signals but weak public signals.

    Value logic:
    - Strong model score relative to field
    - Low RPR rank (public undervalues them)
    - Weak or neutral text sentiment (flying under the radar)
    - Good recent form but not hyped in spotlight
    """
    df = df.copy()

    # Ensure we have the required columns
    has_model_score = "model_score" in df.columns
    has_rpr_rank = "rpr_rank_in_race" in df.columns

    if has_model_score and has_rpr_rank:
        median_score = df.groupby("race_id")["model_score"].transform("median")
        median_rpr_rank = df.groupby("race_id")["rpr_rank_in_race"].transform("median")

        strong_score = df["model_score"] > median_score
        low_public = df["rpr_rank_in_race"] >= median_rpr_rank
        weak_sentiment = df.get("text_sentiment", 0) < 0.1
        good_form = df.get("avg_finish_last_3", 99) < 4.0

        df["is_value_horse"] = (strong_score & low_public).astype(int)
        df["is_contrarian"] = (strong_score & low_public & weak_sentiment).astype(int)
        df["is_form_value"] = (strong_score & low_public & good_form).astype(int)
    else:
        df["is_value_horse"] = 0
        df["is_contrarian"] = 0
        df["is_form_value"] = 0

    return df


def detect_class_drops(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify horses dropping in class (lower grade race than usual).
    This is a strong positive signal when combined with good form.
    """
    df = df.copy()

    # Use race_class if available; otherwise infer from prize money
    if "race_class" in df.columns:
        # Horse's average race class vs today's class
        # Simplified: we don't have historical class per horse, so skip for now
        df["class_drop_flag"] = 0
    else:
        df["class_drop_flag"] = 0

    return df


def analyze_race(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all race analysis layers."""
    df = detect_pace_profile(df)
    df = detect_value_horses(df)
    df = detect_class_drops(df)
    return df


if __name__ == "__main__":
    df = pd.DataFrame({
        "race_id": ["A", "A", "A", "A"],
        "horse_name": ["Horse1", "Horse2", "Horse3", "Horse4"],
        "text_pace_flag": [1, 1, -1, 0],
        "model_score": [0.8, 0.7, 0.6, 0.5],
        "rpr_rank_in_race": [1, 2, 3, 4],
        "text_sentiment": [0.5, 0.3, -0.2, 0.0],
        "avg_finish_last_3": [2.5, 3.0, 3.5, 5.0],
    })
    df = analyze_race(df)
    print(df[["horse_name", "strong_pace_likely", "hold_up_advantage",
              "is_value_horse", "is_contrarian"]])

