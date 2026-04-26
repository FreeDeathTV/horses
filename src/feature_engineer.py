"""
Feature Engineer

Transforms cleaned racecard data into a rich feature matrix.
Includes race-relative contextual features (critical for racing).
"""

import numpy as np
import pandas as pd

from src.form_parser import compute_form_metrics, parse_dict_string
from src.text_processor import compute_sentiment_score


def layoff_bucket(days: float) -> str:
    """Categorise days since last run into fitness buckets."""
    if pd.isna(days) or days < 0:
        return "unknown"
    if days <= 14:
        return "sharp"
    if days <= 45:
        return "ideal"
    if days <= 120:
        return "okay"
    return "fitness_risk"


def parse_horse_stats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Parse stringified dict columns like stats_horse_course into numeric runs/wins."""
    parsed = df[col].apply(parse_dict_string)
    runs_col = f"{col}_runs"
    wins_col = f"{col}_wins"
    df[runs_col] = parsed.apply(lambda d: float(d.get("runs", 0)) if d else 0.0)
    df[wins_col] = parsed.apply(lambda d: float(d.get("wins", 0)) if d else 0.0)
    # Strike rate
    df[f"{col}_sr"] = np.where(
        df[runs_col] > 0,
        df[wins_col] / df[runs_col],
        0.0,
    )
    return df


def compute_jockey_trainer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive jockey and trainer strike rates from available stats."""
    # Overall jockey
    df["jockey_win_rate"] = np.where(
        df["stats_jockey_ovr_runs"] > 0,
        df["stats_jockey_ovr_wins"] / df["stats_jockey_ovr_runs"],
        0.0,
    )
    df["jockey_win_rate_ovr_pct"] = df["stats_jockey_ovr_wins_pct"] / 100.0

    # Last 14 days jockey
    df["jockey_win_rate_last14"] = np.where(
        df["stats_jockey_last_14_runs"] > 0,
        df["stats_jockey_last_14_wins"] / df["stats_jockey_last_14_runs"],
        0.0,
    )

    # Overall trainer
    df["trainer_win_rate"] = np.where(
        df["stats_trainer_ovr_runs"] > 0,
        df["stats_trainer_ovr_wins"] / df["stats_trainer_ovr_runs"],
        0.0,
    )
    df["trainer_win_rate_ovr_pct"] = df["stats_trainer_ovr_wins_pct"] / 100.0

    # Last 14 days trainer
    df["trainer_win_rate_last14"] = np.where(
        df["stats_trainer_last_14_runs"] > 0,
        df["stats_trainer_last_14_wins"] / df["stats_trainer_last_14_runs"],
        0.0,
    )

    # 14-day profit signals (positive = profitable)
    df["trainer_profit_last14"] = df["stats_trainer_last_14_profit"]
    df["jockey_profit_last14"] = df["stats_jockey_last_14_profit"]

    return df


def compute_race_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Racing is relative — compute within-race differentials.
    """
    race_groups = df.groupby("race_id")

    # RPR (Racing Post Rating) relative
    df["max_rpr_in_race"] = race_groups["rpr"].transform("max")
    df["min_rpr_in_race"] = race_groups["rpr"].transform("min")
    df["rpr_diff_from_top"] = df["rpr"] - df["max_rpr_in_race"]
    df["rpr_rank_in_race"] = race_groups["rpr"].rank(ascending=False, method="min").fillna(99).astype(int)

    # TS (Top Speed) relative
    df["max_ts_in_race"] = race_groups["ts"].transform("max")
    df["ts_diff_from_top"] = df["ts"] - df["max_ts_in_race"]
    df["ts_rank_in_race"] = race_groups["ts"].rank(ascending=False, method="min").fillna(99).astype(int)

    # OR (Official Rating) relative
    df["max_or_in_race"] = race_groups["ofr"].transform("max")
    df["or_diff_from_top"] = df["ofr"] - df["max_or_in_race"]
    df["or_rank_in_race"] = race_groups["ofr"].rank(ascending=False, method="min").fillna(99).astype(int)

    # Weight relative
    df["min_lbs_in_race"] = race_groups["lbs"].transform("min")
    df["lbs_diff_from_min"] = df["lbs"] - df["min_lbs_in_race"]

    # Age relative
    df["min_age_in_race"] = race_groups["age"].transform("min")
    df["age_diff_from_min"] = df["age"] - df["min_age_in_race"]

    # Draw relative (flat races only, where draw matters)
    df["draw_rank_in_race"] = race_groups["draw"].rank(ascending=True, method="min").fillna(99).astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Main entry point: add all engineered features to cleaned DataFrame."""
    print("Engineering features...")

    # 1. Form parsing
    form_metrics = df["form"].apply(compute_form_metrics)
    form_df = pd.DataFrame(form_metrics.tolist(), index=df.index)
    df = pd.concat([df, form_df], axis=1)

    # 2. Dict parsing for horse stats
    for col in ["stats_horse_course", "stats_horse_going", "stats_horse_distance"]:
        if col in df.columns:
            df = parse_horse_stats(df, col)

    # 3. Text sentiment
    text_feats = df.apply(
        lambda row: compute_sentiment_score(row.get("comment"), row.get("spotlight"), row.get("quotes")),
        axis=1,
    )
    text_df = pd.DataFrame(text_feats.tolist(), index=df.index)
    df = pd.concat([df, text_df], axis=1)

    # 4. Jockey / trainer features
    df = compute_jockey_trainer_features(df)

    # 5. Layoff bucket
    df["layoff_bucket"] = df["days_since_run"].apply(layoff_bucket)
    # One-hot encode buckets
    for bucket in ["sharp", "ideal", "okay", "fitness_risk", "unknown"]:
        df[f"layoff_{bucket}"] = (df["layoff_bucket"] == bucket).astype(int)

    # 6. Race-relative features
    df = compute_race_relative_features(df)

    # 7. Course / distance / going suitability composites
    df["course_suitability"] = df.get("stats_horse_course_sr", 0.0)
    df["going_suitability"] = df.get("stats_horse_going_sr", 0.0)
    df["distance_suitability"] = df.get("stats_horse_distance_sr", 0.0)

    # 8. Headgear / wind surgery signals
    df["wind_surgery_flag"] = (df["wind_surgery_first"] | df["wind_surgery_second"]).astype(int)
    df["headgear_change_flag"] = df["headgear_first"].astype(int)

    # 9. Sex-based adjustments (mares vs geldings vs colts in certain races)
    df["is_mare"] = (df["sex"].str.lower() == "mare").astype(int)
    df["is_filly"] = (df["sex"].str.lower() == "filly").astype(int)

    print(f"Feature engineering complete. Shape: {df.shape}")
    return df


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from src.data_cleaner import clean_raw_csv

    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/2026-04-18.csv")
    df = clean_raw_csv(raw_path)
    df = engineer_features(df)
    print(df[["horse_name", "avg_finish_last_3", "rpr_rank_in_race", "text_sentiment"]].head())
