"""
Results Ingester

Merges actual race results with engineered racecard features to create
a training dataset.

Usage
-----
    from results_ingester import ingest_results
    train_df = ingest_results(racecard_df, results_list)
    train_df.to_parquet("data/processed/train.parquet")

Schema for results_list
-----------------------
Each dict must contain:
    - race_id (str)
    - horse_name or horse_id (str)
    - finish_pos (int or str: 'F', 'PU', 'UR', etc. for non-finishers)
    - sp (str, optional) — starting price, e.g. '4/1', '100/30'
"""

from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd


def parse_finish_pos(pos: Union[int, str]) -> tuple:
    """
    Parse finish position into numeric rank and completion flag.

    Returns
    -------
    (finish_rank, completed, is_winner, is_top3, is_placed)
    """
    non_finisher_codes = {"F", "PU", "UR", "BD", "RR", "RO", "SU", "L", "DSQ", "NR"}

    if isinstance(pos, str):
        pos_clean = pos.strip().upper()
        if pos_clean in non_finisher_codes or pos_clean == "":
            return np.nan, False, False, False, False
        # Try to extract number
        try:
            pos_num = int(pos_clean)
        except ValueError:
            return np.nan, False, False, False, False
    else:
        pos_num = int(pos)

    if pos_num <= 0:
        return np.nan, False, False, False, False

    return (
        pos_num,
        True,
        pos_num == 1,
        pos_num <= 3,
        pos_num <= 4,
    )


def parse_sp(sp: Optional[str]) -> float:
    """Convert '4/1', '100/30', '2/1F' to decimal odds."""
    if not sp or not isinstance(sp, str):
        return np.nan
    sp = sp.strip().upper().replace("F", "").replace("J", "").replace("C", "")
    if "EV" in sp or "EVS" in sp:
        return 2.0
    parts = sp.split("/")
    if len(parts) == 2:
        try:
            num, denom = float(parts[0]), float(parts[1])
            return 1.0 + (num / denom)
        except ValueError:
            return np.nan
    return np.nan


def ingest_results(
    racecard_df: pd.DataFrame,
    results: List[Dict[str, Union[str, int]]],
) -> pd.DataFrame:
    """
    Merge racecard features with actual results.

    Parameters
    ----------
    racecard_df : pd.DataFrame
        Engineered racecard (output of pipeline before scoring).
    results : list of dict
        Each dict has race_id, horse_name/horse_id, finish_pos, optional sp.

    Returns
    -------
    DataFrame with all original features plus target columns.
    """
    results_df = pd.DataFrame(results)

    # Parse finish positions
    parsed = results_df["finish_pos"].apply(parse_finish_pos)
    parsed_df = pd.DataFrame(
        parsed.tolist(),
        columns=["finish_rank", "completed", "is_winner", "is_top3", "is_placed"],
        index=results_df.index,
    )
    results_df = pd.concat([results_df, parsed_df], axis=1)

    # Parse SP to decimal odds
    if "sp" in results_df.columns:
        results_df["sp_decimal"] = results_df["sp"].apply(parse_sp)

    # Merge keys
    merge_on = None
    if "horse_id" in results_df.columns and "horse_id" in racecard_df.columns:
        merge_on = ["race_id", "horse_id"]
    else:
        merge_on = ["race_id", "horse_name"]

    # Ensure merge columns exist
    for col in merge_on:
        if col not in results_df.columns:
            raise ValueError(f"Results missing merge column: {col}")
        if col not in racecard_df.columns:
            raise ValueError(f"Racecard missing merge column: {col}")

    merged = racecard_df.merge(results_df, on=merge_on, how="left")

    # Compute inverse finish pos (stronger signal than binary)
    merged["inverse_finish_pos"] = 1.0 / merged["finish_rank"].clip(lower=1.0)

    # Market implied probability from SP
    if "sp_decimal" in merged.columns:
        merged["market_ip"] = 1.0 / merged["sp_decimal"]

    # Ensure finish_pos is string for parquet compatibility
    merged["finish_pos"] = merged["finish_pos"].astype(str)

    n_matched = merged["finish_rank"].notna().sum()
    print(f"Results ingested: {n_matched} / {len(results_df)} horses matched")

    return merged


def build_training_dataset(
    raw_dir: str = "data/raw",
    results_file: str = "data/processed/manual_results.json",
    out_path: str = "data/processed/train.parquet",
) -> pd.DataFrame:
    """
    End-to-end: load raw racecards, engineer features, ingest results, save.
    """
    import json
    from pathlib import Path

    from data_cleaner import clean_raw_csv
    from feature_engineer import engineer_features
    from market_proxy import add_market_proxy_features
    from normalizer import normalize_features

    # Load results
    results = json.loads(Path(results_file).read_text(encoding="utf-8"))

    # Determine which race dates we need
    needed_dates = set()
    for r in results:
        # Find matching raw file by race_id — we need to load all and filter
        pass

    # Load all raw files, engineer, normalize
    raw_files = sorted(Path(raw_dir).glob("*.csv"))
    dfs = []
    for f in raw_files:
        df = clean_raw_csv(f)
        df = engineer_features(df)
        df = normalize_features(df)
        df = add_market_proxy_features(df)
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)

    # Ingest results
    train_df = ingest_results(combined, results)
    train_df.to_parquet(out_path, index=False)
    print(f"Training dataset saved: {out_path} ({len(train_df)} rows)")
    return train_df


if __name__ == "__main__":
    # Demo with dummy data
    racecard = pd.DataFrame({
        "race_id": ["R1", "R1", "R1", "R2", "R2"],
        "horse_name": ["A", "B", "C", "D", "E"],
        "rpr_norm": [1.0, 0.5, 0.3, 0.9, 0.4],
        "form_trajectory_score": [0.8, 0.4, 0.2, 0.9, 0.5],
    })
    results = [
        {"race_id": "R1", "horse_name": "A", "finish_pos": 1, "sp": "4/1"},
        {"race_id": "R1", "horse_name": "B", "finish_pos": 2, "sp": "5/1"},
        {"race_id": "R1", "horse_name": "C", "finish_pos": "F"},
        {"race_id": "R2", "horse_name": "D", "finish_pos": 3, "sp": "2/1F"},
        {"race_id": "R2", "horse_name": "E", "finish_pos": 1, "sp": "10/1"},
    ]
    out = ingest_results(racecard, results)
    print(out[["race_id", "horse_name", "finish_rank", "is_winner", "is_top3", "sp_decimal"]])

