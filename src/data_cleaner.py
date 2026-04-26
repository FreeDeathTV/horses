"""
Data Cleaner

Parses the raw racecard CSV into a clean, typed DataFrame.
Handles missing values, malformed rows, and inconsistent delimiters.
"""

import ast
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def safe_int(val, default=0):
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def safe_float(val, default=0.0):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def parse_date(val) -> Optional[datetime]:
    """Parse dates like '18/04/2026' or '2026-04-18'."""
    if pd.isna(val) or val == "":
        return None
    val = str(val).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    return None


def parse_prize(val) -> float:
    """Extract numeric prize money from strings like '£42,203'."""
    if pd.isna(val):
        return 0.0
    nums = re.findall(r"[\d,]+", str(val))
    if nums:
        return float(nums[0].replace(",", ""))
    return 0.0


def parse_distance_y(val) -> float:
    """Distance in yards already numeric."""
    return safe_float(val)


def parse_distance_f(val) -> float:
    """Distance in furlongs."""
    return safe_float(val)


def parse_rating_band(val) -> Optional[str]:
    """Normalize rating band like '0-140' or '0-150'."""
    if pd.isna(val):
        return None
    return str(val).strip()


def parse_age_band(val) -> Optional[str]:
    if pd.isna(val):
        return None
    return str(val).strip()


def parse_headgear_change(val) -> bool:
    """headgear_first is TRUE/FALSE string."""
    if isinstance(val, str):
        return val.upper() == "TRUE"
    return bool(val)


def clean_raw_csv(path: Path) -> pd.DataFrame:
    """
    Main entry point: read raw CSV and return cleaned DataFrame.
    """
    print(f"Reading raw CSV: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    print(f"Raw rows: {len(df):,} | cols: {len(df.columns)}")

    # Normalize column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Drop completely empty rows
    df.dropna(how="all", inplace=True)

    # Core race identifiers
    df["course"] = df.get("course", pd.Series("", index=df.index)).astype(str).str.strip()
    df["off_time"] = df.get("off_time", pd.Series("", index=df.index)).astype(str).str.strip()
    df["race_name"] = df.get("race_name", pd.Series("", index=df.index)).astype(str).str.strip()
    df["race_id"] = df.get("race_id", pd.Series("", index=df.index)).astype(str).str.strip()

    # Horse identifiers
    df["horse_name"] = df.get("name", pd.Series("", index=df.index)).astype(str).str.strip()
    df["horse_id"] = df.get("horse_id", pd.Series("", index=df.index)).astype(str).str.strip()

    # Numeric conversions with safety
    for col, func in [
        ("age", safe_int),
        ("number", safe_int),
        ("draw", lambda x: safe_int(x) if pd.notna(x) else None),
        ("lbs", safe_float),
        ("ofr", safe_float),
        ("rpr", safe_float),
        ("ts", safe_float),
        ("field_size", safe_int),
        ("prize", parse_prize),
        ("distance_y", parse_distance_y),
        ("distance_f", parse_distance_f),
    ]:
        if col in df.columns:
            df[col] = df[col].apply(func)
        else:
            df[col] = np.nan

    # Categorical / string
    df["sex"] = df.get("sex", pd.Series("", index=df.index)).astype(str).str.strip()
    df["sex_code"] = df.get("sex_code", pd.Series("", index=df.index)).astype(str).str.strip()
    df["going"] = df.get("going", pd.Series("", index=df.index)).astype(str).str.strip()
    df["race_type"] = df.get("race_type", pd.Series("", index=df.index)).astype(str).str.strip()
    df["surface"] = df.get("surface", pd.Series("", index=df.index)).astype(str).str.strip()
    df["pattern"] = df.get("pattern", pd.Series("", index=df.index)).astype(str).str.strip()
    df["handicap"] = df.get("handicap", pd.Series("", index=df.index)).astype(str).str.upper().map({"TRUE": True, "FALSE": False, "": None}).fillna(False)
    df["headgear"] = df.get("headgear", pd.Series("", index=df.index)).astype(str).str.strip()
    df["headgear_first"] = df.get("headgear_first", pd.Series(False, index=df.index)).apply(parse_headgear_change)

    # Trainer / jockey
    df["trainer"] = df.get("trainer", pd.Series("", index=df.index)).astype(str).str.strip()
    df["jockey"] = df.get("jockey", pd.Series("", index=df.index)).astype(str).str.strip()
    if "jockey_allowance" in df.columns:
        df["jockey_allowance"] = df["jockey_allowance"].apply(safe_float)
    else:
        df["jockey_allowance"] = np.nan

    # Date parsing
    for col, func in [
        ("date", parse_date),
        ("dob", parse_date),
    ]:
        if col in df.columns:
            df[col] = df[col].apply(func)
        else:
            df[col] = np.nan

    # Days since last run (from 'last_run' column if numeric, else from date inference)
    df["last_run"] = df.get("last_run", np.nan).apply(safe_float)
    df["days_since_run"] = df["last_run"]

    # Form string
    df["form"] = df.get("form", pd.Series("", index=df.index)).astype(str).str.strip()

    # Text fields
    df["comment"] = df.get("comment", pd.Series("", index=df.index)).astype(str).str.strip()
    df["spotlight"] = df.get("spotlight", pd.Series("", index=df.index)).astype(str).str.strip()
    df["quotes"] = df.get("quotes", pd.Series("", index=df.index)).astype(str).str.strip()

    # Stats columns (keep as strings for later parsing)
    for col in [
        "stats_horse_course",
        "stats_horse_going",
        "stats_horse_distance",
    ]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Numeric stats
    for col, func in [
        ("stats_trainer_last_14_wins", safe_float),
        ("stats_trainer_last_14_runs", safe_float),
        ("stats_trainer_ovr_wins", safe_float),
        ("stats_trainer_ovr_runs", safe_float),
        ("stats_jockey_ovr_wins", safe_float),
        ("stats_jockey_ovr_runs", safe_float),
        ("stats_jockey_last_14_wins", safe_float),
        ("stats_jockey_last_14_runs", safe_float),
        ("stats_trainer_last_14_profit", safe_float),
        ("stats_jockey_last_14_profit", safe_float),
        ("stats_trainer_ovr_profit", safe_float),
        ("stats_trainer_ovr_wins_pct", safe_float),
        ("stats_jockey_ovr_wins_pct", safe_float),
        ("trainer_14_days_wins", safe_float),
        ("trainer_14_days_runs", safe_float),
    ]:
        if col in df.columns:
            df[col] = df[col].apply(func)
        else:
            df[col] = np.nan

    # Wind surgery flags
    df["wind_surgery_first"] = df.get("wind_surgery_first", pd.Series(False, index=df.index)).apply(parse_headgear_change)
    df["wind_surgery_second"] = df.get("wind_surgery_second", pd.Series(False, index=df.index)).apply(parse_headgear_change)

    # Non-runner flag
    df["non_runner"] = df.get("non_runner", pd.Series(False, index=df.index)).apply(parse_headgear_change)

    print(f"Cleaned rows: {len(df):,}")
    return df


if __name__ == "__main__":
    import sys
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/2026-04-18.csv")
    df = clean_raw_csv(path)
    print(df.head())

