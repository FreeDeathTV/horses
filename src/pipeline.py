"""
End-to-End Pipeline

Orchestrates the full flow:
    raw CSV  →  clean  →  engineer features  →  normalize  →  score  →  analyze

Produces a scored racecard ready for betting decisions.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure src/ is on path when run from project root
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_cleaner import clean_raw_csv
from feature_engineer import engineer_features
from market_proxy import add_market_proxy_features
from model import ScoringEngine
from normalizer import normalize_features
from race_analyzer import analyze_race


def process_racecard(raw_path: Path, model_path: Optional[Path] = None) -> pd.DataFrame:
    """Process a single raw CSV through the full pipeline."""
    print(f"\n{'='*60}")
    print(f"Processing: {raw_path.name}")
    print(f"{'='*60}")

    # 1. Clean
    df = clean_raw_csv(raw_path)

    # 2. Engineer features
    df = engineer_features(df)

    # 3. Normalize (race-level)
    df = normalize_features(df)

    # 4. Market proxy signal
    df = add_market_proxy_features(df)

    # 5. Score (heuristic fallback or trained ML)
    engine = ScoringEngine(model_path=model_path)
    df = engine.predict(df)

    # 6. Race analysis (pace, value, etc.)
    df = analyze_race(df)

    print(f"Pipeline complete: {len(df)} horses scored across {df['race_id'].nunique()} races")
    return df


def build_racecard(raw_paths: list[Path], out_path: Path, model_path: Optional[Path] = None) -> None:
    """Process multiple raw CSVs and write a single scored racecard."""
    dfs = [process_racecard(p, model_path=model_path) for p in raw_paths]
    combined = pd.concat(dfs, ignore_index=True)

    combined.to_parquet(out_path, index=False)
    print(f"\n{'='*60}")
    print(f"Wrote scored racecard: {out_path}")
    print(f"  Total horses: {len(combined):,}")
    print(f"  Total races:  {combined['race_id'].nunique():,}")
    print(f"{'='*60}")

    # Quick preview: top pick per race
    print("\nTop pick per race (preview):")
    top = combined.loc[combined.groupby("race_id")["model_probability"].idxmax()]
    preview_cols = ["race_id", "course", "off_time", "horse_name", "model_probability", "predicted_rank"]
    available_cols = [c for c in preview_cols if c in top.columns]
    print(top[available_cols].head(10).to_string(index=False))


def build_training_dataset(raw_dir: Path, results_file: Path, out_path: Path) -> None:
    """Build train.parquet from raw racecards + manual results."""
    from results_ingester import ingest_results

    raw_files = sorted(raw_dir.glob("*.csv"))
    dfs = []
    for f in raw_files:
        df = clean_raw_csv(f)
        df = engineer_features(df)
        df = normalize_features(df)
        df = add_market_proxy_features(df)
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    results = json.loads(results_file.read_text(encoding="utf-8"))
    train_df = ingest_results(combined, results)
    train_df.to_parquet(out_path, index=False)
    print(f"Training dataset: {out_path} ({len(train_df)} rows, {train_df['finish_rank'].notna().sum()} with results)")


def main():
    parser = argparse.ArgumentParser(
        description="Horse racing prediction pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["predict", "train", "evaluate"],
        default="predict",
        help="Pipeline mode",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing raw .csv files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/racecard_scored.parquet"),
        help="Output parquet path (predict mode)",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/processed/manual_results.json"),
        help="Path to manual results JSON (train mode)",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=Path("data/processed/train.parquet"),
        help="Output train parquet path (train mode)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to trained .pkl model (predict mode)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.csv",
        help="Glob pattern for raw files",
    )
    args = parser.parse_args()

    if args.mode == "predict":
        raw_files = sorted(args.raw_dir.glob(args.pattern))
        if not raw_files:
            print(f"No files matching '{args.pattern}' in {args.raw_dir}")
            return
        print(f"Found {len(raw_files)} raw file(s) in {args.raw_dir}")
        build_racecard(raw_files, args.out, model_path=args.model)

    elif args.mode == "train":
        if not args.results.exists():
            print(f"Results file not found: {args.results}")
            return
        build_training_dataset(args.raw_dir, args.results, args.train_out)

    elif args.mode == "evaluate":
        # Load scored racecard and results, compute metrics
        if not args.out.exists():
            print(f"Scored racecard not found: {args.out}")
            return
        scored = pd.read_parquet(args.out)
        if not args.results.exists():
            print(f"Results file not found: {args.results}")
            return
        from results_ingester import ingest_results
        results = json.loads(args.results.read_text(encoding="utf-8"))
        eval_df = ingest_results(scored, results)
        # Top-1 accuracy per race
        top1 = eval_df.loc[eval_df.groupby("race_id")["model_probability"].idxmax()]
        acc = top1["is_winner"].mean()
        print(f"\nTop-1 accuracy (winner picked): {acc:.1%}")
        # Top-3 accuracy
        top3 = eval_df[eval_df["predicted_rank"] <= 3]
        top3_acc = top3["is_top3"].mean()
        print(f"Top-3 accuracy (pick in top3): {top3_acc:.1%}")
        # Probability spread
        spread = eval_df.groupby("race_id")["model_probability"].agg(lambda x: x.max() - x.min())
        print(f"Avg probability spread: {spread.mean():.4f}")


if __name__ == "__main__":
    main()

