"""
Convert 2026 part i.csv into manual_results.json format for pipeline training.
"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def parse_sp(sp_str):
    """Parse SP string like '5/2F', '10/1', '11/8' to decimal odds."""
    if not sp_str or pd.isna(sp_str) or sp_str == "-":
        return None

    clean = str(sp_str).replace("F", "").replace("J", "").strip()

    if "/" in clean:
        parts = clean.split("/")
        if len(parts) == 2:
            try:
                num = float(parts[0])
                den = float(parts[1])
                if den > 0:
                    return 1 + num / den
            except ValueError:
                pass

    try:
        return float(clean)
    except ValueError:
        pass

    return None


def process_csv_results():
    df = pd.read_csv("2026 part i.csv")
    print(f"Total rows in CSV: {len(df)}")

    # Group by race
    races = defaultdict(list)
    for _, row in df.iterrows():
        rid = row.get("race_id")
        if pd.notna(rid):
            races[str(int(rid))].append(row)

    print(f"Total unique races: {len(races)}")

    results = []
    skipped_races = 0
    included_races = 0

    for rid, entries in races.items():
        # Separate numeric finishers from non-completions
        numeric_entries = []
        non_completion_entries = []

        for e in entries:
            pos = str(e.get("pos", "")).strip()
            if pos.isdigit():
                numeric_entries.append(e)
            else:
                non_completion_entries.append(e)

        # Need at least 4 finishers
        if len(numeric_entries) < 4:
            skipped_races += 1
            continue

        # Add all numeric finishers
        for e in numeric_entries:
            results.append({
                "race_id": rid,
                "horse_name": str(e.get("horse", "")).strip(),
                "finish_pos": int(e["pos"]),
                "sp": str(e.get("sp", "")).strip() if pd.notna(e.get("sp")) else "",
            })

        # Add non-completions (they didn't finish top-3)
        for e in non_completion_entries:
            results.append({
                "race_id": rid,
                "horse_name": str(e.get("horse", "")).strip(),
                "finish_pos": str(e.get("pos", "")).strip(),
                "sp": str(e.get("sp", "")).strip() if pd.notna(e.get("sp")) else "",
            })

        included_races += 1

    print(f"Included races: {included_races}")
    print(f"Skipped races (too few finishers): {skipped_races}")
    print(f"Total result entries: {len(results)}")

    # Save
    output_path = Path("data/processed/manual_results_historical.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved to {output_path}")

    # Quick stats
    top3_count = sum(1 for r in results if isinstance(r["finish_pos"], int) and r["finish_pos"] <= 3)
    print(f"Top-3 entries: {top3_count} ({top3_count/len(results):.1%})")

    return results


if __name__ == "__main__":
    process_csv_results()

