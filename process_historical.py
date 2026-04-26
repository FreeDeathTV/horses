"""
Process historical race results from 2026 part i.json into training format.
"""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def parse_sp(sp_str):
    """Parse SP string like '5/2F', '10/1', '11/8' to decimal odds."""
    if not sp_str or sp_str == "-":
        return None
    
    # Remove F (favourite), J (joint favourite), etc.
    clean = sp_str.replace("F", "").replace("J", "").strip()
    
    # Handle fractions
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
    
    # Handle decimal
    try:
        return float(clean)
    except ValueError:
        pass
    
    return None


def process_historical_data():
    with open("2026 part i.json") as f:
        data = json.load(f)
    
    print(f"Total rows in historical data: {len(data)}")
    
    # Group by race
    races = defaultdict(list)
    for row in data:
        rid = row.get("race_id")
        if rid:
            races[rid].append(row)
    
    print(f"Total unique races: {len(races)}")
    
    # Process each race
    results = []
    skipped_races = 0
    included_races = 0
    
    for rid, entries in races.items():
        # Check if we have numeric positions for most horses
        numeric_entries = []
        non_completion_entries = []
        
        for e in entries:
            pos = e.get("pos", "")
            if str(pos).isdigit():
                numeric_entries.append(e)
            else:
                non_completion_entries.append(e)
        
        # Need at least 4 finishers to be useful
        if len(numeric_entries) < 4:
            skipped_races += 1
            continue
        
        # Determine max position (number of finishers)
        max_pos = max(int(e["pos"]) for e in numeric_entries)
        
        # Include all numeric finishers
        for e in numeric_entries:
            sp_decimal = parse_sp(e.get("sp", ""))
            results.append({
                "race_id": str(rid),
                "horse_name": e["horse"],
                "finish_pos": int(e["pos"]),
                "sp": e.get("sp", ""),
                "sp_decimal": sp_decimal,
                "course": e.get("course", ""),
                "date": e.get("date", ""),
                "is_top3": 1 if int(e["pos"]) <= 3 else 0,
            })
        
        # Non-completions are not top-3
        for e in non_completion_entries:
            sp_decimal = parse_sp(e.get("sp", ""))
            results.append({
                "race_id": str(rid),
                "horse_name": e["horse"],
                "finish_pos": e.get("pos", ""),  # F, PU, UR
                "sp": e.get("sp", ""),
                "sp_decimal": sp_decimal,
                "course": e.get("course", ""),
                "date": e.get("date", ""),
                "is_top3": 0,
            })
        
        included_races += 1
    
    print(f"Included races: {included_races}")
    print(f"Skipped races (too few finishers): {skipped_races}")
    print(f"Total result entries: {len(results)}")
    
    # Save
    df = pd.DataFrame(results)
    
    # Also save in manual_results format
    manual_results = []
    for r in results:
        entry = {
            "race_id": r["race_id"],
            "horse_name": r["horse_name"],
            "finish_pos": r["finish_pos"],
            "sp": r["sp"],
        }
        manual_results.append(entry)
    
    with open("data/processed/manual_results_historical.json", "w") as f:
        json.dump(manual_results, f, indent=2)
    
    print(f"\nSaved to data/processed/manual_results_historical.json")
    
    # Stats
    print(f"\nTop-3 rate: {df['is_top3'].mean():.1%}")
    print(f"Races with SP data: {df['sp_decimal'].notna().sum()}/{len(df)}")
    
    return df


if __name__ == "__main__":
    process_historical_data()
