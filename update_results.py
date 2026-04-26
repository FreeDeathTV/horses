"""
Comprehensive results updater with proper positions and SP odds.
"""

import json
from pathlib import Path

# Load existing
path = Path("data/processed/manual_results.json")
with open(path) as f:
    data = json.load(f)

# Cre:te lookup by (race_id, horse_name)
results_map = {(r["race_id"], r["horse_name"]): r for r in data}

# === Curragh 19 Apr 2026 RACES WITH FULL DETAILS ===

# Race 918173 - 13:15: Arizona Blaze EBF Race (6 runners)
race_918173 = [
    {"horse": "Star Prospect", "pos": 1, "sp": "9/2"},
    {"horse": "Carry The Flag", "pos": 2, "sp": "5/2"},
    {"horse": "What A Girl Wants", "pos": 3, "sp": "7/1"},
    {"horse": "Blixen Force", "pos": 4, "sp": "6/5F"},
    {"horse": "Arizona Raider", "pos": 5, "sp": "50/1"},
    {"horse": "Belle Island", "pos": 6, "sp": "14/1"},
]

# Race 918175 - 13:50: SIS Handicap (10 runners)
race_918175 = [
    {"horse": "Stag Night", "pos": 1, "sp": "3/1F"},
    {"horse": "Likedbymike", "pos": 2, "sp": "9/2"},
    {"horse": "Noble Nation", "pos": 3, "sp": "4/1"},
    {"horse": "Sommelier", "pos": 4, "sp": "40/1"},
    {"horse": "Buddy Batt", "pos": 5, "sp": "7/1"},
    {"horse": "Sarahmae", "pos": 6, "sp": "16/1"},
    {"horse": "Gazelle d'Or", "pos": 7, "sp": "12/1"},  # Note: apostrophe in name
    {"horse": "Shadow Of The Moon", "pos": 8, "sp": "11/1"},
    {"horse": "Cuban Grey", "pos": 9, "sp": "11/2"},
    {"horse": "Ribble Emperor", "pos": 10, "sp": "18/1"},
]

# Race 918172 - 14:25: EBF Maiden (7 runners)
race_918172 = [
    {"horse": "Great Barrier Reef", "pos": 1, "sp": "4/9F"},
    {"horse": "Ischgl", "pos": 2, "sp": "100/1"},
    {"horse": "Bull Shark", "pos": 3, "sp": "3/1"},
    {"horse": "Duke Of Arrakis", "pos": 4, "sp": "14/1"},
    {"horse": "Santerno", "pos": 5, "sp": "7/1"},
    {"horse": "New Mexico", "pos": 6, "sp": "50/1"},
    {"horse": "Frogs Hollow Creek", "pos": 7, "sp": "150/1"},
]

# Race 918178 - 15:00: Final Furlong Handicap (21 runners)
race_918178 = [
    {"horse": "Bint Majestic Roi", "pos": 1, "sp": "6/1"},
    {"horse": "Reposado", "pos": 2, "sp": "11/1"},
    {"horse": "Alnofoor", "pos": 3, "sp": "100/30F"},
    {"horse": "Eichan San", "pos": 4, "sp": "14/1"},
    {"horse": "Royal Impact", "pos": 5, "sp": "4/1"},
    {"horse": "Apothic Red", "pos": 6, "sp": "50/1"},
    {"horse": "Go Out", "pos": 7, "sp": "20/1"},
    {"horse": "Carrigans Grove", "pos": 8, "sp": "16/1"},
    {"horse": "Rosato", "pos": 9, "sp": "9/1"},
    {"horse": "Rappell", "pos": 10, "sp": "20/1"},
    {"horse": "Oppenheimer", "pos": 11, "sp": "20/1"},
    {"horse": "Art Of Unity", "pos": 12, "sp": "22/1"},
    {"horse": "Blue Anthem", "pos": 13, "sp": "14/1"},
    {"horse": "Andosky", "pos": 14, "sp": "18/1"},
    {"horse": "Fontaine Khaled", "pos": 15, "sp": "28/1"},
    {"horse": "Aboveheronlysky", "pos": 16, "sp": "25/1"},
    {"horse": "William F Browne", "pos": 17, "sp": "18/1"},
    {"horse": "Nouvel Espoir", "pos": 18, "sp": "40/1"},
    {"horse": "The Love Machine", "pos": 19, "sp": "80/1"},
    {"horse": "Angel Of Promise", "pos": 20, "sp": "33/1"},
    {"horse": "Astute Power", "pos": 21, "sp": "50/1"},
]

updated_count = 0

# Build updates
all_updates = {
    "918173": race_918173,
    "918175": race_918175,
    "918172": race_918172,
    "918178": race_918178,
}

for race_id, entries in all_updates.items():
    for entry in entries:
        key = (race_id, entry["horse"])
        
        # Check if entry exists
        if key in results_map:
            # Update existing
            results_map[key]["finish_pos"] = entry["pos"]
            results_map[key]["sp"] = entry["sp"]
            updated_count += 1
        else:
            # Add new entry
            data.append({
                "race_id": race_id,
                "horse_name": entry["horse"],
                "finish_pos": entry["pos"],
                "sp": entry["sp"],
            })
            # Update map
            results_map[key] = data[-1]
            updated_count += 1

# Special handling - Gazelle d'Or might be stored as Gazelle dOr without apostrophe
# Check for Gazelle dOr in results
if ("918175", "Gazelle dOr") in results_map:
    del results_map[("918175", "Gazelle dOr")]
    # Remove from data list too
    data = [r for r in data if not (r["race_id"] == "918175" and r.get("horse_name") == "Gazelle dOr")]

# Also remove old entries with pos=99
old_99 = [r for r in data if r.get("finish_pos") == 99]
for r in old_99:
    data.remove(r)
    if (r["race_id"], r["horse_name"]) in results_map:
        del results_map[(r["race_id"], r["horse_name"])]

print(f"Updated/added {updated_count} entries")
print(f"Total entries in file: {len(data)}")

# Verify
for race_id in ["918173", "918175", "918172", "918178"]:
    race_entries = [r for r in data if r["race_id"] == race_id]
    positions = sorted([r["finish_pos"] for r in race_entries])
    print(f"Race {race_id}: {len(race_entries)} horses, positions: {positions}")

# Save
with open(path, 'w') as f:
    json.dump(data, f, indent=2)

print(f"\nSaved to {path}")
