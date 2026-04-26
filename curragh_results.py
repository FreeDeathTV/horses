import json

# Curragh race results from 19 Apr 2026
# Mapping: race_id -> {horse_name: finish_pos}
curragh_results = {
    "918173": {  # 13:15 - Arizona Blaze
        "Star Prospect": 1,
        "Carry The Flag": 2,
        "What A Girl Wants": 3,
        "Arizona Raider": 99,
        "Blixen Force": 99,
        "Belle Island": 99,
    },
    "918175": {  # 13:50 - SIS Handicap
        "Stag Night": 1,
        "Likedbymike": 2,
        "Noble Nation": 3,
        "Gazelle dOr": 99,
        "Sommelier": 99,
        "Sarahmae": 99,
        "Buddy Batt": 99,
        "Shadow Of The Moon": 99,
        "Cuban Grey": 99,
        "Ribble Emperor": 99,
    },
    "918172": {  # 14:25 - EBF Maiden
        "Great Barrier Reef": 1,
        "Ischgl": 2,
        "Bull Shark": 3,
        "Duke Of Arrakis": 99,
        "Frogs Hollow Creek": 99,
        "New Mexico": 99,
        "Santerno": 99,
    },
    "918178": {  # 15:00 - Final Furlong Handicap
        "Bint Majestic Roi": 1,
        "Reposado": 2,
        "Alnofoor": 3,
        "Eichan San": 4,
        "Carrigans Grove": 99,
        "Go Out": 99,
        "Astute Power": 99,
        "Rappell": 99,
        "Blue Anthem": 99,
        "Royal Impact": 99,
        "Nouvel Espoir": 99,
        "Angel Of Promise": 99,
        "Rosato": 99,
        "William F Browne": 99,
        "Aboveheronlysky": 99,
        "The Love Machine": 99,
        "Oppenheimer": 99,
        "Apothic Red": 99,
        "Andosky": 99,
        "Fontaine Khaled": 99,
        "Art Of Unity": 99,
    },
    "916759": {  # 15:35 - Alleged Stakes
        "Starford": 1,
        "Beset": 2,
        "Red Letter": 3,
        "Trustyourinstinct": 99,
        "Eastwatch": 99,
        "Edward Hamilton": 99,
        "Green Impact": 99,
        "Omni Man": 99,
        "Royal Rhyme": 99,
        "Twain": 99,
        "Bubble Gum": 99,
        "Carolina Jetstream": 99,
    },
    "918174": {  # 16:10 - Bermingham Maiden
        "Thenandnow": 1,
        "Cool Azul": 2,
        "Starman Tom": 3,
        "Bartolito": 99,
        "Classical Symphony": 99,
        "Dreaminthejungle": 99,
        "A Good Yarn": 99,
        "Cantilever": 99,
        "Changing Direction": 99,
        "Concaire": 99,
        "New Divide": 99,
        "Ragaire": 99,
        "Threebiggulps": 99,
        "Tide Of Fortune": 99,
        "Cactus": 99,
        "Gilts": 99,
        "Glen And Tonic": 99,
        "Grande Cuvee": 99,
        "Lar Na Coille": 99,
        "Magna Kotcha": 99,
        "Miss Moore Cen": 99,
        "Ochtar Againn": 99,
        "Spiritofthedawn": 99,
        "Sweet Baby Zou": 99,
    },
    "918176": {  # 16:45 - Safe Gambling Handicap
        "Merisi Diamond": 1,
        "Red Charlie": 2,
        "Lady Mary Heath": 3,
        "Blues Emperor": 4,
        "Real Force": 99,
        "Earls": 99,
        "San Aer": 99,
        "Smoke Them Out": 99,
        "Sun Soldier": 99,
        "Jon Riggens": 99,
        "Local Lad": 99,
        "Lahore Da King": 99,
        "Loingseoir": 99,
        "Hexagonal": 99,
        "Goal Exceeded": 99,
        "L L Koulsty": 99,
        "Mickey The Steel": 99,
    },
}

# Convert to flat list format
entries = []
for race_id, horses in curragh_results.items():
    for horse_name, finish_pos in horses.items():
        entries.append({
            "race_id": race_id,
            "horse_name": horse_name,
            "finish_pos": finish_pos,
        })

# Load existing results
with open('data/processed/manual_results.json') as f:
    existing = json.load(f)

# Append new entries
combined = existing + entries

# Save back
with open('data/processed/manual_results.json', 'w') as f:
    json.dump(combined, f, indent=2)

print(f"Added {len(entries)} new results")
print(f"Total results: {len(combined)}")

