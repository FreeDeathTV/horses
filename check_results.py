import json
with open('data/processed/manual_results.json') as f:
    data = json.load(f)
print(type(data))
for race in data:
    race_id = race.get('race_id')
    if str(race_id) in ['915377', '915378']:
        print(f'=== RACE {race_id} ===')
        print(f'Course: {race.get(course)}')
        print(f'Time: {race.get(off_time)}')
        print(f'Winners: {race.get(winners, [])}')
        print()
