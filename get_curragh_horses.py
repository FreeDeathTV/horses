import pandas as pd
df = pd.read_csv('data/raw/2026-04-19.csv')
df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
curragh = df[df['course'] == 'Curragh']

# Map off_time to race_id
for rid, grp in curragh.groupby('race_id'):
    off_time = grp.iloc[0]['off_time']
    race_name = grp.iloc[0]['race_name']
    print(f'Race {rid} ({off_time}): {race_name}')
    for _, row in grp.iterrows():
        print(f'  {row["number"]}. {row["name"]}')
    print()

