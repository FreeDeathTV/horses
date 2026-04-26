import pandas as pd
df = pd.read_csv('data/raw/2026-04-19.csv')
df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
curragh = df[df['course'] == 'Curragh']
print('Curragh races:')
for rid, grp in curragh.groupby('race_id'):
    off_time = grp.iloc[0]['off_time']
    race_name = grp.iloc[0]['race_name']
    print(f'  Race ID {rid}: {off_time} - {race_name} - {len(grp)} horses')

