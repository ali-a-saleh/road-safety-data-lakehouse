from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
df = pd.read_csv(root / 'data/raw/collisions_2024.csv', dtype=str)
print('SHAPE', df.shape)
print('COLUMNS', df.columns.tolist())
print(df.head(2).to_string(index=False))
book = pd.ExcelFile(root / 'data/raw/data_guide.xlsx')
print('SHEETS', book.sheet_names)
codes = pd.read_excel(book, sheet_name=0)
for field in ['police_force', 'collision_severity', 'road_type', 'speed_limit', 'urban_or_rural_area']:
    print(field, codes[(codes['table']=='collision') & (codes['field name']==field)].to_string(index=False))
    print('Observed', df[field].value_counts(dropna=False).to_dict())
print('Duplicates', df.collision_index.duplicated().sum())
