"""Open only the committed Part 1 Gold snapshot and verify its grain and integrity."""
from pathlib import Path
import hashlib
import json
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent


def open_gold():
    directory = ROOT / 'gold_snapshot'
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    con = duckdb.connect()
    con.execute('CREATE SCHEMA gold')
    expected = {'fact_collision','dim_date','dim_location','dim_road','dim_severity'}
    assert {entry['table'].split('.')[1] for entry in manifest['tables']}==expected
    for item in manifest['tables']:
        path = directory / item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'], f'Checksum mismatch: {path.name}'
        table = item['table'].split('.')[1]
        con.execute(f"CREATE VIEW gold.{table} AS SELECT * FROM read_parquet('{path.as_posix()}')")
        assert con.execute(f'SELECT count(*) FROM gold.{table}').fetchone()[0]==item['rows']
    return con, manifest


def validate_gold(con):
    checks = []
    def add(name,value):
        checks.append({'check':name,'violations':int(value)})
    for table,key in [('fact_collision','collision_id'),('dim_date','date_key'),('dim_location','location_key'),
                      ('dim_road','road_key'),('dim_severity','severity_key')]:
        add(f'{table}: nonnull unique primary key',con.execute(
            f'SELECT count(*)-count(DISTINCT {key}) FROM gold.{table}').fetchone()[0])
    for table,key in [('dim_date','date_key'),('dim_location','location_key'),('dim_road','road_key'),('dim_severity','severity_key')]:
        add(f'fact -> {table}: no missing references',con.execute(f'''SELECT count(*) FROM gold.fact_collision f
            LEFT JOIN gold.{table} d USING ({key}) WHERE d.{key} IS NULL''').fetchone()[0])
    add('all records in 2024; positive integer measures; one collision per fact',con.execute('''SELECT count(*)
        FROM gold.fact_collision f JOIN gold.dim_date d USING(date_key)
        WHERE d.year<>2024 OR f.casualty_count IS NULL OR f.casualty_count<1
        OR f.vehicle_count IS NULL OR f.vehicle_count<1 OR f.collision_count IS DISTINCT FROM 1''').fetchone()[0])
    add('severity categories exactly Fatal/Serious/Slight',con.execute('''SELECT count(*) FROM gold.dim_severity
        WHERE severity_key NOT IN (1,2,3) OR severity IS NULL''').fetchone()[0])
    joined_count = con.execute('''SELECT count(*) FROM gold.fact_collision
        JOIN gold.dim_date USING(date_key) JOIN gold.dim_location USING(location_key)
        JOIN gold.dim_road USING(road_key) JOIN gold.dim_severity USING(severity_key)''').fetchone()[0]
    count = con.execute('SELECT count(*) FROM gold.fact_collision').fetchone()[0]
    add('four dimension joins preserve fact row count',abs(joined_count-count))
    calendar = con.execute('SELECT count(DISTINCT full_date) FROM gold.dim_date WHERE year=2024').fetchone()[0]
    add('complete 2024 calendar coverage (366 days)',abs(calendar-366))
    assert count==100927
    result = pd.DataFrame(checks)
    assert result.violations.sum()==0,result
    return result
