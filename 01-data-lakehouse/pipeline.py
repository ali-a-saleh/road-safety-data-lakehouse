"""Incremental monthly batches in DuckLake; every selected batch is one transaction."""
from datetime import date, datetime, timezone
from pathlib import Path
import hashlib
import uuid
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIELDS = ['collision_index', 'collision_year', 'collision_ref_no', 'date', 'police_force',
          'collision_severity', 'number_of_vehicles', 'number_of_casualties',
          'road_type', 'speed_limit', 'urban_or_rural_area']
CODE_FIELDS = ['police_force', 'collision_severity', 'road_type', 'speed_limit', 'urban_or_rural_area']


def connect(lake_directory=None):
    directory = Path(lake_directory) if lake_directory else ROOT / 'lakehouse/incremental'
    directory.mkdir(parents=True, exist_ok=True)
    extensions = ROOT / 'data/extensions'
    extensions.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET extension_directory='{extensions.as_posix()}'")
    con.execute('INSTALL ducklake')
    con.execute('LOAD ducklake')
    con.execute(f"ATTACH 'ducklake:{directory.as_posix()}/catalog.ducklake' AS lake "
                f"(DATA_PATH '{directory.as_posix()}/files')")
    con.execute('USE lake')
    for schema in ['bronze', 'silver', 'gold', 'audit']:
        con.execute(f'CREATE SCHEMA IF NOT EXISTS {schema}')
    return con


def table_exists(con, schema, table):
    return con.execute('''SELECT count(*) FROM information_schema.tables
        WHERE table_catalog=current_database() AND table_schema=? AND table_name=?''',
        [schema, table]).fetchone()[0] > 0


def replace_batch(con, table, select_sql, load_date):
    """Create an empty destination once, then replace only this load_date."""
    con.execute(f'CREATE TABLE IF NOT EXISTS {table} AS {select_sql} LIMIT 0')
    con.execute(f'DELETE FROM {table} WHERE load_date=?', [load_date])
    con.execute(f'INSERT INTO {table} {select_sql}')


def read_codes():
    codes = pd.read_excel(ROOT / 'data/raw/data_guide.xlsx', sheet_name='2024_code_list')
    codes = codes[codes['table'].eq('collision') & codes['field name'].isin(CODE_FIELDS)].copy()
    codes['code'] = pd.to_numeric(codes['code/format'], errors='coerce').astype('Int64')
    codes = codes.dropna(subset=['code', 'label'])[['field name', 'code', 'label']]
    codes.columns = ['field_name', 'code', 'label']
    assert not codes.duplicated(['field_name', 'code']).any()
    return codes


def ingest(con, load_date, batches_root=None):
    """Read only CSVs inside the selected load-date folder. Caller owns transaction."""
    batch_root = Path(batches_root) if batches_root else ROOT / 'data/batches'
    folder = batch_root / load_date.isoformat()
    paths = sorted(folder.glob('*.csv'))
    if not paths:
        raise FileNotFoundError(f'No CSV files for load_date {load_date} in {folder}')
    load_id, timestamp = str(uuid.uuid4()), datetime.now(timezone.utc)
    frames, logs, expected_columns = [], [], None
    for path in paths:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        columns = list(raw.columns)
        if not set(FIELDS).issubset(columns):
            raise ValueError(f'Required source columns missing in {path.name}')
        if expected_columns is not None and columns != expected_columns:
            raise ValueError('Batch CSV schemas differ')
        expected_columns = columns
        logs.append({'load_date':load_date, 'load_id':load_id, 'source_name':path.name,
                     'ingested_at':timestamp, 'input_rows':len(raw), 'source_columns':len(columns),
                     'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        raw['source_name'], raw['ingested_at'], raw['load_id'] = path.name, timestamp, load_id
        raw['load_date'] = load_date
        raw['source_row_number'] = range(1, len(raw)+1)
        frames.append(raw)
    raw = pd.concat(frames, ignore_index=True)
    if raw.empty:
        raise ValueError('Empty batch is not supported; use an explicit deletion workflow')
    codes = read_codes()
    con.register('code_input', codes)
    if table_exists(con, 'bronze', 'codes'):
        existing = con.execute('SELECT * FROM bronze.codes ORDER BY field_name,code').df()
        pd.testing.assert_frame_equal(existing, codes.sort_values(['field_name','code']).reset_index(drop=True), check_dtype=False)
    else:
        con.execute('CREATE TABLE bronze.codes AS SELECT * FROM code_input')
    con.register('raw_input', raw)
    replace_batch(con, 'bronze.collisions', 'SELECT * FROM raw_input', load_date)
    log = pd.DataFrame(logs)
    con.register('load_input', log)
    con.execute('CREATE TABLE IF NOT EXISTS audit.loads AS SELECT * FROM load_input LIMIT 0')
    con.execute('INSERT INTO audit.loads SELECT * FROM load_input')
    stored = con.execute('''SELECT * FROM bronze.collisions WHERE load_date=?
                          ORDER BY source_name,source_row_number''', [load_date]).df()
    original = raw.sort_values(['source_name','source_row_number']).reset_index(drop=True)
    pd.testing.assert_frame_equal(original[expected_columns], stored[expected_columns], check_dtype=False)
    return log


def clean(con, load_date):
    """Validate only the current Bronze batch; prior trusted rows are not recleaned."""
    con.execute('''CREATE OR REPLACE TEMP TABLE typed AS
        SELECT *, nullif(trim(collision_index),'') AS collision_id,
        CASE WHEN regexp_full_match(trim(collision_year),'[0-9]+') THEN try_cast(collision_year AS INTEGER) END AS year_value,
        try_strptime(trim(date), '%d/%m/%Y')::DATE AS collision_date,
        CASE WHEN regexp_full_match(trim(police_force),'-?[0-9]+') THEN try_cast(police_force AS INTEGER) END AS police_code,
        CASE WHEN regexp_full_match(trim(collision_severity),'-?[0-9]+') THEN try_cast(collision_severity AS INTEGER) END AS severity_code,
        CASE WHEN regexp_full_match(trim(number_of_vehicles),'[0-9]+') THEN try_cast(number_of_vehicles AS INTEGER) END AS vehicle_count,
        CASE WHEN regexp_full_match(trim(number_of_casualties),'[0-9]+') THEN try_cast(number_of_casualties AS INTEGER) END AS casualty_count,
        CASE WHEN regexp_full_match(trim(road_type),'-?[0-9]+') THEN try_cast(road_type AS INTEGER) END AS road_code,
        CASE WHEN regexp_full_match(trim(speed_limit),'-?[0-9]+') THEN try_cast(speed_limit AS INTEGER) END AS speed_code,
        CASE WHEN regexp_full_match(trim(urban_or_rural_area),'-?[0-9]+') THEN try_cast(urban_or_rural_area AS INTEGER) END AS area_code
        FROM bronze.collisions WHERE load_date=?''', [load_date])
    con.execute('CREATE OR REPLACE TEMP TABLE prior_keys (collision_id VARCHAR)')
    if table_exists(con, 'silver', 'collisions'):
        con.execute('INSERT INTO prior_keys SELECT collision_id FROM silver.collisions WHERE load_date<>?', [load_date])
    con.execute('''CREATE OR REPLACE TEMP TABLE assessed AS
        SELECT *, concat_ws('; ',
          CASE WHEN collision_id IS NULL THEN 'missing collision key' END,
          CASE WHEN collision_id IS DISTINCT FROM trim(collision_year)||trim(collision_ref_no) THEN 'inconsistent collision key' END,
          CASE WHEN year_value IS DISTINCT FROM 2024 OR collision_date IS NULL OR year(collision_date)<>2024 THEN 'invalid date or year' END,
          CASE WHEN collision_date IS NOT NULL AND last_day(collision_date)<>load_date THEN 'date outside batch month' END,
          CASE WHEN severity_code IS NULL OR severity_code NOT IN (1,2,3) THEN 'invalid severity' END,
          CASE WHEN casualty_count IS NULL OR casualty_count<1 THEN 'invalid casualty count' END,
          CASE WHEN vehicle_count IS NULL OR vehicle_count<1 THEN 'invalid vehicle count' END,
          CASE WHEN police_code IS NULL OR police_code NOT IN (SELECT code FROM bronze.codes WHERE field_name='police_force') THEN 'invalid police code' END,
          CASE WHEN road_code IS NULL OR road_code NOT IN (SELECT code FROM bronze.codes WHERE field_name='road_type') THEN 'invalid road code' END,
          CASE WHEN area_code IS NULL OR area_code NOT IN (-1,1,2,3) THEN 'invalid area code' END,
          CASE WHEN speed_code IS NULL OR speed_code NOT IN (-1,20,30,40,50,60,70,99) THEN 'invalid speed code' END,
          CASE WHEN count(*) OVER (PARTITION BY collision_id)>1 THEN 'duplicate key within batch; all copies quarantined' END,
          CASE WHEN collision_id IN (SELECT collision_id FROM prior_keys) THEN 'duplicate key across batches; new copy quarantined' END
        ) AS rejection_reason FROM typed''')
    exploration = []
    for field in FIELDS:
        numeric = field not in ['collision_index','collision_ref_no','date']
        numeric_sql = f'try_cast("{field}" AS DOUBLE)' if numeric else 'NULL::DOUBLE'
        item = con.execute(f'''SELECT count(*) FILTER (WHERE "{field}" IS NULL OR trim("{field}")='') AS raw_null_or_blank,
            count(*) FILTER (WHERE trim("{field}") IN ('-1','99')) AS sentinel_code_count,
            min({numeric_sql}) AS numeric_min, max({numeric_sql}) AS numeric_max FROM typed''').df()
        exploration.append({'load_date':load_date,'field':field, **item.iloc[0].to_dict()})
    con.register('explore_input', pd.DataFrame(exploration))
    replace_batch(con, 'audit.exploration', 'SELECT * FROM explore_input', load_date)
    replace_batch(con, 'silver.quarantine', "SELECT * FROM assessed WHERE rejection_reason<>''", load_date)
    silver_sql = '''SELECT collision_id, collision_date, police_code, severity_code, vehicle_count, casualty_count,
        CASE WHEN road_code IN (-1,9) THEN NULL ELSE road_code END AS road_code,
        CASE WHEN speed_code IN (-1,99) THEN NULL ELSE speed_code END AS speed_limit_mph,
        CASE WHEN area_code IN (-1,3) THEN NULL ELSE area_code END AS area_code,
        source_name, ingested_at, load_id, load_date, source_row_number FROM assessed WHERE rejection_reason='' '''
    replace_batch(con, 'silver.collisions', silver_sql, load_date)
    quality = con.execute('''SELECT max(load_date) AS load_date, max(load_id) AS load_id,
        count(*) AS bronze_rows, count(*) FILTER (WHERE rejection_reason='') AS silver_valid_rows,
        count(*) FILTER (WHERE rejection_reason<>'') AS quarantined_rows,
        count(collision_id)-count(DISTINCT collision_id) AS duplicate_excess_rows,
        count(*) FILTER (WHERE rejection_reason LIKE '%duplicate key%') AS duplicate_affected_rows,
        count(*) FILTER (WHERE collision_id IS NULL) AS raw_null_key,
        count(*) FILTER (WHERE collision_date IS NULL) AS raw_invalid_or_null_date,
        count(*) FILTER (WHERE severity_code IS NULL) AS raw_null_or_malformed_severity,
        count(*) FILTER (WHERE casualty_count IS NULL) AS raw_null_or_malformed_casualty_count,
        count(*) FILTER (WHERE rejection_reason='' AND road_code IN (-1,9)) AS unknown_road,
        count(*) FILTER (WHERE rejection_reason='' AND speed_code IN (-1,99)) AS unknown_speed,
        count(*) FILTER (WHERE rejection_reason='' AND area_code IN (-1,3)) AS unknown_area FROM assessed''').df()
    row = quality.iloc[0]
    assert row.bronze_rows == row.silver_valid_rows + row.quarantined_rows
    con.register('quality_input', quality)
    replace_batch(con, 'audit.quality_batches', 'SELECT * FROM quality_input', load_date)
    return quality


def model(con, load_date):
    """Insert unseen dimension members, replace only this batch's fact rows."""
    con.execute("CREATE OR REPLACE TEMP VIEW current_silver AS SELECT * FROM silver.collisions WHERE load_date=DATE '"+load_date.isoformat()+"'")
    dimensions = [
        ('dim_date', 'date_key', '''SELECT DISTINCT cast(strftime(collision_date,'%Y%m%d') AS INTEGER) AS date_key,
            collision_date AS full_date, year(collision_date) AS year, month(collision_date) AS month_number,
            strftime(collision_date,'%b') AS month_name FROM current_silver'''),
        ('dim_location', 'location_key', '''SELECT DISTINCT police_code*10+coalesce(area_code,0) AS location_key,
            police_code, coalesce(area_code,0) AS area_code, p.label AS police_force,
            coalesce(a.label,'Unknown/unallocated') AS area_type FROM current_silver s
            JOIN bronze.codes p ON p.field_name='police_force' AND p.code=s.police_code
            LEFT JOIN bronze.codes a ON a.field_name='urban_or_rural_area' AND a.code=s.area_code'''),
        ('dim_road', 'road_key', '''SELECT DISTINCT coalesce(road_code,0)*100+coalesce(speed_limit_mph,0) AS road_key,
            coalesce(road_code,0) AS road_code, coalesce(r.label,'Unknown/missing') AS road_type,
            coalesce(speed_limit_mph,0) AS speed_limit_mph, CASE WHEN speed_limit_mph IS NULL THEN 'Unknown/missing'
                 ELSE cast(speed_limit_mph AS VARCHAR)||' mph' END AS speed_label FROM current_silver s
            LEFT JOIN bronze.codes r ON r.field_name='road_type' AND r.code=s.road_code'''),
        ('dim_severity', 'severity_key', '''SELECT code AS severity_key, label AS severity,
            CASE WHEN code IN (1,2) THEN 1 ELSE 0 END AS fatal_or_serious FROM bronze.codes WHERE field_name='collision_severity' ''')]
    for table, key, sql in dimensions:
        con.execute(f'CREATE OR REPLACE TEMP VIEW dimension_input AS {sql}')
        con.execute(f'CREATE TABLE IF NOT EXISTS gold.{table} AS SELECT * FROM dimension_input LIMIT 0')
        con.execute(f'''INSERT INTO gold.{table} SELECT i.* FROM dimension_input i
                        WHERE NOT EXISTS (SELECT 1 FROM gold.{table} d WHERE d.{key}=i.{key})''')
    fact_sql = '''SELECT collision_id, cast(strftime(collision_date,'%Y%m%d') AS INTEGER) AS date_key,
        police_code*10+coalesce(area_code,0) AS location_key,
        coalesce(road_code,0)*100+coalesce(speed_limit_mph,0) AS road_key,
        severity_code AS severity_key, 1 AS collision_count, casualty_count, vehicle_count, load_id, load_date FROM current_silver'''
    replace_batch(con, 'gold.fact_collision', fact_sql, load_date)
    return check_model(con)


def check_model(con):
    checks = []
    for table, key in [('dim_date','date_key'), ('dim_location','location_key'),
                       ('dim_road','road_key'), ('dim_severity','severity_key'), ('fact_collision','collision_id')]:
        bad = con.execute(f'SELECT count(*)-count(DISTINCT {key}) FROM gold.{table}').fetchone()[0]
        checks.append({'check':f'{table} PK null/duplicate violations','violations':bad})
    for dimension, key in [('dim_date','date_key'), ('dim_location','location_key'), ('dim_road','road_key'), ('dim_severity','severity_key')]:
        bad = con.execute(f'''SELECT count(*) FROM gold.fact_collision f LEFT JOIN gold.{dimension} d
            ON f.{key}=d.{key} WHERE d.{key} IS NULL''').fetchone()[0]
        checks.append({'check':f'fact -> {dimension} FK violations','violations':bad})
    silver_totals = con.execute('SELECT count(*),coalesce(sum(casualty_count),0),coalesce(sum(vehicle_count),0) FROM silver.collisions').fetchone()
    gold_totals = con.execute('SELECT count(*),coalesce(sum(casualty_count),0),coalesce(sum(vehicle_count),0) FROM gold.fact_collision').fetchone()
    checks.append({'check':'Silver/Gold row and additive-measure reconciliation','violations':int(silver_totals!=gold_totals)})
    report = pd.DataFrame(checks)
    assert report.violations.sum()==0, report
    silver_bad = con.execute('''SELECT count(*)-count(DISTINCT collision_id) + count(*) FILTER (
        WHERE collision_date IS NULL OR police_code IS NULL OR severity_code IS NULL OR casualty_count IS NULL) FROM silver.collisions''').fetchone()[0]
    assert silver_bad==0
    return report


def quality_summary(con):
    """Reporting reads history; only selected batches are transformed/written."""
    return con.execute('''SELECT (SELECT count(*) FROM bronze.collisions) AS bronze_rows,
        count(*) AS silver_valid_rows, (SELECT count(*) FROM silver.quarantine) AS quarantined_rows,
        (SELECT coalesce(sum(duplicate_excess_rows),0)::BIGINT FROM audit.quality_batches) AS duplicate_excess_rows,
        (SELECT coalesce(sum(duplicate_affected_rows),0)::BIGINT FROM audit.quality_batches) AS duplicate_affected_rows,
        count(*)-count(DISTINCT collision_id) AS silver_duplicate_excess_rows,
        count(*) FILTER (WHERE collision_id IS NULL OR collision_id='') AS null_key,
        count(*) FILTER (WHERE collision_date IS NULL) AS null_date,
        count(*) FILTER (WHERE severity_code IS NULL) AS null_severity,
        count(*) FILTER (WHERE casualty_count IS NULL) AS null_casualty_count,
        count(*) FILTER (WHERE police_code IS NULL) AS null_police,
        count(*) FILTER (WHERE road_code IS NULL) AS unknown_road,
        count(*) FILTER (WHERE speed_limit_mph IS NULL) AS unknown_speed,
        count(*) FILTER (WHERE area_code IS NULL) AS unknown_area FROM silver.collisions''').df()


def run_batch(con, load_date, batches_root=None, fail_after=None):
    """Public entry: ISO month-end load_date; all layers commit or roll back."""
    load_date = date.fromisoformat(str(load_date))
    if (pd.Timestamp(load_date)+pd.offsets.MonthEnd(0)).date()!=load_date:
        raise ValueError('load_date must be the simulated month-end arrival date')
    con.execute('BEGIN')
    try:
        log = ingest(con, load_date, batches_root)
        quality = clean(con, load_date)
        if fail_after=='silver':
            raise RuntimeError('Simulated failure after Silver for rollback verification')
        checks = model(con, load_date)
        total = con.execute('SELECT count(*) FROM gold.fact_collision').fetchone()[0]
        con.execute('COMMIT')
    except Exception:
        con.execute('ROLLBACK')
        raise
    return {'load_date':load_date.isoformat(), 'load_id':log.iloc[0].load_id,
            'input_rows':int(log.input_rows.sum()), 'silver_batch_rows':int(quality.iloc[0].silver_valid_rows),
            'quarantined_rows':int(quality.iloc[0].quarantined_rows), 'cumulative_gold_rows':total,
            'quality':quality, 'checks':checks}
