"""Check actual notebook evidence and exercise rejection paths with isolated fixtures."""
from pathlib import Path
import json
import uuid
import nbformat
import pandas as pd
from pipeline import connect, run_batch, check_model

root = Path(__file__).resolve().parent
nb = nbformat.read(root / 'road_safety_lakehouse.ipynb', as_version=4)
code_cells = [c for c in nb.cells if c.cell_type == 'code']
assert all(c.execution_count is not None for c in code_cells)
assert not any(o.output_type == 'error' for c in code_cells for o in c.outputs)
images = sum('image/png' in o.get('data',{}) for c in code_cells for o in c.outputs)
assert images >= 4
reflection = next(c.source for c in nb.cells if c.source.startswith('## 7. Reflection'))
reflection = reflection.split('\n\n',1)[1].split('\n\n## External')[0]
word_count = len(reflection.split())
assert 200 <= word_count <= 300, word_count
quality = pd.read_csv(root / 'results/quality.csv').iloc[0]
q1 = pd.read_csv(root / 'results/q1.csv')
q3 = pd.read_csv(root / 'results/q3.csv')
q4 = pd.read_csv(root / 'results/q4.csv')
assert q1.collisions.sum() == q3.collisions.sum() == q4.collisions.sum() == quality.silver_valid_rows
assert pd.read_csv(root / 'results/referential_checks.csv').violations.sum() == 0

# Deliberately corrupted synthetic rows, never written to the real lakehouse.
base = pd.read_csv(root / 'data/raw/collisions_2024.csv', dtype=str, keep_default_na=False).iloc[0].to_dict()
rows = []
def fixture(changes):
    row = dict(base)
    reference = f'TEST{len(rows):05}'
    row.update(collision_ref_no=reference, collision_index='2024'+reference,
               source_name='synthetic_fixture', ingested_at='2026-10-14T00:00:00Z',
               load_id='isolated-validation-test', source_row_number=len(rows)+1)
    row.update(changes)
    rows.append(row)
fixture({})
fixture({'speed_limit':'-1','road_type':'9','urban_or_rural_area':'3'})
fixture({'date':'31/02/2024'})
fixture({'number_of_casualties':'0'})
fixture({'collision_severity':'4'})
fixture({'police_force':'999'})
fixture({'speed_limit':'41'})
fixture({'road_type':'999'})
fixture({'collision_index':'2024DUP','collision_ref_no':'DUP'})
fixture({'collision_index':'2024DUP','collision_ref_no':'DUP'})
fixture({'collision_index':''})
fixture({'number_of_casualties':'1.5'})
fixture({'collision_index':' 2024PAD ', 'collision_ref_no':' PAD ', 'collision_year':' 2024 ',
         'date':' 12/01/2024 ', 'speed_limit':' 30 '})
fixture({'date':'12/02/2024'})

test_root = root / 'data/verification_runs' / uuid.uuid4().hex
batches = test_root / 'batches'
jan = batches / '2024-01-31'
jan.mkdir(parents=True)
source_columns = list(base)
pd.DataFrame(rows)[source_columns].to_csv(jan / 'collisions.csv',index=False)
con = connect(test_root / 'lakehouse')
first = run_batch(con, '2024-01-31', batches)
report = first['quality'].iloc[0]
assert first['input_rows']==14 and report.silver_valid_rows==3 and report.quarantined_rows==11
assert report.duplicate_excess_rows == 1 and report.duplicate_affected_rows == 2
assert report.unknown_speed == report.unknown_road == report.unknown_area == 1
assert con.execute("SELECT speed_limit_mph FROM silver.collisions WHERE collision_id='2024PAD'").fetchone()[0]==30
reasons = con.execute('SELECT rejection_reason, count(*) AS rows FROM silver.quarantine GROUP BY 1 ORDER BY 1').df()
reasons.to_csv(root / 'results/synthetic_validation.csv',index=False)

def snapshot():
    return {table:con.execute(f'SELECT * FROM {table} ORDER BY ALL').df() for table in
            ['bronze.collisions','silver.collisions','silver.quarantine','gold.fact_collision','audit.loads','audit.quality_batches']}

# A second delivery includes a new collision and a repeated key from January.
feb = batches / '2024-02-29'
feb.mkdir()
feb_rows = []
for identifier in ['2024FEB1','2024TEST00000']:
    row = dict(base)
    row.update(collision_index=identifier,collision_ref_no=identifier[4:],date='12/02/2024')
    feb_rows.append(row)
pd.DataFrame(feb_rows)[source_columns].to_csv(feb / 'collisions.csv',index=False)
second = run_batch(con, '2024-02-29', batches)
assert second['silver_batch_rows']==1 and second['quarantined_rows']==1 and second['cumulative_gold_rows']==4
assert 'duplicate key across batches' in con.execute("SELECT rejection_reason FROM silver.quarantine WHERE load_date=DATE '2024-02-29'").fetchone()[0]
other_before = con.execute("SELECT * FROM gold.fact_collision WHERE load_date=DATE '2024-02-29'").df()
replay = run_batch(con, '2024-01-31', batches)
assert replay['input_rows']==14 and replay['cumulative_gold_rows']==4
pd.testing.assert_frame_equal(other_before,con.execute("SELECT * FROM gold.fact_collision WHERE load_date=DATE '2024-02-29'").df())

# Inject a failure after Silver and prove all persisted layer/audit rows roll back.
before_failure = snapshot()
try:
    run_batch(con,'2024-01-31',batches,fail_after='silver')
    raise AssertionError('Expected the injected failure')
except RuntimeError as error:
    assert 'Simulated failure' in str(error)
for table, frame in before_failure.items():
    pd.testing.assert_frame_equal(frame,snapshot()[table])

# Correct February: remove its old valid row and deliver a replacement with a new speed.
corrected = dict(base)
corrected.update(collision_index='2024FEB2',collision_ref_no='FEB2',date='13/02/2024',speed_limit='20')
pd.DataFrame([corrected])[source_columns].to_csv(feb / 'collisions.csv',index=False)
jan_before = con.execute("SELECT * FROM gold.fact_collision WHERE load_date=DATE '2024-01-31' ORDER BY collision_id").df()
fixed = run_batch(con,'2024-02-29',batches)
assert fixed['input_rows']==1 and fixed['cumulative_gold_rows']==4
assert con.execute("SELECT count(*) FROM gold.fact_collision WHERE collision_id='2024FEB1'").fetchone()[0]==0
assert con.execute("SELECT count(*) FROM silver.quarantine WHERE load_date=DATE '2024-02-29'").fetchone()[0]==0
pd.testing.assert_frame_equal(jan_before,con.execute("SELECT * FROM gold.fact_collision WHERE load_date=DATE '2024-01-31' ORDER BY collision_id").df())
assert check_model(con).violations.sum()==0
con.close()
progress = pd.read_csv(root / 'results/batch_progress.csv')
assert len(progress)==12 and progress.cumulative_gold_rows.tolist()==progress.input_rows.cumsum().tolist()
rerun = pd.read_csv(root / 'results/batch_rerun.csv').iloc[0]
assert rerun.gold_rows_before==rerun.gold_rows_after==rerun.unique_keys_after
assert rerun.other_month_fact_rows_unchanged
summary = {'all_notebook_cells_executed':True,'notebook_errors':0,
           'embedded_png_outputs':images,'reflection_words':word_count,
           'gold_query_totals_reconcile':True,'pk_fk_violations':0,
           'synthetic_input_rows':14,'synthetic_valid_rows':3,'synthetic_quarantined_rows':11,
           'monthly_batches':12,'same_date_rerun_no_duplicates':True,'other_batches_unchanged':True,
           'cross_batch_duplicate_quarantined':True,'malformed_fractional_count_rejected':True,
           'whitespace_standardized':True,'failed_batch_all_layers_rolled_back':True,
           'corrected_batch_replaces_only_selected_date':True}
(root / 'results/verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
