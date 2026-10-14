"""Maintain the notebook source; execute with run_notebook.py."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
cells = []
def md(text): cells.append(nbf.v4.new_markdown_cell(text))
def code(text): cells.append(nbf.v4.new_code_cell(text))

md('''# Great Britain road collisions, 2024: a DuckLake lakehouse

CMPS 360 Assignment 1 — Ali (as2304639)

Source → Bronze → Silver → Gold → four SQL answers.

## 1. Source, grain and questions

**Source:** Department for Transport, *Road Safety Data – Collisions – 2024*.
[Dataset page](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).
My instructor approved this dataset.

One source row describes one police-recorded personal-injury collision on a public road in Great Britain.
`collision_index` is the candidate key; it combines `collision_year` and `collision_ref_no`.
The collision file already contains casualty and vehicle counts, so no casualty/vehicle joins are needed.
This avoids multiplying collision measures through one-to-many joins.

Exactly four questions, defined before pipeline construction:
1. How do monthly collision and casualty totals vary during 2024?
2. Which ten police-force areas record the most collisions, and how many casualties are recorded in those collisions?
3. How do collision counts and the proportion of fatal or serious collisions compare between urban and rural areas?
4. How do collision counts and the proportion of fatal or serious collisions differ by speed limit and road type?

I chose this dataset to examine when and where recorded injury collisions occur, and how their severity varies by road context.
Counts describe recorded events, not exposure-adjusted risk or causal effects.''')
code('''from pathlib import Path
import sys, json, hashlib
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

ROOT = Path.cwd() if (Path.cwd() / 'pipeline.py').exists() else Path.cwd() / 'assign1'
sys.path.insert(0, str(ROOT))
from download_data import download, SOURCES
from pipeline import connect, run_batch, quality_summary, check_model, read_codes
from prepare_batches import prepare_batches
manifest = download()
source_profile = pd.read_csv(ROOT / 'data/raw/collisions_2024.csv', dtype=str, keep_default_na=False)
display(pd.DataFrame([{'file': name, **metadata} for name, metadata in manifest.items()]))
print(f'1 analytical CSV: {len(source_profile):,} rows x {len(source_profile.columns)} columns; 1 supporting XLSX code dictionary.')
print('Recorded access date: 2026-10-14 (Asia/Qatar); original downloads performed during project setup.')
display(source_profile.head(3))''')
md('''### Source exploration before cleaning

I start by inspecting blanks/nulls, duplicate keys, numeric ranges, business rules and official lookup membership
before choosing cleaning rules. Coded unknowns must be distinguished from actual nulls. Per-batch exploration
is also saved during every pipeline run, so future loads receive the same checks.''')
code('''exploration = pd.DataFrame({
    'field':source_profile.columns,
    'null_or_blank':[int((source_profile[c].isna() | source_profile[c].str.strip().eq('')).sum()) for c in source_profile.columns]
})
display(exploration)
numeric_fields = ['collision_year','number_of_vehicles','number_of_casualties','speed_limit','collision_severity']
display(source_profile[numeric_fields].apply(pd.to_numeric, errors='coerce').describe())
parsed_dates = pd.to_datetime(source_profile['date'], format='%d/%m/%Y', errors='coerce')
source_checks = pd.DataFrame([
    {'check':'duplicate collision IDs (excess)','issues':int(source_profile.collision_index.duplicated().sum())},
    {'check':'invalid or blank dates','issues':int(parsed_dates.isna().sum())},
    {'check':'dates outside 2024','issues':int((parsed_dates.notna() & parsed_dates.dt.year.ne(2024)).sum())},
    {'check':'nonpositive casualty counts','issues':int(pd.to_numeric(source_profile.number_of_casualties, errors='coerce').le(0).sum())}
])
display(source_checks)
lookup = read_codes()
for field in ['police_force','collision_severity','road_type','urban_or_rural_area']:
    observed = pd.to_numeric(source_profile[field], errors='coerce')
    allowed = lookup.loc[lookup.field_name.eq(field),'code']
    print(field, 'unrecognized lookup values:', int((~observed.isin(allowed)).sum()))
print('Speed-limit -1 sentinel:', int(source_profile.speed_limit.eq('-1').sum()))
print('Road-type 9 unknown:', int(source_profile.road_type.eq('9').sum()))
print('Area-type 3 unallocated:', int(source_profile.urban_or_rural_area.eq('3').sum()))
(ROOT / 'results').mkdir(exist_ok=True)
exploration.to_csv(ROOT / 'results/source_null_profile.csv',index=False)
source_checks.to_csv(ROOT / 'results/source_business_checks.csv',index=False)''')
md('''### Compact data dictionary

The XLSX `2024_code_list` is the authoritative code lookup. Bronze preserves all 44 fields as text.
Silver keeps only the fields needed for these questions and traceability.

|Source column|Silver type / unit|Meaning and policy|
|---|---|---|
|collision_index|VARCHAR|Unique collision identifier; cannot be blank or duplicated|
|collision_year / collision_ref_no|INTEGER / text (validation)|Year plus in-year reference must reproduce collision_index|
|date|DATE|Day/month/year; must agree with 2024 extract|
|police_force|INTEGER code|Reporting force; labels from official guide|
|collision_severity|INTEGER code|1 fatal, 2 serious, 3 slight; collision's most severe injury category|
|number_of_casualties|INTEGER, persons|Injured people in this collision, not fatalities; positive|
|number_of_vehicles|INTEGER, vehicles|Vehicles involved; positive|
|road_type|INTEGER code|Road configuration; -1/9 become unknown, not a fabricated road type|
|speed_limit|INTEGER, mph|20/30/40/50/60/70; -1/99 become null|
|urban_or_rural_area|INTEGER code|1 urban, 2 rural; -1/3 become unknown/unallocated|

## 2. Ingestion decisions

I use **incremental batch pull**, with twelve monthly arrivals to simulate new data reaching the pipeline.
The annual source is downloaded once and split without changing source values into `data/batches/YYYY-MM-DD/collisions.csv`.
Each folder date is the month-end **simulated arrival date**; it is not the actual DfT publication date.
Monthly batches suit this historical demonstration and its monthly analysis. Streaming is unnecessary for published CSVs.
The pipeline initiates the download, so delivery is pull. For the real annual feed, I would check monthly for new releases or revisions.

`run_batch(con, load_date)` reads only the selected folder, preserves it in Bronze, cleans only that batch into Silver,
adds unseen dimension members, and replaces only that batch's Gold fact rows. The three layers, per-file load log and
quality report commit in one transaction. A failure rolls back the entire batch; retry that date after fixing the issue.
Successful attempts have distinct UUID load IDs. Earlier audit entries remain; current table rows retain the latest
successful load ID for their batch. DuckLake snapshots additionally retain table history.

Rerunning a date replaces that date's rows, including removal of rows absent from a corrected batch. Other dates are
untouched. Exact duplicates and conflicting duplicate keys within a batch are removed from trusted Silver by quarantining
all copies. New copies of a key already trusted in a different batch are quarantined; the earlier trusted record remains.
The operational watermark can be the greatest successfully committed `load_date`, but checksum changes and failed dates
must still be replayed, even below that watermark. A batch load-date parameter, rather than a global event-date filter,
supports safe retries and corrected deliveries.

Preparing historical folders is a separate one-time operation that reads the annual source. Routine batch processing
does not reread it or rebuild historical Silver/Gold tables. Global reconciliation queries may scan history for verification;
they do not transform or rewrite it. Code dictionary changes and source schema changes stop the run for investigation.
Cross-month moves of an existing collision need an explicit coordinated correction and are not silently accepted.

Downloads use temporary files and rename after success. Preserve raw files for exact historical reproduction, because
source URLs may be revised. Batch splitting checks that all source rows and values are preserved.''')
code('''batch_manifest = prepare_batches()
display(batch_manifest)
batch_manifest.to_csv(ROOT / 'results/batch_manifest.csv',index=False)
assert batch_manifest.rows.sum()==len(source_profile)
import uuid
# A fresh demonstration catalog makes cumulative growth reproducible on every notebook execution.
con = connect(ROOT / 'lakehouse/notebook_runs' / uuid.uuid4().hex)
display(con.execute("SELECT extension_name, extension_version, loaded FROM duckdb_extensions() WHERE extension_name='ducklake'").df())
print('Fresh DuckLake catalog and Parquet files are under assign1/lakehouse/notebook_runs/.')''')
md('''## 3. Bronze: preserve raw source values

Ingestion reads every source column as text without interpreting blanks as numeric values or dropping rows.
It adds `source_name`, UTC `ingested_at`, UUID `load_id`, `load_date`, and a source row number. The load log stores
the file checksum, input row count and source column count. A full cell-by-cell comparison verifies raw-value preservation.
The supporting code lookup is loaded separately as `bronze.codes`.''')
code('''progress = []
for load_date in batch_manifest.load_date:
    report = run_batch(con,load_date)
    progress.append({k:v for k,v in report.items() if k not in ['quality','checks']})
    print(load_date, 'input:', report['input_rows'], 'cumulative Gold:', report['cumulative_gold_rows'])
batch_progress = pd.DataFrame(progress)
display(batch_progress)
assert batch_progress.cumulative_gold_rows.tolist()==batch_manifest.rows.cumsum().tolist()
batch_progress.to_csv(ROOT / 'results/batch_progress.csv',index=False)
display(con.execute('SELECT * FROM audit.loads ORDER BY load_date').df())
display(con.execute('SELECT collision_index, speed_limit, source_name, ingested_at, load_id, load_date, source_row_number FROM bronze.collisions LIMIT 5').df())''')
md('''### Repeat one date without duplicating history

After all arrivals, I replay June alone and compare complete fact rows from every other month, their load IDs,
and total/key counts. Only June receives a new load ID. The batch audit confirms only June's CSV was read.''')
code('''retry_date = '2024-06-30'
other_before = con.execute("SELECT * FROM gold.fact_collision WHERE load_date<>? ORDER BY collision_id",[retry_date]).df()
before_count = con.execute('SELECT count(*),count(DISTINCT collision_id) FROM gold.fact_collision').fetchone()
retry = run_batch(con,retry_date)
other_after = con.execute("SELECT * FROM gold.fact_collision WHERE load_date<>? ORDER BY collision_id",[retry_date]).df()
pd.testing.assert_frame_equal(other_before,other_after)
after_count = con.execute('SELECT count(*),count(DISTINCT collision_id) FROM gold.fact_collision').fetchone()
assert before_count==after_count
assert retry['input_rows']==int(batch_manifest.loc[batch_manifest.load_date.eq(retry_date),'rows'].iloc[0])
rerun_evidence = pd.DataFrame([{'rerun_load_date':retry_date,'rows_read':retry['input_rows'],
    'gold_rows_before':before_count[0],'gold_rows_after':after_count[0],
    'unique_keys_after':after_count[1],'other_month_fact_rows_unchanged':True}])
display(rerun_evidence)
rerun_evidence.to_csv(ROOT / 'results/batch_rerun.csv',index=False)''')
md('''## 4. Silver: relevant cleaning and quality evidence

The implementation is in `pipeline.py`; `clean()` casts types, validates, quarantines with reason strings,
and selects analysis fields. It does not use unrelated weather, time or geographic coordinates.

Validation rules cover: nonempty and internally consistent collision key; date/year agreement; allowed severity;
positive integer casualty and vehicle counts; known police/road/area/speed codes; and key uniqueness.
Unexpected or malformed values are quarantined. Recognized missing-value codes are retained as null dimensions.
All copies of a duplicate key within a batch are quarantined to avoid arbitrarily choosing conflicting reports.
Copies arriving in another batch are quarantined without removing the earlier trusted record. The report distinguishes
duplicate excess rows from all rows affected by duplicate keys. A record with multiple failures is counted once in quarantine.

Unknown road types, speed limits and area classes do not invalidate a collision. They remain visible in Gold as explicit
unknown categories. They are included in overall totals and shown separately in grouped results.''')
code('''quality = quality_summary(con)
display(quality.T.rename(columns={0:'count'}))
display(con.execute('SELECT * FROM audit.quality_batches ORDER BY load_date').df())
display(con.execute('SELECT * FROM audit.exploration ORDER BY load_date,field LIMIT 22').df())
con.execute('SELECT * FROM audit.quality_batches ORDER BY load_date').df().to_csv(ROOT / 'results/quality_by_batch.csv',index=False)
con.execute('SELECT * FROM audit.exploration ORDER BY load_date,field').df().to_csv(ROOT / 'results/exploration_by_batch.csv',index=False)
display(con.execute("SELECT rejection_reason, count(*) AS rows FROM silver.quarantine GROUP BY 1 ORDER BY rows DESC").df())
display(con.execute("SELECT collision_id, road_code, speed_limit_mph, area_code FROM silver.collisions WHERE road_code IS NULL OR speed_limit_mph IS NULL OR area_code IS NULL LIMIT 8").df())''')
md('''## 5. Gold: one fact, four dimensions

**Fact grain:** one valid collision; primary key `collision_id`. Additive measures are `collision_count` (=1),
`casualty_count` and `vehicle_count`. The severity flag belongs to the severity dimension; a percentage is calculated
from grouped counts, never summed or averaged across previously aggregated percentages.

|Table|Primary key|Descriptive content / role|
|---|---|---|
|dim_date|date_key, YYYYMMDD|Date, year, month number/name; Q1|
|dim_location|location_key, encoded integer|Unique police-force/area-class combination; Q2–Q3|
|dim_road|road_key, encoded integer|Unique road-type/speed-limit combination; Q4|
|dim_severity|severity_key, source code|Severity label and fatal_or_serious flag; Q3–Q4|
|fact_collision|collision_id|Four dimension foreign keys, counts, lineage load_id|

Dimensions connect directly to the fact. Zero is an explicit unknown member code for road/area attributes,
not a zero mph speed limit. Location keys use `police_code*10+area_code`; road keys use `road_code*100+speed_limit_mph`.
These deterministic integer encodings are unique over the validated code ranges and remain stable across batches.
Dimensions only gain unseen members; a batch never renumbers existing members. Unreferenced members may remain after corrections.
DuckLake does not enforce these logical PK/FK relationships here; explicit uniqueness, null, orphan and measure checks do.

```mermaid
erDiagram
    DIM_DATE ||--o{ FACT_COLLISION : date_key
    DIM_LOCATION ||--o{ FACT_COLLISION : location_key
    DIM_ROAD ||--o{ FACT_COLLISION : road_key
    DIM_SEVERITY ||--o{ FACT_COLLISION : severity_key
    FACT_COLLISION {
        varchar collision_id PK
        integer date_key FK
        bigint location_key FK
        bigint road_key FK
        integer severity_key FK
        integer collision_count
        integer casualty_count
        integer vehicle_count
        varchar load_id
        date load_date
    }
```

A standalone PNG diagram is also supplied for notebook viewers without Mermaid support.''')
code('''referential_checks = check_model(con)
display(referential_checks)
display(con.execute("SELECT 'fact_collision' AS table_name, count(*) AS rows FROM gold.fact_collision UNION ALL SELECT 'dim_date',count(*) FROM gold.dim_date UNION ALL SELECT 'dim_location',count(*) FROM gold.dim_location UNION ALL SELECT 'dim_road',count(*) FROM gold.dim_road UNION ALL SELECT 'dim_severity',count(*) FROM gold.dim_severity").df())
from IPython.display import Image
display(Image(filename=str(ROOT / 'figures/star_schema.png')))''')

queries = [
('Q1. Monthly collision and casualty totals', '''SELECT d.month_number, d.month_name,
       sum(f.collision_count) AS collisions, sum(f.casualty_count) AS casualties
FROM gold.fact_collision f JOIN gold.dim_date d USING (date_key)
GROUP BY d.month_number, d.month_name ORDER BY d.month_number'''),
('Q2. Top ten police-force areas by collision count', '''SELECT l.police_force, sum(f.collision_count) AS collisions,
       sum(f.casualty_count) AS casualties
FROM gold.fact_collision f JOIN gold.dim_location l USING (location_key)
GROUP BY l.police_force ORDER BY collisions DESC, l.police_force LIMIT 10'''),
('Q3. Urban versus rural collision severity', '''SELECT l.area_type, sum(f.collision_count) AS collisions,
       sum(s.fatal_or_serious) AS fatal_or_serious_collisions,
       round(100.0 * sum(s.fatal_or_serious) / sum(f.collision_count), 2) AS fatal_or_serious_pct
FROM gold.fact_collision f JOIN gold.dim_location l USING (location_key)
JOIN gold.dim_severity s USING (severity_key)
GROUP BY l.area_type ORDER BY collisions DESC, l.area_type'''),
('Q4. Severity by speed limit and road type', '''SELECT r.road_type, r.speed_label, r.speed_limit_mph,
       sum(f.collision_count) AS collisions,
       sum(s.fatal_or_serious) AS fatal_or_serious_collisions,
       round(100.0 * sum(s.fatal_or_serious) / sum(f.collision_count), 2) AS fatal_or_serious_pct
FROM gold.fact_collision f JOIN gold.dim_road r USING (road_key)
JOIN gold.dim_severity s USING (severity_key)
GROUP BY r.road_type, r.speed_label, r.speed_limit_mph
ORDER BY r.speed_limit_mph, r.road_type''')]

md('''## 6. Four Gold-only SQL answers

These queries reference only Gold tables. Severity means reported collision severity, not the number of people
killed or seriously injured. Unadjusted severity comparisons can reflect differences in injury-reporting systems
between police forces. Charts and interpretations are generated from the executed query results.''')
code('''(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'figures').mkdir(exist_ok=True)
plt.rcParams.update({'figure.figsize':(10,5), 'axes.spines.top':False, 'axes.spines.right':False})
def save_chart(name):
    plt.tight_layout()
    plt.savefig(ROOT / f'figures/{name}.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()''')
for i, (title, query) in enumerate(queries, 1):
    md(f'### {title}\n\n```sql\n{query}\n```')
    code(f"sql_q{i} = {query!r}\nq{i} = con.execute(sql_q{i}).df()\ndisplay(q{i})\nq{i}.to_csv(ROOT / 'results/q{i}.csv', index=False)")
    if i == 1:
        code('''q1.plot(x='month_name', y=['collisions','casualties'], marker='o')
plt.ylabel('Recorded count'); plt.xlabel('Month, 2024'); plt.title('Monthly recorded collisions and casualties')
save_chart('q1_monthly')
peak = q1.loc[q1.collisions.idxmax()]; low = q1.loc[q1.collisions.idxmin()]
display(Markdown(f"**Interpretation:** {peak.month_name} records the most collisions ({peak.collisions:,}); {low.month_name} records the fewest ({low.collisions:,}). The annual totals are {q1.collisions.sum():,} collisions and {q1.casualties.sum():,} casualties. These are monthly counts without adjustment for month length or traffic volume."))''')
    elif i == 2:
        code('''q2.sort_values('collisions').plot.barh(x='police_force',y='collisions',legend=False)
plt.xlabel('Recorded collisions'); plt.ylabel('Police force'); plt.title('Ten highest collision counts by police-force area')
save_chart('q2_ranking')
top = q2.iloc[0]
total = int(q1.collisions.sum())
display(Markdown(f"**Interpretation:** {top.police_force} ranks first with {top.collisions:,} collisions ({100*top.collisions/total:.1f}% of the national total), involving {top.casualties:,} casualties. Forces cover different populations, road networks and traffic volumes, so this is a count ranking rather than a safety ranking."))''')
    elif i == 3:
        code('''q3.plot.bar(x='area_type', y='fatal_or_serious_pct', legend=False, color='#247b91')
plt.ylabel('Fatal or serious collisions (%)'); plt.xlabel('Area class'); plt.xticks(rotation=0)
plt.title('Reported severity among recorded collisions, by area class')
save_chart('q3_area')
urban = q3.loc[q3.area_type.eq('Urban')].iloc[0]
rural = q3.loc[q3.area_type.eq('Rural')].iloc[0]
display(Markdown(f"**Interpretation:** Urban areas record {urban.collisions:,} collisions versus {rural.collisions:,} in rural areas. Fatal or serious collisions represent {urban.fatal_or_serious_pct:.2f}% of urban collisions and {rural.fatal_or_serious_pct:.2f}% of rural collisions, a rural-minus-urban difference of {rural.fatal_or_serious_pct-urban.fatal_or_serious_pct:.2f} percentage points. Unallocated records are shown separately. The denominator is recorded collisions, not distance travelled."))''')
    else:
        code('''known = q4[q4.speed_limit_mph.gt(0) & ~q4.road_type.eq('Unknown/missing')]
matrix = known.pivot(index='road_type',columns='speed_limit_mph',values='fatal_or_serious_pct')
fig, ax = plt.subplots(figsize=(10,6))
im = ax.imshow(matrix.to_numpy(dtype=float), cmap='YlOrRd', vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(len(matrix.columns)), matrix.columns)
ax.set_yticks(range(len(matrix.index)), matrix.index)
for row in range(len(matrix.index)):
    for col in range(len(matrix.columns)):
        value = matrix.iloc[row,col]
        if pd.notna(value): ax.text(col,row,f'{value:.1f}%',ha='center',va='center',fontsize=8)
ax.set_xlabel('Speed limit (mph)'); ax.set_title('Fatal or serious share of recorded collisions (%)')
fig.colorbar(im, ax=ax, label='Percent'); save_chart('q4_road_speed')
eligible = known[known.collisions.ge(100)]
highest = eligible.loc[eligible.fatal_or_serious_pct.idxmax()]
largest = known.loc[known.collisions.idxmax()]
display(Markdown(f"**Interpretation:** Among known road/speed groups with at least 100 recorded collisions, {highest.road_type} at {highest.speed_label} has the highest fatal-or-serious share ({highest.fatal_or_serious_pct:.2f}%, {highest.collisions:,} collisions). The largest known group is {largest.road_type} at {largest.speed_label} ({largest.collisions:,} collisions). The 100-record threshold is used only to avoid highlighting tiny groups in this interpretation; the complete SQL table retains every group, including unknown values. Empty heatmap cells mean no observed group, not zero severity. This association does not establish that the speed limit caused injury severity."))''')

md('''## 7. Reflection

I chose one collision as the grain throughout the pipeline. This was my most important design decision because
the source already contains casualty and vehicle counts. Joining separate casualty and vehicle files could multiply
these counts unless I handled the different grains carefully. A single collision fact keeps the model simple and
supports all four questions through date, location, road and severity dimensions.

The main cleaning challenge was distinguishing missing information from invalid records. Unknown road types,
missing speed limits and unallocated areas are represented by numeric codes. I converted those codes to null
attributes in Silver and explicit unknown labels in Gold. This keeps useful collision records in the totals without
treating a negative code as a real speed limit. Invalid dates, counts and unsupported codes go to quarantine
with reasons. Duplicate keys are also excluded from trusted data. Row reconciliation, uniqueness checks and
foreign-key checks provide evidence that cleaning and joins preserve the intended grain.

One limitation is that the dataset covers police-recorded personal-injury collisions, rather than every road incident.
Without traffic-volume or distance-travelled data, I cannot interpret higher collision counts as higher driving risk.
Reported severity also varies with injury-reporting systems, so the percentages are descriptive and unadjusted.

I used monthly batches to simulate incremental arrivals. Replaying one month replaces only that batch, and all
layers commit together. For regular refreshes, I would add automatic arrival detection and alerts for schema changes
or quality failures. File checksums would help identify corrected deliveries that need replay below the latest
successful load date.
''')
code('''quality.to_csv(ROOT / 'results/quality.csv', index=False)
referential_checks.to_csv(ROOT / 'results/referential_checks.csv', index=False)
snapshot = con.execute('SELECT count(*), sum(casualty_count), sum(vehicle_count) FROM gold.fact_collision').fetchone()
print('Final verified Gold totals (collisions, casualties, vehicles):', snapshot)
con.close()''')
md('''## External sources and AI acknowledgment

- Department for Transport: the collision CSV and official XLSX data guide, linked in the source manifest.
- [DuckLake documentation](https://ducklake.select/docs/stable/duckdb/introduction): local catalog and data-path setup.

I used OpenAI Codex to help plan the pipeline, generate and debug Python and SQL code, and prepare documentation,
charts and result interpretations. The numerical findings come from the executed queries, and the submission
includes checks for data quality, key relationships and repeatable batch loading.
''')
for cell in cells:
    # DuckDB SUM returns HUGEINT; cast integer measures for readable result tables.
    if cell.cell_type == 'code' and cell.source.startswith('sql_q'):
        import re
        cell.source = re.sub(r'sum\(f\.(collision_count|casualty_count)\) AS', r'cast(sum(f.\1) AS BIGINT) AS', cell.source)
        cell.source = cell.source.replace('sum(s.fatal_or_serious) AS', 'cast(sum(s.fatal_or_serious) AS BIGINT) AS')
notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec = {'display_name':'Python 3', 'language':'python', 'name':'python3'}
nbf.write(notebook, ROOT / 'road_safety_lakehouse.ipynb')
print('Notebook written')
