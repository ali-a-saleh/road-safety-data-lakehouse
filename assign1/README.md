# Assignment 1: Great Britain road collisions, 2024

**CMPS 360 — Data Science Fundamentals**

**Ali — as2304639**

I use DuckLake to build an incremental Bronze-to-Silver-to-Gold pipeline for police-recorded injury collisions. The submission includes the [executed notebook](road_safety_lakehouse.ipynb), four Gold-layer SQL answers, four charts, a star-schema diagram and data quality evidence.

## Dataset and questions

The dataset is the Department for Transport's [Road Safety Data — Collisions — 2024](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data), accessed on **14 October 2026**. My instructor approved this dataset.

- [Collision CSV](https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2024.csv): **100,927 rows and 44 columns**.
- [Official XLSX data guide](https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx): supporting dictionary, using the `2024_code_list` sheet.

There is one analytical CSV and one supporting XLSX file. Each source row represents one police-recorded personal-injury collision on a public road in Great Britain. `collision_index` is its unique key. I chose this dataset to examine the timing, location and road context of recorded collisions. The notebook includes a compact field dictionary and answers these four questions:

1. How do monthly collision and casualty totals vary during 2024?
2. Which ten police-force areas record the most collisions, and how many casualties are recorded in those collisions?
3. How do collision counts and the proportion of fatal or serious collisions compare between urban and rural areas?
4. How do collision counts and the proportion of fatal or serious collisions differ by speed limit and road type?

## Setup and execution

Use **Python 3.12**. From the repository root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r assign1/requirements.txt
.\.venv\Scripts\python.exe assign1/download_data.py
.\.venv\Scripts\python.exe assign1/prepare_batches.py
.\.venv\Scripts\python.exe assign1/draw_schema.py
.\.venv\Scripts\python.exe assign1/run_notebook.py
.\.venv\Scripts\python.exe assign1/verify_submission.py
```

With `uv`, the environment setup can instead use:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r assign1/requirements.txt
```

Then run the same download, preparation, diagram, notebook and verification commands. On macOS/Linux, replace `.venv\Scripts\python.exe` with `.venv/bin/python`. Internet access is required for initial dependencies, source downloads and the DuckLake extension.

`run_notebook.py` executes every notebook cell using its Python environment and saves the outputs. The notebook can also run interactively from the repository root or `assign1/` with the same environment selected as its kernel. Paths are resolved relative to the project. `build_notebook.py` generates the notebook from its source template; if used, it must be followed by `run_notebook.py` to restore executed outputs.

## Incremental monthly ingestion

I split the downloaded annual source into twelve monthly batches without changing source values. Folder names represent month-end **simulated arrival dates**, not actual Department for Transport publication dates:

```text
assign1/data/batches/
  2024-01-31/collisions.csv
  2024-02-29/collisions.csv
  ...
  2024-12-31/collisions.csv
```

Historical splitting is a separate preparation step. Routine processing reads only the selected date's files:

```powershell
.\.venv\Scripts\python.exe assign1/run_pipeline.py --load-date 2024-01-31
.\.venv\Scripts\python.exe assign1/run_pipeline.py --load-date 2024-02-29
.\.venv\Scripts\python.exe assign1/run_pipeline.py --load-date 2024-01-31
```

The third command safely replays January while retaining February. `--all` runs each available batch in date order. The CLI uses `lakehouse/incremental/`; `--lake-directory` selects another catalog. The notebook uses a fresh catalog under `lakehouse/notebook_runs/` on each execution to demonstrate cumulative growth from an empty lakehouse.

Each batch completes Bronze → Silver → Gold before the next batch begins. Its load date and UUID load ID provide traceability. Reruns replace only that date's current rows; they do not reclean or rewrite historical batches. New dimension members receive stable integer keys. All layer changes and load/quality audit entries commit in one transaction, so a failure rolls back the batch. Corrected deliveries replace obsolete records for the selected date.

The latest successful `load_date` is a possible watermark, supplemented by file hashes and the load log. Failed or revised earlier deliveries still need replay. For the real annual source, I would check monthly for releases or revisions. Schema and dictionary changes stop processing for investigation; moving a collision between months requires a coordinated correction. Global reporting and integrity checks may scan history without rewriting it.

## Layers and validation

- **Bronze:** all 44 source columns preserved as text, with source name, UTC ingestion timestamp, load date, load ID and source row number. Per-file audit entries record row/column counts and SHA-256 checksums.
- **Silver:** relevant fields are typed and standardized. Rules check keys, dates, the batch month, positive integer counts and official code domains. Recognized missing codes become null attributes. Invalid rows retain all rejection reasons in quarantine. Within-batch duplicate keys are quarantined in full; a repeated key from another batch is rejected while the existing trusted record remains.
- **Gold:** one fact row per valid collision, connected directly to date, location, road and severity dimensions. Primary-key, foreign-key, uniqueness and measure-reconciliation checks verify the model.

![Gold star schema](figures/star_schema.png)

The source and per-batch exploration check nulls, ranges, business rules and lookup membership. Final counts are **100,927 Bronze rows, 100,927 valid Silver rows, zero quarantined source rows and zero duplicate keys**. Silver retains **2,568 unknown road types, three missing speed limits and three unallocated areas** as explicit unknown categories in Gold.

The verification script separately tests synthetic dirty batches, including malformed counts/dates, duplicate keys, whitespace cleaning, quarantine, batch corrections, replay behavior and rollback. These records do not enter the analytical dataset. The notebook demonstrates all twelve arrivals and a June-only replay that reads **9,064 rows**, preserves **100,927 unique facts**, and leaves all other months unchanged.

## Files and evidence

|Location|Contents|
|---|---|
|`road_safety_lakehouse.ipynb`|Executed analysis, source dictionary, ingestion decisions, quality reports, SQL answers, charts and reflection|
|`pipeline.py`, `run_pipeline.py`|Incremental DuckLake implementation and dated-batch CLI|
|`download_data.py`, `prepare_batches.py`|Reproducible downloads and monthly batch preparation|
|`source_manifest.json`|Source URLs, recorded download timestamps and verified file hashes|
|`figures/`|Star-schema PNG and four analytical charts|
|`results/`|SQL result tables, batch progression/replay evidence, quality reports and verification summary|
|[DESIGN.md](DESIGN.md)|Design decisions and mapping to assignment requirements|

Downloaded sources, generated batches, DuckLake storage, Python packages and caches are excluded from Git. The download and preparation scripts recreate the inputs.

## Limitations

The analysis covers 2024 police-recorded personal-injury collisions, rather than all road incidents. It has no traffic-exposure denominator, so counts and severity shares are not estimates of risk per journey. Severity is reported and unadjusted; differences in injury-reporting systems can affect comparisons. Unknown categories remain visible. Source revisions can change results, so exact historical reproduction requires preserving the downloaded files and checking `source_manifest.json`. The publisher provides the data under the Open Government Licence linked from its dataset page.

## AI acknowledgment and references

I used OpenAI Codex to help plan the pipeline, generate and debug Python and SQL code, and prepare documentation, charts and result interpretations. The numerical findings come from the executed queries, and the submission includes checks for data quality, key relationships and repeatable batch loading.

Data and code labels come from the Department for Transport sources above. I also used the [DuckLake documentation](https://ducklake.select/docs/stable/duckdb/introduction) for catalog and data-path setup.
