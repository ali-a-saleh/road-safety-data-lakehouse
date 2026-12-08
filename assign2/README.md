# Part 2: Road-safety analytics on the Gold star schema

Course work: CMPS 360 Data Science Fundamentals, Assignment 2 (Data Analytics) · [Back to project overview](../README.md)

I analyze the **Assignment 1 Gold-layer star schema** for Great Britain road collisions in 2024. The
[executed notebook](road_safety_analytics.ipynb) contains a four-row analytical plan and exactly four tasks.
Each task follows the required five steps: question; variables and analysis level; calculations; visualization;
and interpretation. It includes all code, result tables, descriptive measures, charts and interpretations.

## Analyses and findings

|Task|Category|Measure and question focus|Main result|
|---|---|---|---|
|1|Trend|Monthly recorded collisions per calendar day, month-on-month change and deviation from the annual average|June averaged **302.13 collisions/day**, versus **275.76** across the year. October's larger raw count does not imply the highest daily average.|
|2|Comparison and Ranking|Ten highest mean casualties per collision among force areas with at least 1,000 collisions; multi-casualty shares|Dyfed-Powys averaged **1.418 casualties/collision** from **1,024 collisions**, versus the national **1.271**.|
|3|Part-to-Whole|Fatal, serious and slight shares of all recorded collisions|Slight collisions were **75.16%** of the total; fatal and serious together were **24.84%**.|
|4|Distribution|Exact casualty-count frequencies, center/spread and the three-plus-casualty tail|The median was **one casualty**. Three-plus-casualty events made up **5.46% of collisions** but **15.37% of casualties**.|

The questions extend Assignment 1: I normalize monthly counts, replace a volume ranking with a per-event
measure, quantify a complete severity composition, and examine a numeric distribution and its tail. These
are four different analytical purposes. Comparison and Ranking is counted as one category.

## Data and provenance

The original source is the Department for Transport's
[Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data),
using the 2024 collision extract and official XLSX dictionary accessed on **14 October 2026** for Assignment 1.
The source was cleaned and modeled in the [Assignment 1 pipeline](../assign1/README.md).

I use **100,927 collision facts and 128,272 casualties**, covering 1 January–31 December 2024. One fact row
is one police-recorded personal-injury collision on a public road in Great Britain. The primary key is
`collision_id`. Casualty count means people killed or injured, not fatalities alone.

`gold_snapshot/` contains five unchanged Parquet exports of the verified Assignment 1 Gold tables:

- `fact_collision`: 100,927 rows, with all original measures, keys, load IDs and load dates.
- `dim_date`: 366 rows.
- `dim_location`: 90 rows.
- `dim_road`: 36 rows.
- `dim_severity`: 3 rows.

The five files total approximately **612 KB**. They preserve the Gold star schema and are included in Git
so that a fresh clone can run the analysis without downloads, hidden local paths or a pre-existing DuckLake catalog.
[The snapshot manifest](gold_snapshot/manifest.json) records the Assignment 1 commit, original source hashes,
export timestamp, table shapes and individual Parquet checksums. The notebook opens these exports as `gold.*`
views in DuckDB. All analytical retrieval uses only Gold tables; it does not reclean or query Bronze/Silver.

## Setup and execution

Use **Python 3.12**. From the repository root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r assign2/requirements.txt
.\.venv\Scripts\python.exe assign2/run_notebook.py
.\.venv\Scripts\python.exe assign2/verify_submission.py
```

With `uv` installed, the first two commands can instead be:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r assign2/requirements.txt
```

If using the environment from Assignment 1, install `assign2/requirements.txt` into that same environment
and run the last two commands. On macOS/Linux use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.
Internet access is needed to install dependencies; the standard notebook run needs no network access.

`run_notebook.py` starts a fresh kernel, runs every cell in order and saves the executed notebook. It derives
the working directory from its own location, so it also runs from outside the repository. For interactive use,
open the notebook in VS Code or Jupyter, select the project environment, restart the kernel and run all cells.
The notebook supports the repository root or `assign2/` as its working directory. Tables and chart files are
regenerated on every execution, and all notebook outputs remain visible.

`build_notebook.py` is the editable source template. Rebuilding is optional and clears saved outputs,
so always follow it with `run_notebook.py` and `verify_submission.py`.

### Rebuilding the Gold snapshot

This is optional: the required input files are already included. To reproduce them from the original
Assignment 1 pipeline, first install both assignments' dependencies, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r assign1/requirements.txt -r assign2/requirements.txt
.\.venv\Scripts\python.exe assign2/export_gold.py --rebuild
.\.venv\Scripts\python.exe assign2/run_notebook.py
.\.venv\Scripts\python.exe assign2/verify_submission.py
```

This downloads or reuses the original sources, prepares all twelve monthly batches, processes them using
the Assignment 1 incremental pipeline into a separate ignored catalog, and exports its Gold tables.
Existing original source files are checked against the frozen hashes. A publisher revision requires
investigation; the old URLs do not guarantee that a historical version remains downloadable.
Without `--rebuild`, the exporter uses the latest local Assignment 1 notebook lakehouse. The regular
Assignment 2 notebook never requires either export mode.

## Calculation and presentation checks

- **Gold integrity:** checksums, primary-key uniqueness/nulls, foreign keys, date scope, positive measures,
  one-collision grain and all-dimension join reconciliation.
- **Trend:** all twelve months, correct 29-day February, 366-day annual denominator, weighted annual daily
  average, and a missing first-month change rather than a fabricated zero.
- **Ranking:** eligibility applied after area aggregation; ratios use area collision counts; sorting uses
  unrounded values; the national reference uses all collisions rather than an unweighted mean of areas.
- **Composition:** categories are exhaustive, mutually exclusive and total 100% before rounding.
- **Distribution:** exact count frequencies, discrete quartiles, explicitly grouped `5+` chart bin, retained
  outliers, and separate collision/casualty denominators for the three-plus tail.

`verify_submission.py` independently recomputes the measures in pandas from Gold facts and compares them
with the saved SQL results. It also checks the planning table, all five headings in each task, one chart per
task, saved outputs, interpretation lengths and Gold-only query references. The interpretations contain
**136, 133, 118 and 121 words**, respectively, with at least two numerical results per task.

An isolated portability run started with only the submitted notebook, helper scripts and Gold snapshot,
with all previous notebook outputs cleared and no result files or local HW1 catalog. Every cell executed
successfully and every result CSV matched the main run. Evidence is recorded in `results/portability.json`.

Charts have labeled units, meaningful ordering, zero-based scales and consistent colors. The tiny fatal
segment is labeled outside the 100% bar without exaggerating its width. The comparison chart shows collision
denominators, and the distribution chart clearly labels its grouped upper tail.

## Submission files

|File or folder|Purpose|
|---|---|
|[road_safety_analytics.ipynb](road_safety_analytics.ipynb)|Executed notebook: plan, four analyses, tables, charts and interpretations|
|`gold_snapshot/`|Five original HW1 Gold tables and checksum/provenance manifest|
|`gold_data.py`|Snapshot loading and Gold integrity checks used by the notebook|
|`figures/`|Four standalone final chart PNGs|
|`results/`|SQL tables, distribution summaries, interpretation text and verification reports|
|`build_notebook.py`, `run_notebook.py`|Editable notebook template and fresh-kernel execution|
|`verify_submission.py`|Independent calculation and submission checks|
|`export_gold.py`|Optional reproduction of the HW1-to-HW2 Gold exports|
|`requirements.txt`|Pinned analysis dependencies|

Local caches, extracted assignment text, reconstructed lakehouses and installed packages are excluded from
Git. The previously submitted Assignment 1 files are unchanged.

## Limitations

These analyses describe recorded personal-injury collisions in one year, not all road incidents. They have
no traffic-volume, population or distance-travelled denominators, so they do not rank driving risk. Police
areas differ in geography and reporting. Severity is reported and unadjusted, and collision severity is not
a count of fatalities or seriously injured people. The ranking's 1,000-collision threshold changes its scope;
it does not establish statistical significance. High casualty counts remain in the distribution. None of
the analyses establishes causation, predicts future outcomes, or demonstrates seasonality from a single year.

## External sources and AI acknowledgment

- Department for Transport: [road safety data and official code dictionary](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data),
  as downloaded and recorded in Assignment 1's source manifest. Publisher attribution: contains public-sector
  information licensed under the Open Government Licence v3.0.

- Assignment 1: my existing [Gold-layer pipeline and schema](../assign1/README.md) in this repository.

- DuckDB documentation: [aggregates](https://duckdb.org/docs/1.5/sql/functions/aggregates),
  [window functions](https://duckdb.org/docs/1.5/sql/functions/window_functions) and
  [Parquet reading/writing](https://duckdb.org/docs/1.5/data/parquet/overview).

- [Matplotlib documentation](https://matplotlib.org/stable/plot_types/index.html): plotting methods and chart construction.

I used OpenAI Codex for analytical planning, coding, debugging and documentation support, including help
with chart design and result interpretations. The calculation and verification code extends my Assignment 1
work; the kernel runner follows the same approach. All numerical findings come from executed Gold-layer
queries, and the submission includes independent checks of the calculations, denominators and join grain.
