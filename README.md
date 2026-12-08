# Road Safety Data Lakehouse

An end-to-end data science project on **100,927 police-recorded road collisions in Great Britain
(2024)**: an incremental Bronze/Silver/Gold lakehouse, SQL analytics on a star schema, severity
classification with scikit-learn, and a separate A/B-testing analysis.

By Ali Saleh. Each part builds on the one before it, and every notebook is saved fully executed.

## Highlights

| Part | What it does | Key result |
| --- | --- | --- |
| [1. Data engineering](01-data-lakehouse/README.md) | DuckLake pipeline with twelve monthly batches, Bronze → Silver → Gold, quarantine, idempotent replays, transactional rollback | 100,927 rows in, 100,927 valid facts out, 0 duplicates; a June replay reprocesses 9,064 rows and leaves every other month unchanged |
| [2. Analytics](02-analytics/README.md) | Four analyses on the Gold star schema: trend, ranking, part-to-whole, distribution | Collisions with 3+ casualties are 5.46% of collisions but 15.37% of casualties |
| [3. Prediction](03-severity-prediction/README.md) | Logistic Regression and Decision Tree for fatal/serious vs slight, with training-only grid search | Tuning raised fatal/serious F1 from 0.05 to 0.42 (logistic); the notebook explains why accuracy alone is misleading at 75% slight collisions |
| [4. A/B testing](04-ab-testing/README.md) | Two-proportion test, exact randomization check, confidence intervals, power analysis | +7.0 point lift (p = 0.011), but not proven above the required +5 points; 1,181 students per group needed for 80% power |

Part 4 analyses a separate, supplied A/B experiment rather than the road-safety data.

## Architecture

```
DfT collision CSV (100,927 rows, 44 columns)
        │  split into 12 monthly batches (simulated arrivals)
        ▼
Bronze   raw text, load date, load ID, row number, SHA-256 file audit
        ▼
Silver   typed and validated; invalid rows quarantined with every reason
        ▼
Gold     star schema: fact_collision + date, location, road, severity dimensions
        ▼
Analytics (DuckDB SQL)  ·  Prediction (scikit-learn)
```

Each batch commits Bronze, Silver, Gold and its audit entries in one transaction, so a failed load
rolls back completely. Re-running a date replaces only that date's rows. A verification script tests
the pipeline against synthetic dirty batches (malformed values, duplicate keys, corrections, replays).

![Gold star schema](01-data-lakehouse/figures/star_schema.png)

## Tech stack

Python 3.12 · DuckDB and DuckLake · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Jupyter

## Running it

Every part runs from a fresh clone. For example, Part 2 needs no downloads, because a verified Gold
snapshot is included:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r 02-analytics/requirements.txt
.\.venv\Scripts\python.exe 02-analytics/run_notebook.py
.\.venv\Scripts\python.exe 02-analytics/verify_results.py
```

Each part's README has its full instructions, including rebuilding the lakehouse from the original source.

## Repository layout

| Folder | Contents |
| --- | --- |
| `01-data-lakehouse/` | Pipeline code, CLI, design notes, quality reports, executed notebook |
| `02-analytics/` | Gold snapshot (Parquet + checksums), analyses, charts, executed notebook |
| `03-severity-prediction/` | Modeling code, grid-search results, confusion matrices, executed notebook |
| `04-ab-testing/` | Experiment counts, statistical tests, power analysis, executed notebook |

## Data and licence

Collision data: UK Department for Transport,
[Road Safety Open Data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data),
under the Open Government Licence. The counts are recorded injury collisions, not risk per journey;
each part's README lists its limitations.

## AI use

AI coding assistants were used for coding and debugging support, as acknowledged in each part's
README. All code, queries, results and interpretations were reviewed and verified by me.
