# Pipeline design and assignment evidence

## Source and model

I use the 2024 Great Britain collision extract at a grain of one collision. The source already includes casualty and vehicle counts, so the analytical model does not need one-to-many joins to the separate vehicle or casualty extracts. The fact's primary key is `collision_id`, derived from `collision_index`.

The Gold model has four dimensions. Date supports monthly totals, location supports police-force rankings and urban/rural comparisons, road supports road-type/speed-limit comparisons, and severity supports the fatal-or-serious share of recorded collisions. Each dimension connects directly to the fact. Counts are additive; severity percentages are calculated from grouped numerators and denominators.

## Ingestion and recovery

I use incremental batch pull with monthly simulated arrivals. One-time preparation preserves the annual source's values in twelve dated folders. A routine run reads only the selected folder and updates that date's Bronze, Silver, quarantine and Gold fact rows. Dimensions gain new members without renumbering existing keys. The watermark is the latest successful load date, supplemented by file hashes and the load log to identify retries and revisions.

All changes for a batch share one transaction. A failed run rolls back its layer updates and audit entries. Rerunning a date replaces that date's rows, including obsolete records removed from a corrected delivery, while preserving other batches. Cross-month moves and dictionary/schema changes need explicit handling. The source is published annually, so monthly historical arrivals are a simulation; I would check the real feed monthly for releases or revisions.

## Data quality policy

I profile source nulls/blanks, numeric ranges, key uniqueness, dates, positive counts and official code membership. The pipeline repeats relevant exploration for every arriving batch.

Silver trims text, parses dates and enforces integer syntax before casting counts and codes. Recognized missing-value codes become null attributes and receive explicit unknown labels in Gold. These records stay in overall totals. Malformed values and business-rule violations are quarantined with source name, row number, load date, load ID and rejection reasons.

Duplicate keys within a batch are all removed from trusted Silver and retained in quarantine. This avoids choosing between potentially conflicting reports. A trusted key arriving in a different batch causes the new copy to be quarantined while the existing trusted record remains. Corrections to a batch replace its quarantine as well as its valid records.

## Evidence by requirement

|Requirement|Evidence|
|---|---|
|Dataset understanding and four questions|Notebook section 1: source metadata, measured shape, grain, key, dictionary and four feasible questions|
|Source exploration|`results/source_null_profile.csv`, `source_business_checks.csv`, `exploration_by_batch.csv`|
|Incremental ingestion design|Notebook section 2; `prepare_batches.py`; `run_pipeline.py --load-date`; batch manifests and progression|
|Raw Bronze and traceability|Notebook section 3; `audit.loads`; raw-value comparison; row counts and checksums|
|Cleaning, duplicates and quarantine|Notebook section 4; `pipeline.clean`; isolated synthetic validation cases|
|Quality reporting|`results/quality.csv`, `quality_by_batch.csv`, `synthetic_validation.csv`|
|Gold star schema|Notebook section 5; `figures/star_schema.png`; `results/referential_checks.csv`|
|Four Gold-only answers and visuals|Notebook section 6; `results/q1.csv` through `q4.csv`; four chart PNGs|
|Reflection|Notebook section 7|
|Repeatable loading and recovery|`results/batch_rerun.csv`, `results/verification.json`; replay, correction and rollback tests|
|Reproducibility|README execution order, pinned requirements, relative paths and executed notebook outputs|
|External assistance|First-person AI acknowledgment at the end of the notebook and README|

## Verified behavior

All twelve monthly batches reconcile to **100,927 collisions**. Replaying June reads its **9,064 rows**, retains the same **100,927 unique facts**, and preserves all other months' fact rows and load IDs. All Gold key and referential checks pass.

The isolated validation tests exercise fourteen initial fixture records: three are valid after cleaning and eleven are quarantined. Further tests check duplicates arriving in a later batch, corrected deliveries, whitespace standardization, fractional-count rejection and rollback after a failure following Silver. These fixtures remain separate from the real analysis.
