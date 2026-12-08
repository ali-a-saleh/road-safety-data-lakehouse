# Part 3: Predicting collision severity

Course work: CMPS 360 Data Science Fundamentals, Assignment 3 (Predictive Analytics) · [Back to project overview](../README.md)

The [executed notebook](road_safety_prediction.ipynb) answers one predictive question using exactly two
techniques: **Logistic Regression** and **Decision Tree Classification**. It follows the assignment's six
step headings, with default baselines, interpretable outputs, held-out evaluation, error analysis,
training-only hyperparameter tuning, and before/after comparisons.

## Problem and data

**Question:** Given a collision's known road setting, police-force area and calendar context in Great
Britain in 2024, can the two classifiers distinguish fatal/serious recorded collisions from slight ones
before the injury outcome is known?

The target is `severe`: **1 = fatal or serious**, **0 = slight**. The population is the same **100,927
collision records** used in Assignments 1 and 2. A collision is one police-recorded personal-injury event
on a public road in Great Britain. This is conditional severity classification, not prediction of whether
a collision will occur or risk per journey.

The notebook uses the unchanged [Assignment 1 Gold tables exported for Assignment 2](../assign2/gold_snapshot/manifest.json).
`modeling.load_data()` imports the existing `assign2/gold_data.py` loader, verifies checksums and Gold
integrity, and joins fact/date/road/location tables. No new dataset, repeated data engineering or exploratory
analysis is introduced. Source provenance remains in the earlier assignments.

The six predictors are road type, posted-speed label, urban/rural class, police-force geographic area,
calendar month and weekday. All are categorical; month/weekday are derived from the date. The intended
prediction point assumes the location/road context and date are known, but injury outcomes are not.
Police-force area is a geographic proxy and may also capture reporting differences. Historical road attributes
can contain retrospective errors, so prospective availability would need confirmation before real use.

The target's severity code/label, casualty count, vehicle count, collision identifiers, technical keys and
ingestion metadata are excluded from predictors. IDs are retained separately for split and prediction audits.

## Split, preprocessing and reference

- **Training:** 80,741 collisions, including 20,055 fatal/serious cases (**24.84%**).
- **Test:** 20,186 collisions, including 5,014 fatal/serious cases (**24.84%**).
- **Split:** stratified 80/20 random holdout, seed **42**, identical for both models and tuned variants.
- **Preprocessing:** split first; fit a separate OneHotEncoder Pipeline on each model's training rows.
  In cross-validation the encoder is refitted within each fold. Existing unknown labels are preserved;
  `handle_unknown='ignore'` handles unseen test categories. No imputation, scaling or resampling is needed.
- **Reference:** always predict the training-set majority class, slight. Its held-out accuracy is **0.752**,
  but positive recall and F1 are **0**, making the imbalance visible. The reference is a constant rule,
  not a third fitted technique.

## Baselines and improvements

Both default baselines set only `random_state=42`. The notebook records installed-version defaults and
shows logistic coefficients and tree feature importances. All evaluation uses positive-class precision,
recall and F1 alongside accuracy; confusion matrices include both class labels.

**PDF revision:** the document contains tracked edits. The old prohibition on automated hyperparameter
search and cross-validation is crossed out. The revised Step 6 requires **GridSearchCV with cross-validation**,
so the notebook follows that final visible requirement.

I fix the following small grids before test evaluation:

|Technique|Hyperparameter 1|Hyperparameter 2|Candidates / validation|
|---|---|---|---|
|Logistic Regression|`C`: 0.1, 1, 10|`class_weight`: None, balanced, {0:1, 1:2}|9 candidates × 5 stratified folds|
|Decision Tree|`max_depth`: 4, 8, 12|`class_weight`: None, balanced, {0:1, 1:2}|9 candidates × 5 stratified folds|

Selection maximizes **mean validation F1 for fatal/serious cases**, using training data only. Both techniques
use the same seeded folds. `balanced` weights are derived within each fit; no test labels inform preprocessing,
weights or candidate selection. Best settings are refitted on the full training split. The default prediction
rule is retained throughout; no threshold is optimized using test data. Grid search runs serially to avoid
platform-specific worker/cache issues, with native computational threads limited during fitting.

## Results and interpretation

|Technique/version|Test accuracy|Precision|Recall|F1|
|---|---:|---:|---:|---:|
|Majority-class reference|0.752|0.000|0.000|0.000|
|Logistic Regression, default|0.753|0.566|0.026|0.049|
|Decision Tree, default|0.709|0.318|0.150|0.204|
|Logistic Regression, tuned|0.594|0.324|0.586|0.418|
|Decision Tree, tuned|0.422|0.277|0.822|0.414|

The selected logistic setting is **C=0.1, balanced class weights**; the selected tree has **max_depth=4,
balanced class weights**. Both increase positive F1 and recall relative to their defaults, at the cost of
accuracy and more false positives. The default tree's training/test F1 gap is approximately **0.305**;
the shallow tuned tree has very similar training and test F1, consistent with reduced overfitting.

The tree narrowly leads training-only mean CV F1 (**0.410818 versus 0.410753**), so it is the provisional
choice under the stated selection rule. This difference is effectively a near-tie, not reliable evidence
of superiority. On the holdout, logistic has slightly higher F1 and better precision/accuracy, while the tree
has higher recall and fewer missed severe cases (**892 versus 2,078**), at the cost of more false alarms
(**10,783 versus 6,114**). The notebook states this trade-off explicitly. If false alarms were costly,
logistic would be a more attractive candidate for further validation. Neither model is proposed for deployment.

Error analysis includes road-type/area-class subgroup counts and error rates, false positives/negatives,
and examples of the most confident wrong predictions. The displayed subgroup comparisons require at least
200 test records; complete tables retain all groups. These are diagnostics, not causal findings.

## Setup and execution

Use **Python 3.12**. From the repository root, in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r assign3/requirements.txt
.\.venv\Scripts\python.exe assign3/run_notebook.py
.\.venv\Scripts\python.exe assign3/verify_submission.py
```

If the project environment already exists, install the requirements into it and run the last two commands.
With `uv`, environment setup can instead use:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r assign3/requirements.txt
```

On macOS/Linux replace `.venv\Scripts\python.exe` with `.venv/bin/python`. Internet access is needed only
for dependency installation; normal execution uses the committed Gold snapshot and needs no network.
Keep the repository's `assign2/gold_data.py` and `assign2/gold_snapshot/` alongside `assign3/`.

`run_notebook.py` starts a fresh kernel using its own Python environment, executes all cells in order and
saves outputs. Grid search may take several minutes depending on the machine. The notebook can also be
opened in VS Code/Jupyter with the project environment, restarted and run from the repository root or
`assign3/`. `build_notebook.py` is the editable source template; rebuilding clears outputs, so follow it
with execution and verification.

## Verification and deliverables

|File/folder|Purpose|
|---|---|
|[road_safety_prediction.ipynb](road_safety_prediction.ipynb)|Executed six-step notebook, code, tables, seven chart outputs and interpretations|
|`modeling.py`|Gold-only retrieval, preprocessing construction, evaluation, plots and error analysis|
|`build_notebook.py`, `run_notebook.py`|Editable notebook template and fresh-kernel runner|
|`verify_submission.py`|Independent metrics, split, CV-selection and submission checks|
|`results/`|Default/tuned settings, all CV candidates, scores, coefficients/importances, error tables and audit reports|
|`results/*predictions.parquet`|Record-level train/test labels, predictions and model scores for independent metric checks|
|`results/split_assignments.parquet`|Collision-ID split audit without using IDs as predictors|
|`figures/`|Default/tuned confusion matrices, metric comparisons, two grid-search plots and before/after comparison|
|`requirements.txt`|Pinned dependencies|

The verifier recomputes every confusion-matrix cell and metric directly from saved predictions without
using scikit-learn's metric functions. It recreates the seeded split, checks default baseline instantiation,
reconciles subgroup errors, verifies the training-only folds and grid winners, and checks that an unseen
category does not change a trained encoder. All model inputs and variants share the same target/features/split.
An isolated fresh-copy run cleared all notebook outputs and started without result files, figures or a local
lakehouse; it reproduced the evaluation and CV tables using only the submitted HW3 sources and existing
HW2 Gold snapshot. Its result is recorded in `results/portability.json`.
Local source-PDF extracts, caches and environments are ignored by Git; earlier assignment files remain unchanged.

## Limitations and next steps

Important predictors such as actual speed, road-user characteristics, occupancy and detailed circumstances
are absent from this Gold model. Some rows therefore have identical predictors but different outcomes.
Reporting systems can affect severity labels and geographic differences. Class-weighted scores are not
assumed to be calibrated probabilities. A random 2024 holdout is not a test on future years or unseen regions.
The severe class combines fatal and serious events. Results concern reported injury collisions, not all
road incidents or journeys. More informative pre-outcome data and future-year validation are needed before
any operational interpretation; further tuning on the existing test set would undermine its evaluation role.

## External sources and AI acknowledgment

- My existing Assignment 1 Gold pipeline and Assignment 2 unchanged Gold-table exports, including the
  Department for Transport source attribution and checksums. Original data: public-sector information
  licensed under the Open Government Licence v3.0.

- scikit-learn documentation: [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
  [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html),
  [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html),
  and [leakage prevention with pipelines](https://scikit-learn.org/stable/common_pitfalls.html).

I used OpenAI Codex for problem formulation, coding, debugging, chart construction and documentation support,
including help interpreting model results. Numerical findings come from the executed code; independent checks
validate split membership, evaluation metrics and tuning selection. The Gold loader and kernel runner build
on my earlier assignment code.
