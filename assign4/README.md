# Part 4: A/B test of a learning-platform redesign

Course work: CMPS 360 Data Science Fundamentals, Assignment 4 (A/B Testing) · [Back to project overview](../README.md)

The [executed notebook](learning_platform_ab_test.ipynb) analyzes the randomized learning-platform
experiment supplied in the assignment. It contains all six required step headings, visible code outputs,
four charts, statistical tests, uncertainty estimates, power calculations and a recommendation.

## Experiment and source

The source is **CMPS 360, Assignment 4: A/B Testing**, supplied by the instructor. Unlike the earlier
assignments, this task provides its own experiment and does not use the road-safety dataset.
[experiment_counts.csv](experiment_counts.csv) transcribes the provided aggregate results:

|Assigned version|Students|Completed|Did not complete|
|---|---:|---:|---:|
|A: current interface|500|290|210|
|B: redesigned interface|500|325|175|

The experimental unit is one student. The primary outcome is completion of the target activity within
two weeks, using all assigned students as the denominator. The university requires a practically meaningful
increase of **at least five percentage points**. The specified practical hypothesis tests whether the
true increase **exceeds** five points, with equality included in its null. All tests use **α=0.05**.
The notebook explains randomization, Type I/II errors, interference and measurement threats. It does not
invent student-level records or covariates unavailable in the aggregate table.

## Results and decision

|Quantity|Result|
|---|---:|
|A completion rate|58%|
|B completion rate|65%|
|Observed absolute lift, B − A|+7.00 percentage points|
|Relative improvement over A|12.07%|
|Primary one-sided pooled z statistic|2.2746|
|Primary p-value for improvement above zero|0.01147|
|Exact conditional randomization p-value|0.01354|
|Two-sided 95% unpooled Wald interval for B − A|+0.98 to +13.02 percentage points|
|One-sided Wald p-value against the +5-point boundary|0.25734|
|One-sided 95% lower bound|+1.95 percentage points|
|Required sample size for 80% power to detect +5 points above zero|1,181 students per group|
|Approximate power at the current 500 per group|48.90%|

I recommend **continue testing**, retaining A as the default for now. The results support an increase
above zero, but do not establish that the true improvement is larger than the five-point adoption threshold.
The interval includes effects both below and above five points. This is not proof of no useful effect;
the observed lift is promising but uncertain. Logging validity, accessibility, reliability and implementation
costs also matter to a deployment decision.

## Methods and interpretation

1. **Hypotheses:** the primary comparison is $H_0:p_B-p_A\leq0$ versus $H_1:p_B-p_A>0$.
   The one-sided direction is justified before calculating a p-value because adoption requires an increase.
2. **Completion-rate chart:** two-sided 95% Wilson intervals for the individual arms. Their overlap is
   not used as a test of the difference.
3. **Primary test:** pooled two-proportion z-test, evaluated at the equality boundary. Observed and null-expected
   success/failure counts exceed ten in both groups. Independence, allocation integrity and comparable
   outcome measurement require study logs and cannot be verified from the totals alone.
4. **Validation:** exact label-randomization distribution conditional on 615 completions and 500 assignments
   to B. `scipy.stats.hypergeom.sf(324, 1000, 615, 500)` calculates the tail at least as favorable to B as
   the observed result. No simulation or fabricated student data is needed.
5. **Difference uncertainty:** unpooled, large-sample Wald interval, justified by these large counts and
   rates away from zero/one. The practical test is explicitly a one-sided Wald test of
   $H_0:p_B-p_A\leq0.05$ versus $H_1:p_B-p_A>0.05$, using the unpooled standard error. It does not reuse
   the equality-null pooled variance as if that were a nonzero-margin null model.
6. **Power:** an explicit equal-arm normal-approximation formula for a one-sided zero-null test, with
   A=0.58, alternative B=0.63, α=0.05 and power=0.80. The unrounded n is 1,180.935, rounded up to 1,181
   per arm. The code checks that one fewer per arm falls below 80% under the stated approximation.

The power calculation answers **detecting a true +5-point effect versus zero**, not **proving an effect
above +5 points**. At a true effect of exactly five points, the latter null is true at its boundary, so
no correctly sized 5% test can have 80% rejection probability there. A threshold-focused follow-up must
specify a larger planning alternative and calculate its power separately. The notebook makes this
distinction explicit rather than treating 1,181 per group as a deployment guarantee.

The recommendation also discusses limited study duration/population, possible measurement failures,
multiple testing, preregistration and fixed stopping. It proposes an independent longer-term, multi-course
replication with the same locked primary endpoint and implementation guardrails. It does not propose
unplanned extension of an already inspected experiment until a desired p-value appears.

## Setup and execution

Use **Python 3.12**. From the repository root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r assign4/requirements.txt
.\.venv\Scripts\python.exe assign4/run_notebook.py
.\.venv\Scripts\python.exe assign4/verify_submission.py
```

For an existing project environment, install the requirements into it and run the final two commands.
With `uv`, environment setup can instead use:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r assign4/requirements.txt
```

On macOS/Linux replace `.venv\Scripts\python.exe` with `.venv/bin/python`. Installation needs network
access; normal notebook execution uses only the included counts CSV and requires no downloads or earlier
assignment files. No Monte Carlo seed is required because all analyses and the exact validation are deterministic.

`run_notebook.py` starts a fresh kernel with its own Python environment, runs every cell in order and
saves all outputs. For interactive use, open the notebook in VS Code/Jupyter, select the project environment,
restart the kernel and run all cells. The notebook supports the repository root or `assign4/` as its
working directory. `build_notebook.py` is the editable source template; if rebuilt, follow it with execution
and verification to restore outputs.

## Verification and files

|File/folder|Purpose|
|---|---|
|[learning_platform_ab_test.ipynb](learning_platform_ab_test.ipynb)|Executed six-step submission, code, tables, four charts and explanations|
|[experiment_counts.csv](experiment_counts.csv)|Exact transcription of the supplied experiment counts|
|`build_notebook.py`, `run_notebook.py`|Editable notebook source and fresh-kernel runner|
|`verify_submission.py`|Independent statistical and notebook checks|
|`results/`|Rates, effects, hypotheses, assumptions, test results, interval, power, interpretations and verification evidence|
|`figures/`|Completion rates with error bars, exact randomization null, difference interval and power curve|
|`requirements.txt`|Pinned Python dependencies|

The verifier checks the rates and z/Wald results with Python's `statistics.NormalDist`, verifies the
exact p-value using integer combinatorial counts and SciPy's Fisher exact test, solves the Wilson endpoints
by score-equation inversion, and independently finds the sample-size threshold by numerical root finding
on the power function. It also checks all six headings, saved outputs and source counts. A fresh-copy run
with prior notebook outputs cleared and no result/chart folders reproduced every table using only the
submitted files; evidence is in `results/portability.json`. Local PDF extracts,
package caches and environments are ignored by Git. Earlier assignments are unchanged.

## External sources and AI acknowledgment

- CMPS 360, *Assignment 4: A/B Testing*: experiment scenario, counts, significance level and practical threshold.

- SciPy documentation: [`norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html)
  and [`hypergeom`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html) for
  normal probabilities/quantiles and exact conditional randomization probabilities.

- [Matplotlib documentation](https://matplotlib.org/stable/plot_types/index.html): error bars and statistical charts.

The test/interval/sample-size formulas are implemented explicitly in the notebook, with all library calls
identified. The kernel runner follows the approach from my earlier assignments. I used OpenAI Codex for
statistical planning, coding, debugging, visualization and documentation support, including help with the
interpretation. Numerical results are generated by the executed code and checked independently.
