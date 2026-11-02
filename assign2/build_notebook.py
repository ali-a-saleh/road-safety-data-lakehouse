"""Generate the Assignment 2 notebook; execute run_notebook.py after rebuilding."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source.strip()))


def code(source):
    cells.append(nbf.v4.new_code_cell(source.strip()))


def sql_result(variable, query, formatting):
    code(f'''sql_{variable} = """{query.strip()}"""
{variable} = con.execute(sql_{variable}).df()
show_table({variable}, {formatting!r})
{variable}.to_csv(RESULTS / '{variable}.csv', index=False)''')


md('''# Assignment 2: Data Analytics

**CMPS 360 — Data Science Fundamentals**

**Ali — as2304639**

## Scope and analytical plan

I use the verified **Gold-layer star schema from Assignment 1**, covering 100,927 police-recorded
personal-injury collisions on public roads in Great Britain during 2024. The fact grain is one collision,
identified by `collision_id`. Its measures include one collision, the number of casualties and the number
of vehicles. Casualties are people killed or injured; a casualty count is not a fatality count.

The source is the [Department for Transport road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).
The underlying collision CSV and official dictionary were accessed for Assignment 1 on 14 October 2026.
No new analytical dataset is introduced here. The five small, unchanged Gold-table exports in `gold_snapshot/`
make this notebook reproducible without a local copy of the DuckLake catalog. Their manifest records
checksums, row counts, columns and Assignment 1 lineage. `export_gold.py` can reproduce them with the original pipeline.

I chose **exactly four distinct categories** before the analysis. Each question has a different purpose:
change over time, comparison of areas, composition of a whole, and spread of a numeric measure.

|Category|Focused analytical question|Relevant Gold tables and columns|Intended measure|Feasibility|
|---|---|---|---|---|
|Trend|How did mean recorded collisions per calendar day change month to month in Great Britain in 2024, and which month differed most from the annual daily average?|`fact_collision`: collision_id, date_key, collision_count; `dim_date`: full_date, year, month_number, month_name|Monthly count / calendar days; month-on-month change; deviation from weighted annual daily average|Dated collision facts cover all 366 calendar days; month lengths are known, including leap-year February.|
|Comparison and Ranking|Among police-force areas with at least 1,000 recorded collisions in 2024, which ten had the highest mean casualties per collision, and how did their multi-casualty shares compare?|`fact_collision`: location_key, casualty_count; `dim_location`: police_force|Total casualties / collisions; percentage of collisions with at least two casualties; ordered top ten|Each collision has a positive casualty count and a reporting-force label; areas can be grouped at the same fact grain.|
|Part-to-Whole|What proportions of all recorded 2024 collisions in Great Britain were fatal, serious and slight, and what combined share was fatal or serious?|`fact_collision`: collision_id, severity_key; `dim_severity`: severity_key, severity|Count and share of total collisions per severity; combined fatal-or-serious share|Each fact has exactly one of three mutually exclusive severity categories, so the shares form one complete whole.|
|Distribution|How were casualties per recorded collision distributed in Great Britain in 2024, and how much of the casualty total came from collisions with at least three casualties?|`fact_collision`: collision_id, casualty_count|Frequency, mean, median, quartiles, observed range; collision and casualty shares for the three-plus tail|Casualty count is a positive discrete measure at collision grain; all values and the high-count tail remain available.|

### How this extends Assignment 1

I normalize monthly counts by the number of calendar days, rank areas by casualties per collision rather
than collision volume, quantify the complete national severity composition, and examine the discrete casualty
distribution and its tail. These extend the earlier count-based SQL results with denominators, descriptive
statistics and more detailed interpretation. I do not estimate exposure-adjusted road risk or causal effects.
''')
code('''from pathlib import Path
import os
import sys
import json
import calendar

ROOT = Path.cwd() if (Path.cwd() / 'gold_data.py').exists() else Path.cwd() / 'assign2'
ROOT = ROOT.resolve()
(ROOT / 'data/matplotlib').mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'data/matplotlib'))
sys.path.insert(0, str(ROOT))

import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from IPython.display import display, Markdown
from gold_data import open_gold, validate_gold

RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
COLORS = {'main':'#176b87', 'reference':'#626b73', 'fatal':'#a92332',
          'serious':'#ce7908', 'slight':'#547782', 'tail':'#a92332'}
plt.rcParams.update({'figure.dpi':110, 'savefig.dpi':170, 'font.size':11,
    'axes.titlesize':15, 'axes.labelsize':11, 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.axisbelow':True, 'font.family':'DejaVu Sans'})

def show_chart(name):
    plt.savefig(FIGURES / f'{name}.png', bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close()

interpretations = {}
def show_table(frame, formatting=None):
    shown = frame.copy()
    for column,template in (formatting or {}).items():
        shown[column] = shown[column].map(lambda value: template.format(value) if pd.notna(value) else '—')
    display(shown)

print('DuckDB:', duckdb.__version__, '| pandas:', pd.__version__)
con, manifest = open_gold()
display(pd.DataFrame([{k:item[k] for k in ['table','rows','bytes']} for item in manifest['tables']]))
gold_checks = validate_gold(con)
display(gold_checks)
gold_checks.to_csv(RESULTS / 'gold_checks.csv', index=False)
population = con.execute("""SELECT count(*)::BIGINT AS collisions,
    sum(casualty_count)::BIGINT AS casualties, avg(casualty_count) AS mean_casualties
    FROM gold.fact_collision""").df().iloc[0]
display(pd.DataFrame([{'collisions':int(population.collisions), 'casualties':int(population.casualties),
    'period':'1 January–31 December 2024', 'coverage':'Great Britain'}]))''')

md('''## Task 1 — Trend

### Step 1. Ask one focused analytical question

How did mean recorded collisions per calendar day change month to month in Great Britain in 2024,
and which month differed most from the annual daily average?

### Step 2. Identify variables and the analysis level

|Variable|Type|Unit or meaning|
|---|---|---|
|`collision_id`|Categorical identifier|One collision; fact primary key|
|`date_key`|Categorical join key|Many facts to one date dimension member|
|`full_date`|Date/time|Calendar date in 2024|
|`month_number`, `month_name`|Ordered categorical|January through December|
|`collision_count`|Numeric integer|One recorded collision per fact|
|Calendar days|Numeric integer, derived|Days in the relevant month, not just dates with observed collisions|
|Collisions per day|Numeric continuous, calculated|Monthly collisions divided by calendar days|

The input level is one collision; the output level is one calendar month. I join the fact to `dim_date`
and group by year/month. A generated monthly calendar supplies denominators even if a date has no collisions.
All months of 2024 are included. The annual reference is **annual collisions / 366**, not an unweighted
mean of monthly averages. Month-on-month percentages use the previous month's daily average; January has
no prior month in this scope, so its change is left missing rather than set to zero.

### Step 3. Calculate and show the evidence

The initial calculation is monthly collision count. I retain it in the table, then refine the measure
to account for unequal month lengths. No daily rates are interpreted as traffic-exposure-adjusted risk.
''')
sql_result('task1_monthly', '''WITH calendar AS (
    SELECT month_start::DATE AS month_start,
           month(month_start)::INTEGER AS month_number,
           strftime(month_start, '%b') AS month_name,
           day(last_day(month_start))::INTEGER AS calendar_days
    FROM generate_series(DATE '2024-01-01', DATE '2024-12-01', INTERVAL '1 month') t(month_start)
), monthly AS (
    SELECT d.month_number, sum(f.collision_count)::BIGINT AS collisions
    FROM gold.fact_collision f JOIN gold.dim_date d USING (date_key)
    WHERE d.year=2024 GROUP BY d.month_number
), rates AS (
    SELECT c.*, coalesce(m.collisions,0)::BIGINT AS collisions,
           coalesce(m.collisions,0)*1.0/c.calendar_days AS collisions_per_day
    FROM calendar c LEFT JOIN monthly m USING (month_number)
), period_baselines AS (
    SELECT *, lag(collisions_per_day) OVER (ORDER BY month_number) AS previous_daily_average,
        sum(collisions) OVER ()*1.0/sum(calendar_days) OVER () AS annual_daily_average
    FROM rates
)
SELECT month_number, month_name, calendar_days, collisions, collisions_per_day,
       100.0*(collisions_per_day/previous_daily_average-1) AS mom_change_pct,
       annual_daily_average,
       100.0*(collisions_per_day/annual_daily_average-1) AS annual_deviation_pct
FROM period_baselines ORDER BY month_number''', {'collisions':'{:,.0f}', 'collisions_per_day':'{:,.2f}',
    'mom_change_pct':'{:+.2f}', 'annual_daily_average':'{:,.2f}', 'annual_deviation_pct':'{:+.2f}'})
code('''assert len(task1_monthly)==12
assert task1_monthly.calendar_days.sum()==366
assert task1_monthly.collisions.sum()==population.collisions
assert task1_monthly.loc[task1_monthly.month_number.eq(2),'calendar_days'].iloc[0]==29
assert pd.isna(task1_monthly.mom_change_pct.iloc[0])
np.testing.assert_allclose(task1_monthly.collisions_per_day,
                           task1_monthly.collisions/task1_monthly.calendar_days)
raw_peak = task1_monthly.loc[task1_monthly.collisions.idxmax()]
trend_peak = task1_monthly.loc[task1_monthly.collisions_per_day.idxmax()]
trend_low = task1_monthly.loc[task1_monthly.collisions_per_day.idxmin()]
largest_deviation = task1_monthly.loc[task1_monthly.annual_deviation_pct.abs().idxmax()]
largest_rise = task1_monthly.loc[task1_monthly.mom_change_pct.idxmax()]
largest_fall = task1_monthly.loc[task1_monthly.mom_change_pct.idxmin()]
print(f'Initial count ranking peaks in {raw_peak.month_name}: {raw_peak.collisions:,.0f} collisions.')
print(f'After normalization, {trend_peak.month_name} peaks at {trend_peak.collisions_per_day:.2f} collisions/day.')
print('Checks passed: complete calendar, denominators, totals and missing first-period change.')''')
md('''### Step 4. Create a suitable visualization

A line chart preserves calendar order and shows how the daily average changes across the year.
The dashed annual reference makes departures visible. The y-axis starts at zero, all twelve months are
labeled, and only the maximum/minimum receive direct labels. This refines a raw-count plot by removing
the predictable influence of month length; it does not adjust for differences in traffic volume.
''')
code('''fig, ax = plt.subplots(figsize=(11,5.3), layout='constrained')
ax.plot(task1_monthly.month_number, task1_monthly.collisions_per_day,
        color=COLORS['main'], linewidth=2.4, marker='o', markersize=5)
annual_daily_average = float(task1_monthly.annual_daily_average.iloc[0])
ax.axhline(annual_daily_average, color=COLORS['reference'], linestyle='--', linewidth=1.4,
           label=f'Annual daily average: {annual_daily_average:.2f}')
for point, offset in [(trend_peak,18),(trend_low,-25)]:
    ax.annotate(f'{point.month_name}: {point.collisions_per_day:.2f}',
        (point.month_number,point.collisions_per_day),xytext=(0,offset),
        textcoords='offset points',ha='center',fontsize=10,color=COLORS['main'])
ax.set(xticks=task1_monthly.month_number, xticklabels=task1_monthly.month_name,
       xlabel='Month in 2024',ylabel='Recorded collisions per calendar day',
       title='Monthly daily collision averages, Great Britain, 2024',
       ylim=(0,350),xlim=(0.6,12.4))
ax.grid(axis='y',alpha=.18)
ax.legend(loc='lower left',frameon=False)
show_chart('task1_trend')''')
md('''### Step 5. Interpretation and insight''')
code('''interpretations['task1'] = (
    f"{trend_peak.month_name} had the highest monthly daily average, at {trend_peak.collisions_per_day:.2f} "
    f"recorded collisions per day, while {trend_low.month_name} had the lowest, at {trend_low.collisions_per_day:.2f}. "
    f"The weighted annual average was {annual_daily_average:.2f} per day across 366 days. "
    f"{largest_deviation.month_name} showed the largest absolute departure from that reference "
    f"({largest_deviation.annual_deviation_pct:+.2f}%). Raw counts would instead place {raw_peak.month_name} first "
    f"with {raw_peak.collisions:,.0f} collisions, illustrating why month length matters. "
    f"The largest month-on-month rise was {largest_rise.mom_change_pct:.2f}% in {largest_rise.month_name}; "
    f"the largest fall was {abs(largest_fall.mom_change_pct):.2f}% in {largest_fall.month_name}. "
    "This pattern describes variation within one observed year and could help identify periods for closer "
    "operational review of recorded demand. A reasonable next step is to examine daily patterns and compare "
    "additional years before calling the changes seasonal. Traffic volumes, weather and reporting practices "
    "are not controlled here, so the chart does not establish why the changes occurred or whether driving "
    "risk per journey increased."
)
display(Markdown(interpretations['task1']))''')

md('''## Task 2 — Comparison and Ranking

### Step 1. Ask one focused analytical question

Among police-force areas with at least 1,000 recorded collisions in 2024, which ten had the highest mean
casualties per collision, and how did their multi-casualty shares compare?

### Step 2. Identify variables and the analysis level

|Variable|Type|Unit or meaning|
|---|---|---|
|`location_key`|Categorical join key|Many collision facts to one force/area-class dimension member|
|`police_force`|Categorical|Reporting police-force area|
|`casualty_count`|Numeric integer|People killed or injured in one collision|
|Multi-casualty flag|Boolean, calculated|True when casualty_count is at least two|
|Mean casualties|Numeric continuous, calculated|Total casualties / total recorded collisions in an area|
|Multi-casualty share|Numeric continuous, calculated|100 × multi-casualty collisions / all area collisions|

The input is one collision and the output is one police-force area. Joining `dim_location` preserves fact
grain; grouping by force combines its urban/rural members. The minimum of 1,000 collisions is an explicit
scope choice to avoid highlighting very small groups; it does not establish statistical significance or remove
all uncertainty. It is applied after area aggregation. I rank using the **unrounded mean**, with force name
as a deterministic tie-breaker, and show the top ten. The national reference includes **all** collisions,
including areas below the threshold, and is weighted by collisions.

### Step 3. Calculate and show the evidence

I first inspect the full force-level table and denominators, then restrict the ranking to eligible areas.
The multi-casualty share supplements the mean so that the result is not explained only by a single ratio.
''')
sql_result('task2_forces', '''WITH areas AS (
    SELECT l.police_force, count(*)::BIGINT AS collisions,
           sum(f.casualty_count)::BIGINT AS casualties,
           avg(f.casualty_count) AS mean_casualties,
           count(*) FILTER (WHERE f.casualty_count>=2)::BIGINT AS multi_casualty_collisions
    FROM gold.fact_collision f
    JOIN gold.dim_location l USING (location_key)
    JOIN gold.dim_date d USING (date_key)
    WHERE d.year=2024 GROUP BY l.police_force
)
SELECT *, 100.0*multi_casualty_collisions/collisions AS multi_casualty_pct,
       collisions>=1000 AS eligible
FROM areas ORDER BY mean_casualties DESC, police_force''', {'collisions':'{:,.0f}', 'casualties':'{:,.0f}',
    'mean_casualties':'{:.3f}', 'multi_casualty_pct':'{:.2f}'})
code('''task2_top10 = task2_forces.loc[task2_forces.eligible].head(10).copy()
task2_top10.insert(0,'rank',range(1,len(task2_top10)+1))
show_table(task2_top10, {'mean_casualties':'{:.3f}','multi_casualty_pct':'{:.2f}',
                       'collisions':'{:,.0f}','casualties':'{:,.0f}'})
task2_top10.to_csv(RESULTS / 'task2_top10.csv',index=False)
assert task2_forces.collisions.sum()==population.collisions
assert task2_forces.casualties.sum()==population.casualties
assert len(task2_top10)==10 and task2_top10.collisions.ge(1000).all()
np.testing.assert_allclose(task2_forces.mean_casualties,task2_forces.casualties/task2_forces.collisions)
assert task2_top10.mean_casualties.is_monotonic_decreasing
eligible_n = int(task2_forces.eligible.sum())
print(f'Eligible areas: {eligible_n} of {len(task2_forces)}; excluded below threshold: {len(task2_forces)-eligible_n}.')
print(f'National weighted mean, all areas: {population.mean_casualties:.3f} casualties/collision.')''')
md('''### Step 4. Create a suitable visualization

A horizontal dot plot fits an ordered comparison and accommodates long force names. The highest mean is
at the top, the scale starts at zero, and a dashed national reference gives context. Row labels include each
collision denominator. All areas use the same color because the labels, rather than color, identify them.
The multi-casualty shares are shown in the evidence table, avoiding a second, incompatible scale on the plot.
''')
code('''fig, ax = plt.subplots(figsize=(11,6.3), layout='constrained')
y = np.arange(len(task2_top10))
ax.hlines(y,0,task2_top10.mean_casualties,color=COLORS['main'],alpha=.25,linewidth=2)
ax.scatter(task2_top10.mean_casualties,y,s=62,color=COLORS['main'],zorder=3)
ax.axvline(population.mean_casualties,color=COLORS['reference'],linestyle='--',linewidth=1.4,
           label=f'All-area national mean: {population.mean_casualties:.3f}')
for row_number,row in enumerate(task2_top10.itertuples()):
    ax.text(row.mean_casualties+.035,row_number,f'{row.mean_casualties:.3f}',va='center',fontsize=10)
labels = [f'{r.police_force}  (n={r.collisions:,})' for r in task2_top10.itertuples()]
ax.set(yticks=y,yticklabels=labels,xlim=(0,1.7),
       xlabel='Mean casualties per recorded collision (people/collision)',
       title='Highest casualty averages by police-force area, 2024\\nTop ten among areas with at least 1,000 recorded collisions')
ax.invert_yaxis()
ax.grid(axis='x',alpha=.18)
ax.legend(loc='upper left',bbox_to_anchor=(0,-.17),frameon=False,fontsize=10,borderaxespad=0)
show_chart('task2_ranking')''')
md('''### Step 5. Interpretation and insight''')
code('''top_area = task2_top10.iloc[0]
next_area = task2_top10.iloc[1]
interpretations['task2'] = (
    f"{top_area.police_force} ranked first among the {eligible_n} eligible areas, with "
    f"{top_area.mean_casualties:.3f} casualties per collision from {top_area.collisions:,} collisions. "
    f"{next_area.police_force} followed at {next_area.mean_casualties:.3f}; the national weighted average "
    f"was {population.mean_casualties:.3f}. In {top_area.police_force}, {top_area.multi_casualty_pct:.2f}% "
    f"of collisions involved at least two casualties, compared with {next_area.multi_casualty_pct:.2f}% "
    f"in {next_area.police_force}. The ranking therefore describes the number of people "
    "affected per recorded event, rather than simply favoring areas with the largest collision totals. "
    "It could guide a closer review of multi-person incidents and their road contexts. A useful next step "
    "would be to examine vehicle mix and occupancy before drawing operational conclusions. Force boundaries "
    "cover different road networks and populations, and casualty count does not measure injury severity. "
    "The threshold limits the comparison's scope; it does not make these areas a ranking of driving risk "
    "or establish meaningful differences between closely spaced means."
)
display(Markdown(interpretations['task2']))''')

md('''## Task 3 — Part-to-Whole

### Step 1. Ask one focused analytical question

What proportions of all recorded 2024 collisions in Great Britain were fatal, serious and slight,
and what combined share was fatal or serious?

### Step 2. Identify variables and the analysis level

|Variable|Type|Unit or meaning|
|---|---|---|
|`collision_id`|Categorical identifier|One recorded collision|
|`severity_key`|Ordered categorical code|1 fatal, 2 serious, 3 slight|
|`severity`|Ordered categorical label|Most severe casualty injury category in the collision|
|`year`|Date/time grouping attribute|Scope restricted to 2024|
|Severity share|Numeric continuous, calculated|100 × category collisions / all 2024 collisions|

I join the fact to `dim_severity` and `dim_date`. The output is one severity category. Categories are
mutually exclusive and exhaustive, and every collision enters the denominator once. I calculate national
composition, rather than a conditional injury risk. A fatal collision can include several casualties;
the number of fatal collisions must not be read as the number of people killed. No unknown category is
silently removed: the setup checks confirm every fact references one of these three categories.

### Step 3. Calculate and show the evidence

I start with category counts, then calculate percentages using the same full-population denominator.
Before plotting, I verify the counts add to the fact total and the shares add to 100% before rounding.
''')
sql_result('task3_severity', '''WITH categories AS (
    SELECT s.severity_key, s.severity, count(*)::BIGINT AS collisions
    FROM gold.fact_collision f
    JOIN gold.dim_severity s USING (severity_key)
    JOIN gold.dim_date d USING (date_key)
    WHERE d.year=2024 GROUP BY s.severity_key,s.severity
)
SELECT *, 100.0*collisions/sum(collisions) OVER () AS collision_share_pct
FROM categories ORDER BY severity_key''', {'collisions':'{:,.0f}','collision_share_pct':'{:.2f}'})
code('''assert task3_severity.severity.tolist()==['Fatal','Serious','Slight']
assert task3_severity.collisions.sum()==population.collisions
np.testing.assert_allclose(task3_severity.collision_share_pct.sum(),100)
severity_values = task3_severity.set_index('severity')
serious_or_fatal = task3_severity.loc[task3_severity.severity_key.isin([1,2])]
combined_count = int(serious_or_fatal.collisions.sum())
combined_pct = 100*combined_count/population.collisions
show_table(pd.DataFrame([{'group':'Fatal or serious','collisions':combined_count,'share_pct':combined_pct}]), {'share_pct':'{:.2f}'})
print('Checks passed: one exhaustive severity assignment per collision; 100% composition.')''')
md('''### Step 4. Create a suitable visualization

A 100% stacked horizontal bar shows the three categories as parts of one national whole. The x-axis runs
from 0% to 100% and segments follow severity order. Direct labels show both counts and shares. The fatal
segment is too narrow for an internal label, so its label sits outside with a pointer; its width is not
enlarged. Color progresses from red for fatal to amber for serious and muted blue for slight.
''')
code('''fig, ax = plt.subplots(figsize=(11,4.2), layout='constrained')
left = 0
for row in task3_severity.itertuples():
    ax.barh(0,row.collision_share_pct,left=left,height=.42,
            color=COLORS[row.severity.lower()],edgecolor='white',linewidth=1)
    label = f'{row.severity}: {row.collision_share_pct:.2f}%\\n{row.collisions:,} collisions'
    if row.severity=='Fatal':
        ax.annotate(label,(left+row.collision_share_pct/2,.21),xytext=(4.5,.63),
                    ha='left',va='center',fontsize=10,color=COLORS['fatal'],
                    arrowprops={'arrowstyle':'-','color':COLORS['fatal'],'lw':1})
    else:
        ax.text(left+row.collision_share_pct/2,0,label,ha='center',va='center',color='white',fontsize=10)
    left += row.collision_share_pct
ax.set(xlim=(0,100),ylim=(-.45,.92),yticks=[],xlabel='Share of all recorded collisions (%)',
       title=f'Collision severity composition, Great Britain, 2024\\nAll {int(population.collisions):,} recorded collisions')
ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
ax.spines['left'].set_visible(False)
show_chart('task3_composition')''')
md('''### Step 5. Interpretation and insight''')
code('''fatal = severity_values.loc['Fatal']
serious = severity_values.loc['Serious']
slight = severity_values.loc['Slight']
interpretations['task3'] = (
    f"Slight collisions formed the largest part of the recorded total: {slight.collisions:,.0f} "
    f"collisions, or {slight.collision_share_pct:.2f}%. Serious collisions accounted for "
    f"{serious.collision_share_pct:.2f}%, while {fatal.collisions:,.0f} fatal collisions represented "
    f"{fatal.collision_share_pct:.2f}%. Together, fatal and serious collisions made up "
    f"{combined_pct:.2f}% of all recorded collisions ({combined_count:,} events). This separates the "
    "high-volume slight category from the smaller but more severe categories, giving a clearer picture "
    "than one total collision count. A reasonable next step is to examine where the severe events are "
    "concentrated before considering interventions or resource priorities. The composition alone cannot "
    "determine the cost or service needs of each event. These are collision categories, not counts of "
    "fatalities or serious injuries, and the reported, unadjusted severity labels can be affected by "
    "differences in injury-reporting systems."
)
display(Markdown(interpretations['task3']))''')

md('''## Task 4 — Distribution

### Step 1. Ask one focused analytical question

How were casualties per recorded collision distributed in Great Britain in 2024, and how much of the
casualty total came from collisions with at least three casualties?

### Step 2. Identify variables and the analysis level

|Variable|Type|Unit or meaning|
|---|---|---|
|`collision_id`|Categorical identifier|One collision, the unit of analysis|
|`casualty_count`|Numeric discrete integer|People killed or injured per collision|
|`year`|Date/time grouping attribute|2024 scope, via `dim_date`|
|Frequency and collision share|Numeric, calculated|Collisions at a given casualty count; percentage of all collisions|
|Casualty contribution|Numeric, calculated|Count × frequency; percentage of all casualties|

The input remains one collision. The exact frequency table groups by the number of casualties, retaining
all observed values. Mean and median describe the typical value; quartiles and range describe concentration
and spread. I use discrete empirical quartiles (the smallest observed count reaching the specified cumulative
proportion), with no interpolation between people. The tail is defined as **at least three casualties**.
The chart groups counts of five or more only for readability; exact frequencies and tail measures still use
the original values. Collision-share and casualty-share denominators are different and are labeled separately.

### Step 3. Calculate and show the evidence

The initial frequency table exposes the full high-count tail. I check every value and retain high-count
records rather than trimming them. I then consolidate the tail for the final chart and reconcile both
collision totals and casualty totals, avoiding a chart that silently loses rare high-count events.
''')
sql_result('task4_frequency', '''WITH frequencies AS (
    SELECT f.casualty_count, count(*)::BIGINT AS collisions
    FROM gold.fact_collision f JOIN gold.dim_date d USING (date_key)
    WHERE d.year=2024 GROUP BY f.casualty_count
)
SELECT casualty_count, collisions, (casualty_count*collisions)::BIGINT AS casualties,
       100.0*collisions/sum(collisions) OVER () AS collision_share_pct,
       100.0*(casualty_count*collisions)/sum(casualty_count*collisions) OVER () AS casualty_share_pct
FROM frequencies ORDER BY casualty_count''', {'collisions':'{:,.0f}','casualties':'{:,.0f}',
    'collision_share_pct':'{:.3f}','casualty_share_pct':'{:.3f}'})
sql_result('task4_summary', '''SELECT count(*)::BIGINT AS collisions,
       sum(f.casualty_count)::BIGINT AS casualties,
       avg(f.casualty_count) AS mean_casualties,
       median(f.casualty_count) AS median_casualties,
       quantile_disc(f.casualty_count,0.25) AS q1_casualties,
       quantile_disc(f.casualty_count,0.75) AS q3_casualties,
       min(f.casualty_count) AS min_casualties,
       max(f.casualty_count) AS max_casualties,
       count(*) FILTER (WHERE f.casualty_count>=3)::BIGINT AS tail_collisions,
       sum(CASE WHEN f.casualty_count>=3 THEN f.casualty_count ELSE 0 END)::BIGINT AS tail_casualties
FROM gold.fact_collision f JOIN gold.dim_date d USING (date_key)
WHERE d.year=2024''', {'collisions':'{:,.0f}','casualties':'{:,.0f}',
    'mean_casualties':'{:.3f}','median_casualties':'{:.0f}'})
code('''summary = task4_summary.iloc[0]
task4_plot = task4_frequency.copy()
task4_plot['bin_number'] = task4_plot.casualty_count.clip(upper=5)
task4_plot = task4_plot.groupby('bin_number',as_index=False).agg(
    collisions=('collisions','sum'),casualties=('casualties','sum'))
task4_plot['bin_label'] = task4_plot.bin_number.map({1:'1',2:'2',3:'3',4:'4',5:'5+'})
task4_plot['collision_share_pct'] = 100*task4_plot.collisions/population.collisions
task4_plot.to_csv(RESULTS / 'task4_plot.csv',index=False)
show_table(task4_plot, {'collision_share_pct':'{:.3f}','collisions':'{:,.0f}'})
tail_collision_pct = 100*summary.tail_collisions/summary.collisions
tail_casualty_pct = 100*summary.tail_casualties/summary.casualties
task4_tail = pd.DataFrame([{'minimum_casualties':3,'collisions':int(summary.tail_collisions),
    'collision_share_pct':tail_collision_pct,'casualties':int(summary.tail_casualties),
    'casualty_share_pct':tail_casualty_pct}])
show_table(task4_tail, {'collision_share_pct':'{:.2f}','casualty_share_pct':'{:.2f}'})
task4_tail.to_csv(RESULTS / 'task4_tail.csv',index=False)
assert task4_frequency.collisions.sum()==task4_plot.collisions.sum()==population.collisions
assert task4_frequency.casualties.sum()==task4_plot.casualties.sum()==population.casualties
assert summary.tail_collisions==task4_frequency.loc[task4_frequency.casualty_count.ge(3),'collisions'].sum()
assert summary.tail_casualties==task4_frequency.loc[task4_frequency.casualty_count.ge(3),'casualties'].sum()
np.testing.assert_allclose(task4_frequency.collision_share_pct.sum(),100)
np.testing.assert_allclose(task4_frequency.casualty_share_pct.sum(),100)
print('Checks passed: exact frequencies, chart bins and tail calculations preserve every collision and casualty.')''')
md('''### Step 4. Create a suitable visualization

An ordered discrete frequency bar chart fits an integer-valued distribution. The zero-based percentage
axis makes the concentration at one casualty visible. The labeled `5+` bin retains the entire long tail
without creating many almost invisible bars; the exact frequency table remains above. Bars for the defined
three-plus tail use red consistently, with a legend identifying the threshold. The binning is explicit,
so the final bar is not presented as an exact value of five.
''')
code('''from matplotlib.patches import Patch
fig, ax = plt.subplots(figsize=(10.5,5.6), layout='constrained')
bar_colors = [COLORS['tail'] if number>=3 else COLORS['main'] for number in task4_plot.bin_number]
ax.bar(task4_plot.bin_label,task4_plot.collision_share_pct,color=bar_colors,width=.65)
for row in task4_plot.itertuples():
    ax.text(row.bin_label,row.collision_share_pct+1.3,
            f'{row.collision_share_pct:.2f}%\\nn={row.collisions:,}',ha='center',va='bottom',fontsize=10)
ax.set(ylim=(0,100),xlabel='Casualties per recorded collision (people; 5+ is a grouped tail)',
       ylabel='Share of recorded collisions (%)',
       title='Casualties per recorded collision, Great Britain, 2024')
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
ax.grid(axis='y',alpha=.18)
ax.legend(handles=[Patch(color=COLORS['main'],label='One or two casualties'),
                   Patch(color=COLORS['tail'],label='At least three casualties')],frameon=False,loc='upper right')
show_chart('task4_distribution')''')
md('''### Step 5. Interpretation and insight''')
code('''single = task4_frequency.loc[task4_frequency.casualty_count.eq(1)].iloc[0]
interpretations['task4'] = (
    f"The distribution was concentrated at one casualty: {single.collisions:,.0f} collisions "
    f"({single.collision_share_pct:.2f}%) had exactly one person killed or injured. The median was "
    f"{summary.median_casualties:.0f} and the mean was higher at {summary.mean_casualties:.3f} casualties "
    f"per collision. Both quartiles were {summary.q1_casualties:.0f}, while the observed range was "
    f"{summary.min_casualties:.0f}–{summary.max_casualties:.0f}, indicating a concentrated center and "
    f"a long right tail. Collisions with at least three casualties represented only {tail_collision_pct:.2f}% "
    f"of events but {tail_casualty_pct:.2f}% of all casualties. This shows why a typical-event summary "
    "alone can understate the contribution of less frequent multi-person incidents. A useful next step "
    "is to inspect the circumstances of the high-count records and confirm their reporting, rather than "
    "automatically deleting them as outliers. Casualty numbers alone do not indicate injury severity or "
    "the resources required by an incident."
)
display(Markdown(interpretations['task4']))''')

md('''## Reproducibility and final checks

All retrieval queries above use only the Assignment 1 Gold tables. I verify primary/foreign keys and join
grain before analysis, check each denominator and reconcile every exhaustive grouping with the population
totals. The source is a complete set of recorded collisions within scope, so the measures are descriptive;
I do not attach sampling confidence intervals or claim coverage of unreported incidents.

The four final charts use zero-based count/percentage scales and consistent semantic colors. Results are
retained at full numerical precision in CSV files; displayed values are rounded only for readability.
Each task includes an initial calculation, a documented refinement and explicit checks before interpretation.
''')
code('''assert set(interpretations)=={'task1','task2','task3','task4'}
word_counts = {task:len(text.split()) for task,text in interpretations.items()}
assert all(100<=words<=150 for words in word_counts.values()),word_counts
print('Interpretation word counts:',word_counts)
(RESULTS / 'interpretations.json').write_text(json.dumps(interpretations,indent=2,ensure_ascii=False)+'\\n',encoding='utf-8')
summary_report = {'source_collisions':int(population.collisions),'source_casualties':int(population.casualties),
    'categories':['Trend','Comparison and Ranking','Part-to-Whole','Distribution'],
    'interpretation_words':word_counts,'gold_integrity_violations':int(gold_checks.violations.sum()),
    'gold_only_retrieval':True,'final_charts':4,'calendar_days':int(task1_monthly.calendar_days.sum())}
(RESULTS / 'analysis_summary.json').write_text(json.dumps(summary_report,indent=2)+'\\n',encoding='utf-8')
display(pd.DataFrame([{'task':key,'interpretation_words':value} for key,value in word_counts.items()]))
con.close()
print('All four analyses complete; result tables and chart files regenerated successfully.')''')
md('''## External sources and AI acknowledgment

- Department for Transport: the collision CSV and official XLSX data guide used in Assignment 1.

- Assignment 1: the verified Gold-layer star schema and its source manifest in this repository.

- DuckDB documentation: [aggregates](https://duckdb.org/docs/1.5/sql/functions/aggregates),
  [window functions](https://duckdb.org/docs/1.5/sql/functions/window_functions) and
  [Parquet access](https://duckdb.org/docs/1.5/data/parquet/overview).

- [Matplotlib documentation](https://matplotlib.org/stable/plot_types/index.html):
  line charts, horizontal comparison plots, stacked bars and discrete frequency plots.

I used OpenAI Codex for analytical planning, coding, debugging and documentation support, including help
with chart design and result interpretations. All numerical findings are generated from the Assignment 1
Gold tables by the executed queries; automated checks validate the calculations, denominators and join grain.
''')

notebook = nbf.v4.new_notebook(cells=cells)
for index,cell in enumerate(cells):
    if cell.cell_type=='code':
        compile(cell.source, f'notebook cell {index}', 'exec')
notebook.metadata.kernelspec = {'display_name':'Python 3', 'language':'python', 'name':'python3'}
nbf.write(notebook,ROOT / 'road_safety_analytics.ipynb')
print('Wrote road_safety_analytics.ipynb')
