"""Independently reconcile the saved Part 2 results with the committed Gold facts."""
from pathlib import Path
import ast
import hashlib
import json
import re
import nbformat
import numpy as np
import pandas as pd
from gold_data import open_gold, validate_gold

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def saved(name):
    return pd.read_csv(RESULTS / f'{name}.csv')


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-10, equal_nan=True)


def main():
    notebook = nbformat.read(ROOT / 'road_safety_analytics.ipynb', as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type=='code']
    assert all(cell.execution_count is not None for cell in code_cells)
    assert [cell.execution_count for cell in code_cells]==list(range(1,len(code_cells)+1))
    assert not any(out.output_type=='error' for cell in code_cells for out in cell.outputs)
    embedded_charts = sum('image/png' in output.get('data',{}) for cell in code_cells for output in cell.outputs)
    assert embedded_charts==4
    task_positions = [i for i,cell in enumerate(notebook.cells) if cell.cell_type=='markdown' and cell.source.startswith('## Task ')]
    assert len(task_positions)==4
    categories = ['Trend','Comparison and Ranking','Part-to-Whole','Distribution']
    headings = ['Step 1. Ask one focused analytical question','Step 2. Identify variables and the analysis level',
                'Step 3. Calculate and show the evidence','Step 4. Create a suitable visualization',
                'Step 5. Interpretation and insight']
    for task,(start,end) in enumerate(zip(task_positions,task_positions[1:]+[len(notebook.cells)])):
        block = notebook.cells[start:end]
        markdown = '\n'.join(cell.source for cell in block if cell.cell_type=='markdown')
        assert f'## Task {task+1} — {categories[task]}' in markdown
        for heading in headings:
            assert markdown.count(heading)==1,(task,heading)
        assert sum('image/png' in output.get('data',{}) for cell in block if cell.cell_type=='code'
                   for output in cell.outputs)==1
    plan = notebook.cells[0].source
    assert sum(line.startswith('|'+category+'|') for line in plan.splitlines() for category in categories)==4
    interpretations = json.loads((RESULTS / 'interpretations.json').read_text(encoding='utf-8'))
    assert set(interpretations)=={'task1','task2','task3','task4'}
    words = {task:len(text.split()) for task,text in interpretations.items()}
    assert all(100<=count<=150 for count in words.values()),words
    displayed = [out['data']['text/markdown'] for cell in code_cells for out in cell.outputs
                 if 'text/markdown' in out.get('data',{})]
    for text in interpretations.values():
        assert text in displayed
        assert len(re.findall(r'\d+(?:[.,]\d+)*',text))>=2

    con,manifest = open_gold()
    try:
        checks = validate_gold(con)
        # These independent pandas calculations do not reuse the notebook's aggregation SQL.
        facts = con.execute('SELECT * FROM gold.fact_collision').df()
        dates = con.execute('SELECT * FROM gold.dim_date').df()
        locations = con.execute('SELECT * FROM gold.dim_location').df()
        severities = con.execute('SELECT * FROM gold.dim_severity').df()
        joined = facts.merge(dates,on='date_key',validate='many_to_one').merge(
            locations,on='location_key',validate='many_to_one').merge(severities,on='severity_key',validate='many_to_one')
        assert len(joined)==len(facts)==100927
        assert joined.year.eq(2024).all()
        assert facts.casualty_count.sum()==128272

        monthly = saved('task1_monthly')
        expected_count = joined.groupby('month_number').size().reindex(range(1,13))
        days = pd.date_range('2024-01-01',periods=12,freq='MS').days_in_month.to_numpy()
        close(monthly.collisions,expected_count)
        close(monthly.calendar_days,days)
        rate = expected_count.to_numpy()/days
        close(monthly.collisions_per_day,rate)
        close(monthly.mom_change_pct,pd.Series(rate).pct_change()*100)
        close(monthly.annual_daily_average,len(facts)/366)
        close(monthly.annual_deviation_pct,100*(rate/(len(facts)/366)-1))

        expected_forces = joined.groupby('police_force').agg(
            collisions=('collision_id','size'),casualties=('casualty_count','sum'),
            multi_casualty_collisions=('casualty_count',lambda x:int(x.ge(2).sum()))).reset_index()
        expected_forces['mean_casualties'] = expected_forces.casualties/expected_forces.collisions
        expected_forces['multi_casualty_pct'] = 100*expected_forces.multi_casualty_collisions/expected_forces.collisions
        expected_forces['eligible'] = expected_forces.collisions.ge(1000)
        expected_forces = expected_forces.sort_values(['mean_casualties','police_force'],ascending=[False,True]).reset_index(drop=True)
        forces = saved('task2_forces')
        assert forces.police_force.tolist()==expected_forces.police_force.tolist()
        for column in ['collisions','casualties','multi_casualty_collisions','mean_casualties','multi_casualty_pct']:
            close(forces[column],expected_forces[column])
        assert forces.eligible.tolist()==expected_forces.eligible.tolist()
        top = saved('task2_top10')
        expected_top = expected_forces[expected_forces.eligible].head(10)
        assert top.police_force.tolist()==expected_top.police_force.tolist()
        close(top.mean_casualties,expected_top.mean_casualties)
        assert top['rank'].tolist()==list(range(1,11))

        severity = saved('task3_severity')
        expected_severity = joined.groupby(['severity_key','severity']).size().reset_index(name='collisions').sort_values('severity_key')
        assert severity.severity.tolist()==expected_severity.severity.tolist()
        close(severity.collisions,expected_severity.collisions)
        close(severity.collision_share_pct,100*expected_severity.collisions/len(facts))
        close(severity.collision_share_pct.sum(),100)

        frequency = saved('task4_frequency')
        expected_frequency = facts.casualty_count.value_counts().sort_index()
        assert frequency.casualty_count.tolist()==expected_frequency.index.tolist()
        close(frequency.collisions,expected_frequency)
        close(frequency.casualties,expected_frequency.index*expected_frequency.values)
        close(frequency.collision_share_pct,100*frequency.collisions/len(facts))
        close(frequency.casualty_share_pct,100*frequency.casualties/facts.casualty_count.sum())
        values = facts.casualty_count.to_numpy()
        summary = saved('task4_summary').iloc[0]
        for name,value in {'mean_casualties':values.mean(),'median_casualties':np.median(values),
                           'q1_casualties':np.quantile(values,.25,method='inverted_cdf'),
                           'q3_casualties':np.quantile(values,.75,method='inverted_cdf'),
                           'min_casualties':values.min(),'max_casualties':values.max(),
                           'tail_collisions':int((values>=3).sum()),'tail_casualties':values[values>=3].sum()}.items():
            close(summary[name],value)
        plot = saved('task4_plot')
        expected_bins = facts.casualty_count.clip(upper=5).value_counts().sort_index()
        close(plot.collisions,expected_bins)
        close(plot.collision_share_pct,100*expected_bins/len(facts))
        assert plot.collisions.sum()==len(facts) and plot.casualties.sum()==values.sum()
        tail = saved('task4_tail').iloc[0]
        close(tail.collision_share_pct,100*(values>=3).mean())
        close(tail.casualty_share_pct,100*values[values>=3].sum()/values.sum())

        queries_checked = 0
        allowed = {'gold.fact_collision','gold.dim_date','gold.dim_location','gold.dim_road','gold.dim_severity'}
        for cell in code_cells:
            for node in ast.parse(cell.source).body:
                if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id.startswith('sql_task'):
                    name = node.targets[0].id.removeprefix('sql_')
                    query = ast.literal_eval(node.value)
                    references = set(re.findall(r'\b(?:FROM|JOIN)\s+([a-zA-Z_][\w.]*)',query,re.I))
                    ctes = set(re.findall(r'(?:\bWITH|,)\s*(\w+)\s+AS\s*\(',query,re.I))
                    assert references & allowed,(name,references)
                    assert references.issubset(allowed | ctes | {'generate_series'}),(name,references)
                    actual = con.execute(query).df()
                    result = saved(name)
                    assert actual.columns.tolist()==result.columns.tolist()
                    for column in actual:
                        if pd.api.types.is_numeric_dtype(actual[column]):
                            close(result[column],actual[column])
                        else:
                            assert result[column].astype(str).tolist()==actual[column].astype(str).tolist()
                    queries_checked += 1
        assert queries_checked==5
    finally:
        con.close()

    for name in ['task1_trend','task2_ranking','task3_composition','task4_distribution']:
        assert (ROOT / f'figures/{name}.png').stat().st_size>10000
    for directory in [ROOT,ROOT/'results']:
        for path in directory.iterdir():
            if path.is_file() and path.suffix in {'.py','.md','.json','.csv','.ipynb'}:
                text = path.read_text(encoding='utf-8')
                assert not re.search(r'[A-Za-z]:[\\/]+Users[\\/]+',text,re.I),path.name
    report = {'all_code_cells_executed':len(code_cells),'notebook_errors':0,'distinct_categories':categories,
              'tasks_with_all_five_steps':4,'planning_rows':4,'saved_chart_outputs':embedded_charts,
              'interpretation_words':words,'gold_checks_passed':len(checks),'gold_integrity_violations':0,
              'independent_pandas_calculations_match':True,'gold_only_queries_verified':queries_checked,
              'source_collisions':len(facts),'source_casualties':int(facts.casualty_count.sum()),
              'snapshot_sha256_verified':True,'chart_files_present':4,'local_owner_paths_present':False,
              'notebook_sha256':hashlib.sha256((ROOT/'road_safety_analytics.ipynb').read_bytes()).hexdigest()}
    (RESULTS / 'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
