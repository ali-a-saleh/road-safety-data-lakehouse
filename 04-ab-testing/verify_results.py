"""Verify the A/B calculations independently, including an exact combinatorial tail."""
from pathlib import Path
from statistics import NormalDist
from fractions import Fraction
import hashlib
import json
import math
import re
import nbformat
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import fisher_exact

ROOT=Path(__file__).resolve().parent


def main():
    results=ROOT/'results'
    notebook=nbformat.read(ROOT/'learning_platform_ab_test.ipynb',as_version=4)
    code_cells=[cell for cell in notebook.cells if cell.cell_type=='code']
    assert [cell.execution_count for cell in code_cells]==list(range(1,len(code_cells)+1))
    assert not any(out.output_type=='error' for cell in code_cells for out in cell.outputs)
    assert not any(out.text.strip() for cell in code_cells for out in cell.outputs
                   if out.output_type=='stream' and out.name=='stderr')
    titles=[line for cell in notebook.cells if cell.cell_type=='markdown'
            for line in cell.source.splitlines() if line.startswith('## Step ')]
    expected_titles=['Define the experiment and decision problem','Formulate the hypotheses',
        'Summarize the observed effect','Conduct the hypothesis test',
        'Estimate uncertainty and assess practical significance','Make a recommendation and evaluate limitations']
    assert titles==[f'## Step {i}. {title}' for i,title in enumerate(expected_titles,1)]
    image_count=sum('image/png' in out.get('data',{}) for cell in code_cells for out in cell.outputs)
    assert image_count==4
    for cell in notebook.cells:
        assert not any(ord(character)<32 and character not in '\n\r\t' for character in cell.source)
        if cell.cell_type=='code':compile(cell.source,'notebook cell','exec')
    assert notebook.cells[-1].cell_type=='markdown' and 'AI acknowledgment' in notebook.cells[-1].source
    summary=json.loads((results/'analysis_summary.json').read_text())
    counts=pd.read_csv(ROOT/'experiment_counts.csv')
    assert counts.to_dict(orient='records')==[
        {'group':'A','interface':'Current','assigned':500,'completed':290,'not_completed':210},
        {'group':'B','interface':'Redesigned','assigned':500,'completed':325,'not_completed':175}]
    assert hashlib.sha256((ROOT/'experiment_counts.csv').read_bytes()).hexdigest()==summary['counts_sha256']
    assert summary['alpha']==.05 and summary['direction']=='B greater than A'
    pA=float(Fraction(290,500)); pB=float(Fraction(325,500)); delta=float(Fraction(35,500))
    pool=float(Fraction(615,1000))
    se_null=math.sqrt(pool*(1-pool)*(1/500+1/500))
    se_difference=math.sqrt((pA*(1-pA)+pB*(1-pB))/500)
    gaussian=NormalDist()
    primary_z=delta/se_null
    primary_p=1-gaussian.cdf(primary_z)
    margin_z=(delta-.05)/se_difference
    margin_p=1-gaussian.cdf(margin_z)
    critical_two=gaussian.inv_cdf(.975)
    interval=(delta-critical_two*se_difference,delta+critical_two*se_difference)
    one_lower=delta-gaussian.inv_cdf(.95)*se_difference
    # Count assignments exactly with integer combinatorics; no hypergeom.sf reuse.
    numerator=sum(math.comb(615,k)*math.comb(385,500-k) for k in range(325,501))
    exact_p=numerator/math.comb(1000,500)
    np.testing.assert_allclose(exact_p,fisher_exact([[325,175],[290,210]],alternative='greater').pvalue,rtol=1e-11)
    expected={'rate_A':pA,'rate_B':pB,'difference':delta,'difference_pp':7,
        'relative_lift':float(Fraction(35,290)),'pooled_z':primary_z,'primary_p':primary_p,
        'exact_p':exact_p,'practical_z':margin_z,'practical_p':margin_p,'one_sided_lower_95':one_lower}
    for name,value in expected.items():
        np.testing.assert_allclose(summary[name],value,rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(summary['difference_ci_95'],interval,rtol=1e-11)
    assert primary_p<.05 and exact_p<.05 and margin_p>.05
    assert 0<interval[0]<.05<delta<interval[1] and one_lower<.05
    assert summary['recommendation']=='continue testing'
    rates=pd.read_csv(results/'completion_rates.csv')
    for index,rate in enumerate([pA,pB]):
        # Independent Wilson check by solving the score-test equation for both endpoints.
        def score_equation(p):return (rate-p)**2-critical_two**2*p*(1-p)/500
        lower=brentq(score_equation,0,rate)
        upper=brentq(score_equation,rate,1)
        np.testing.assert_allclose(rates.iloc[index].rate_pct,100*rate)
        np.testing.assert_allclose([rates.iloc[index].wilson_lower_pct,rates.iloc[index].wilson_upper_pct],
                                   [100*lower,100*upper],rtol=1e-10,atol=1e-9)
    primary=pd.read_csv(results/'primary_test.csv').iloc[0]
    practical=pd.read_csv(results/'practical_test.csv').iloc[0]
    assert primary.reject_null and not practical.reject_null
    np.testing.assert_allclose([primary.statistic,primary.one_sided_p],[primary_z,primary_p])
    np.testing.assert_allclose([practical.statistic,practical.p_value],[margin_z,margin_p])
    saved_interval=pd.read_csv(results/'difference_interval.csv').iloc[0]
    np.testing.assert_allclose([saved_interval.two_sided_95_lower_pp,saved_interval.two_sided_95_upper_pp],np.asarray(interval)*100)
    distribution=pd.read_csv(results/'exact_null_distribution.csv')
    np.testing.assert_allclose(distribution.null_probability.sum(),1)
    np.testing.assert_allclose(distribution[distribution.B_completed.ge(325)].null_probability.sum(),exact_p,rtol=1e-10)
    np.testing.assert_allclose(distribution.difference_pp,100*(distribution.B_completed/500-(615-distribution.B_completed)/500))
    checks=pd.read_csv(results/'count_assumptions.csv')
    assert len(checks)==8 and checks.passes_count_check.all() and checks.value.ge(10).all()

    # Solve the power target numerically instead of reusing the closed-form sample-size formula.
    V0=2*((.58+.63)/2)*(1-(.58+.63)/2)
    V1=.58*.42+.63*.37
    def power(n):return gaussian.cdf((math.sqrt(n)*.05-gaussian.inv_cdf(.95)*math.sqrt(V0))/math.sqrt(V1))
    root=brentq(lambda n:power(n)-.8,10,10000,xtol=1e-9)
    required=math.ceil(root)
    assert required==summary['sample_size_per_arm']==1181
    np.testing.assert_allclose(root,summary['sample_size_unrounded'],rtol=1e-11)
    np.testing.assert_allclose(power(500),summary['power_at_500'],rtol=1e-11)
    assert power(required)>=.8>power(required-1) and power(500)<.8
    power_table=pd.read_csv(results/'sample_size_power.csv')
    np.testing.assert_allclose(power_table.approx_power,[power(int(n)) for n in power_table.students_per_arm])
    assert summary['power_target_null_margin']==0 and summary['planning_B']-summary['planning_A']<.051
    np.testing.assert_allclose(summary['probability_any_false_positive_20_independent_null_tests'],1-.95**20)
    notes=json.loads((results/'interpretations.json').read_text(encoding='utf-8'))
    displayed=[out['data']['text/markdown'] for cell in code_cells for out in cell.outputs
               if 'text/markdown' in out.get('data',{})]
    assert all(text in displayed for text in notes.values())
    assert len(notes)==5
    for name in ['completion_rates','randomization_null','effect_interval','power_curve']:
        assert (ROOT/f'figures/{name}.png').stat().st_size>10000
    for directory in [ROOT,results]:
        for path in directory.iterdir():
            if path.is_file() and path.suffix in {'.py','.md','.ipynb','.json','.csv'}:
                contents=path.read_text(encoding='utf-8')
                assert not re.search(r'[A-Za-z]:[\\/]+Users[\\/]+',contents),path.name
    report={'executed_code_cells':len(code_cells),'execution_errors':0,'step_headings':6,
        'saved_chart_outputs':image_count,'source_counts_verified':True,
        'primary_z_verified_with_python_normaldist':True,'exact_p_verified_by_integer_combinatorics':True,
        'exact_p_matches_fisher_exact':True,'wilson_intervals_verified_by_score_inversion':True,
        'difference_interval_and_margin_test_verified':True,'sample_size_verified_by_numerical_power_root':True,
        'sample_size_per_arm':required,'recommendation':'continue testing',
        'power_question_distinguished_from_practical_margin':True,
        'notebook_sha256':hashlib.sha256((ROOT/'learning_platform_ab_test.ipynb').read_bytes()).hexdigest()}
    (results/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
