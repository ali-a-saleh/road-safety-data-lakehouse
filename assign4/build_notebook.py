"""Generate Assignment 4; run run_notebook.py afterward to save executed outputs."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
cells=[]
def md(source): cells.append(nbf.v4.new_markdown_cell(source.strip()))
def code(source): cells.append(nbf.v4.new_code_cell(source.strip()))

md(r'''# Assignment 4: A/B Testing

**CMPS 360 — Data Science Fundamentals**

**Ali — as2304639**

## Step 1. Define the experiment and decision problem

**Question:** Does a redesigned learning-platform interface increase two-week completion of the target
learning activity, and is the improvement convincingly larger than the university's five-percentage-point
practical threshold?

|Experiment element|Definition|
|---|---|
|Experimental unit|One student, randomly assigned once for the two-week study|
|Control A|Current interface; 500 students assigned|
|Treatment B|Redesigned interface; 500 students assigned|
|Primary metric|Proportion of assigned students completing the same target activity within two weeks|
|Analysis denominator|All assigned students in each arm; intention-to-treat using the supplied outcome counts|
|Statistical level|α = 0.05 for each of the two prespecified nested questions|
|Practical threshold|At least +5 percentage points; Step 5 tests whether the true improvement exceeds +5 points|
|Decision|Deploy B, do not deploy it, or continue testing after considering size, uncertainty, validity and implementation costs|

Random assignment makes treatment independent of students' pre-existing characteristics in expectation,
reducing confounding and supporting a causal interpretation if the experiment is implemented as intended.
It does not guarantee exact covariate balance in this sample. This analysis uses the **aggregate counts
supplied in the assignment**, not the road-safety data from earlier assignments. I do not fabricate student
records, pre-treatment characteristics or missing-outcome information.

Two threats that randomization alone does not eliminate are:

1. **Interference/contamination:** students may share screenshots, accounts or advice across versions,
   so one student's exposure can influence another's outcome. This weakens the no-interference assumption.
2. **Differential outcome measurement:** a new interface might log completion differently, or unequal
   technical failures might prevent some completions from being recorded. Randomization does not repair
   inconsistent measurement. The same completion definition and reliable server-side event logging are needed.

The provided table treats every assigned student as completed or not completed. Individual logs are needed
to verify exposure, unique assignments, absence of missing outcomes and the threats above; the aggregate
counts alone cannot establish those conditions.
''')
code('''from pathlib import Path
import os, json, math, hashlib
ROOT=Path.cwd() if (Path.cwd()/'experiment_counts.csv').exists() else Path.cwd()/'assign4'
ROOT=ROOT.resolve()
(ROOT/'data/matplotlib').mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'data/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
from scipy.stats import norm, hypergeom
from IPython.display import display, Markdown
RESULTS=ROOT/'results'; FIGURES=ROOT/'figures'
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':170,'font.size':11,
    'axes.titlesize':14,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
COLORS={'A':'#5c7184','B':'#176b87','threshold':'#af6611','null':'#68757c'}
def show_table(table,digits=4): display(table.round(digits))
def save_chart(name):
    plt.savefig(FIGURES/f'{name}.png',bbox_inches='tight',facecolor='white')
    plt.show(); plt.close()
counts=pd.read_csv(ROOT/'experiment_counts.csv')
assert counts.group.tolist()==['A','B']
assert counts.assigned.tolist()==[500,500]
assert counts.completed.tolist()==[290,325]
assert counts.not_completed.tolist()==[210,175]
assert counts.assigned.eq(counts.completed+counts.not_completed).all()
nA,nB=counts.assigned.to_numpy(dtype=int)
xA,xB=counts.completed.to_numpy(dtype=int)
ALPHA=.05; MARGIN=.05; TARGET_POWER=.80
notes={}
display(counts)
print('Aggregate source: assignment PDF; no simulated student records. SciPy:',scipy.__version__)
''')
md(r'''## Step 2. Formulate the hypotheses

Let $p_A$ and $p_B$ be the true two-week completion probabilities under the respective interfaces
for students represented by this experiment, and let $\Delta=p_B-p_A$.

The **primary directional test** is:

$$H_0:\Delta\leq 0\qquad\text{versus}\qquad H_1:\Delta>0.$$

I choose a **one-sided** test before calculating a p-value because the decision question specifically asks
whether the redesign increases completion. A fall in completion would not support adoption. A two-sided
test would instead answer whether either direction differs; I do not switch directions after seeing results.
The pooled z statistic is evaluated at the null boundary $p_A=p_B$.

The stricter, prespecified practical-effect test in Step 5 is:

$$H_{0,5}:\Delta\leq 0.05\qquad\text{versus}\qquad H_{1,5}:\Delta>0.05.$$

The +0.05 margin is **five percentage points**, not a 5% relative increase. Equality is included in the
practical null as required by the assignment. An effect exactly at the threshold is on its boundary.

- **Type I error (primary test):** conclude B improves true completion when it does not, potentially
  supporting an ineffective redesign and wasting implementation resources. At the practical test, a false
  positive instead means claiming an effect above five points when the true improvement is at most five.
- **Type II error (primary test):** fail to detect a real completion improvement, delaying a useful redesign.
  For the practical test, this means missing an improvement genuinely larger than five points. Failure to
  reject either null is not proof that its corresponding effect is absent.

I treat these as nested, fixed questions: first assess improvement, then assess the stricter threshold.
The exact-method check in Step 4 is a validation of the same hypothesis, not a new chance to select a
favorable p-value. I report both outcomes, rather than claiming all tests jointly have 95% coverage.
''')
code('''hypotheses=pd.DataFrame([
    {'question':'Any improvement','null':'pB - pA <= 0','alternative':'pB - pA > 0','direction':'one-sided (B greater)','alpha':ALPHA},
    {'question':'Above practical threshold','null':'pB - pA <= 0.05','alternative':'pB - pA > 0.05','direction':'one-sided (B greater)','alpha':ALPHA}
])
display(hypotheses)
hypotheses.to_csv(RESULTS/'hypotheses.csv',index=False)
''')
md(r'''## Step 3. Summarize the observed effect

I calculate the two rates, B minus A in percentage points, and relative improvement using A as the
denominator. The chart uses **two-sided 95% Wilson score intervals** for the individual completion rates.
Wilson intervals avoid treating each observed proportion as if it were known without error. They are
calculated explicitly below using `scipy.stats.norm.ppf`; no confidence-interval library is hidden.
Overlap of two individual-rate intervals is **not** the hypothesis test for their difference.
''')
code('''pA=xA/nA; pB=xB/nB
effect=pB-pA
relative_lift=effect/pA
z975=norm.ppf(1-ALPHA/2)
def wilson_interval(successes,total,alpha=.05):
    proportion=successes/total
    z=norm.ppf(1-alpha/2)
    denominator=1+z*z/total
    center=(proportion+z*z/(2*total))/denominator
    half=z*np.sqrt(proportion*(1-proportion)/total+z*z/(4*total*total))/denominator
    return float(center-half),float(center+half)
rates=counts.copy()
rates['rate']=rates.completed/rates.assigned
rates['rate_pct']=100*rates.rate
intervals=[wilson_interval(x,n,ALPHA) for x,n in zip(rates.completed,rates.assigned)]
rates['wilson_lower_pct']=[100*interval[0] for interval in intervals]
rates['wilson_upper_pct']=[100*interval[1] for interval in intervals]
show_table(rates,2)
rates.to_csv(RESULTS/'completion_rates.csv',index=False)
effect_table=pd.DataFrame([{'absolute_lift_pp':100*effect,'relative_lift_pct':100*relative_lift,
    'additional_completions_at_equal_n':int(xB-xA)}])
show_table(effect_table,3)
effect_table.to_csv(RESULTS/'observed_effect.csv',index=False)
fig,ax=plt.subplots(figsize=(8.5,5.4),layout='constrained')
errors=np.vstack([rates.rate_pct-rates.wilson_lower_pct,rates.wilson_upper_pct-rates.rate_pct])
bars=ax.bar(['A: current','B: redesigned'],rates.rate_pct,width=.55,
    color=[COLORS['A'],COLORS['B']],yerr=errors,capsize=7,error_kw={'elinewidth':1.6,'ecolor':'#172d3b'})
for bar,row in zip(bars,rates.itertuples()):
    ax.text(bar.get_x()+bar.get_width()/2,row.wilson_upper_pct+2,
            f'{row.rate_pct:.0f}%\\n{row.completed}/{row.assigned} students',ha='center',fontsize=11)
ax.set(ylim=(0,100),ylabel='Students completing within two weeks (%)',
       xlabel='Assigned interface',title='Two-week completion by interface\\nError bars: individual 95% Wilson intervals')
ax.grid(axis='y',alpha=.18)
save_chart('completion_rates')
notes['observed']=(f"A's observed completion rate was {pA:.0%}, compared with {pB:.0%} for B. "
    f"The observed absolute lift is {100*effect:.1f} percentage points, or {100*relative_lift:.2f}% "
    f"relative to A, equivalent to {xB-xA} additional observed completions among equally sized groups. "
    "This is a sample difference, not yet a significance or deployment conclusion; the error bars show "
    "uncertainty about each arm's completion probability.")
display(Markdown(notes['observed']))
''')
md(r'''## Step 4. Conduct the hypothesis test

### Pooled two-proportion z-test

The outcome is binary, the arms are separately randomized, and each student should contribute one outcome.
Under the null boundary, both groups share one completion probability, so I use the pooled estimate:

$$\hat p=\frac{x_A+x_B}{n_A+n_B},\qquad
SE_0=\sqrt{\hat p(1-\hat p)(1/n_A+1/n_B)},\qquad
z=\frac{\hat p_B-\hat p_A}{SE_0}.$$

The one-sided p-value is `scipy.stats.norm.sf(z)`. No continuity correction is applied to this z-test.
The count assumptions are checkable; unique independent outcomes, successful randomization, comparable
logging and no spillover require study records that the aggregate table does not supply. A clustered
assignment or dependent outcomes would require a different uncertainty calculation.
''')
code('''pooled=(xA+xB)/(nA+nB)
se_null=np.sqrt(pooled*(1-pooled)*(1/nA+1/nB))
z_statistic=effect/se_null
p_primary=float(norm.sf(z_statistic))
assumptions=pd.DataFrame([
    {'check':'A observed completed','value':xA,'passes_count_check':bool(xA>=10)},
    {'check':'A observed not completed','value':nA-xA,'passes_count_check':bool(nA-xA>=10)},
    {'check':'B observed completed','value':xB,'passes_count_check':bool(xB>=10)},
    {'check':'B observed not completed','value':nB-xB,'passes_count_check':bool(nB-xB>=10)},
    {'check':'A expected completed under equality','value':nA*pooled,'passes_count_check':bool(nA*pooled>=10)},
    {'check':'A expected not completed under equality','value':nA*(1-pooled),'passes_count_check':bool(nA*(1-pooled)>=10)},
    {'check':'B expected completed under equality','value':nB*pooled,'passes_count_check':bool(nB*pooled>=10)},
    {'check':'B expected not completed under equality','value':nB*(1-pooled),'passes_count_check':bool(nB*(1-pooled)>=10)}
])
assert assumptions.passes_count_check.all()
show_table(assumptions,2)
assumptions.to_csv(RESULTS/'count_assumptions.csv',index=False)
primary=pd.DataFrame([{'method':'Pooled two-proportion z','null_margin':0.0,'statistic':z_statistic,
    'one_sided_p':p_primary,'alpha':ALPHA,'reject_null':bool(p_primary<ALPHA)}])
show_table(primary,6)
primary.to_csv(RESULTS/'primary_test.csv',index=False)
''')
md(r'''### Independent validation: exact conditional randomization test

Under no interface effect, hold the **615 observed completions** fixed and reassign exactly 500 of the
1,000 students to B. The number of completions assigned to B follows
$X_B\sim\operatorname{Hypergeom}(N=1000,K=615,n_B=500)$.
This is the exact label-permutation distribution for the supplied binary outcomes and balanced allocation.
For these fixed totals, a larger B completion count means a larger B-minus-A rate difference. The one-sided
tail is $P(X_B\geq325)$, calculated with `scipy.stats.hypergeom.sf(324, ...)`.

This enumerates the permutation distribution analytically; it does not generate fake student data or use
Monte Carlo draws. It therefore has no simulation seed or Monte Carlo error. It is conditional on the fixed
total outcomes and allocation sizes and still relies on valid random assignment/no interference.
''')
code('''N=int(nA+nB); K=int(xA+xB)
lower=max(0,int(nB)-(N-K)); upper=min(int(nB),K)
support=np.arange(lower,upper+1)
null_probabilities=hypergeom.pmf(support,N,K,int(nB))
null_differences=support/nB-(K-support)/nA
p_exact=float(hypergeom.sf(int(xB)-1,N,K,int(nB)))
assert np.isclose(null_probabilities.sum(),1)
assert (p_primary<ALPHA)==(p_exact<ALPHA)
validation=pd.DataFrame([
    {'method':'Normal approximation (pooled z)','p_value':p_primary,'reject_at_005':bool(p_primary<ALPHA)},
    {'method':'Exact conditional randomization','p_value':p_exact,'reject_at_005':bool(p_exact<ALPHA)}
])
show_table(validation,6)
validation.to_csv(RESULTS/'validation_test.csv',index=False)
pd.DataFrame({'B_completed':support,'difference_pp':100*null_differences,
    'null_probability':null_probabilities}).to_csv(RESULTS/'exact_null_distribution.csv',index=False)
fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
visible=(null_differences>=-.16)&(null_differences<=.18)
tail=support>=xB
ax.bar(100*null_differences[visible],null_probabilities[visible],width=.35,
    color=np.where(tail[visible],COLORS['B'],COLORS['A']))
ax.axvline(100*effect,color=COLORS['B'],linestyle='--',label=f'Observed difference: {100*effect:.1f} pp')
ax.set(xlabel='B − A completion-rate difference under reassignment (percentage points)',
       ylabel='Exact probability mass',title='Exact randomization null distribution\\nHighlighted tail: differences at least as favorable to B as observed')
ax.legend(frameon=False); save_chart('randomization_null')
notes['primary_test']=(f"The pooled z statistic is {z_statistic:.4f}, giving a one-sided p-value "
    f"of {p_primary:.5f}. I reject the no-improvement null at α=0.05. The exact randomization p-value "
    f"is {p_exact:.5f}, which gives the same decision; the modest difference reflects the normal "
    "approximation and discreteness. Conditional on the design assumptions, the results support an "
    "increase above zero. They do not yet establish an increase greater than five points. A p-value "
    "is not the probability that the null hypothesis is true.")
display(Markdown(notes['primary_test']))
''')
md(r'''## Step 5. Estimate uncertainty and assess practical significance

### 95% confidence interval for the difference

For independent proportions away from the boundaries and these large outcome counts, I use the
large-sample **unpooled Wald interval**:

$$SE_{\Delta}=\sqrt{\hat p_A(1-\hat p_A)/n_A+\hat p_B(1-\hat p_B)/n_B},\qquad
CI_{95\%}=\hat\Delta\pm z_{0.975}SE_{\Delta}.$$

Unlike the equality test, this standard error does not impose a shared probability. It is an asymptotic
interval, not an exact randomization interval. Normal quantiles come from `scipy.stats.norm.ppf`.
It has a repeated-sampling coverage interpretation: the procedure covers the true difference in about 95%
of comparable repetitions under its assumptions, not a 95% probability assigned to a fixed parameter.

### Practical-margin hypothesis test

For $H_{0,5}:\Delta\leq0.05$ versus $H_{1,5}:\Delta>0.05$, I use the one-sided large-sample Wald test:

$$z_5=\frac{\hat\Delta-0.05}{SE_{\Delta}},\qquad p_5=1-\Phi(z_5).$$

This is an explicitly labeled **Wald** test using the unrestricted consistent standard error. I do not
reuse the equality-null pooled standard error, which assumes a zero difference and would be inappropriate
as that null model for a nonzero margin. A one-sided 95% lower bound corresponds directly to this
one-sided test; I show it alongside the required two-sided 95% interval to distinguish the confidence levels.
''')
code('''se_difference=np.sqrt(pA*(1-pA)/nA+pB*(1-pB)/nB)
ci_lower=float(effect-z975*se_difference); ci_upper=float(effect+z975*se_difference)
z_margin=(effect-MARGIN)/se_difference
p_margin=float(norm.sf(z_margin))
lower_one_sided=float(effect-norm.ppf(1-ALPHA)*se_difference)
uncertainty=pd.DataFrame([{'effect_pp':100*effect,'unpooled_SE_pp':100*se_difference,
    'two_sided_95_lower_pp':100*ci_lower,'two_sided_95_upper_pp':100*ci_upper,
    'one_sided_95_lower_pp':100*lower_one_sided,'practical_threshold_pp':100*MARGIN}])
practical=pd.DataFrame([{'method':'Unpooled Wald, one-sided','null_margin_pp':100*MARGIN,
    'statistic':z_margin,'p_value':p_margin,'reject_null':bool(p_margin<ALPHA)}])
show_table(uncertainty,4); show_table(practical,6)
uncertainty.to_csv(RESULTS/'difference_interval.csv',index=False)
practical.to_csv(RESULTS/'practical_test.csv',index=False)
assert ci_lower<effect<ci_upper
assert ci_lower<MARGIN<ci_upper
assert (p_margin<ALPHA)==(lower_one_sided>MARGIN)
fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
ax.errorbar([100*effect],[0],xerr=[[100*(effect-ci_lower)],[100*(ci_upper-effect)]],
    fmt='o',color=COLORS['B'],capsize=7,markersize=8,linewidth=2,
    label=f'B − A: {100*effect:.1f} pp; 95% CI [{100*ci_lower:.2f}, {100*ci_upper:.2f}]')
ax.axvline(0,color=COLORS['null'],linestyle=':',label='No improvement (0 pp)')
ax.axvline(100*MARGIN,color=COLORS['threshold'],linestyle='--',label='Practical threshold (+5 pp)')
ax.set(xlim=(-2,16),ylim=(-.65,.65),yticks=[],xlabel='B − A completion rate (percentage points)',
       title='Uncertainty about the improvement relative to +5 percentage points')
ax.legend(frameon=False,loc='upper left',fontsize=10)
save_chart('effect_interval')
notes['practical_significance']=(f"The estimated improvement is {100*effect:.1f} percentage points, "
    f"with a two-sided 95% interval from {100*ci_lower:.2f} to {100*ci_upper:.2f} points. "
    "The interval is above zero but includes effects both below and above five points. "
    f"Against the five-point null boundary, z={z_margin:.4f} and the one-sided p-value is {p_margin:.4f}; "
    "I fail to reject that the true improvement is at most five points. "
    f"The corresponding one-sided 95% lower bound is {100*lower_one_sided:.2f} points, below five. "
    "Thus Step 4 provides statistical evidence of some improvement, whereas Step 5 does not provide "
    "sufficient evidence that the benefit clears the adoption threshold. The observed seven-point lift "
    "is practically promising, but its uncertainty matters. This does not prove the true effect is too small.")
display(Markdown(notes['practical_significance']))
''')
md(r'''## Step 6. Make a recommendation and evaluate limitations

### Recommendation

I recommend **continue testing**, while retaining A as the default rather than adopting B university-wide
on the present evidence. Deployment costs, accessibility, system reliability and support burden are not
quantified in the supplied data; they must be reviewed alongside the completion benefit.
''')
code('''notes['recommendation']=(f"B achieved {pB:.0%} completion versus {pA:.0%} for A: a "
    f"{100*effect:.1f}-point observed improvement ({100*relative_lift:.2f}% relative lift). "
    f"The primary one-sided p-value is {p_primary:.5f}, validated by exact p={p_exact:.5f}, "
    f"but the 95% difference interval is [{100*ci_lower:.2f}, {100*ci_upper:.2f}] points. "
    f"The test for exceeding +5 points gives p={p_margin:.4f}. I would continue testing because "
    "the result is promising without establishing the minimum benefit needed to justify adoption. "
    "This recommendation also depends on valid assignment, comparable outcome logging and acceptable "
    "implementation consequences; a small p-value alone does not resolve those questions.")
display(Markdown(notes['recommendation']))
''')
md(r'''### Sample size and power

I plan equal-sized groups for a **one-sided pooled two-proportion test of no improvement**, with control
rate 0.58, alternative B rate 0.63, α=0.05 and 80% power. The control rate is the observed A rate as requested;
it is a planning assumption, not known exactly. This is prospective power for the specified **five-point**
alternative, not retrospective power using the observed seven-point effect.

Let $\bar p=(p_A+p_B)/2$, $V_0=2\bar p(1-\bar p)$ and
$V_1=p_A(1-p_A)+p_B(1-p_B)$. The normal-approximation equal-arm formula is:

$$n=\left\lceil\frac{[z_{1-\alpha}\sqrt{V_0}+z_{0.80}\sqrt{V_1}]^2}{(p_B-p_A)^2}\right\rceil.$$

The corresponding approximate power at an equal-arm size n is
$\Phi((\sqrt n\,\Delta-z_{1-\alpha}\sqrt{V_0})/\sqrt{V_1})$.
This calculation ignores clustering, attrition and continuity corrections, so operational recruitment may
need to be larger. I round **up** and check that the resulting power reaches 0.80 while one fewer student
per arm does not under this formula.
''')
code('''planning_A=float(pA); planning_B=planning_A+MARGIN
planning_bar=(planning_A+planning_B)/2
variance_null=2*planning_bar*(1-planning_bar)
variance_alternative=planning_A*(1-planning_A)+planning_B*(1-planning_B)
z_alpha=norm.ppf(1-ALPHA); z_power=norm.ppf(TARGET_POWER)
n_unrounded=(z_alpha*np.sqrt(variance_null)+z_power*np.sqrt(variance_alternative))**2/MARGIN**2
n_required=math.ceil(n_unrounded)
def planned_power(n):
    return float(norm.cdf((np.sqrt(n)*MARGIN-z_alpha*np.sqrt(variance_null))/np.sqrt(variance_alternative)))
power_existing=planned_power(nA)
power_table=pd.DataFrame([
    {'students_per_arm':int(nA),'total_students':int(nA+nB),'approx_power':power_existing,'purpose':'Current experiment'},
    {'students_per_arm':n_required-1,'total_students':2*(n_required-1),'approx_power':planned_power(n_required-1),'purpose':'One below required ceiling'},
    {'students_per_arm':n_required,'total_students':2*n_required,'approx_power':planned_power(n_required),'purpose':'Rounded-up target'}
])
show_table(power_table,6)
power_table.to_csv(RESULTS/'sample_size_power.csv',index=False)
assert planned_power(n_required)>=TARGET_POWER>planned_power(n_required-1)
assert power_existing<TARGET_POWER
fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
sizes=np.arange(100,1801)
powers=norm.cdf((np.sqrt(sizes)*MARGIN-z_alpha*np.sqrt(variance_null))/np.sqrt(variance_alternative))
ax.plot(sizes,100*powers,color=COLORS['B'],linewidth=2)
ax.axhline(80,color=COLORS['threshold'],linestyle='--',label='Target: 80% power')
ax.scatter([nA,n_required],[100*power_existing,100*planned_power(n_required)],color=[COLORS['A'],COLORS['B']],zorder=3)
ax.annotate(f'Current: 500/arm\\n{100*power_existing:.1f}% power',(nA,100*power_existing),
    xytext=(18,-28),textcoords='offset points')
ax.annotate(f'Required: {n_required:,}/arm',(n_required,100*planned_power(n_required)),
    xytext=(12,-24),textcoords='offset points')
ax.set(xlim=(0,1800),ylim=(0,100),xlabel='Students per arm (equal allocation)',
       ylabel='Approximate power (%)',title='Power to detect a +5-point effect above zero\\nPlanning rates: A=58%, B=63%; one-sided α=0.05')
ax.legend(frameon=False,loc='lower right'); ax.grid(axis='y',alpha=.18)
save_chart('power_curve')
notes['power']=(f"The formula gives n={n_unrounded:.3f}, rounded up to {n_required:,} students "
    f"per arm ({2*n_required:,} total). At 500 per arm, approximate power is {100*power_existing:.1f}%, "
    "so the present study does not meet the 80% design target for detecting a five-point improvement "
    "over zero. A significant observed seven-point difference can still arise in a study with limited "
    "power for a smaller planned effect; those facts are not contradictory.")
display(Markdown(notes['power']))
''')
md(r'''**Different power question for adoption:** the sample size above detects a true +5-point effect
against a **zero-effect null** (Step 4). It does not guarantee 80% power to establish an effect **above +5**
(Step 5). At a true effect exactly +5, that value is on the practical-test null boundary; no sample size
can give 80% power to reject that valid null with a correctly sized 5% test. A threshold-focused replication
must specify an alternative greater than +5 and plan its power separately. I do not use 1,181/arm as a
promise of proving the adoption requirement.

### Limitations, false positives and follow-up

1. **Two-week duration and limited population:** a novelty effect or a favorable activity/cohort may not
   persist across a semester or transfer to other courses. Longer follow-up or different users could reduce
   the benefit, changing an adoption decision.
2. **Measurement/design integrity and implementation costs:** the aggregate table cannot verify unique
   exposure, compatible outcome logging, adherence or contamination. Accessibility failures, outages or
   support costs could outweigh the completion benefit, even if an effect above five points were established.

If many metrics or subgroups are tested and only significant results reported, there are more chances to
find a false positive. For example, for 20 **independent null tests**, each at 0.05, the chance of at least
one false positive is $1-0.95^{20}\approx64.15\%$. Dependence changes that exact number but does not remove
the selection problem. I would **preregister the completion metric, direction, practical threshold,
sample size and fixed stopping rule**, report all planned outcomes, and label extra subgroup work exploratory.
If a family of secondary metrics required confirmatory claims, I would also apply a multiplicity adjustment
such as Holm's procedure. Repeatedly checking and stopping when p<0.05 also invalidates a simple fixed-horizon
interpretation unless a sequential design is used.

**Follow-up experiment:** run an independent, preregistered replication over a longer term and multiple
courses, using the same student-level randomization, locked two-week primary endpoint, verified server-side
logging and accessibility/reliability guardrails. Keep later sustained-use outcomes secondary. Set the
primary decision to the +5-point superiority margin and plan recruitment for a justified larger alternative
(for example +8 points) before launch, rather than assuming the zero-null sample-size result is sufficient.
This would provide independent evidence about a benefit above the practical threshold, its persistence
and implementation risks. An independent replication avoids unplanned peeking or simply adding students
to this already examined dataset.
''')
code('''multiple_testing_probability=1-(1-ALPHA)**20
print(f'At least one false positive across 20 independent null tests: {100*multiple_testing_probability:.2f}%')
summary={'counts':counts.to_dict(orient='records'),'alpha':ALPHA,'direction':'B greater than A',
    'rate_A':float(pA),'rate_B':float(pB),'difference':float(effect),'difference_pp':float(100*effect),
    'relative_lift':float(relative_lift),'pooled_z':float(z_statistic),'primary_p':p_primary,'exact_p':p_exact,
    'difference_ci_95':[ci_lower,ci_upper],'difference_ci_method':'unpooled Wald, two-sided',
    'practical_margin':MARGIN,'practical_z':float(z_margin),'practical_p':p_margin,
    'one_sided_lower_95':lower_one_sided,'recommendation':'continue testing',
    'planning_A':planning_A,'planning_B':planning_B,'target_power':TARGET_POWER,
    'sample_size_unrounded':float(n_unrounded),'sample_size_per_arm':n_required,
    'power_at_500':power_existing,'power_target_null_margin':0.0,
    'probability_any_false_positive_20_independent_null_tests':multiple_testing_probability,
    'counts_sha256':hashlib.sha256((ROOT/'experiment_counts.csv').read_bytes()).hexdigest()}
(RESULTS/'analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\\n',encoding='utf-8')
(RESULTS/'interpretations.json').write_text(json.dumps(notes,indent=2,ensure_ascii=False)+'\\n',encoding='utf-8')
assert p_primary<ALPHA and p_exact<ALPHA and p_margin>ALPHA
assert abs(100*effect-7)<1e-10
print('Completed all six steps; tests, intervals, effect sizes, power and recommendation are consistent.')
''')
md(r'''### External sources and AI acknowledgment

- CMPS 360, *Assignment 4: A/B Testing*: supplied experiment, aggregate counts, α=0.05 and +5-point
  adoption threshold. This assignment's scenario is separate from the earlier road-safety analyses.

- SciPy documentation: [`norm`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html)
  for normal survival probabilities/quantiles and power calculations;
  [`hypergeom`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html)
  for the exact conditional randomization distribution.

- [Matplotlib documentation](https://matplotlib.org/stable/plot_types/index.html): error bars and charts.

The pooled test, unpooled Wald interval/margin test, Wilson intervals and normal-approximation sample-size
formula are implemented explicitly in the notebook. The runner builds on my earlier assignments.
I used OpenAI Codex for statistical planning, coding, debugging, visualization and documentation support,
including help interpreting the experiment. The numerical findings come from executed calculations, with
independent verification of the tests, interval, power calculation and source counts.
''')

for index,cell in enumerate(cells):
    if cell.cell_type=='code':compile(cell.source,f'cell {index}','exec')
notebook=nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(notebook,ROOT/'learning_platform_ab_test.ipynb')
print('Wrote learning_platform_ab_test.ipynb')
