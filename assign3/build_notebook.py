"""Generate HW3; follow with run_notebook.py to preserve executed outputs."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
cells=[]
def md(source): cells.append(nbf.v4.new_markdown_cell(source.strip()))
def code(source): cells.append(nbf.v4.new_code_cell(source.strip()))

md('''# Assignment 3: Predictive Analytics

**CMPS 360 — Data Science Fundamentals**

**Ali — as2304639**

## Step 1. Define the problem and its relevance

**Predictive question:** Given a collision's known road setting, police-force area and calendar context
in Great Britain in 2024, can Logistic Regression and Decision Tree Classification distinguish a
fatal/serious recorded collision from a slight recorded collision before its injury outcome is known?

This is a binary classification problem conditional on a collision being recorded. A road-safety analyst
could use the comparison to assess whether routinely known context is informative enough to justify a more
detailed severity-modeling study. It does not predict whether a collision will occur, and the outputs are
not suitable for emergency triage or deployment without additional evidence. The positive class is fatal/serious.

I use the same verified Assignment 1 Gold tables exported for Assignment 2, without repeating ingestion,
cleaning or exploratory analysis. Exactly two predictive techniques are compared, first at defaults and
then after tuning. The majority-class rule is a reference calculation, not a third fitted technique.

**Reading the revised PDF:** its tracked deletions cross out the old ban on automated search and
cross-validation. The visible revised Step 6 explicitly requires GridSearchCV with cross-validation.
I therefore use small training-only grids and preserve the held-out test set. No neural/deep-learning
models or additional techniques are used.
''')
code('''from pathlib import Path
import os, sys, json, hashlib, time
ROOT=Path.cwd() if (Path.cwd()/'modeling.py').exists() else Path.cwd()/'assign3'
ROOT=ROOT.resolve()
for variable,folder in [('MPLCONFIGDIR','matplotlib'),('JOBLIB_TEMP_FOLDER','joblib')]:
    (ROOT/'data'/folder).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault(variable,str(ROOT/'data'/folder))
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from IPython.display import display, Markdown
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, ParameterGrid
from threadpoolctl import threadpool_limits
from modeling import (FEATURES,SEED,SQL,COLOR,load_data,make_pipeline,fit_checked,metrics,
    evaluate,interpretation,cv_table,confusion_plot,comparison_plot,cv_plot,error_summary,save_parquet)
RESULTS=ROOT/'results'; FIGURES=ROOT/'figures'
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':160,'font.size':10,'axes.titlesize':13,
    'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
def show_table(frame,decimals=3): display(frame.round(decimals))
def save_chart(name):
    plt.savefig(FIGURES/f'{name}.png',bbox_inches='tight',facecolor='white')
    plt.show(); plt.close()
print('scikit-learn:',sklearn.__version__,'| random seed:',SEED)
notes={}
''')
md('''## Step 2. Identify the target and predictors

|Role/variable|Source|Type|Justification and availability|
|---|---|---|---|
|Target `severe`|`gold.fact_collision.severity_key`|Boolean/integer: 1 fatal/serious; 0 slight|One target, derived from the recorded injury outcome and used only as y.|
|`road_type`|`gold.dim_road.road_type`|Categorical|Road configuration is known from the site before injury assessment.|
|`speed_label`|`gold.dim_road.speed_label`|Categorical, speed-limit label in mph|Posted speed limit is a pre-existing road attribute; unknown stays explicit.|
|`area_type`|`gold.dim_location.area_type`|Categorical|Urban/rural context is known from the site.|
|`police_force`|`gold.dim_location.police_force`|Categorical geographic area|Represents the administrative area identifiable from location; may also capture reporting differences.|
|`month`|`gold.dim_date.full_date`|Categorical calendar label|Month is known for a proposed/observed calendar context; no injury information is used.|
|`weekday`|`gold.dim_date.full_date`|Categorical calendar label|Day of week is deterministically known from the calendar date.|

The source grain and modeling unit are one recorded collision. The prediction point is a **known road
setting and calendar context before the injury outcome is available**, rather than a completed incident report.
The features are a limited static-context description, not details learned from the injury assessment.
Road attributes in historical reports may still contain retrospective recording error; this limits real use.

I exclude severity codes/labels, `fatal_or_serious`, casualty count and vehicle count from X because they
are outcomes or details not guaranteed before the incident. I also exclude collision identifiers, dimension
keys, load IDs and load dates: they identify or trace records rather than provide justified predictors.
The date is used only to derive two calendar labels; IDs are retained separately for split auditing.
Both models and all tuned variants use precisely the same six predictors.
''')
md('''## Step 3. Prepare the data and split it

I retrieve the existing Gold records in stable collision-ID order and use an **80/20 stratified random
split with seed 42**. Stratification preserves the minority-class balance. This tests held-out collisions
from the same 2024 population; it is not a future-year or unseen-region test.

I split **before fitting preprocessing**. All six predictors are categorical, so each model uses its own
Pipeline with OneHotEncoder. The encoder is fitted only on training data; during cross-validation it is
refitted inside each training fold. `handle_unknown='ignore'` supports an unseen category without fitting
on test data. Explicit unknown labels from Gold remain valid categories; there are no null predictors to
impute. No scaling is needed for 0/1 indicators, and no feature selection or resampling is performed.

I choose **positive-class F1** as the main model-selection metric before evaluation: a majority prediction
can have good accuracy while missing every fatal/serious collision. Precision and recall show the false-alarm
and missed-case trade-off. Class weights are explored only in Step 6; defaults remain unchanged in Step 4.
The grids and five-fold stratified CV design below are fixed before inspecting test performance. No probability
threshold is selected on the test set; predictions use each classifier's default rule throughout.
''')
code('''frame,gold_checks,manifest=load_data()
display(gold_checks)
print(SQL)
X=frame[FEATURES].copy(); y=frame.severe.copy()
train_ids,test_ids=train_test_split(frame.index,test_size=.20,random_state=SEED,stratify=y)
X_train=X.loc[train_ids]; X_test=X.loc[test_ids]
y_train=y.loc[train_ids]; y_test=y.loc[test_ids]
assert set(train_ids).isdisjoint(set(test_ids))
assert len(train_ids)+len(test_ids)==len(frame)
assert list(X_train.columns)==list(X_test.columns)==FEATURES
balance=pd.DataFrame([{'split':name,'rows':len(labels),'slight_0':int(labels.eq(0).sum()),
    'fatal_serious_1':int(labels.eq(1).sum()),'positive_pct':100*labels.mean()}
    for name,labels in [('train',y_train),('test',y_test)]])
show_table(balance)
balance.to_csv(RESULTS/'split_balance.csv',index=False)
split_audit=frame[['collision_id','severe']].copy()
split_audit['split']=np.where(split_audit.index.isin(train_ids),'train','test')
save_parquet(split_audit,RESULTS/'split_assignments.parquet')
reference_class=int(y_train.mode().iloc[0])
reference=pd.DataFrame([{'split':name,**metrics(labels,np.full(len(labels),reference_class))}
    for name,labels in [('train',y_train),('test',y_test)]])
show_table(reference)
reference.to_csv(RESULTS/'reference_metrics.csv',index=False)
print('Training-set majority class:',reference_class,'(0 = slight)')

# Exactly nine candidates per technique, defined before any model's test evaluation.
weight_options=[None,'balanced',{0:1,1:2}]
grids={'Logistic Regression':{'model__C':[.1,1.0,10.0],'model__class_weight':weight_options},
       'Decision Tree':{'model__max_depth':[4,8,12],'model__class_weight':weight_options}}
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
display(pd.DataFrame([{'technique':name,'parameter_grid':str(grid),
    'candidates':len(ParameterGrid(grid)),'folds':5,'selection':'mean CV positive-class F1'}
    for name,grid in grids.items()]))
(RESULTS/'search_plan.json').write_text(json.dumps({'seed':SEED,'test_fraction':.2,'cv_folds':5,
    'scoring':'f1','features':FEATURES,'grids':grids},indent=2)+'\\n',encoding='utf-8')
''')
md('''## Step 4. Train the two models

**Logistic Regression** provides a regularized linear comparison using interpretable signed weights on
encoded categories. It may underfit interactions and, at the default threshold, favor the majority class.

**Decision Tree Classification** can represent nonlinear combinations of road and geographic context.
Its unrestricted default depth makes overfitting a likely weakness to examine using train/test scores.

I use `LogisticRegression(random_state=42)` and `DecisionTreeClassifier(random_state=42)` with all other
estimator settings at the installed version's defaults. Logistic Regression is already regularized by default;
Step 6 varies regularization strength rather than pretending the baseline has no regularization.
''')
code('''baselines={'Logistic Regression':make_pipeline(LogisticRegression(random_state=SEED)),
           'Decision Tree':make_pipeline(DecisionTreeClassifier(random_state=SEED))}
settings=[]
for name,estimator in baselines.items():
    parameters=estimator.named_steps['model'].get_params()
    settings.append({'technique':name,**{key:parameters.get(key,'not applicable') for key in
        ['random_state','C','solver','max_iter','class_weight','criterion','max_depth','min_samples_leaf']}})
show_table(pd.DataFrame(settings))
pd.DataFrame(settings).to_csv(RESULTS/'baseline_settings.csv',index=False)
with threadpool_limits(limits=1):
    for name,estimator in baselines.items():
        fit_checked(estimator,X_train,y_train)
        print('Fitted default baseline:',name,flush=True)
        encoder=estimator.named_steps['preprocess'].named_transformers_['categories']
        assert all(set(values)==set(X_train[column].unique())
                   for column,values in zip(FEATURES,encoder.categories_))
encoder_audit=pd.DataFrame([{'feature':column,'training_categories':X_train[column].nunique(),
    'unseen_test_categories':len(set(X_test[column])-set(X_train[column]))} for column in FEATURES])
display(encoder_audit)
encoder_audit.to_csv(RESULTS/'encoder_audit.csv',index=False)
coefficients=interpretation(baselines['Logistic Regression'],'Logistic Regression')
importances=interpretation(baselines['Decision Tree'],'Decision Tree')
coefficients.to_csv(RESULTS/'baseline_logistic_coefficients.csv',index=False)
importances.to_csv(RESULTS/'baseline_tree_importances.csv',index=False)
display(Markdown('**Logistic Regression: largest positive and negative encoded-feature weights**'))
show_table(pd.concat([coefficients.head(6),coefficients.tail(6)]))
display(Markdown('**Decision Tree: ten largest impurity feature importances**'))
show_table(importances.head(10))
tree=baselines['Decision Tree'].named_steps['model']
print('Default tree depth:',tree.get_depth(),'| leaves:',tree.get_n_leaves())
''')
md('''A positive logistic weight raises the fitted score for the positive class; a negative weight lowers it.
The table reports log-odds weights and their exponentiated multipliers, not causal effects. With full one-hot
encoding, coefficients depend on the regularized coding; comparing two levels requires their coefficient
difference. Tree importances sum to one but can favor features with many possible splits, and they do not
show a direction of effect. These are model descriptions, not claims that a category causes injury severity.
''')
md('''## Step 5. Predict, evaluate, and compare

I report accuracy, positive-class precision, recall and F1, together with labeled confusion matrices.
Rows of each matrix are actual classes and columns are predictions. A false negative is a fatal/serious
collision labeled slight; a false positive is a slight collision labeled fatal/serious.

The training scores show fit to seen records; the held-out scores show generalization within this split.
All comparison bars use a 0–1 scale. The majority reference's undefined positive precision is set to zero,
because it predicts no positive cases, and its F1/recall are also zero.
''')
code('''baseline_metrics=pd.concat([evaluate(model,X_train,y_train,X_test,y_test,name,'baseline')
    for name,model in baselines.items()],ignore_index=True)
show_table(baseline_metrics)
baseline_metrics.to_csv(RESULTS/'baseline_metrics.csv',index=False)
baseline_test=baseline_metrics[baseline_metrics.split.eq('test')].copy()
display(Markdown('**Held-out baseline comparison**'))
show_table(baseline_test[['technique','accuracy','precision','recall','f1','tn','fp','fn','tp']])
confusion_plot(y_test,baselines,X_test,'Default baselines — held-out confusion matrices')
save_chart('baseline_confusion')
reference_f1=float(reference.loc[reference.split.eq('test'),'f1'].iloc[0])
comparison_plot(baseline_test,'Default baseline test metrics',reference_f1)
save_chart('baseline_comparison')
''')
code('''baseline_lookup=baseline_test.set_index('technique')
baseline_winner=baseline_test.sort_values(['f1','recall','technique'],ascending=[False,False,True]).iloc[0]
lr=baseline_lookup.loc['Logistic Regression']; dt=baseline_lookup.loc['Decision Tree']
train_lookup=baseline_metrics[baseline_metrics.split.eq('train')].set_index('technique')
notes['baseline_comparison']=(
    f"{baseline_winner.technique} is the stronger default baseline by the preselected F1 criterion "
    f"(F1 {baseline_winner.f1:.3f}, recall {baseline_winner.recall:.3f}). Logistic Regression has test F1 "
    f"{lr.f1:.3f} and recall {lr.recall:.3f}; the tree has F1 {dt.f1:.3f} and recall {dt.recall:.3f}. "
    f"The majority reference scores {reference.loc[reference.split.eq('test'),'accuracy'].iloc[0]:.3f} "
    "accuracy but zero positive recall/F1, showing why accuracy alone is insufficient. "
    f"Training/test F1 are {train_lookup.loc['Logistic Regression','f1']:.3f}/{lr.f1:.3f} for logistic "
    f"and {train_lookup.loc['Decision Tree','f1']:.3f}/{dt.f1:.3f} for the tree. "
    f"The tree's {train_lookup.loc['Decision Tree','f1']-dt.f1:.3f} training-minus-test gap indicates "
    "overfitting, while logistic has no substantial positive gap and instead misses minority cases. "
    "This motivates the prespecified changes, not tuning against the test data."
)
display(Markdown(notes['baseline_comparison']))
''')
md('''**Error analysis.** For classification, the largest errors are missed positive cases and confident
wrong classifications, rather than a numerical residual. I compare subgroup error rates for road type ×
urban/rural area, displaying groups with at least 200 test collisions to avoid emphasizing tiny denominators.
The complete table retains smaller groups. I also show eight most confident wrong predictions per baseline;
the model scores are not assumed calibrated probabilities.
''')
code('''for name,estimator in baselines.items():
    groups,cases=error_summary(frame,test_ids,y_test,estimator.predict(X_test),estimator.predict_proba(X_test)[:,1],name)
    slug='logistic' if name=='Logistic Regression' else 'tree'
    groups.to_csv(RESULTS/f'baseline_{slug}_error_groups.csv',index=False)
    cases.to_csv(RESULTS/f'baseline_{slug}_error_examples.csv',index=False)
    display(Markdown(f'**{name}: largest error rates (test groups with n ≥ 200)**'))
    show_table(groups[groups.meets_200_minimum].head(5))
    display(Markdown('**Most confident wrong predictions**'))
    show_table(cases)
    worst=groups[groups.meets_200_minimum].iloc[0]
    notes[f'baseline_{slug}_errors']=(f"For {name}, the highest error-rate eligible group is "
        f"{worst.road_type}, {worst.area_type}: {worst.error_rate:.1%} "
        f"({worst.errors:,}/{worst.collisions:,}). Its {worst.false_negatives:,} false negatives and "
        f"{worst.false_positives:,} false positives explain the direction of errors. These are diagnostic "
        "subgroups, not evidence of causal differences or a separately validated ranking.")
    display(Markdown(notes[f'baseline_{slug}_errors']))
''')
md('''**Strengths and weaknesses in this setting**

|Technique|Strength|Weakness|
|---|---|---|
|Logistic Regression|Compact, regularized coefficients make its use of road/context indicators inspectable; its limited complexity can reduce train/test gaps.|Additive log-odds cannot flexibly represent interactions; an unweighted default can miss many minority-class severe collisions.|
|Decision Tree|Can represent interactions and nonlinear rules without manually creating cross-features.|An unrestricted tree can memorize rare combinations; impurity importances can favor high-cardinality categories and unstable splits.|

**Limitations:** the available Gold predictors omit speed actually traveled, occupancy, vehicle/road-user
characteristics and detailed circumstances. Injury outcomes can differ even with identical inputs. Geographic
features can reflect reporting practices rather than physical risk. Labels are reported, unadjusted severity;
fatal and serious are combined. Random holdout does not measure future-year performance or performance in
unseen regions. The sample contains only police-recorded injury collisions, so conclusions do not extend to
all journeys, damage-only incidents or unreported events. These limitations constrain both models.
''')
md('''## Step 6. Improve both models and tune hyperparameters

### Justification and selection design

I keep the same six predictors, training/test split and decision rule. **Logistic Regression:** I vary `C`
(0.1, 1, 10) to explore stronger/weaker regularization and `class_weight` (none, balanced, 2:1 positive weight)
to address missed minority cases. Smaller C means stronger regularization; weighting can improve recall at
the cost of precision/accuracy. **Decision Tree:** I vary `max_depth` (4, 8, 12) to limit overfitting and the
same three class-weight options to address imbalance. This is nine candidates per model, not extra techniques.

GridSearchCV uses the same **five stratified training folds** for both models, with shuffling and seed 42.
Every candidate fits its own encoder inside each fold. Class weights in `balanced` mode are learned from
that fold's training labels. Selection maximizes mean validation positive-class F1; test scores do not pick
hyperparameters. Fold standard deviations describe variation across folds, not a formal confidence interval.
The best setting is refitted on all training rows, then evaluated on the same held-out test set as the baseline.
''')
code('''searches={}; improved={}; cv_results={}; choices=[]
for name,baseline in baselines.items():
    from sklearn.base import clone
    search=GridSearchCV(clone(baseline),grids[name],scoring='f1',cv=cv,n_jobs=1,
        refit=True,return_train_score=True,error_score='raise')
    started=time.perf_counter()
    print('Starting 9 candidates × 5 folds:',name,flush=True)
    with threadpool_limits(limits=1):
        fit_checked(search,X_train,y_train)
    searches[name]=search; improved[name]=search.best_estimator_
    table=cv_table(search); cv_results[name]=table
    slug='logistic' if name=='Logistic Regression' else 'tree'
    table.to_csv(RESULTS/f'{slug}_cv_results.csv',index=False)
    display(Markdown(f'**{name}: all candidate settings (validation F1 descending)**'))
    show_table(table,4)
    cv_plot(table,name); save_chart(f'{slug}_grid_search')
    choices.append({'technique':name,'best_parameters':json.dumps(search.best_params_,sort_keys=True),
        'mean_validation_f1':search.best_score_,'candidates':len(table),'folds':5})
    print('Selected by training CV:',search.best_params_,'| elapsed seconds:',round(time.perf_counter()-started,1),flush=True)
selected=pd.DataFrame(choices)
show_table(selected,4)
selected.to_csv(RESULTS/'selected_settings.csv',index=False)
''')
code('''improved_metrics=pd.concat([evaluate(model,X_train,y_train,X_test,y_test,name,'tuned')
    for name,model in improved.items()],ignore_index=True)
all_metrics=pd.concat([baseline_metrics,improved_metrics],ignore_index=True)
all_metrics.to_csv(RESULTS/'all_metrics.csv',index=False)
show_table(all_metrics)
before_after=all_metrics.pivot(index='technique',columns=['version','split'],values=['f1','recall','accuracy'])
display(Markdown('**Before/after: training and held-out scores for both techniques**'))
show_table(before_after)
before_after.to_csv(RESULTS/'before_after.csv')
tuned_test=improved_metrics[improved_metrics.split.eq('test')].copy()
show_table(tuned_test[['technique','accuracy','precision','recall','f1','tn','fp','fn','tp']])
confusion_plot(y_test,improved,X_test,'Tuned models — held-out confusion matrices')
save_chart('tuned_confusion')
comparison_plot(tuned_test,'Tuned model test metrics',reference_f1)
save_chart('tuned_comparison')
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,name in zip(axes,['Logistic Regression','Decision Tree']):
    rows=all_metrics[all_metrics.technique.eq(name)]
    for offset,split,color in [(-.18,'train','#65717c'),(.18,'test',COLOR[name])]:
        values=[rows[(rows.version.eq(version))&(rows.split.eq(split))].f1.iloc[0] for version in ['baseline','tuned']]
        bars=ax.bar(np.arange(2)+offset,values,width=.36,label=split,color=color)
        ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.set(xticks=[0,1],xticklabels=['Default baseline','CV-selected'],ylim=(0,1.08),
           ylabel='F1 (fatal/serious)',title=name)
    ax.legend(frameon=False)
fig.suptitle('Before and after tuning: training versus held-out F1',fontsize=14)
save_chart('before_after')
for name,model in improved.items():
    slug='logistic' if name=='Logistic Regression' else 'tree'
    details=interpretation(model,name)
    details.to_csv(RESULTS/f'tuned_{slug}_interpretation.csv',index=False)
    display(Markdown(f'**Tuned {name}: interpretable feature output**'))
    show_table(details.head(8))
    groups,cases=error_summary(frame,test_ids,y_test,model.predict(X_test),model.predict_proba(X_test)[:,1],name)
    groups.to_csv(RESULTS/f'tuned_{slug}_error_groups.csv',index=False)
    cases.to_csv(RESULTS/f'tuned_{slug}_error_examples.csv',index=False)
    display(Markdown(f'**Tuned {name}: remaining high-error groups (n ≥ 200)**'))
    show_table(groups[groups.meets_200_minimum].head(3))
''')
code('''improvements=[]
for name in baselines:
    before=baseline_test[baseline_test.technique.eq(name)].iloc[0]
    after=tuned_test[tuned_test.technique.eq(name)].iloc[0]
    gain=after.f1-before.f1
    selection=selected[selected.technique.eq(name)].iloc[0]
    before_train=baseline_metrics[(baseline_metrics.technique.eq(name))&(baseline_metrics.split.eq('train'))].iloc[0]
    after_train=improved_metrics[(improved_metrics.technique.eq(name))&(improved_metrics.split.eq('train'))].iloc[0]
    improvements.append({'technique':name,'baseline_test_f1':before.f1,'tuned_test_f1':after.f1,
        'test_f1_change':gain,'baseline_recall':before.recall,'tuned_recall':after.recall,
        'baseline_accuracy':before.accuracy,'tuned_accuracy':after.accuracy})
    notes[f'{name}_improvement']=(f"For {name}, test F1 changed from {before.f1:.3f} to {after.f1:.3f} "
        f"({gain:+.3f}, or {gain*100:+.2f} percentage points). Recall changed from {before.recall:.3f} "
        f"to {after.recall:.3f}, precision from {before.precision:.3f} to {after.precision:.3f}, and accuracy "
        f"from {before.accuracy:.3f} to {after.accuracy:.3f}. Selected settings were {selection.best_parameters}; "
        f"their mean training-only validation F1 was {selection.mean_validation_f1:.3f}. "
        "Changing class weights changes the minority-class trade-off rather than adding information. "
        "For the tree, limiting depth also restricts memorization. A higher F1 can accompany lower accuracy. "
        f"The training-minus-test F1 gap changed from {before_train.f1-before.f1:+.3f} "
        f"to {after_train.f1-after.f1:+.3f}, which provides a direct check on overfitting.")
    display(Markdown(notes[f'{name}_improvement']))
improvement_table=pd.DataFrame(improvements)
improvement_table.to_csv(RESULTS/'improvement_summary.csv',index=False)
show_table(improvement_table)

# Technique recommendation is based on training CV; test provides reported supporting evidence only.
cv_winner=selected.sort_values(['mean_validation_f1','technique'],ascending=[False,True]).iloc[0]
chosen=tuned_test[tuned_test.technique.eq(cv_winner.technique)].iloc[0]
other=tuned_test[tuned_test.technique.ne(cv_winner.technique)].iloc[0]
notes['final_choice']=(f"I recommend {cv_winner.technique} for this limited comparison because it had the "
    f"highest training-only cross-validation F1 ({cv_winner.mean_validation_f1:.6f}), ahead by only "
    f"{selected.mean_validation_f1.max()-selected.mean_validation_f1.min():.6f}. This is effectively a near-tie, "
    "so the selection should be treated as provisional. On the held-out set "
    f"it achieved F1 {chosen.f1:.3f} versus {other.f1:.3f} for {other.technique}, with precision "
    f"{chosen.precision:.3f} and recall {chosen.recall:.3f}. It missed {chosen.fn:,} fatal/serious collisions "
    f"and raised {chosen.fp:,} false alarms; that is still too much error to treat it as an operational tool. "
    "The tuned logistic model has slightly higher held-out F1 and better precision/accuracy, while the "
    "tuned tree has higher recall and fewer missed severe collisions. If false alarms were costly, "
    "logistic would be the more attractive candidate for a further validation study. "
    f"The default-baseline F1 comparison favored {baseline_winner.technique}. "
    "The recommendation weighs the preselected minority-class criterion, the train/test gap and the limited "
    "predictors rather than accuracy alone. The test scores are point estimates from one split, so small "
    "differences are not evidence of statistically reliable superiority. More informative pre-outcome features "
    "and a future-year evaluation would be the next steps; further tuning on this test set would compromise "
    "its role as a final check.")
display(Markdown(notes['final_choice']))
''')
code('''# Save record-level predictions so verification can independently recompute every reported metric.
for split,ids,inputs,labels in [('train',train_ids,X_train,y_train),('test',test_ids,X_test,y_test)]:
    predictions=pd.DataFrame({'collision_id':frame.loc[ids,'collision_id'].to_numpy(),'actual':labels.to_numpy()})
    for version,models in [('baseline',baselines),('tuned',improved)]:
        for name,model in models.items():
            slug='logistic' if name=='Logistic Regression' else 'tree'
            predictions[f'{version}_{slug}_prediction']=model.predict(inputs)
            predictions[f'{version}_{slug}_probability']=model.predict_proba(inputs)[:,1]
    save_parquet(predictions,RESULTS/f'{split}_predictions.parquet')
assert len(baselines)==len(improved)==2
assert set(baselines)==set(improved)=={'Logistic Regression','Decision Tree'}
assert all(len(search.cv_results_['params'])==9 for search in searches.values())
assert all(search.n_splits_==5 for search in searches.values())
audit={'seed':SEED,'predictors':FEATURES,'target':'severe: fatal/serious=1; slight=0',
    'population':len(frame),'train_size':len(train_ids),'test_size':len(test_ids),
    'training_positive':int(y_train.sum()),'test_positive':int(y_test.sum()),'majority_reference_class':reference_class,
    'techniques':list(baselines),'candidates_per_model':9,'cv_folds':5,'selection_metric':'positive-class F1',
    'selection_uses_test':False,'recommended_technique':cv_winner.technique,
    'source_gold_manifest_sha256':hashlib.sha256((ROOT.parent/'assign2/gold_snapshot/manifest.json').read_bytes()).hexdigest(),
    'source_assignment2_commit':'9ebf54f','gold_integrity_violations':int(gold_checks.violations.sum())}
(RESULTS/'modeling_summary.json').write_text(json.dumps(audit,indent=2)+'\\n',encoding='utf-8')
(RESULTS/'interpretations.json').write_text(json.dumps(notes,indent=2,ensure_ascii=False)+'\\n',encoding='utf-8')
print('Completed: exactly two techniques, default baselines, training-only tuning, held-out evaluation and saved evidence.')
''')
md('''### External sources and AI acknowledgment

- Assignment 1: the cleaned Gold-layer road-collision schema and source dictionary.

- Assignment 2: the unchanged Gold Parquet exports and checksum manifest included in this repository.

- [scikit-learn documentation](https://scikit-learn.org/stable/): LogisticRegression,
  DecisionTreeClassifier, Pipeline, OneHotEncoder, GridSearchCV, StratifiedKFold and classification metrics.

- [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html): split first and
  fit preprocessing only within training data/folds.

I used OpenAI Codex for problem formulation, coding, debugging, chart construction and documentation support,
including help interpreting the model results. The numerical findings are generated from the executed code;
the submission includes split, preprocessing, metric and tuning checks. The Gold-loading and notebook-runner
approaches build on my earlier assignments. The original data is Department for Transport road safety open
data, attributed in the Assignment 1 source manifest and provided under the Open Government Licence v3.0.
''')

for index,cell in enumerate(cells):
    if cell.cell_type=='code': compile(cell.source,f'cell {index}','exec')
notebook=nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(notebook,ROOT/'road_safety_prediction.ipynb')
print('Wrote road_safety_prediction.ipynb')
