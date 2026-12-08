"""Data access, reproducible evaluation and plots for the two Part 3 classifiers."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'data/matplotlib'))
import json
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parent
SEED = 42
FEATURES = ['road_type','speed_label','area_type','police_force','month','weekday']
LABELS = ['Slight (0)','Fatal/serious (1)']
COLOR = {'Logistic Regression':'#176b87','Decision Tree':'#b06a11','reference':'#65717c'}
SQL = '''SELECT f.collision_id, d.full_date,
    r.road_type, r.speed_label, l.area_type, l.police_force,
    strftime(d.full_date,'%m') AS month, strftime(d.full_date,'%w') AS weekday,
    CASE WHEN f.severity_key IN (1,2) THEN 1 ELSE 0 END AS severe
FROM gold.fact_collision f
JOIN gold.dim_date d USING (date_key)
JOIN gold.dim_road r USING (road_key)
JOIN gold.dim_location l USING (location_key)
WHERE d.year=2024 ORDER BY f.collision_id'''


def load_data():
    sys.path.insert(0,str(ROOT.parent/'02-analytics'))
    from gold_data import open_gold, validate_gold
    con,manifest = open_gold()
    try:
        checks=validate_gold(con)
        frame=con.execute(SQL).df()
    finally:
        con.close()
    assert len(frame)==100927 and frame.collision_id.is_unique
    assert not frame[FEATURES+['severe']].isna().any().any()
    assert set(frame.severe)=={0,1} and int(frame.severe.sum())==25069
    return frame,checks,manifest


def make_pipeline(estimator):
    # Every predictor is categorical, including calendar labels; no scaling is needed.
    encoder=ColumnTransformer([('categories',OneHotEncoder(handle_unknown='ignore'),FEATURES)],remainder='drop')
    return Pipeline([('preprocess',encoder),('model',estimator)])


def fit_checked(estimator,X,y):
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning)
        estimator.fit(X,y)
    convergence=[str(item.message) for item in captured if issubclass(item.category,ConvergenceWarning)]
    if convergence:
        raise RuntimeError('Logistic optimization did not converge: '+'; '.join(convergence))
    return estimator


def metrics(y,prediction):
    tn,fp,fn,tp=confusion_matrix(y,prediction,labels=[0,1]).ravel()
    return {'accuracy':accuracy_score(y,prediction),'precision':precision_score(y,prediction,zero_division=0),
            'recall':recall_score(y,prediction,zero_division=0),'f1':f1_score(y,prediction,zero_division=0),
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}


def evaluate(estimator,X_train,y_train,X_test,y_test,technique,version):
    return pd.DataFrame([{'technique':technique,'version':version,'split':split,**metrics(y,estimator.predict(X))}
                        for split,X,y in [('train',X_train,y_train),('test',X_test,y_test)]])


def interpretation(estimator,technique):
    names=estimator.named_steps['preprocess'].get_feature_names_out()
    model=estimator.named_steps['model']
    if technique=='Logistic Regression':
        result=pd.DataFrame({'encoded_feature':names,'coefficient':model.coef_[0]})
        result['odds_multiplier']=np.exp(result.coefficient)
        result=result.sort_values('coefficient',ascending=False)
    else:
        result=pd.DataFrame({'encoded_feature':names,'impurity_importance':model.feature_importances_})
        result=result.sort_values('impurity_importance',ascending=False)
    return result.reset_index(drop=True)


def cv_table(search):
    result=pd.DataFrame(search.cv_results_)
    result['parameters']=result['params'].map(lambda p:json.dumps(p,sort_keys=True))
    result=result[['rank_test_score','parameters','mean_train_score','mean_test_score','std_test_score']]
    return result.sort_values(['rank_test_score','parameters']).reset_index(drop=True)


def confusion_plot(y,models,X,title):
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,(technique,estimator) in zip(axes,models.items()):
        matrix=confusion_matrix(y,estimator.predict(X),labels=[0,1])
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=len(y))
        for row in range(2):
            for col in range(2):
                ax.text(col,row,f'{matrix[row,col]:,}',ha='center',va='center',fontsize=13,
                        color='white' if matrix[row,col]>len(y)*.5 else '#172d3b')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=LABELS,yticklabels=LABELS,
               xlabel='Predicted class',ylabel='Actual class',title=technique)
    fig.suptitle(title,fontsize=15)
    return fig


def comparison_plot(table,title,reference_f1):
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    names=['accuracy','precision','recall','f1']
    x=np.arange(4)
    for index,row in enumerate(table.itertuples()):
        values=[getattr(row,name) for name in names]
        bars=ax.bar(x+(index-.5)*.34,values,width=.34,color=COLOR[row.technique],label=row.technique)
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=['Accuracy','Precision','Recall','F1 (positive class)'],ylim=(0,1.05),
           ylabel='Test score (0–1)',title=title)
    ax.text(.01,-.19,f'Majority-class reference: F1 = {reference_f1:.3f}; positive class = fatal/serious',
            transform=ax.transAxes,fontsize=9)
    ax.legend(frameon=False,loc='upper right')
    return fig


def cv_plot(table,technique):
    fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
    # Candidate numbering maps to the complete, labeled parameter table.
    x=np.arange(1,len(table)+1)
    ax.plot(x,table.mean_train_score,'o--',color='#65717c',label='Mean training F1')
    ax.errorbar(x,table.mean_test_score,yerr=table.std_test_score,fmt='o-',
                color=COLOR[technique],capsize=4,label='Mean validation F1 ± fold SD')
    ax.set(xticks=x,xlabel='Candidate (rows 1–9 in the sorted parameter table)',ylabel='F1 (fatal/serious)',
           ylim=(0,1),title=f'{technique}: training-only five-fold grid search')
    ax.legend(frameon=False)
    ax.grid(axis='y',alpha=.18)
    return fig


def error_summary(frame,ids,y,predictions,probabilities,technique):
    cases=frame.loc[ids,['collision_id','road_type','speed_label','area_type','police_force','month','weekday']].copy()
    cases['actual']=np.asarray(y)
    cases['predicted']=predictions
    cases['probability_severe']=probabilities
    cases['error']=cases.actual.ne(cases.predicted)
    cases['false_negative']=cases.actual.eq(1)&cases.predicted.eq(0)
    cases['false_positive']=cases.actual.eq(0)&cases.predicted.eq(1)
    cases['wrong_class_confidence']=np.where(cases.predicted.eq(1),probabilities,1-probabilities)
    groups=cases.groupby(['road_type','area_type'],dropna=False).agg(
        collisions=('collision_id','size'),errors=('error','sum'),
        false_negatives=('false_negative','sum'),false_positives=('false_positive','sum')).reset_index()
    groups['error_rate']=groups.errors/groups.collisions
    groups['technique']=technique
    groups['meets_200_minimum']=groups.collisions.ge(200)
    groups=groups.sort_values(['error_rate','collisions','road_type','area_type'],ascending=[False,False,True,True])
    worst=cases[cases.error].sort_values(['wrong_class_confidence','collision_id'],ascending=[False,True]).head(8)
    return groups.reset_index(drop=True),worst.reset_index(drop=True)


def save_parquet(frame,path):
    import duckdb
    con=duckdb.connect()
    try:
        con.register('data_input',frame)
        con.execute(f"COPY data_input TO '{Path(path).as_posix()}' (FORMAT PARQUET,COMPRESSION ZSTD)")
    finally:
        con.close()
