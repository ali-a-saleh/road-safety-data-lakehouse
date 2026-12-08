"""Independently verify saved predictions, split, metrics, CV selection and notebook evidence."""
from pathlib import Path
import ast
import hashlib
import json
import re
import duckdb
import nbformat
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, ParameterGrid
from sklearn.linear_model import LogisticRegression
from modeling import ROOT, FEATURES, SEED, load_data, make_pipeline


def manual_metrics(actual,predicted):
    a=np.asarray(actual); p=np.asarray(predicted)
    tn=int(((a==0)&(p==0)).sum()); fp=int(((a==0)&(p==1)).sum())
    fn=int(((a==1)&(p==0)).sum()); tp=int(((a==1)&(p==1)).sum())
    return {'tn':tn,'fp':fp,'fn':fn,'tp':tp,'accuracy':(tn+tp)/len(a),
            'precision':tp/(tp+fp) if tp+fp else 0,
            'recall':tp/(tp+fn) if tp+fn else 0,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}


def main():
    results=ROOT/'results'
    notebook=nbformat.read(ROOT/'road_safety_prediction.ipynb',as_version=4)
    code_cells=[cell for cell in notebook.cells if cell.cell_type=='code']
    assert all(cell.execution_count is not None for cell in code_cells)
    assert [cell.execution_count for cell in code_cells]==list(range(1,len(code_cells)+1))
    assert not any(out.output_type=='error' for cell in code_cells for out in cell.outputs)
    stderr='\n'.join(out.text for cell in code_cells for out in cell.outputs if out.output_type=='stream' and out.name=='stderr')
    assert 'ConvergenceWarning' not in stderr,stderr
    headings=[line for cell in notebook.cells if cell.cell_type=='markdown'
              for line in cell.source.splitlines() if line.startswith('## Step ')]
    assert len(headings)==6 and all(heading.startswith(f'## Step {i}.') for i,heading in enumerate(headings,1))
    assert notebook.cells[-1].cell_type=='markdown' and 'AI acknowledgment' in notebook.cells[-1].source
    picture_count=sum('image/png' in out.get('data',{}) for cell in code_cells for out in cell.outputs)
    assert picture_count==7,picture_count

    frame,checks,manifest=load_data()
    summary=json.loads((results/'modeling_summary.json').read_text())
    plan=json.loads((results/'search_plan.json').read_text())
    assert summary['predictors']==plan['features']==FEATURES
    assert summary['techniques']==['Logistic Regression','Decision Tree']
    assert summary['selection_uses_test'] is False
    assert summary['seed']==42 and plan['cv_folds']==5
    assert hashlib.sha256((ROOT.parent/'02-analytics/gold_snapshot/manifest.json').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==summary['source_gold_manifest_sha256']
    excluded={'severe','severity_key','fatal_or_serious','casualty_count','vehicle_count','collision_id','load_id','load_date'}
    assert not excluded.intersection(FEATURES)
    train_ids,test_ids=train_test_split(frame.index,test_size=.2,random_state=SEED,stratify=frame.severe)
    assert len(train_ids)==80741 and len(test_ids)==20186 and set(train_ids).isdisjoint(test_ids)
    con=duckdb.connect()
    try:
        split=con.execute(f"SELECT * FROM read_parquet('{(results/'split_assignments.parquet').as_posix()}')").df()
        assert split.collision_id.is_unique and set(split.collision_id)==set(frame.collision_id)
        assert set(split[split.split.eq('train')].collision_id)==set(frame.loc[train_ids,'collision_id'])
        assert set(split[split.split.eq('test')].collision_id)==set(frame.loc[test_ids,'collision_id'])
        all_metrics=pd.read_csv(results/'all_metrics.csv')
        assert len(all_metrics)==8
        metric_checks=0
        for name,ids in [('train',train_ids),('test',test_ids)]:
            predictions=con.execute(f"SELECT * FROM read_parquet('{(results/f'{name}_predictions.parquet').as_posix()}')").df()
            assert predictions.collision_id.tolist()==frame.loc[ids,'collision_id'].tolist()
            assert predictions.actual.tolist()==frame.loc[ids,'severe'].tolist()
            for version in ['baseline','tuned']:
                for technique,slug in [('Logistic Regression','logistic'),('Decision Tree','tree')]:
                    pred=predictions[f'{version}_{slug}_prediction']
                    probability=predictions[f'{version}_{slug}_probability']
                    assert set(pred).issubset({0,1}) and probability.between(0,1).all()
                    np.testing.assert_array_equal(pred,probability.gt(.5).astype(int))
                    expected=manual_metrics(predictions.actual,pred)
                    rows=all_metrics[(all_metrics.split.eq(name))&(all_metrics.version.eq(version))&(all_metrics.technique.eq(technique))]
                    assert len(rows)==1
                    for metric,value in expected.items():
                        np.testing.assert_allclose(rows.iloc[0][metric],value,rtol=1e-11,atol=1e-12)
                        metric_checks+=1
            if name=='test':
                test_predictions=predictions
        reference=pd.read_csv(results/'reference_metrics.csv')
        majority=int(frame.loc[train_ids,'severe'].mode().iloc[0])
        assert majority==summary['majority_reference_class']==0
        for name,ids in [('train',train_ids),('test',test_ids)]:
            expected=manual_metrics(frame.loc[ids,'severe'],np.full(len(ids),majority))
            for metric,value in expected.items():
                np.testing.assert_allclose(reference[reference.split.eq(name)].iloc[0][metric],value)
    finally:
        con.close()
    balance=pd.read_csv(results/'split_balance.csv')
    assert balance.rows.tolist()==[len(train_ids),len(test_ids)]
    assert balance.fatal_serious_1.tolist()==[20055,5014]
    encoder_audit=pd.read_csv(results/'encoder_audit.csv')
    assert encoder_audit.feature.tolist()==FEATURES
    assert encoder_audit.training_categories.tolist()==[frame.loc[train_ids,column].nunique() for column in FEATURES]

    # The default estimators are instantiated with only random_state; no hidden balancing or tuning.
    model_calls=[]
    for cell in code_cells:
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ['LogisticRegression','DecisionTreeClassifier']:
                model_calls.append((node.func.id,{keyword.arg for keyword in node.keywords}))
    assert sorted(model_calls)==[('DecisionTreeClassifier',{'random_state'}),('LogisticRegression',{'random_state'})]
    assert 'GridSearchCV' in ''.join(cell.source for cell in code_cells)
    assert 'fit_checked(search,X_train,y_train)' in ''.join(cell.source for cell in code_cells)
    assert 'fit_checked(search,X_test' not in ''.join(cell.source for cell in code_cells)
    fold_count=0
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    for train_fold,validation_fold in cv.split(frame.loc[train_ids,FEATURES],frame.loc[train_ids,'severe']):
        assert not set(train_fold).intersection(validation_fold)
        assert not set(np.asarray(train_ids)[validation_fold]).intersection(test_ids)
        assert set(frame.loc[np.asarray(train_ids)[validation_fold],'severe'])=={0,1}
        fold_count+=1
    selected=pd.read_csv(results/'selected_settings.csv')
    for technique,slug in [('Logistic Regression','logistic'),('Decision Tree','tree')]:
        table=pd.read_csv(results/f'{slug}_cv_results.csv')
        assert len(table)==9 and table.mean_test_score.between(0,1).all()
        assert table.mean_train_score.between(0,1).all() and table.std_test_score.ge(0).all()
        selected_row=selected[selected.technique.eq(technique)].iloc[0]
        np.testing.assert_allclose(selected_row.mean_validation_f1,table.mean_test_score.max())
        best=table[table.parameters.eq(selected_row.best_parameters)]
        assert len(best)==1 and best.iloc[0].rank_test_score==1
        assert {row for row in table.parameters}=={json.dumps(p,sort_keys=True) for p in ParameterGrid(plan['grids'][technique])}
        assert selected_row.candidates==9 and selected_row.folds==5
    recommendation=selected.sort_values(['mean_validation_f1','technique'],ascending=[False,True]).iloc[0].technique
    assert recommendation==summary['recommended_technique']

    # Check saved subgroup errors directly from test predictions and Gold attributes.
    error_checks=0
    context=frame.set_index('collision_id')
    for version in ['baseline','tuned']:
        for technique,slug in [('Logistic Regression','logistic'),('Decision Tree','tree')]:
            records=test_predictions.set_index('collision_id').join(context[['road_type','area_type']])
            pred=records[f'{version}_{slug}_prediction']
            records['wrong']=records.actual.ne(pred)
            records['fn']=records.actual.eq(1)&pred.eq(0)
            records['fp']=records.actual.eq(0)&pred.eq(1)
            expected=records.groupby(['road_type','area_type']).agg(collisions=('actual','size'),
                errors=('wrong','sum'),false_negatives=('fn','sum'),false_positives=('fp','sum'))
            actual=pd.read_csv(results/f'{version}_{slug}_error_groups.csv').set_index(['road_type','area_type'])
            for key in expected.index:
                for metric in ['collisions','errors','false_negatives','false_positives']:
                    assert actual.loc[key,metric]==expected.loc[key,metric]
                np.testing.assert_allclose(actual.loc[key,'error_rate'],expected.loc[key,'errors']/expected.loc[key,'collisions'])
                error_checks+=1
    for file in ['baseline_logistic_coefficients.csv','tuned_logistic_interpretation.csv']:
        coefficients=pd.read_csv(results/file)
        np.testing.assert_allclose(coefficients.odds_multiplier,np.exp(coefficients.coefficient))
    for file in ['baseline_tree_importances.csv','tuned_tree_interpretation.csv']:
        importance=pd.read_csv(results/file)
        np.testing.assert_allclose(importance.impurity_importance.sum(),1)

    # Isolated regression check: an unseen category is never learned from test records.
    small=pd.DataFrame({column:['a','b']*6 for column in FEATURES})
    labels=np.array([0,1]*6)
    pipeline=make_pipeline(LogisticRegression(random_state=42)).fit(small,labels)
    unseen=pd.DataFrame({column:['new_test_only'] for column in FEATURES})
    categories_before=[values.copy() for values in pipeline.named_steps['preprocess'].named_transformers_['categories'].categories_]
    assert len(pipeline.predict(unseen))==1
    categories_after=pipeline.named_steps['preprocess'].named_transformers_['categories'].categories_
    assert all(np.array_equal(a,b) and 'new_test_only' not in b for a,b in zip(categories_before,categories_after))
    figure_names=['baseline_confusion','baseline_comparison','logistic_grid_search','tree_grid_search',
                  'tuned_confusion','tuned_comparison','before_after']
    assert all((ROOT/f'figures/{name}.png').stat().st_size>10000 for name in figure_names)
    for directory in [ROOT,results]:
        for path in directory.iterdir():
            if path.is_file() and path.suffix in {'.py','.md','.ipynb','.json','.csv'}:
                assert not re.search(r'[A-Za-z]:[\\/]+Users[\\/]+',path.read_text(encoding='utf-8')),path.name
    report={'executed_code_cells':len(code_cells),'execution_errors':0,'required_step_headings':6,
        'predictive_techniques':2,'saved_chart_outputs':picture_count,'train_rows':len(train_ids),
        'test_rows':len(test_ids),'same_split_and_features':True,'baseline_defaults_verified':True,
        'majority_reference_verified':True,'manual_metric_checks':metric_checks,
        'independent_error_subgroups_checked':error_checks,'training_only_cv_folds':fold_count,
        'candidates_per_model':9,'cv_best_settings_verified':True,'test_not_used_for_tuning':True,
        'unseen_category_isolation_passed':True,'gold_integrity_violations':int(checks.violations.sum()),
        'recommended_technique':recommendation,
        'notebook_sha256':hashlib.sha256((ROOT/'road_safety_prediction.ipynb').read_bytes()).hexdigest()}
    (results/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
