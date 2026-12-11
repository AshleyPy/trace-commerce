"""Fixed baseline benchmark; validation selection followed by one holdout evaluation."""
from pathlib import Path
import json, hashlib, time, platform
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

SEED=7832
FEATURES=['purchase_hour','purchase_weekday','purchase_month','promised_days','customer_state','prior_orders','days_since_prior_order']
NUM=[x for x in FEATURES if x!='customer_state']
DATA=Path('data/processed/olist_delivery_features.csv')

def models():
    def prep():
        return ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),NUM),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),['customer_state'])],sparse_threshold=0)
    return {name:Pipeline([('features',prep()),('model',model)]) for name,model in {
        'logistic':LogisticRegression(max_iter=1000,random_state=SEED),
        'random_forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=20,max_features='sqrt',random_state=SEED,n_jobs=2),
        'hist_gradient_boosting':HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=SEED)
    }.items()}

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    both=len(np.unique(y))==2
    return {'n':len(y),'positive':int(y.sum()),'prevalence':float(y.mean()),'mean_prediction':float(p.mean()),'auroc':float(roc_auc_score(y,p)) if both else None,'auprc':float(average_precision_score(y,p)) if both else None,'brier':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,p,labels=[0,1]))}

def benchmark(f):
    assert f.order_id.is_unique
    assert set(f.split)=={'train','validation','test'}
    assert set(f.target)=={0,1}
    parts={s:f.loc[f.split.eq(s)].copy() for s in ['train','validation','test']}
    for s,g in parts.items():
        assert g.target.nunique()==2, s
    for a,b in [('train','validation'),('validation','test')]:
        assert pd.to_datetime(parts[a].purchased).max()<pd.to_datetime(parts[b].purchased).min()
        assert pd.to_datetime(parts[a].delivered).max()<pd.to_datetime(parts[b].purchased).min()
    train,val,test=[parts[s] for s in ['train','validation','test']]
    candidates=models(); scores={}
    for name,m in candidates.items():
        start=time.perf_counter(); m.fit(train[FEATURES],train.target)
        scores[name]=metrics(val.target,m.predict_proba(val[FEATURES])[:,1]); scores[name]['fit_seconds']=time.perf_counter()-start
        print(name, scores[name],flush=True)
    selected=max(scores,key=lambda k:scores[k]['auprc'])
    # Keep fitted training-only model frozen; no holdout-driven updates or threshold tuning.
    model=candidates[selected]; p=model.predict_proba(test[FEATURES])[:,1]
    baseline=np.full(len(test),train.target.mean())
    predictions=test[['order_id','customer_unique_id','purchased','customer_state','target']].copy(); predictions['probability']=p
    report={'selected':selected,'selection_metric':'validation average precision','validation':scores,'validation_constant_baseline':metrics(val.target,np.full(len(val),train.target.mean())),'holdout':metrics(test.target,p),'holdout_constant_baseline':metrics(test.target,baseline),'features':FEATURES,'seed':SEED,'python':platform.python_version(),'sklearn':sklearn.__version__,'limitations':['Fixed baseline configurations, no hyperparameter tuning.','Model frozen after training; validation used for selection only.','Delivered-order conditional target and retrospective boundary exclusions limit applicability.','Holdout prevalence was previously inspected for feasibility; no performance-driven model selection permitted.','Customers may recur across partitions; uncertainty requires customer-aware analysis.']}
    return report,model,predictions

def main():
    f=pd.read_csv(DATA)
    report,model,predictions=benchmark(f)
    report['data_sha256']=hashlib.sha256(DATA.read_bytes()).hexdigest()
    Path('reports').mkdir(exist_ok=True); Path('artifacts').mkdir(exist_ok=True)
    Path('reports/olist_delivery_benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    predictions.to_csv('reports/olist_delivery_holdout_predictions.csv',index=False)
    joblib.dump({'model':model,'features':FEATURES,'target':'late_delivery','report':report},'artifacts/olist_delivery_model.joblib')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
