"""Point-in-time repeat purchase prediction. All timestamps are UTC."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import joblib
FEATURES=['recency','frequency','monetary','tenure']
def synthetic(seed=7832):
    rng=np.random.default_rng(seed); rows=[]
    for c in range(1800):
        rate=rng.gamma(1.8,0.025); start=rng.integers(0,180)
        for day in range(start,420):
            if rng.random()<rate*(1 if day<300 else .8):
                rows.append((str(c),f'{c}-{day}',pd.Timestamp('2024-01-01',tz='UTC')+pd.Timedelta(days=day),round(float(rng.lognormal(4.5,.6)),2)))
    return pd.DataFrame(rows,columns=['customer_id','order_id','timestamp','amount'])
def snapshot(df,cutoff,horizon=30):
    t=pd.Timestamp(cutoff,tz='UTC'); past=df[df.timestamp<t]; future=df[(df.timestamp>=t)&(df.timestamp<t+pd.Timedelta(days=horizon))]
    g=past.groupby('customer_id').agg(last=('timestamp','max'),first=('timestamp','min'),frequency=('order_id','nunique'),monetary=('amount','sum'))
    g['recency']=(t-g['last']).dt.total_seconds()/86400; g['tenure']=(t-g['first']).dt.total_seconds()/86400
    g['target']=g.index.isin(future.customer_id).astype(int); g['cutoff']=cutoff
    return g.reset_index()[['customer_id','cutoff',*FEATURES,'target']]
def metrics(y,p):
    return dict(n=len(y), prevalence=float(np.mean(y)),auroc=float(roc_auc_score(y,p)) if len(set(y))>1 else None,auprc=float(average_precision_score(y,p)) if len(set(y))>1 else None,brier=float(brier_score_loss(y,p)))
def run(df,cfg,out,tracking=False):
    df=df.copy(); df['timestamp']=pd.to_datetime(df.timestamp,utc=True,errors='raise'); df['amount']=pd.to_numeric(df.amount,errors='raise')
    if df[['customer_id','order_id','timestamp','amount']].isna().any().any() or df.order_id.duplicated().any() or (~np.isfinite(df.amount)).any() or (df.amount<0).any(): raise ValueError('Invalid order-level data')
    dates=[*cfg['train'],cfg['validation'],cfg['test']]; ts=pd.to_datetime(dates,utc=True); h=pd.Timedelta(days=cfg['horizon'])
    if any(b-a<h for a,b in zip(ts,ts[1:])): raise ValueError('Label windows must not overlap')
    if df.timestamp.max()<ts[-1]+h: raise ValueError('Incomplete final label window: verify observation coverage')
    train=pd.concat([snapshot(df,d,cfg['horizon']) for d in cfg['train']]); val=snapshot(df,cfg['validation'],cfg['horizon']); test=snapshot(df,cfg['test'],cfg['horizon'])
    seed=cfg['seed']; models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed)), 'rf':RandomForestClassifier(n_estimators=100,min_samples_leaf=10,random_state=seed,n_jobs=1), 'boosting':HistGradientBoostingClassifier(max_iter=100,random_state=seed)}
    scores={}
    for name,m in models.items():
        m.fit(train[FEATURES],train.target); scores[name]=metrics(val.target,m.predict_proba(val[FEATURES])[:,1])
    winner=max(scores,key=lambda k:scores[k]['auroc']); model=models[winner]; dev=pd.concat([train,val]); model.fit(dev[FEATURES],dev.target); p=model.predict_proba(test[FEATURES])[:,1]
    segments={}
    for name,mask in {'one_prior_order':test.frequency==1,'repeat_customer':test.frequency>1,'recent':test.recency<=30,'inactive':test.recency>30}.items():
        if mask.any(): segments[name]=metrics(test.target[mask],p[mask])
    report={'selected':winner,'validation':scores,'holdout':metrics(test.target,p),'segments':segments,'feature_mean_shift':{f:float((test[f].mean()-dev[f].mean())/max(dev[f].std(),1e-9)) for f in FEATURES},'config':cfg}
    out=Path(out); out.mkdir(parents=True,exist_ok=True); joblib.dump({'model':model,'features':FEATURES,'horizon':cfg['horizon']},out/'model.joblib'); (out/'metrics.json').write_text(json.dumps(report,indent=2));
    if tracking:
        import mlflow
        mlflow.set_experiment('trace-commerce')
        with mlflow.start_run():
            mlflow.log_params({'selected':winner,'seed':seed,'horizon':cfg['horizon']}); mlflow.log_metrics({k:v for k,v in report['holdout'].items() if v is not None}); mlflow.log_artifacts(str(out))
    return report
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--csv'); a.add_argument('--config',default='config.json'); a.add_argument('--out',default='artifacts'); a.add_argument('--mlflow',action='store_true'); args=a.parse_args(); cfg=json.loads(Path(args.config).read_text()); df=pd.read_csv(args.csv) if args.csv else synthetic(cfg['seed']); print(json.dumps(run(df,cfg,args.out,args.mlflow),indent=2))
