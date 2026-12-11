"""Read-only evaluation of frozen delivery predictions; no model fitting or selection."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

SEED=7832
B=500

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    return dict(n=len(y),positive=int(y.sum()),prevalence=float(y.mean()),mean_prediction=float(p.mean()),auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,average_precision=float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,brier=float(brier_score_loss(y,p)))

def cluster_bootstrap(f,b=B):
    rng=np.random.default_rng(SEED)
    groups=list(f.groupby('customer_unique_id',sort=True).indices.values())
    y=f.target.to_numpy(); p=f.probability.to_numpy(); results=[]
    for _ in range(b):
        ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        if len(np.unique(y[ix]))!=2: continue
        results.append([roc_auc_score(y[ix],p[ix]),average_precision_score(y[ix],p[ix]),brier_score_loss(y[ix],p[ix])])
    a=np.asarray(results)
    if not len(a): raise ValueError('No valid bootstrap replicates')
    return dict(requested=b,valid=len(a),customers=len(groups),intervals={k:[float(x) for x in np.quantile(a[:,i],[.025,.975])] for i,k in enumerate(['auroc','average_precision','brier'])})

def evaluate(f,b=B):
    assert f.order_id.is_unique and f.customer_unique_id.notna().all()
    assert set(f.target)=={0,1} and f.probability.between(0,1).all()
    f=f.reset_index(drop=True).copy(); f['month']=pd.to_datetime(f.purchased).dt.to_period('M').astype(str)
    segments=[]
    for col in ['month','customer_state']:
        for name,g in f.groupby(col,dropna=False):
            m=metrics(g.target,g.probability)
            # Small strata are reported but ranking metrics suppressed for stability.
            if min(m['positive'],m['n']-m['positive'])<20:
                m['auroc']=m['average_precision']=None
            segments.append(dict(group_type=col,group=str(name),**m))
    f['bin']=pd.qcut(f.probability,10,duplicates='drop')
    calibration=f.groupby('bin',observed=True).agg(n=('target','size'),observed=('target','mean'),predicted=('probability','mean')).reset_index()
    calibration['bin']=calibration['bin'].astype(str)
    # Descriptive capacity scenarios, not selected operational thresholds.
    ranked=f.sort_values(['probability','order_id'],ascending=[False,True]); capacity=[]
    for fraction in [.01,.05,.10,.20]:
        k=max(1,int(np.ceil(len(f)*fraction))); g=ranked.head(k); tp=int(g.target.sum())
        capacity.append(dict(fraction=fraction,flagged=k,late_flagged=tp,precision=tp/k,recall=tp/int(f.target.sum()),lift=(tp/k)/f.target.mean()))
    summary=dict(overall=metrics(f.target,f.probability),bootstrap=cluster_bootstrap(f,b),ece=float((calibration.n*(calibration.observed-calibration.predicted).abs()).sum()/len(f)),capacity=capacity,limitations=['Frozen predictions only; no tuning or recalibration.','Customer-cluster bootstrap assumes independent customers; does not quantify future temporal shifts or training uncertainty.','Small strata ranking metrics suppressed below 20 observations in either class.','Capacity scenarios are retrospective descriptions, not deployed thresholds or causal intervention effects.','Delivered-order conditional population; no claim of all-order coverage.'])
    return summary,pd.DataFrame(segments),calibration

def main():
    path=Path('reports/olist_delivery_holdout_predictions.csv'); f=pd.read_csv(path)
    summary,segments,calibration=evaluate(f)
    summary['predictions_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    Path('reports/olist_delivery_evaluation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    segments.to_csv('reports/olist_delivery_segments.csv',index=False)
    calibration.to_csv('reports/olist_delivery_calibration.csv',index=False)
    print(json.dumps(summary,indent=2)); print(segments.to_string(index=False)); print(calibration.to_string(index=False))
if __name__=='__main__': main()
