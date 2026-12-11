"""Retrospective monthly monitoring; no fitting or recalibration."""
from pathlib import Path
import hashlib
import json
import math
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

FEATURES = ['purchase_hour','purchase_weekday','purchase_month','promised_days','customer_state','prior_orders','days_since_prior_order']
EXPECTED_HASH = '53977110d01464fe46103020094ccc7d11a23b1a897524c1da9ea74c8a02eccb'


def psi(ref, cur):
    a = np.asarray(pd.Series(ref).dropna(), dtype=float)
    b = np.asarray(pd.Series(cur).dropna(), dtype=float)
    if not len(a) or not len(b):
        return np.nan
    cuts = np.unique(np.quantile(a, np.arange(0.1, 1, 0.1)))
    edges = np.r_[-np.inf, cuts, np.inf]
    p = np.histogram(a, edges)[0] + 0.5
    q = np.histogram(b, edges)[0] + 0.5
    p, q = p/p.sum(), q/q.sum()
    return float(np.sum((q-p)*np.log(q/p)))


def js(ref, cur):
    a = pd.Series(ref).astype('string').fillna('<missing>').value_counts(normalize=True)
    b = pd.Series(cur).astype('string').fillna('<missing>').value_counts(normalize=True)
    a,b = a.align(b, join='outer', fill_value=0)
    return float(jensenshannon(a,b,base=2)**2)


def ece(y,p):
    bins = np.minimum((p*10).astype(int),9)
    return float(sum(np.mean(bins==i)*abs(y[bins==i].mean()-p[bins==i].mean()) for i in range(10) if np.any(bins==i)))


def metrics(frame):
    y=frame.target.to_numpy(); p=frame.probability.to_numpy(); n=len(y)
    events=int(y.sum()); adequate=min(events,n-events)>=30
    # Fractional credit at a tied capacity boundary avoids arbitrary row ordering.
    k=math.ceil(n*.1); cutoff=np.sort(p)[-k]; above=p>cutoff; tied=p==cutoff
    hits=float(y[above].sum()+(k-above.sum())/tied.sum()*y[tied].sum())
    prevalence=float(y.mean())
    return dict(n=n,events=events,prevalence=prevalence,mean_probability=float(p.mean()),
        auroc=float(roc_auc_score(y,p)) if adequate else np.nan,
        auprc=float(average_precision_score(y,p)) if adequate else np.nan,
        brier=float(brier_score_loss(y,p)),ece=ece(y,p),
        calibration_gap=float(p.mean()-prevalence),capacity=k,
        recall_at_10pct=hits/events if adequate else np.nan,
        lift_at_10pct=hits/k/prevalence if adequate else np.nan,
        event_support_adequate=adequate)


def main():
    path=Path('artifacts/olist_delivery_model.joblib')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=EXPECTED_HASH: raise ValueError('Unexpected model fingerprint; verify provenance before loading')
    bundle=joblib.load(path)  # only load the trusted locally generated artefact
    if list(bundle['features'])!=FEATURES: raise ValueError('Feature contract mismatch')
    f=pd.read_csv('data/processed/olist_delivery_features.csv')
    h=pd.read_csv('reports/olist_delivery_holdout_predictions.csv')
    ref=f.loc[f.split.eq('validation')].copy(); test=f.loc[f.split.eq('test')].copy()
    if len(ref)!=14842 or len(test)!=20914 or len(h)!=len(test): raise ValueError('Unexpected partition size')
    if not f.order_id.is_unique or not h.order_id.is_unique or set(test.order_id)!=set(h.order_id): raise ValueError('Order identity mismatch')
    h=h.set_index('order_id').loc[test.order_id].reset_index()
    for c in ['target','customer_unique_id','purchased','customer_state']:
        if not np.array_equal(test[c].to_numpy(),h[c].to_numpy()): raise ValueError('Saved prediction metadata mismatch: '+c)
    ref['probability']=bundle['model'].predict_proba(ref[FEATURES])[:,1]
    test['probability']=h.probability.to_numpy()
    check=bundle['model'].predict_proba(test[FEATURES])[:,1]
    if not np.allclose(check,test.probability,rtol=1e-10,atol=1e-12): raise ValueError('Saved probabilities do not match frozen model')
    for d in [ref,test]:
        if not d.target.isin([0,1]).all() or not d.probability.between(0,1).all(): raise ValueError('Invalid target or probability')
    test['month']=pd.to_datetime(test.purchased).dt.to_period('M').astype(str)
    baseline=metrics(ref); rows=[]; drift=[]
    for month,cur in test.groupby('month',sort=True):
        m=metrics(cur); m['month']=month
        flags=[]
        for c in FEATURES+['probability']:
            a,b=ref[c],cur[c]; missing_delta=float(b.isna().mean()-a.isna().mean())
            if c in ['customer_state','purchase_hour','purchase_weekday','purchase_month']:
                method='JS_divergence_base2'; value=js(a,b); ks=np.nan; threshold=.10
            else:
                method='PSI'; value=psi(a,b); threshold=.25
                ks=float(ks_2samp(a.dropna(),b.dropna()).statistic) if a.notna().any() and b.notna().any() else np.nan
            alert=bool((np.isfinite(value) and value>=threshold) or abs(missing_delta)>=.05)
            seasonal=c=='purchase_month'
            if alert and not seasonal: flags.append(c+' drift')
            drift.append(dict(month=month,feature=c,method=method,value=value,threshold=threshold,ks_statistic=ks,reference_missing=float(a.isna().mean()),current_missing=float(b.isna().mean()),missing_delta=missing_delta,alert=alert,expected_calendar_shift=seasonal))
        if m['event_support_adequate']:
            if baseline['auroc']-m['auroc']>=.05: flags.append('AUROC decline')
        else: flags.append('Insufficient event support')
        if abs(m['calibration_gap'])>=.03:
            flags.append('Calibration gap' if m['event_support_adequate'] else 'Calibration gap (limited event support)')
        m['auroc_delta']=m['auroc']-baseline['auroc']; m['alerts']='; '.join(flags); m['status']='INVESTIGATE' if flags else 'NO HEURISTIC ALERT'
        rows.append(m)
    out=Path('reports'); out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'olist_monitoring_monthly.csv',index=False)
    pd.DataFrame(drift).to_csv(out/'olist_monitoring_drift.csv',index=False)
    meta=dict(model_sha256=digest,reference=baseline,reference_partition='validation',reference_calibration_alert=abs(baseline['calibration_gap'])>=.03,monitoring_partition='test',retrained=False,recalibrated=False,thresholds=dict(psi=.25,js_divergence=.10,missingness_absolute=.05,auroc_decline=.05,calibration_gap=.03,min_events_and_nonevents=30),limitations=['Retrospective, delivered-order conditional population; not live monitoring.','Outcomes assessed after observation; no simulation of real-time label availability.','Validation selected the model; reference performance may be optimistic.','Thresholds illustrative, not calibrated or prospective; no automatic retraining.','Purchase month shift expected by design and excluded from alert decision.','No uncertainty intervals; customers can recur.','AP and Brier depend on prevalence; compare with prevalence and constant-risk baseline.'])
    (out/'olist_monitoring_metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    print(pd.DataFrame(rows)[['month','n','events','prevalence','auroc','auprc','brier','ece','status','alerts']].to_string(index=False))
    print('\nMonitoring reports written; no model fitting performed.')

if __name__=='__main__':
    main()
