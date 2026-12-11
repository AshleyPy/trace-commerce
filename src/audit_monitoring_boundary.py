"""Audit historical eligibility; no changes to partitions or model."""
from pathlib import Path
import pandas as pd


def main():
    raw = pd.read_csv('data/raw/olist_orders_dataset.csv')
    p = pd.to_datetime(raw.order_purchase_timestamp, errors='coerce')
    d = pd.to_datetime(raw.order_delivered_customer_date, errors='coerce')
    e = pd.to_datetime(raw.order_estimated_delivery_date, errors='coerce')
    eligible = raw.order_status.eq('delivered') & d.notna() & e.notna() & d.ge(p) & e.dt.normalize().ge(p.dt.normalize())
    period = p.ge('2018-04-01') & p.lt('2018-08-01')
    boundary = pd.Timestamp('2018-08-01')
    f = pd.DataFrame({'month': p.dt.to_period('M').astype(str), 'late': d.dt.normalize().gt(e.dt.normalize()), 'retained': d.lt(boundary) & e.lt(boundary), 'promised_days': (e.dt.normalize()-p.dt.normalize()).dt.days, 'delivery_days': (d-p).dt.total_seconds()/86400})
    f = f.loc[eligible & period]
    rows = []
    for month, g in f.groupby('month'):
        kept = g[g.retained]; excluded = g[~g.retained]
        rows.append(dict(month=month, eligible_delivered=len(g), retained=len(kept), excluded=len(excluded), retained_fraction=len(kept)/len(g), retained_late_rate=kept.late.mean(), excluded_late_rate=excluded.late.mean(), all_delivered_late_rate=g.late.mean(), retained_median_promised_days=kept.promised_days.median(), excluded_median_promised_days=excluded.promised_days.median(), retained_median_delivery_days=kept.delivery_days.median(), excluded_median_delivery_days=excluded.delivery_days.median()))
    result=pd.DataFrame(rows)
    Path('reports').mkdir(exist_ok=True)
    result.to_csv('reports/olist_monitoring_boundary_audit.csv',index=False)
    print(result.to_string(index=False))
    print('\nRetrospective selection audit only; excluded outcomes are not available at the original cutoff. No model fitting or evaluation partition changes.')

if __name__=='__main__':
    main()
