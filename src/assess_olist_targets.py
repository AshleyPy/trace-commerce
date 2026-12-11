"""Descriptive target feasibility audit; no model training.
Run from project root: python -m src.assess_olist_targets
"""
from pathlib import Path
import json
import pandas as pd

RAW = Path('data/raw')
REPORTS = Path('reports')
# Conservative administrative cutoff: before the sparse final purchase months.
CUTOFF = pd.Timestamp('2018-08-01')

def assess(orders, customers, reviews):
    o = orders.merge(customers[['customer_id','customer_unique_id','customer_state']], on='customer_id', validate='one_to_one')
    for col in ['order_purchase_timestamp','order_delivered_customer_date','order_estimated_delivery_date']:
        o[col] = pd.to_datetime(o[col], errors='coerce')
    purchase = o.order_purchase_timestamp
    delivered = o.order_delivered_customer_date
    due = o.order_estimated_delivery_date
    # Dates are day-level promises; delivery on the promised calendar day is on time.
    eligible = (o.order_status.eq('delivered') & purchase.notna() & delivered.notna() & due.notna() & (delivered >= purchase) & (due.dt.normalize() >= purchase.dt.normalize()) & (delivered < CUTOFF) & (due < CUTOFF))
    late = o.loc[eligible].copy()
    late['target'] = (late.order_delivered_customer_date.dt.normalize() > late.order_estimated_delivery_date.dt.normalize()).astype(int)
    late['month'] = late.order_purchase_timestamp.dt.to_period('M').astype(str)
    # First observed order, not necessarily first lifetime order. All placed orders used;
    # no retrospective delivered-status filter for this purchase-event target.
    placed = o.loc[purchase.notna() & (purchase < CUTOFF)].sort_values(['order_purchase_timestamp','order_id']).copy()
    grouped = placed.groupby('customer_unique_id', sort=False)
    placed['next_purchase'] = grouped.order_purchase_timestamp.shift(-1)
    first = placed.loc[~placed.customer_unique_id.duplicated()].copy()
    first = first.loc[first.order_purchase_timestamp + pd.Timedelta(days=30) < CUTOFF].copy()
    gap = first.next_purchase - first.order_purchase_timestamp
    first['target'] = (gap.gt(pd.Timedelta(0)) & gap.le(pd.Timedelta(days=30))).astype(int)
    first['month'] = first.order_purchase_timestamp.dt.to_period('M').astype(str)
    # Reviews may be absent or duplicated; use only orders with a unique valid score.
    r = reviews[['order_id','review_score']].copy()
    r['review_score'] = pd.to_numeric(r.review_score, errors='coerce')
    r = r.loc[r.review_score.between(1,5)].drop_duplicates()
    r = r.loc[~r.order_id.duplicated(keep=False)]
    sat = o.loc[purchase.notna() & (purchase < CUTOFF)].merge(r,on='order_id',validate='one_to_one')
    sat['target'] = sat.review_score.le(2).astype(int)
    sat['month'] = sat.order_purchase_timestamp.dt.to_period('M').astype(str)
    return {'late_delivery':late,'repeat_purchase_30d':first,'low_review_score':sat}

def main():
    REPORTS.mkdir(exist_ok=True)
    frames = assess(pd.read_csv(RAW/'olist_orders_dataset.csv'),pd.read_csv(RAW/'olist_customers_dataset.csv'),pd.read_csv(RAW/'olist_order_reviews_dataset.csv'))
    summary = {}
    tables = []
    for name, frame in frames.items():
        n=len(frame); p=int(frame.target.sum())
        summary[name]={'n':n,'positive':p,'negative':n-p,'prevalence':p/n if n else None}
        for dimension in ['month','customer_state']:
            t=frame.groupby(dimension,dropna=False).target.agg(n='size',positive='sum').reset_index().rename(columns={dimension:'group'})
            t['prevalence']=t.positive/t.n; t['target_name']=name; t['dimension']=dimension
            tables.append(t)
    result={'administrative_cutoff':str(CUTOFF),'targets':summary,'limitations':['Late delivery is conditional on observed delivered orders and excludes unresolved orders; not an all-order service failure target.','Repeat purchase counts placed orders, including orders subsequently cancelled, and uses first observed order. Simultaneous purchases are not counted as a later purchase.','Review analysis is descriptive, conditional on observed unambiguous valid scores; review availability and timing require a separate audit before modelling.','Cutoff is an analytical choice, not a verified extraction date. No models trained.']}
    pd.concat(tables,ignore_index=True).to_csv(REPORTS/'olist_target_groups.csv',index=False)
    (REPORTS/'olist_target_feasibility.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
