"""TRACE-Commerce: checkout-time delivery features and chronological partitions.
Run from project root: python -m src.build_olist_delivery
No training; raw CSVs are read-only. SQLite uses a temporary in-memory database.
"""
from pathlib import Path
import sqlite3, json
import pandas as pd

RAW=Path('data/raw'); OUT=Path('data/processed'); REPORTS=Path('reports')
CUTOFF='2018-08-01 00:00:00'
# Each development partition requires delivery AND promised date before its next boundary.
WINDOWS={'train':('2017-01-01','2018-01-01'), 'validation':('2018-01-01','2018-04-01'), 'test':('2018-04-01','2018-08-01')}
FEATURES=['purchase_hour','purchase_weekday','purchase_month','promised_days','customer_state','prior_orders','days_since_prior_order']
SQL='''
WITH base AS (
 SELECT o.order_id,c.customer_unique_id,c.customer_state,
 o.order_purchase_timestamp AS purchased,o.order_estimated_delivery_date AS promised,
 o.order_delivered_customer_date AS delivered,o.order_status
 FROM orders o JOIN customers c ON o.customer_id=c.customer_id
), times AS (
 SELECT customer_unique_id,purchased,COUNT(*) AS n
 FROM base WHERE purchased IS NOT NULL GROUP BY customer_unique_id,purchased
), history AS (
 SELECT customer_unique_id,purchased,
 COALESCE(SUM(n) OVER (PARTITION BY customer_unique_id ORDER BY purchased ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),0) AS prior_orders,
 LAG(purchased) OVER (PARTITION BY customer_unique_id ORDER BY purchased) AS previous_purchase
 FROM times
)
SELECT b.*, CAST(strftime('%H',b.purchased) AS INTEGER) AS purchase_hour,
 CAST(strftime('%w',b.purchased) AS INTEGER) AS purchase_weekday,
 CAST(strftime('%m',b.purchased) AS INTEGER) AS purchase_month,
 CAST(julianday(date(b.promised))-julianday(date(b.purchased)) AS INTEGER) AS promised_days,
 h.prior_orders, julianday(b.purchased)-julianday(h.previous_purchase) AS days_since_prior_order
 FROM base b JOIN history h ON b.customer_unique_id=h.customer_unique_id AND b.purchased=h.purchased
'''

def build(orders,customers):
    assert orders.order_id.is_unique and customers.customer_id.is_unique
    assert orders.customer_id.isin(customers.customer_id).all()
    assert customers.customer_unique_id.notna().all()
    for c in ['order_purchase_timestamp','order_estimated_delivery_date','order_delivered_customer_date']:
        orders=orders.copy() if c=='order_purchase_timestamp' else orders
        orders[c]=pd.to_datetime(orders[c],errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
    with sqlite3.connect(':memory:') as db:
        orders.to_sql('orders',db,index=False); customers.to_sql('customers',db,index=False)
        db.execute('CREATE UNIQUE INDEX customer_key ON customers(customer_id)')
        f=pd.read_sql_query(SQL,db)
    for c in ['purchased','promised','delivered']: f[c]=pd.to_datetime(f[c],errors='coerce')
    eligible=f.order_status.eq('delivered') & f.delivered.notna() & f.promised.notna() & (f.delivered>=f.purchased) & (f.promised_days>=0)
    f=f.loc[eligible].copy()
    f['target']=(f.delivered.dt.normalize()>f.promised.dt.normalize()).astype(int)
    parts=[]; stats={}
    for name,(start,end) in WINDOWS.items():
        in_window=f.purchased.ge(start)&f.purchased.lt(end)
        # Purge records whose outcome or promise extends beyond the partition boundary.
        g=f.loc[in_window & f.delivered.lt(end)&f.promised.lt(end)].copy()
        g['split']=name
        n=len(g); pos=int(g.target.sum()); stats[name]={'n':n,'positive':pos,'negative':n-pos,'prevalence':pos/n if n else None,'excluded_boundary':int(in_window.sum()-n)}
        parts.append(g)
    result=pd.concat(parts,ignore_index=True)
    assert result.order_id.is_unique
    assert (result.prior_orders>=0).all()
    assert (result.days_since_prior_order.dropna()>0).all()
    return result,stats

def main():
    OUT.mkdir(parents=True,exist_ok=True); REPORTS.mkdir(exist_ok=True); Path('sql').mkdir(exist_ok=True)
    f,stats=build(pd.read_csv(RAW/'olist_orders_dataset.csv'),pd.read_csv(RAW/'olist_customers_dataset.csv'))
    # Identifiers and timestamps are retained for audit only, never included in FEATURES.
    f[['order_id','customer_unique_id','purchased','promised','delivered','split','target']+FEATURES].to_csv(OUT/'olist_delivery_features.csv',index=False)
    Path('sql/olist_delivery_features.sql').write_text(SQL,encoding='utf-8')
    summary={'status':'PASS' if all(s['positive']>0 and s['negative']>0 for s in stats.values()) else 'FAIL','features':FEATURES,'windows':WINDOWS,'partitions':stats,'limitations':['Conditional on delivered orders with observed outcomes before each boundary; selection bias possible.','Estimated delivery date and customer geography assumed available at checkout; source does not verify historical availability.','Previous placed orders include cancelled orders; strictly earlier timestamps only.','Customer history is left-truncated; same customers may appear across time partitions.','No model training. Holdout outcomes are for feasibility/audit only.']}
    (REPORTS/'olist_delivery_design.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    if summary['status']=='FAIL': raise SystemExit(1)
if __name__=='__main__': main()
