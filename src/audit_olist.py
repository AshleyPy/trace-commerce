"""TRACE-Commerce v0.2: read-only Olist ingestion and integrity audit."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'reports'
FILES = {k: f'olist_{k}_dataset.csv' for k in ['customers','orders','order_items','order_payments','order_reviews','products','sellers','geolocation']}
FILES['categories'] = 'product_category_name_translation.csv'
KEYS = {'customers':['customer_id'], 'orders':['order_id'], 'order_items':['order_id','order_item_id'], 'order_payments':['order_id','payment_sequential'], 'products':['product_id'], 'sellers':['seller_id'], 'categories':['product_category_name']}
LINKS = [('orders','customer_id','customers','customer_id'),('order_items','order_id','orders','order_id'),('order_items','product_id','products','product_id'),('order_items','seller_id','sellers','seller_id'),('order_payments','order_id','orders','order_id'),('order_reviews','order_id','orders','order_id')]

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    tables, manifest, schema, checks = {}, [], [], []
    for name, filename in FILES.items():
        path = RAW / filename
        df = pd.read_csv(path)
        tables[name] = df
        manifest.append(dict(table=name,file=filename,bytes=path.stat().st_size,sha256=sha256(path),rows=len(df),columns=len(df.columns),duplicate_rows=int(df.duplicated().sum())))
        for col in df:
            schema.append(dict(table=name,column=col,dtype=str(df[col].dtype),missing=int(df[col].isna().sum()),missing_pct=round(100*df[col].isna().mean(),4),distinct=int(df[col].nunique())))
        print(f'{name:16s} {len(df):>10,} rows | {len(df.columns):2d} columns')
    for name, cols in KEYS.items():
        df=tables[name]
        nulls=int(df[cols].isna().any(axis=1).sum()); dup=int(df.duplicated(cols).sum())
        checks.append(dict(check='primary_key',table=name,key='+'.join(cols),nulls=nulls,violations=dup,status='PASS' if nulls==dup==0 else 'FAIL'))
    for child,col,parent,pcol in LINKS:
        s=tables[child][col]; nulls=int(s.isna().sum()); orphan=int((s.notna() & ~s.isin(tables[parent][pcol])).sum())
        checks.append(dict(check='foreign_key',table=child,key=f'{col} -> {parent}.{pcol}',nulls=nulls,violations=orphan,status='PASS' if nulls==orphan==0 else 'FAIL'))
    pd.DataFrame(manifest).to_csv(OUT/'olist_manifest.csv',index=False)
    pd.DataFrame(schema).to_csv(OUT/'olist_schema.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'olist_integrity.csv',index=False)
    if any(c['status']=='FAIL' for c in checks):
        raise SystemExit('Integrity checks failed; inspect reports/olist_integrity.csv before modelling.')
    orders=tables['orders'].merge(tables['customers'][['customer_id','customer_unique_id','customer_state']],on='customer_id',validate='many_to_one')
    orders['purchase_time']=pd.to_datetime(orders['order_purchase_timestamp'],errors='coerce')
    valid=orders.dropna(subset=['purchase_time','customer_unique_id'])
    delivered=valid[valid['order_status'].eq('delivered')].copy()
    counts=delivered.groupby('customer_unique_id')['order_id'].nunique()
    # Descriptive only: eventual delivered status is not necessarily known at purchase time.
    # Label eligibility and observation horizon will be designed in the next module.
    summary=dict(status='PASS',orders=int(len(orders)),missing_purchase_time=int(orders.purchase_time.isna().sum()),missing_customer_identity=int(orders.customer_unique_id.isna().sum()),first_purchase=str(valid.purchase_time.min()),last_purchase=str(valid.purchase_time.max()),order_status={str(k):int(v) for k,v in orders.order_status.value_counts().items()},delivered_orders=int(len(delivered)),unique_delivered_customers=int(len(counts)),customers_with_multiple_delivered_orders=int((counts>1).sum()),multiple_delivered_order_fraction=float((counts>1).mean()),note='Lifetime repeat fraction is descriptive, not a 30-day outcome prevalence. Delivered status is retrospective. No training performed.')
    (OUT/'olist_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('Reports written to',OUT)

if __name__=='__main__':
    main()
