"""Offline regression test against an actual synthetic BigQuery export."""
import csv
import math
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'bigquery_synthetic_features.csv'
COLUMNS = ['order_id','customer_id','customer_state','purchase_hour','purchase_weekday','purchase_month','promised_days','prior_orders','days_since_prior_order']
ORDERS = [
    ('O001','C001','2018-01-01 10:00:00','2018-01-10 00:00:00','2018-01-08 12:00:00'),
    ('O002','C001','2018-01-05 12:00:00','2018-01-15 00:00:00','2018-01-16 14:00:00'),
    ('O003','C001','2018-01-05 12:00:00','2018-01-17 00:00:00','2018-01-14 09:00:00'),
    ('O004','C001','2018-02-01 08:00:00','2018-02-10 00:00:00','2018-02-09 10:00:00'),
    ('O005','C002','2018-01-07 14:00:00','2018-01-20 00:00:00','2018-01-18 16:00:00'),
    ('O006','C002','2018-01-10 20:00:00','2018-01-25 00:00:00','2018-01-26 08:00:00'),
    ('O007','C003','2018-02-01 09:00:00','2018-02-15 00:00:00','2018-02-12 08:00:00'),
]

def test_bigquery_sqlite_equivalence():
    with sqlite3.connect(':memory:') as db:
        db.row_factory = sqlite3.Row
        db.execute('CREATE TABLE customers (customer_id TEXT, customer_unique_id TEXT, customer_state TEXT)')
        db.executemany('INSERT INTO customers VALUES (?,?,?)', [(c,c,s) for c,s in [('C001','SP'),('C002','RJ'),('C003','BA')]])
        db.execute('CREATE TABLE orders (order_id TEXT, customer_id TEXT, order_purchase_timestamp TEXT, order_estimated_delivery_date TEXT, order_delivered_customer_date TEXT, order_status TEXT)')
        db.executemany('INSERT INTO orders VALUES (?,?,?,?,?,?)', [(*row,'delivered') for row in ORDERS])
        local = [dict(r) for r in db.execute((ROOT/'sql'/'olist_delivery_features.sql').read_text(encoding='utf-8-sig'))]
    with FIXTURE.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLUMNS
        cloud = list(reader)
    assert len(local) == len(cloud) == 7
    assert len({r['order_id'] for r in local}) == len({r['order_id'] for r in cloud}) == 7
    assert {r['order_id'] for r in local} == {r['order_id'] for r in cloud}
    by_id = {r['order_id']:r for r in cloud}
    errors = []
    for a in local:
        b = by_id[a['order_id']]
        assert a['customer_unique_id'] == b['customer_id']
        assert a['customer_state'] == b['customer_state']
        for key in COLUMNS[3:-1]:
            assert a[key] == int(b[key]), (a['order_id'], key)
        x, y = a['days_since_prior_order'], b['days_since_prior_order']
        if x is None:
            assert y == ''
        else:
            assert y != '' and math.isclose(x,float(y),rel_tol=0,abs_tol=1e-6)
            errors.append(abs(x-float(y)))
    assert by_id['O002']['prior_orders'] == by_id['O003']['prior_orders'] == '1'
    assert by_id['O004']['prior_orders'] == '3'
    print(f'7 orders verified; max absolute fractional-day error={max(errors):.12g} days')
