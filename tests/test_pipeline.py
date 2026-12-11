import pandas as pd
from src.pipeline import snapshot,synthetic,metrics

def test_no_future_features():
    df=pd.DataFrame({'customer_id':['a','a','b'],'order_id':['1','2','3'],'timestamp':pd.to_datetime(['2024-01-01','2024-02-02','2024-02-02'],utc=True),'amount':[10,999,20]})
    x=snapshot(df,'2024-02-01'); assert len(x)==1; assert x.iloc[0].monetary==10; assert x.iloc[0].target==1

def test_deterministic_data():
    assert synthetic(7).equals(synthetic(7))

def test_single_class_metrics():
    assert metrics([1,1],[.7,.8])['auroc'] is None
