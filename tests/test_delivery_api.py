"""API contract tests using a fake model; no private or real data needed."""
import pytest
import numpy as np
from fastapi import HTTPException
from pydantic import ValidationError
from src import delivery_api as api

GOOD=dict(purchase_hour=12,purchase_weekday=1,purchase_month=5,promised_days=10,customer_state='SP',prior_orders=0,days_since_prior_order=None)
class Fake:
    def predict_proba(self,row):
        assert list(row.columns)==api.FEATURES
        assert row.days_since_prior_order.isna().all()
        return np.array([[.8,.2]])

def test_prediction(monkeypatch):
    monkeypatch.setattr(api,'load_bundle',lambda:({'model':Fake(),'report':{'selected':'logistic'},'target':'late_delivery'},'test-digest'))
    assert api.health()['status']=='ready'
    assert api.predict(api.CheckoutFeatures(**GOOD))['late_delivery_probability']==.2

@pytest.mark.parametrize('change',[{'purchase_hour':24},{'purchase_weekday':7},{'customer_state':'XX'},{'prior_orders':1},{'days_since_prior_order':1},{'target':1}])
def test_reject_invalid(change):
    with pytest.raises(ValidationError): api.CheckoutFeatures(**(GOOD|change))

def test_unavailable(monkeypatch):
    def fail(): raise FileNotFoundError()
    monkeypatch.setattr(api,'load_bundle',fail)
    with pytest.raises(HTTPException) as err: api.health()
    assert err.value.status_code==503
