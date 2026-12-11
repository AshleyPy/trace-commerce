"""Local serving of the frozen Olist delivery model; never retrains."""
from functools import lru_cache
from pathlib import Path
from typing import Literal
import hashlib
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

FEATURES = ['purchase_hour','purchase_weekday','purchase_month','promised_days','customer_state','prior_orders','days_since_prior_order']
State = Literal['AC','AL','AP','AM','BA','CE','DF','ES','GO','MA','MT','MS','MG','PA','PB','PR','PE','PI','RJ','RN','RS','RO','RR','SC','SP','SE','TO']
app = FastAPI(title='TRACE-Commerce Delivery Intelligence', version='0.2.0')

class CheckoutFeatures(BaseModel):
    model_config = ConfigDict(extra='forbid')
    purchase_hour: int = Field(ge=0, le=23, strict=True)
    purchase_weekday: int = Field(ge=0, le=6, strict=True, description='Sunday=0, Saturday=6 (SQLite convention)')
    purchase_month: int = Field(ge=1, le=12, strict=True)
    promised_days: int = Field(ge=0, strict=True, description='Calendar-day difference between promise and purchase')
    customer_state: State
    prior_orders: int = Field(ge=0, strict=True)
    days_since_prior_order: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def history_consistency(self):
        if (self.prior_orders == 0) != (self.days_since_prior_order is None):
            raise ValueError('No prior orders requires null days_since_prior_order; otherwise supply a positive value')
        return self

@lru_cache(maxsize=1)
def load_bundle():
    path = Path(os.environ.get('DELIVERY_MODEL_PATH','artifacts/olist_delivery_model.joblib'))
    # Only load locally trusted artefacts; joblib deserialisation executes code.
    b = joblib.load(path)
    if b['features'] != FEATURES or b['target'] != 'late_delivery' or list(b['model'].classes_) != [0,1]:
        raise ValueError('Incompatible model contract')
    return b, hashlib.sha256(path.read_bytes()).hexdigest()

def ready_bundle():
    try:
        return load_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail='Delivery model unavailable or incompatible') from exc

@app.get('/health')
def health():
    b, digest = ready_bundle()
    return {'status':'ready','model':b['report']['selected'],'model_sha256':digest,'target':b['target']}

@app.post('/predict')
def predict(x: CheckoutFeatures):
    b, digest = ready_bundle()
    row = pd.DataFrame([x.model_dump()], columns=FEATURES)
    row['days_since_prior_order'] = pd.to_numeric(row['days_since_prior_order'], errors='coerce')
    p = float(b['model'].predict_proba(row)[0,1])
    if not 0 <= p <= 1:
        raise HTTPException(status_code=500,detail='Invalid model output')
    return {'late_delivery_probability':p,'model':b['report']['selected'],'model_sha256':digest,'population':'conditional on delivered orders; historical Olist model, not validated for live deployment'}
