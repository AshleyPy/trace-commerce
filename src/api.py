import os
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
app=FastAPI(title='TRACE-Commerce')
class Features(BaseModel):
    recency:float=Field(ge=0,allow_inf_nan=False)
    frequency:int=Field(ge=1)
    monetary:float=Field(ge=0,allow_inf_nan=False)
    tenure:float=Field(ge=0,allow_inf_nan=False)
@lru_cache
def bundle(): return joblib.load(os.getenv('MODEL_PATH','artifacts/model.joblib'))
@app.get('/health')
def health(): return {'status':'ready','horizon':bundle()['horizon']}
@app.post('/predict')
def predict(x:Features):
    b=bundle(); row=pd.DataFrame([dict(x)])[b['features']]; return {'repeat_purchase_probability':float(b['model'].predict_proba(row)[0,1]),'horizon_days':b['horizon']}
