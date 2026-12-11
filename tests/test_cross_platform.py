"""Opt-in integration checks for native and containerised delivery APIs."""
import json
import math
import os
import urllib.request
import pytest

WINDOWS_URL = 'http://127.0.0.1:8000'
DOCKER_URL = 'http://127.0.0.1:8001'
pytestmark = pytest.mark.skipif(os.getenv('TRACE_INTEGRATION') != '1', reason='Requires both running APIs')


def request_json(base, endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(base + endpoint, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=10) as response:
        assert response.status == 200
        return json.loads(response.read())


def test_model_fingerprint():
    native = request_json(WINDOWS_URL, '/health')
    container = request_json(DOCKER_URL, '/health')
    assert native['status'] == container['status'] == 'ready'
    assert native['model'] == container['model'] == 'logistic'
    assert native['target'] == container['target'] == 'late_delivery'
    assert native['model_sha256'] == container['model_sha256']
    assert len(native['model_sha256']) == 64


@pytest.mark.parametrize('payload', [
    dict(purchase_hour=12, purchase_weekday=1, purchase_month=5, promised_days=10, customer_state='SP', prior_orders=0, days_since_prior_order=None),
    dict(purchase_hour=18, purchase_weekday=4, purchase_month=6, promised_days=15, customer_state='RJ', prior_orders=2, days_since_prior_order=30),
    dict(purchase_hour=9, purchase_weekday=2, purchase_month=4, promised_days=20, customer_state='BA', prior_orders=1, days_since_prior_order=90),
], ids=['new_customer_SP', 'repeat_customer_RJ', 'returning_customer_BA'])
def test_cross_platform_prediction(payload):
    native = request_json(WINDOWS_URL, '/predict', payload)
    container = request_json(DOCKER_URL, '/predict', payload)
    p_native = native['late_delivery_probability']
    p_container = container['late_delivery_probability']
    assert 0 <= p_native <= 1
    assert 0 <= p_container <= 1
    assert native['model'] == container['model']
    assert native['model_sha256'] == container['model_sha256']
    assert math.isclose(p_native, p_container, rel_tol=1e-10, abs_tol=1e-12)
    print(f'Windows={p_native:.15f} | Docker={p_container:.15f} | Difference={abs(p_native-p_container):.15f}')
