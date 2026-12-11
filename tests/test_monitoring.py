"""Data-independent regression tests for retrospective monitoring."""
import numpy as np
import pandas as pd
import pytest

from src.monitor_olist_delivery import psi, js, ece, metrics


def test_psi_identical_distribution():
    x = np.arange(100, dtype=float)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_detects_large_shift():
    x = np.arange(100, dtype=float)
    assert psi(x, x + 1000) >= 0.25


def test_psi_no_observed_values():
    assert np.isnan(psi([1, 2, 3], [np.nan, np.nan]))


def test_js_identical_and_disjoint_categories():
    assert js(['SP', 'RJ'], ['RJ', 'SP']) == pytest.approx(0.0)
    assert js(['SP'] * 10, ['BA'] * 10) == pytest.approx(1.0)


def test_ece_perfect_and_miscalibrated():
    y = np.array([0, 1])
    assert ece(y, np.array([0., 1.])) == pytest.approx(0.0)
    assert ece(y, np.array([.9, .1])) == pytest.approx(.9)


def test_metrics_suppress_low_event_support():
    frame = pd.DataFrame({'target': [1]*13 + [0]*87,
                          'probability': [.05]*100})
    result = metrics(frame)
    assert not result['event_support_adequate']
    for key in ['auroc', 'auprc', 'recall_at_10pct', 'lift_at_10pct']:
        assert np.isnan(result[key])
    assert result['calibration_gap'] == pytest.approx(-.08)
    assert np.isfinite(result['brier'])
    assert np.isfinite(result['ece'])


def test_metrics_perfect_ranking():
    frame = pd.DataFrame({'target': [1]*30 + [0]*70,
                          'probability': [1.]*30 + [0.]*70})
    result = metrics(frame)
    assert result['event_support_adequate']
    assert result['auroc'] == pytest.approx(1.0)
    assert result['auprc'] == pytest.approx(1.0)
    assert result['brier'] == pytest.approx(0.0)
    assert result['capacity'] == 10
    assert result['recall_at_10pct'] == pytest.approx(1/3)
    assert result['lift_at_10pct'] == pytest.approx(10/3)


def test_capacity_ties_are_order_invariant():
    frame = pd.DataFrame({'target': [1]*30 + [0]*70,
                          'probability': [.3]*100})
    a = metrics(frame)
    b = metrics(frame.sample(frac=1, random_state=7832))
    assert a['recall_at_10pct'] == pytest.approx(.1)
    assert a['lift_at_10pct'] == pytest.approx(1.0)
    assert a['recall_at_10pct'] == pytest.approx(b['recall_at_10pct'])
    assert a['lift_at_10pct'] == pytest.approx(b['lift_at_10pct'])
