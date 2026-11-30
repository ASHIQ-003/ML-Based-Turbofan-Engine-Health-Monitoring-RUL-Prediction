"""Tests for evaluation metrics and PHM08 asymmetric NASA scoring."""

from __future__ import annotations

import numpy as np
import pytest

from turboguard.evaluation.metrics import evaluate_predictions, nasa_asymmetric_score


def test_nasa_score_zero_for_exact_predictions() -> None:
    y = np.array([10.0, 42.0, 100.0])
    assert nasa_asymmetric_score(y, y) == pytest.approx(0.0)


def test_nasa_score_penalizes_late_more_than_early() -> None:
    y_true = np.array([50.0])
    early_pred = np.array([40.0])  # d = -10 -> exp(10/13) - 1
    late_pred = np.array([60.0])   # d = +10 -> exp(10/10) - 1

    early_score = nasa_asymmetric_score(y_true, early_pred)
    late_score = nasa_asymmetric_score(y_true, late_pred)

    assert early_score == pytest.approx(np.exp(10.0 / 13.0) - 1.0)
    assert late_score == pytest.approx(np.exp(10.0 / 10.0) - 1.0)
    assert late_score > early_score


def test_evaluate_predictions_summary() -> None:
    y_true = np.array([20.0, 40.0, 60.0, 80.0])
    y_pred = np.array([15.0, 40.0, 70.0, 75.0])  # d = [-5, 0, +10, -5]
    metrics = evaluate_predictions(y_true, y_pred)
    assert metrics["n_samples"] == 4
    assert metrics["mae"] == pytest.approx(5.0)
    assert metrics["late_prediction_rate"] == pytest.approx(0.25)
    assert metrics["nasa_score_total"] > 0.0
