"""
test_predict.py
Unit tests for the inference pipeline.
Run: pytest tests/test_predict.py -v
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from predict import preprocess_input, interpret_risk, SELECTED_FEATURES


# --- Sample valid input ---
VALID_INPUT = {
    'HighBP': 1, 'GenHlth': 3, 'HighChol': 1, 'CholCheck': 1,
    'BMI': 28.0, 'Age': 9, 'AnyHealthcare': 1, 'DiffWalk': 0,
    'PhysActivity': 1, 'HeartDiseaseorAttack': 0, 'Sex': 0, 'Income': 5
}


class TestPreprocessInput:

    def test_valid_input_returns_dataframe(self):
        mock_scaler = MagicMock()
        mock_scaler.transform.return_value = np.array([[0.5]])
        result = preprocess_input(VALID_INPUT, mock_scaler)
        assert isinstance(result, pd.DataFrame)

    def test_output_has_correct_columns(self):
        mock_scaler = MagicMock()
        mock_scaler.transform.return_value = np.array([[0.5]])
        result = preprocess_input(VALID_INPUT, mock_scaler)
        assert list(result.columns) == SELECTED_FEATURES

    def test_output_has_one_row(self):
        mock_scaler = MagicMock()
        mock_scaler.transform.return_value = np.array([[0.5]])
        result = preprocess_input(VALID_INPUT, mock_scaler)
        assert len(result) == 1

    def test_missing_feature_raises_valueerror(self):
        mock_scaler = MagicMock()
        incomplete = {k: v for k, v in VALID_INPUT.items() if k != 'BMI'}
        with pytest.raises(ValueError, match="Missing features"):
            preprocess_input(incomplete, mock_scaler)

    def test_scaler_called_on_bmi(self):
        mock_scaler = MagicMock()
        mock_scaler.transform.return_value = np.array([[0.5]])
        preprocess_input(VALID_INPUT, mock_scaler)
        mock_scaler.transform.assert_called_once()

    def test_dataframe_input_accepted(self):
        mock_scaler = MagicMock()
        mock_scaler.transform.return_value = np.array([[0.5], [0.3]])
        df = pd.DataFrame([VALID_INPUT, VALID_INPUT])
        result = preprocess_input(df, mock_scaler)
        assert len(result) == 2


class TestInterpretRisk:

    def test_low_risk(self):
        assert interpret_risk(0.10) == 'low'

    def test_medium_risk(self):
        assert interpret_risk(0.35) == 'medium'

    def test_high_risk(self):
        assert interpret_risk(0.75) == 'high'

    def test_boundary_low_medium(self):
        assert interpret_risk(0.20) == 'medium'

    def test_boundary_medium_high(self):
        assert interpret_risk(0.50) == 'high'

    def test_zero_probability(self):
        assert interpret_risk(0.0) == 'low'

    def test_one_probability(self):
        assert interpret_risk(1.0) == 'high'


class TestSelectedFeatures:

    def test_feature_count(self):
        assert len(SELECTED_FEATURES) == 12

    def test_required_features_present(self):
        critical = ['HighBP', 'GenHlth', 'BMI', 'Age', 'HighChol']
        for feat in critical:
            assert feat in SELECTED_FEATURES
