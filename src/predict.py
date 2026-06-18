"""
predict.py
Inference script for the Diabetes Risk Predictor.

Usage:
    python src/predict.py --input sample_input.json
    python src/predict.py --input data/new_patients.csv

Input JSON format (single record):
{
    "HighBP": 1, "GenHlth": 3, "HighChol": 1, "CholCheck": 1,
    "BMI": 28, "Age": 9, "AnyHealthcare": 1, "DiffWalk": 0,
    "PhysActivity": 1, "HeartDiseaseorAttack": 0, "Sex": 0, "Income": 5
}
"""

import argparse
import json
import joblib
import numpy as np
import pandas as pd


SELECTED_FEATURES = [
    'HighBP', 'GenHlth', 'HighChol', 'CholCheck',
    'BMI', 'Age', 'AnyHealthcare', 'DiffWalk',
    'PhysActivity', 'HeartDiseaseorAttack', 'Sex', 'Income'
]

RISK_THRESHOLDS = {
    'low':    (0.00, 0.20),
    'medium': (0.20, 0.50),
    'high':   (0.50, 1.01)
}


def load_artifacts(model_path: str = 'outputs/xgb_final_model.pkl',
                   scaler_path: str = 'outputs/bmi_scaler.pkl'):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def preprocess_input(data: dict | pd.DataFrame,
                     scaler) -> pd.DataFrame:
    """Validate, order, and scale a single record or DataFrame."""
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()

    # Validate all required features are present
    missing = set(SELECTED_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing features: {missing}")

    df = df[SELECTED_FEATURES]
    df['BMI'] = scaler.transform(df[['BMI']])
    return df


def interpret_risk(prob: float) -> str:
    """Map probability to a human-readable risk tier."""
    for tier, (low, high) in RISK_THRESHOLDS.items():
        if low <= prob < high:
            return tier
    return 'high'


def predict(input_path: str,
            model_path: str = 'outputs/xgb_final_model.pkl',
            scaler_path: str = 'outputs/bmi_scaler.pkl'):

    model, scaler = load_artifacts(model_path, scaler_path)

    # Load input
    if input_path.endswith('.json'):
        with open(input_path) as f:
            data = json.load(f)
    elif input_path.endswith('.csv'):
        data = pd.read_csv(input_path)
    else:
        raise ValueError("Input must be .json or .csv")

    X = preprocess_input(data, scaler)

    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)

    results = []
    for i, (pred, prob) in enumerate(zip(preds, probs)):
        result = {
            'record': i + 1,
            'prediction': 'Diabetic' if pred == 1 else 'Non-Diabetic',
            'probability_diabetic': round(float(prob), 4),
            'risk_tier': interpret_risk(prob)
        }
        results.append(result)
        print(f"Record {i+1}: {result['prediction']} "
              f"(prob={result['probability_diabetic']:.4f}, "
              f"risk={result['risk_tier']})")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True,
                        help='Path to input .json or .csv file')
    parser.add_argument('--model', default='outputs/xgb_final_model.pkl')
    parser.add_argument('--scaler', default='outputs/bmi_scaler.pkl')
    args = parser.parse_args()
    predict(args.input, args.model, args.scaler)
