"""
train.py
Full training pipeline for the Diabetes Risk Predictor.
Run: python src/train.py --data data/diabetes_012_health_indicators_BRFSS2015.csv
"""

import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report,
                              roc_auc_score,
                              confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from preprocess import run_preprocessing, SELECTED_FEATURES


BEST_PARAMS = {
    'subsample': 0.7,
    'n_estimators': 500,
    'min_child_weight': 1,
    'max_depth': 6,
    'learning_rate': 0.01,
    'colsample_bytree': 0.7,
    'random_state': 42,
    'eval_metric': 'logloss',
    'n_jobs': -1,
    'verbosity': 0
}


def train(data_path: str, output_dir: str = 'outputs'):
    os.makedirs(output_dir, exist_ok=True)

    # --- Preprocessing ---
    print("\n[1/4] Preprocessing...")
    X_train, X_test, y_train, y_test, scaler = run_preprocessing(data_path)

    # --- Training ---
    print("\n[2/4] Training XGBoost...")
    sample_weights = compute_sample_weight('balanced', y_train)
    model = XGBClassifier(**BEST_PARAMS)
    model.fit(X_train, y_train, sample_weight=sample_weights)
    print("Training complete.")

    # --- Evaluation ---
    print("\n[3/4] Evaluating on test set...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_prob)
    report = classification_report(
        y_test, y_pred,
        target_names=['Non-Diabetic', 'Diabetic'],
        output_dict=True
    )

    print(classification_report(
        y_test, y_pred,
        target_names=['Non-Diabetic', 'Diabetic']
    ))
    print(f"ROC-AUC: {roc_auc:.4f}")

    # Normalized confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    print("\nConfusion Matrix (row-normalized %):")
    print(np.round(cm_norm, 1))

    # --- Save artifacts ---
    print("\n[4/4] Saving artifacts...")
    joblib.dump(model, f'{output_dir}/xgb_final_model.pkl')
    joblib.dump(scaler, f'{output_dir}/bmi_scaler.pkl')

    with open(f'{output_dir}/selected_features.json', 'w') as f:
        json.dump(SELECTED_FEATURES, f)

    summary = {
        'model': 'XGBoost (tuned)',
        'features': SELECTED_FEATURES,
        'n_features': len(SELECTED_FEATURES),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'roc_auc': round(roc_auc, 4),
        'diabetic_recall': round(report['Diabetic']['recall'], 4),
        'diabetic_precision': round(report['Diabetic']['precision'], 4),
        'diabetic_f1': round(report['Diabetic']['f1-score'], 4),
        'params': BEST_PARAMS
    }
    with open(f'{output_dir}/model_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nArtifacts saved to '{output_dir}/'")
    print("Done.")
    return model, scaler


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--data',
        default='data/diabetes_012_health_indicators_BRFSS2015.csv',
        help='Path to raw CSV file'
    )
    parser.add_argument(
        '--output_dir',
        default='outputs',
        help='Directory to save model artifacts'
    )
    args = parser.parse_args()
    train(args.data, args.output_dir)
