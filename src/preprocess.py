"""
preprocess.py
Preprocessing functions for the Diabetes Risk Predictor pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


SELECTED_FEATURES = [
    'HighBP', 'GenHlth', 'HighChol', 'CholCheck',
    'BMI', 'Age', 'AnyHealthcare', 'DiffWalk',
    'PhysActivity', 'HeartDiseaseorAttack', 'Sex', 'Income'
]

TARGET_COL = 'Diabetes_012'


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV and return DataFrame."""
    df = pd.read_csv(filepath)
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows before train/test split to prevent leakage."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    after = len(df)
    print(f"Removed {before - after:,} duplicate rows → {after:,} rows remaining")
    return df


def binarize_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse 3-class target into binary.
    0 = Non-Diabetic (original 0 + 1)
    1 = Diabetic (original 2)
    """
    df = df.copy()
    df['target'] = (df[TARGET_COL] == 2).astype(int)
    df = df.drop(columns=[TARGET_COL])
    print(f"Target distribution:\n{df['target'].value_counts(normalize=True).round(4) * 100}")
    return df


def select_features(df: pd.DataFrame,
                    features: list = SELECTED_FEATURES) -> pd.DataFrame:
    """Keep only selected features + target column."""
    cols = features + ['target']
    return df[cols]


def split_data(df: pd.DataFrame,
               test_size: float = 0.2,
               random_state: int = 42):
    """Stratified train/test split."""
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    print(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    return X_train, X_test, y_train, y_test


def scale_bmi(X_train: pd.DataFrame,
              X_test: pd.DataFrame):
    """
    Fit StandardScaler on train BMI only,
    then apply to both train and test.
    Returns scaled copies and fitted scaler.
    """
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train['BMI'] = scaler.fit_transform(X_train[['BMI']])
    X_test['BMI'] = scaler.transform(X_test[['BMI']])
    return X_train, X_test, scaler


def run_preprocessing(filepath: str):
    """Full preprocessing pipeline. Returns train/test splits + scaler."""
    df = load_data(filepath)
    df = remove_duplicates(df)
    df = binarize_target(df)
    df = select_features(df)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test, scaler = scale_bmi(X_train, X_test)
    return X_train, X_test, y_train, y_test, scaler
