# 🩺 Diabetes Risk Predictor
> Binary classification model to identify individuals at risk of diabetes using CDC BRFSS 2015 survey data.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![ROC--AUC](https://img.shields.io/badge/ROC--AUC-0.8176-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This project builds a machine learning pipeline to predict **diabetes risk** from self-reported health indicators. The model is designed as a **screening tool** — its goal is to flag individuals who should seek further clinical testing, not to serve as a clinical diagnosis.

**Key design decisions:**
- **Binary target**: Diabetic vs. Non-Diabetic (original 3-class target collapsed, as the prediabetes class comprised only 1.83% of the data — insufficient for reliable modeling without synthetic oversampling)
- **Class imbalance handling**: `class_weight='balanced'` via sample weights — no synthetic data generation, preserving real-world distribution
- **Feature selection**: 12 features selected from 21 using combined XGBoost importance + Mutual Information rankings, with negligible performance loss (ROC-AUC drop: 0.0025)
- **Interpretability**: SHAP values used for global and local feature attribution

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | [CDC BRFSS 2015](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) |
| Raw size | 253,680 rows × 22 columns |
| After deduplication | 229,781 rows |
| Target | `Diabetes_012` → binarized (0 = Non-Diabetic, 1 = Diabetic) |
| Class balance | 84.7% Non-Diabetic / 15.3% Diabetic |
| Missing values | None |

**⚠️ Limitation:** Target labels are self-reported (survey respondents answered whether a doctor told them they have diabetes). Undiagnosed cases are counted as Non-Diabetic, meaning the true diabetic prevalence is likely higher than 15.3%.

---

## 🔬 Selected Features (12)

| Feature | Description | Type |
|---|---|---|
| `HighBP` | Ever told you have high blood pressure | Binary |
| `GenHlth` | General health rating (1=Excellent → 5=Poor) | Ordinal |
| `HighChol` | Ever told you have high cholesterol | Binary |
| `CholCheck` | Cholesterol check in last 5 years | Binary |
| `BMI` | Body Mass Index | Continuous |
| `Age` | Age category (1=18-24 → 13=80+) | Ordinal |
| `AnyHealthcare` | Has any form of health insurance | Binary |
| `DiffWalk` | Difficulty walking or climbing stairs | Binary |
| `PhysActivity` | Physical activity in past 30 days | Binary |
| `HeartDiseaseorAttack` | Coronary heart disease or MI history | Binary |
| `Sex` | Biological sex (0=Female, 1=Male) | Binary |
| `Income` | Household income category (1=<$10k → 8=>$75k) | Ordinal |

**Dropped features (9):** Smoker, Stroke, Fruits, Veggies, HvyAlcoholConsump, NoDocbcCost, MentHlth, PhysHlth, Education

---

## 🧪 Modeling Pipeline

```
Raw Data
   │
   ├── Deduplication (253,680 → 229,781 rows)
   ├── Target binarization (3-class → binary)
   ├── Stratified train/test split (80/20)
   ├── BMI standardization (StandardScaler)
   │
   ├── Baseline Models (all 21 features)
   │     ├── Logistic Regression     → ROC-AUC: 0.8115
   │     ├── Random Forest           → ROC-AUC: 0.7801  ✗
   │     └── XGBoost + weights       → ROC-AUC: 0.8174  ✓
   │
   ├── Hyperparameter Tuning (RandomizedSearchCV, 20 iter, 3-fold CV)
   │     └── Tuned XGBoost           → ROC-AUC: 0.8201
   │
   ├── Feature Selection (XGBoost importance + Mutual Information)
   │     └── Top 12 features         → ROC-AUC: 0.8176  (-0.0025)
   │
   └── SHAP Interpretation
         └── Global + local feature attribution
```

---

## 📈 Results

### Final Model: XGBoost (tuned, 12 features)

| Metric | Non-Diabetic | Diabetic |
|---|---|---|
| Precision | 0.95 | 0.32 |
| Recall | 0.70 | 0.79 |
| F1-Score | 0.80 | 0.45 |
| **ROC-AUC** | — | **0.8176** |

### SHAP Feature Importance (Top 6)

| Rank | Feature | Mean |Abs| SHAP |
|---|---|---|
| 1 | GenHlth | 0.532 |
| 2 | HighBP | 0.441 |
| 3 | Age | 0.382 |
| 4 | BMI | 0.362 |
| 5 | HighChol | 0.267 |
| 6 | Sex | 0.111 |

> Poor general health, high blood pressure, older age, and higher BMI are the strongest predictors of diabetes risk in this dataset.

### Comparison with published clinical risk scores
Published tools like the Framingham risk score and FINDRISC typically achieve ROC-AUC of **0.76–0.83** on general population cohorts. Our model sits at **0.8176**, competitive with clinical tools while using only self-reported survey data (no lab values).

---

## 🗂️ Repository Structure

```
diabetes-risk-predictor/
│
├── data/
│   └── README.md               # Data source + download instructions
│
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory data analysis
│   ├── 02_preprocessing.ipynb  # Cleaning, encoding, splitting
│   ├── 03_modeling.ipynb       # Model training + comparison
│   └── 04_shap.ipynb           # SHAP interpretation
│
├── src/
│   ├── preprocess.py           # Preprocessing functions
│   ├── train.py                # Training script
│   └── predict.py              # Inference script
│
├── outputs/
│   ├── xgb_final_model.pkl     # Saved model
│   ├── bmi_scaler.pkl          # Fitted scaler
│   ├── selected_features.json  # Feature list
│   ├── shap_importance.csv     # SHAP scores
│   └── model_summary.json      # Performance summary
│
├── tests/
│   └── test_predict.py         # Unit tests for inference
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quickstart

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/diabetes-risk-predictor.git
cd diabetes-risk-predictor

# Install dependencies
pip install -r requirements.txt

# Download dataset (see data/README.md for instructions)

# Run full pipeline
python src/train.py

# Predict on new data
python src/predict.py --input sample_input.json
```

---

## ⚙️ Requirements

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
shap>=0.44
joblib>=1.3
matplotlib>=3.7
seaborn>=0.12
jupyter>=1.0
```

---

## 🔭 Future Work

- [ ] Apply SMOTE to prediabetes class and revisit 3-class formulation
- [ ] Threshold optimization (currently using default 0.5 — lowering threshold increases diabetic recall at cost of precision)
- [ ] Streamlit web app for interactive risk assessment
- [ ] FastAPI inference endpoint + Docker deployment
- [ ] NHANES validation — test generalizability on a richer clinical dataset

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- Dataset: [Alex Teboul](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) (Kaggle)
- Original source: [CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015](https://www.cdc.gov/brfss/)
