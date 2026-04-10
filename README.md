# Explainable AI for Diabetes Diagnosis (Code Logic Guide)

This project implements an end-to-end ML + XAI workflow for diabetes prediction using the Pima Indians Diabetes dataset.
The main logic lives in:

- `xai_healthcare_pima.ipynb`

## Project Flow at a Glance

1. Install/import dependencies.
2. Download dataset from KaggleHub and save local CSV.
3. Run ETL + preprocessing.
4. Train baseline models.
5. Tune Random Forest and XGBoost.
6. Evaluate with classification metrics, confusion matrices, and ROC curves.
7. Explain predictions with SHAP (global) and LIME (local).
8. Export plots to `figures/` for report usage.

## Repository Structure

- `xai_healthcare_pima.ipynb`: Complete implementation pipeline.
- `pima_diabetes.csv`: Dataset used by notebook.
- `figures/`: Generated output plots (confusion matrices, ROC, SHAP, LIME).
- `report/`: IEEE-style report source (`main.tex`, bibliography).
- `Template/`: Elsevier-style report template.
- `requirements.txt`: Python dependencies.

## Code Logic Breakdown

### 1) Data Ingestion

The notebook uses `kagglehub` to fetch:

- `uciml/pima-indians-diabetes-database`

Then it copies/loads the CSV into the project directory for repeatable local runs.

### 2) ETL and Preprocessing

Core operations:

- Load tabular clinical data into pandas.
- Validate shape and columns.
- Inspect class distribution and feature relationships.
- Apply cleaning/transformation pipeline (including scaling for linear models).
- Split into train/test using `train_test_split` with fixed `random_state` for reproducibility.

### 3) Model Training

Baseline models defined and trained:

- Logistic Regression (with `StandardScaler` in pipeline).
- Random Forest Classifier.
- XGBoost Classifier.

The notebook stores model-wise predictions and probabilities for later comparison.

### 4) Hyperparameter Tuning

The notebook performs search-based tuning for:

- Random Forest
- XGBoost

Goal: improve metric trade-offs (especially recall for screening context).

### 5) Evaluation Logic

For each model (baseline + tuned), the notebook computes:

- Accuracy
- Precision
- Recall
- F1-score

It also generates:

- Confusion matrices (`confusion_matrix_*.png`)
- Combined ROC curves (`roc_curves.png`)

### 6) Explainability Layer (XAI)

#### SHAP (Global + Feature Importance)

Implementation includes a fallback strategy:

- Try `TreeExplainer` for tree models.
- Fallback to generic `shap.Explainer`.
- Final fallback to `KernelExplainer` on sampled data.

Generated:

- `shap_summary.png`
- `shap_feature_importance_bar.png`

#### LIME (Local Instance Explanation)

Uses `LimeTabularExplainer` for one selected test instance to show feature-level contribution for an individual prediction.

Generated:

- `lime_instance_explanation.png`

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Open and run:

- `xai_healthcare_pima.ipynb`

3. Execute cells top-to-bottom to reproduce metrics and figures.

## Output Files Used in Reports

The notebook exports report-ready plots to `figures/`, including:

- `confusion_matrix_logistic_regression.png`
- `confusion_matrix_random_forest.png`
- `confusion_matrix_random_forest_(tuned).png`
- `confusion_matrix_xgboost.png`
- `confusion_matrix_xgboost_(tuned).png`
- `roc_curves.png`
- `shap_summary.png`
- `shap_feature_importance_bar.png`
- `lime_instance_explanation.png`

## Notes

- The notebook is designed as a single-source workflow: data -> model -> explanation -> report assets.
- If KaggleHub download fails in your environment, keep/use local `pima_diabetes.csv` directly and skip the download cells.
