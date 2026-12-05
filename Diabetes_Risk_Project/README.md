# Diabetes Risk Prediction and Patient Segmentation

Predicts a person's diabetes/prediabetes risk from 21 health-survey answers (no lab tests) and assigns them to one of 4 health profiles.

**Data:** CDC BRFSS 2015 diabetes health indicators (253,680 rows → 229,474 after removing duplicates).

## Results (20% held-out test set)
| Metric | Value |
|---|---|
| ROC-AUC | 0.819 |
| PR-AUC | 0.447 (no-skill = 0.153) |
| Recall (threshold 0.14) | 81% |
| Precision (threshold 0.14) | 31% |

Segments (K-Means, k = 4): Healthy & Active (4% diabetic) · Poor Diet, Otherwise Healthy (14%) · Older with Cardiometabolic Risk (21%) · Poor Health & Limited Mobility (33%).

## Project structure
```
diabetes_risk_segmentation.ipynb   training notebook (EDA, models, tuning, segmentation, MLflow, export)
app.py                             Streamlit UI
models/diabetes_bundle.joblib      trained models used by the app (made by the notebook)
data/diabetes_health_indicators.csv   put the dataset here
requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```
To retrain: put `diabetes_health_indicators.csv` in `data/` and run the notebook top to bottom. It overwrites `models/diabetes_bundle.joblib`. The raw CSV is not included in this ZIP; the app can run using the included trained bundle.

> The saved model was made with scikit-learn 1.9.1. If the app shows a version or unpickling error, run the notebook once on your machine to recreate the model file.

## Optional: MLflow / Databricks
MLflow is optional and is not required to run the Streamlit app or use the included trained bundle. The notebook skips experiment tracking if MLflow cannot be imported; the trained bundle is exported before the tracking cell. To enable tracking, install `requirements-mlflow.txt`. The notebook never stores credentials. To log to Databricks, set environment variables before running:
```python
import os
os.environ["DATABRICKS_HOST"] = "https://<your-workspace>.cloud.databricks.com"
os.environ["DATABRICKS_TOKEN"] = userdata.get("DATABRICKS_TOKEN")   # Colab secrets
os.environ["MLFLOW_EXPERIMENT"] = "/Users/<you>/diabetes"
```
Without them, runs are saved locally in `mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Limitations
Self-reported 2015 survey data; diabetes and prediabetes are combined in one label; the output is a risk estimate, **not a diagnosis**.
