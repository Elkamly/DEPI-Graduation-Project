# Diabetes Risk Prediction & Patient Segmentation

An end-to-end Machine Learning project that estimates diabetes/prediabetes risk from health-survey information and groups individuals into interpretable health profiles using K-Means clustering.

The project includes a complete ML workflow, model evaluation, experiment tracking (optional), a saved model bundle, and an interactive Streamlit web application.

---

## 1. Project Overview

The project addresses two tasks:

**A. Diabetes Risk Prediction**
- Estimates the probability of diabetes/prediabetes using 21 survey-based features.
- Uses a tuned Histogram Gradient Boosting classifier.
- Applies a selected classification threshold to prioritize recall for screening purposes.
- Does not require laboratory test results.

**B. Patient Segmentation**
- Uses K-Means clustering to identify 4 health profiles.
- Applies StandardScaler before clustering.
- Uses 15 health and lifestyle features.
- Uses PCA to visualize the resulting segments.
- Keeps segmentation separate from the classification model.

## 2. Dataset

**Source:** CDC Behavioral Risk Factor Surveillance System (BRFSS), 2015 — Diabetes Health Indicators.

| Dataset information | Value |
|---|---:|
| Original records | 253,680 |
| Records after removing duplicates | 229,474 |
| Prediction features | 21 |
| Target variable | `Diabetes_binary` |

The target variable combines diabetes and prediabetes into one positive class.

### Main feature categories

- Demographics: Sex, Age, Education, Income.
- Medical history: High blood pressure, High cholesterol, Stroke, Heart disease.
- Lifestyle: Smoking, Physical activity, Fruit and vegetable consumption, Heavy drinking.
- Health status: BMI, General health, Physical health, Mental health, Walking difficulty.
- Healthcare access: Health coverage and cost-related access to medical care.

**Dataset location:**

`data/diabetes_health_indicators.csv`

The dataset is included in this project repository.

## 3. Machine Learning Workflow

The training notebook (`diabetes_risk_segmentation.ipynb`) contains the following stages:

1. Data loading and preprocessing.
2. Exploratory Data Analysis (EDA).
3. Stratified train/test split (80% / 20%).
4. Model comparison using 5-fold cross-validation:
   - Logistic Regression
   - Random Forest
   - Histogram Gradient Boosting
5. Hyperparameter tuning using RandomizedSearchCV.
6. Decision threshold selection using out-of-fold predictions.
7. Final evaluation on the held-out test set.
8. Feature importance analysis using permutation importance.
9. Patient segmentation using K-Means.
10. Segment visualization using PCA.
11. Model export using Joblib.
12. Optional experiment tracking using MLflow.

## 4. Model Performance

The following results are reported on the held-out test set:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.819 |
| PR-AUC | 0.447 |
| Recall | 81% |
| Precision | 31% |

**Selected classification threshold:** approximately 0.14.

The threshold was selected to achieve approximately 80% recall, prioritizing the identification of positive cases for screening.

These results describe performance on the project's test split and do not establish clinical validity.

## 5. Patient Segmentation

The K-Means model identifies four health profiles:

| Segment | Profile |
|---|---|
| 1 | Healthy & Active |
| 2 | Poor Diet, Otherwise Healthy |
| 3 | Older with Cardiometabolic Risk |
| 4 | Poor Health & Limited Mobility |

The clusters are created from health and lifestyle features without using the prediction target as a clustering input.

The segment names are descriptive interpretations of the resulting cluster profiles, not medical diagnoses.

## 6. Project Structure

```text
Diabetes_Risk_Project/
│
├── app.py
├── diabetes_risk_segmentation.ipynb
├── README.md
│
├── data/
│   ├── diabetes_health_indicators.csv
│   └── README.txt
│
├── models/
│   └── diabetes_bundle.joblib
│
├── requirements.txt
└── requirements-mlflow.txt
```

## 7. Installation & Setup

### Prerequisites

- Python 3.13
- VS Code
- Python extension
- Jupyter extension

### Step 1 — Clone the repository

```bash
git clone https://github.com/Elkamly/DEPI-Graduation-Project.git
```

Navigate to the project directory:

```bash
cd DEPI-Graduation-Project/Diabetes_Risk_Project
```

### Step 2 — Create a virtual environment

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3 — Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4 — Select the Python environment in VS Code

1. Open the project folder in VS Code.
2. Open `diabetes_risk_segmentation.ipynb`.
3. Select the `.venv` Python interpreter as the notebook kernel.

If the environment does not appear as a kernel, install and register IPykernel:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name diabetes-risk --display-name "Python (Diabetes Risk)"
```

---

## 8. Running the Streamlit Application

The repository includes a trained model bundle, so the application can run without retraining.

From the `Diabetes_Risk_Project` directory:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, usually:

`http://localhost:8501`

### Application Features

- Interactive patient information form.
- Low-risk and high-risk example inputs.
- Estimated diabetes/prediabetes risk.
- Risk classification.
- Patient health profile and segment assignment.
- What-if scenario analysis.
- Model information and evaluation metrics.

The application calculates BMI from the entered height and weight.

## 9. Retraining the Models

To reproduce the training workflow:

1. Confirm that the dataset exists at:

   `data/diabetes_health_indicators.csv`

2. Open:

   `diabetes_risk_segmentation.ipynb`

3. Select the project Python environment.
4. Run the notebook cells in order.

The notebook trains and evaluates the classification model, builds the K-Means segmentation model, and exports the artifacts to:

`models/diabetes_bundle.joblib`

**Important:** Retraining overwrites the existing model bundle. The Streamlit application uses this saved bundle to make predictions and assign patient segments.

## 10. MLflow Experiment Tracking (Optional)

MLflow is used for experiment tracking and logging model parameters, metrics, and model artifacts.

It is optional and is not required to run the Streamlit application or load the existing trained model.

To install the optional dependencies:

```bash
python -m pip install -r requirements-mlflow.txt
```

The notebook attempts to initialize MLflow tracking. If MLflow is unavailable or tracking fails, the trained model bundle has already been exported and remains usable.

For Databricks tracking, configure credentials through environment variables. Never commit access tokens or credentials to GitHub.

## 11. Limitations & Responsible Use

- The dataset is based on self-reported survey responses collected in 2015.
- The target combines diabetes and prediabetes.
- The model does not use laboratory measurements such as HbA1c or fasting blood glucose.
- The results are estimates based on the dataset and are not a medical diagnosis.
- The model has not been established as clinically validated for different populations or healthcare settings.

**This project is intended for educational and research purposes only. It must not replace professional medical advice, diagnosis, or laboratory testing.**

---

## 12. Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Joblib
- Streamlit
- MLflow (optional)
- Jupyter Notebook

---

**Project:** DEPI Graduation Project — Diabetes Risk Prediction & Patient Segmentation  
**Repository:** [DEPI-Graduation-Project](https://github.com/Elkamly/DEPI-Graduation-Project)