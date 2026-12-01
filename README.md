# CREDISENSE
### Credit Risk Analytics & Default Prediction

**An End-to-End Machine Learning Platform for Intelligent Credit Card Default Risk Assessment**

[**Live Demo – Launch CREDISENSE**](https://credisense-credit-risk.streamlit.app/) · [GitHub Repository](https://github.com/anshulagg2730/CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction)

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Machine Learning](https://img.shields.io/badge/Machine%20Learning-CatBoost-orange) ![Framework](https://img.shields.io/badge/Framework-Streamlit-red) ![Status](https://img.shields.io/badge/Status-Deployed-success)

---

## 1. Project Overview

**CREDISENSE** is a machine learning-powered web application designed to predict the probability of credit card default and provide meaningful insights into customer credit risk.

The application uses a trained CatBoost classification pipeline to analyze customer financial and repayment information, estimate default probabilities, and categorize customers into different risk levels.

It combines data preprocessing, feature engineering, model evaluation, threshold optimization, and interactive visualization in one platform.

**Project Objective:** To demonstrate how machine learning can support data-driven credit risk analysis and help understand customer repayment behaviour.

## 2. Key Features

- **Credit Default Prediction:** Estimates the probability of a customer defaulting on credit card payments.
- **Customer Risk Assessment:** Categorizes customers into Low, Medium, and High risk levels.
- **CatBoost Model:** Uses a trained and serialized machine learning pipeline.
- **Interactive Dashboard:** Provides an easy-to-use Streamlit interface.
- **Model Comparison:** Displays the evaluation and comparison of multiple ML algorithms.
- **Feature Importance:** Highlights variables that influence model predictions.
- **Threshold Optimization:** Uses a saved classification threshold of 0.62.
- **CSV Export:** Supports downloading customer assessment results.

## 3. Application Modules

| Module | Description |
|---|---|
| Overview | Displays project information, model status, and key application details. |
| Customer Assessment | Accepts customer information and generates default risk predictions. |
| Model Insights | Presents model comparison and threshold evaluation results. |
| Feature Intelligence | Displays feature importance and influential model variables. |

## 4. Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. Dataset loading and exploratory data analysis.
2. Data preprocessing and transformation.
3. Feature engineering.
4. Training and comparison of machine learning models.
5. Model evaluation using classification metrics.
6. Decision threshold selection.
7. Model serialization and configuration saving.
8. Deployment using Streamlit Community Cloud.

### Algorithms Evaluated

- CatBoost
- Random Forest
- XGBoost
- LightGBM
- Logistic Regression

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

### Selected Model: CatBoost

The deployed application uses a trained **CatBoost classification pipeline**.

The serialized pipeline is loaded using Joblib and retains the preprocessing and prediction components required to process customer inputs consistently.

## 5. Feature Engineering

The application uses **30 input features**, consisting of 23 original customer attributes and 7 engineered features.

The engineered features are derived from six months of billing and repayment information.

| Engineered Feature | Description |
|---|---|
| `AVG_BILL_AMT` | Average bill amount across six months |
| `AVG_PAYMENT_AMT` | Average payment amount across six months |
| `TOTAL_BILL_AMT` | Total bill amount across six months |
| `TOTAL_PAYMENT_AMT` | Total payment amount across six months |
| `PAYMENT_TO_BILL_RATIO` | Ratio of total payments to total bills |
| `MAX_REPAYMENT_STATUS` | Maximum repayment status across six months |
| `MONTHS_WITH_DELAY` | Number of months with delayed repayment |

These features help capture customer billing patterns and repayment behaviour.

## 6. Risk Assessment & Prediction Logic

CREDISENSE presents predicted default probability through three risk categories.

| Default Probability | Risk Category |
|---|---|
| Below 20% | Low Risk |
| 20% to below 35% | Medium Risk |
| 35% and above | High Risk |

### Classification Threshold

The deployed model uses a saved decision threshold of **0.62 (62%)**.

The binary classification rule is:

- Probability ≥ 0.62 → **Class 1: Default**
- Probability < 0.62 → **Class 0: No Default**

**Important:** Risk categorization and binary classification are separate mechanisms. A customer can be categorized as Medium Risk but still receive a No Default prediction if the probability is below 0.62.

## 7. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | CatBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Model Persistence | Joblib |
| Web Framework | Streamlit |
| Development Environment | Google Colab |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 8. Repository Structure

```text
CREDISENSE/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── final_catboost_model.joblib
├── catboost_config.json
│
├── advanced_model_comparison.csv
├── catboost_feature_importance.csv
└── optimized_threshold_comparison.csv
```

### Important Files

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `final_catboost_model.joblib` | Trained CatBoost pipeline |
| `catboost_config.json` | Saved model configuration and threshold |
| `advanced_model_comparison.csv` | Model comparison results |
| `catboost_feature_importance.csv` | Feature importance values |
| `optimized_threshold_comparison.csv` | Threshold evaluation results |
| `requirements.txt` | Project dependencies |

## 9. Run the Project Locally

Follow these steps to run CREDISENSE on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/anshulagg2730/CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction.git
```

### Step 2: Open the Project Directory

```bash
cd CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

Open the following address in your browser:

```text
http://localhost:8501
```

## 10. Deployment

CREDISENSE is deployed using **Streamlit Community Cloud** and connected to its GitHub repository.

| Configuration | Value |
|---|---|
| Main File | `app.py` |
| Python Version | 3.11 |
| Scikit-learn Version | 1.6.1 |
| Deployment Platform | Streamlit Community Cloud |

**Live Application:** [https://credisense-credit-risk.streamlit.app/](https://credisense-credit-risk.streamlit.app/)

## 11. Testing & Validation

The deployed application was tested using two sample customer profiles.

| Test Case | Predicted Probability | Risk Category | Prediction |
|---|---:|---|---|
| High-risk sample | 92.88% | High Risk | Class 1 – Default |
| Second sample | 29.12% | Medium Risk | Class 0 – No Default |

Both sample assessments successfully generated predictions using the deployed CatBoost pipeline.

## 12. Model Integrity

The deployed application preserves the original trained model and its configuration.

- Uses the saved CatBoost pipeline.
- Preserves the original feature order and feature engineering.
- Retains the configured decision threshold of 0.62.
- Does not apply additional probability calibration.
- Loads the trained model using Joblib.
- Does not retrain the model during normal application usage.

## 13. Disclaimer

CREDISENSE is an educational and analytical machine learning project developed for learning and demonstration purposes.

Its predictions are model-generated estimates and should not be treated as professional financial advice or used as the sole basis for real-world lending or credit approval decisions.

## 14. Project Developer

**Anshul Aggarwal**

B.Tech – Computer Science & Engineering  
Specialization: Artificial Intelligence & Machine Learning

**Role:** Machine Learning & Application Developer

### Connect With Me

- **GitHub:** [anshulagg2730](https://github.com/anshulagg2730)
- **LeetCode:** [Anshulagg30](https://leetcode.com/u/Anshulagg30/)
- **LinkedIn:** [Anshul Aggarwal](https://www.linkedin.com/in/anshul-aggarwal-1b8331325/)

---

### CREDISENSE
*Understand Risk. Make Smarter Decisions.*

Built with Python, Machine Learning & Streamlit.
