# CREDISENSE | Credit Risk Analytics & Default Prediction

### An End-to-End Machine Learning Platform for Intelligent Credit Card Default Risk Assessment

**Understand Risk. Make Smarter Decisions.**

[**Live Demo – Launch CREDISENSE**](https://credisense-credit-risk.streamlit.app/) · [GitHub Repository](https://github.com/anshulagg2730/CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction)

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/) [![Machine Learning](https://img.shields.io/badge/Machine%20Learning-CatBoost-orange)](https://catboost.ai/) [![Framework](https://img.shields.io/badge/Framework-Streamlit-red)](https://streamlit.io/) [![Status](https://img.shields.io/badge/Status-Deployed-success)](https://credisense-credit-risk.streamlit.app/)

---

## 1. Project Overview

**CREDISENSE** is a machine learning-powered web application designed to predict credit card default probability and provide meaningful insights into customer credit risk.

The application uses a trained CatBoost classification pipeline to analyze customer financial information, repayment history, and billing patterns to estimate default probabilities and categorize customers into different risk levels.

CREDISENSE integrates data preprocessing, feature engineering, model evaluation, threshold optimization, interactive visualization, and downloadable assessment reports into one platform.

**Project Objective:** To demonstrate how machine learning can support data-driven credit risk analysis and help understand customer repayment behaviour.

## 2. Key Features

- **Credit Default Prediction:** Estimates the probability of a customer defaulting on credit card payments.
- **Customer Risk Assessment:** Categorizes customers into Low, Medium, and High risk levels.
- **CatBoost Classification:** Uses a trained and serialized machine learning pipeline.
- **Interactive Dashboard:** Provides a clean and user-friendly Streamlit interface.
- **Bilingual Interface:** Supports English and Hindi language selection.
- **Model Comparison:** Displays evaluation and comparison results of multiple machine learning algorithms.
- **Feature Intelligence:** Visualizes feature importance values from the trained model.
- **Threshold Optimization:** Uses a saved classification threshold of 0.62.
- **PDF Risk Report:** Allows users to download a customer assessment report containing prediction details and risk information.
- **CSV Export:** Supports downloading customer assessment information.
- **Help & User Guide:** Provides instructions for customer assessment, understanding predictions, reports, and model information.

## 3. Application Modules

| **Module** | **Description** |
|---|---|
| Overview | Displays project introduction, model status, key metrics, and workspace navigation. |
| Customer Assessment | Accepts customer profile, repayment history, billing, and payment information to generate risk predictions. |
| Model Insights | Presents model comparison and threshold evaluation results. |
| Feature Intelligence | Displays feature importance and influential model variables. |
| Help & User Guide | Explains application usage, prediction interpretation, risk categories, and report downloads. |

### Customer Assessment & Reporting

Users can enter customer financial information and repayment details to generate a risk assessment.

After a successful assessment, the application displays:

- Estimated default probability
- Predicted class (Default / No Default)
- Customer risk category
- Configured decision threshold

Users can also download assessment information as a CSV file and generate a PDF risk report.

### Bilingual User Interface

CREDISENSE provides English and Hindi language options to improve accessibility and usability.

Users can switch between the supported languages through the language selector without changing the underlying machine learning model or prediction calculations.

## 4. Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. Dataset loading and exploratory data analysis.
2. Data preprocessing and transformation.
3. Feature engineering.
4. Training and comparison of machine learning models.
5. Model evaluation using classification metrics.
6. Decision threshold selection.
7. Model serialization and configuration saving.
8. Integration with the Streamlit application.
9. Deployment using Streamlit Community Cloud.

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

The application uses the saved model rather than retraining it during normal usage.

## 5. Feature Engineering

The application uses **30 input features**, consisting of 23 original customer attributes and 7 engineered features.

The engineered features are derived from six months of billing and repayment information.

| **Engineered Feature** | **Description** |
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

| **Default Probability** | **Risk Category** |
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

| **Category** | **Technologies** |
|---|---|
| Programming Language | Python |
| Machine Learning | CatBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Model Persistence | Joblib |
| Web Framework | Streamlit |
| Development Environment | Google Colab |
| Notebook Format | Jupyter Notebook (`.ipynb`) |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

## 8. Repository Structure

```text
CREDISENSE/
│
├── app.py
├── Credit_Card_Default_Risk_Prediction_CREDISENSE_Project.ipynb
├── default+of+credit+card+clients.zip
├── requirements.txt
├── README.md
├── .gitignore
│
├── .devcontainer/
│
├── .streamlit/
│   └── config.toml
│
├── final_catboost_model.joblib
├── catboost_config.json
│
├── advanced_model_comparison.csv
├── catboost_feature_importance.csv
└── optimized_threshold_comparison.csv
```

### Important Files

| **File** | **Purpose** |
|---|---|
| `app.py` | Main Streamlit application, user interface, and prediction workflow |
| `Credit_Card_Default_Risk_Prediction_CREDISENSE_Project.ipynb` | Google Colab notebook containing the credit risk model development, training, and evaluation workflow |
| `default+of+credit+card+clients.zip` | Original UCI Credit Card Default Clients dataset used for model development |
| `final_catboost_model.joblib` | Trained CatBoost pipeline |
| `catboost_config.json` | Saved model configuration and decision threshold |
| `advanced_model_comparison.csv` | Model comparison results |
| `catboost_feature_importance.csv` | Feature importance values |
| `optimized_threshold_comparison.csv` | Threshold evaluation results |
| `requirements.txt` | Project dependencies |
| `.streamlit/config.toml` | Streamlit application configuration |
| `.gitignore` | Specifies files and folders excluded from Git tracking |

### Dataset Source & Attribution

**Dataset:** Default of Credit Card Clients

**Source:** UCI Machine Learning Repository

**Original Researcher:** I-Cheng Yeh

**Dataset DOI:** [https://doi.org/10.24432/C55S3H](https://doi.org/10.24432/C55S3H)

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The original dataset is included in this repository as `default+of+credit+card+clients.zip`.

Dataset citation:

Yeh, I-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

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

| **Configuration** | **Value** |
|---|---|
| Main File | `app.py` |
| Python Version | 3.11 |
| Scikit-learn Version | 1.6.1 |
| Deployment Platform | Streamlit Community Cloud |

**Live Application:** [https://credisense-credit-risk.streamlit.app/](https://credisense-credit-risk.streamlit.app/)

## 11. Testing & Validation

The deployed application was tested using sample customer profiles.

| **Test Case** | **Predicted Probability** | **Risk Category** | **Prediction** |
|---|---|---|---|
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
- Language selection does not change model calculations or prediction logic.

## 13. Future Enhancements

Potential future improvements for CREDISENSE include:

- Batch prediction for multiple customer records.
- Explainable AI using SHAP values.
- Customer assessment history.
- Advanced downloadable analytics reports.
- Additional interactive model monitoring features.

## 14. Disclaimer

CREDISENSE is an educational and analytical machine learning project developed for learning and demonstration purposes.

Its predictions are model-generated estimates and should not be treated as professional financial advice or used as the sole basis for real-world lending or credit approval decisions.

## 15. Project Developer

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
