# CREDISENSE | Credit Risk Analytics & Default Prediction

\<p align="center">   \<strong>An End-to-End Machine Learning Platform for Intelligent Credit Card Default Risk Assessment\</strong> \</p>

\<p align="center">   \<a href="[https://credisense-credit-risk.streamlit.app/](https://credisense-credit-risk.streamlit.app/)">     \<img src="[https://img.shields.io/badge/Live%20Demo-Launch%20CREDISENSE-00A6A6?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Live%20Demo-Launch%20CREDISENSE-00A6A6?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Live Demo"/>   \</a>   \<a href="[https://github.com/anshulagg2730/CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction](https://github.com/anshulagg2730/CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction)">     \<img src="[https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge\&logo=github)" alt="GitHub Repository"/>   \</a> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square\&logo=python\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/Machine%20Learning-CatBoost-orange?style=flat-square](https://img.shields.io/badge/Machine%20Learning-CatBoost-orange?style=flat-square)"/>   \<img src="[https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=flat-square\&logo=streamlit\&logoColor=white)"/>   \<img src="[https://img.shields.io/badge/Status-Deployed-success?style=flat-square](https://img.shields.io/badge/Status-Deployed-success?style=flat-square)"/> \</p>

---

## 📌 Project Overview

**CREDISENSE** is an end-to-end Machine Learning-powered Credit Card Default Risk Prediction platform designed to estimate customer default probabilities and provide interactive credit risk insights.

Developed using Python, CatBoost, Scikit-learn, and Streamlit, CREDISENSE integrates data preprocessing, feature engineering, model comparison, threshold optimization, and interactive prediction capabilities into a unified web application.

The platform allows users to assess customer financial information, estimate default probabilities, explore model performance, and understand the features influencing credit risk predictions.

**Live Application:** [https://credisense-credit-risk.streamlit.app/](https://credisense-credit-risk.streamlit.app/)

---

## ✨ Key Features

- **Intelligent Risk Assessment:** Generates customer-specific credit default probability predictions.
- **CatBoost ML Pipeline:** Uses a trained CatBoost classification pipeline with saved preprocessing.
- **Interactive Dashboard:** Provides a modern, responsive interface for exploring credit risk insights.
- **Model Performance Analysis:** Compares multiple machine learning algorithms using standard evaluation metrics.
- **Feature Intelligence:** Displays feature importance to help understand influential prediction variables.
- **Risk Categorization:** Classifies customers into Low, Medium, and High risk categories.
- **Optimized Decision Threshold:** Uses a saved classification threshold of 0.62.
- **CSV Export:** Allows users to download customer assessment results.

---

## 🖥️ Application Modules

| Module               | Functionality                                                                                |
| -------------------- | -------------------------------------------------------------------------------------------- |
| Overview             | Displays the selected model, decision threshold, input variables, and application navigation |
| Customer Assessment  | Accepts customer financial details and generates default risk predictions                    |
| Model Insights       | Presents model comparison and threshold evaluation results                                   |
| Feature Intelligence | Explores feature importance and influential model features                                   |

---

## 🧠 Machine Learning Workflow

CREDISENSE follows a structured machine learning pipeline:

1. Dataset loading and exploratory data analysis
2. Data preprocessing and transformation
3. Feature engineering
4. Training and comparison of machine learning models
5. Model evaluation using classification metrics
6. Decision threshold selection
7. Model serialization and configuration saving
8. Deployment of the trained model through Streamlit

### Models Evaluated

The project compares the following machine learning algorithms:

- CatBoost
- Random Forest
- XGBoost
- LightGBM
- Logistic Regression

### Evaluation Metrics

Model performance is analyzed using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

### Selected Model: CatBoost

The deployed application uses a trained **CatBoost classification pipeline**.

The saved pipeline includes preprocessing and classification components, allowing customer inputs to be processed consistently during prediction.

---

## ⚙️ Feature Engineering

CREDISENSE uses 30 input features, consisting of 23 original customer attributes and 7 engineered features.

The engineered features are calculated from six months of billing and repayment information.

| Feature               | Description                                |
| --------------------- | ------------------------------------------ |
| AVG_BILL_AMT          | Average bill amount across six months      |
| AVG_PAYMENT_AMT       | Average payment amount across six months   |
| TOTAL_BILL_AMT        | Total bill amount across six months        |
| TOTAL_PAYMENT_AMT     | Total payment amount across six months     |
| PAYMENT_TO_BILL_RATIO | Ratio of total payments to total bills     |
| MAX_REPAYMENT_STATUS  | Maximum repayment status across six months |
| MONTHS_WITH_DELAY     | Number of months with delayed repayment    |

These additional features help represent customer billing and repayment behaviour in a more informative way.

---

## 📊 Risk Assessment & Prediction Logic

The application displays customer risk using three probability-based categories.

| Default Probability | Risk Category  |
| ------------------- | -------------- |
| Below 20%           | 🟢 Low Risk    |
| 20% to below 35%    | 🟡 Medium Risk |
| 35% and above       | 🔴 High Risk   |

### Binary Classification Threshold

The deployed model uses the saved decision threshold:

**0.62 (62%)**

Classification rule:

- Probability ≥ 0.62 → **Class 1: Default**
- Probability < 0.62 → **Class 0: No Default**

**Important:** Risk categorization and binary classification are separate mechanisms. For example, a customer can be categorized as Medium Risk but still receive Class 0 (No Default) because the predicted probability is below the classification threshold.

---

## 🛠️ Technology Stack

| Category                | Technologies              |
| ----------------------- | ------------------------- |
| Programming Language    | Python                    |
| Machine Learning        | CatBoost, Scikit-learn    |
| Data Processing         | Pandas, NumPy             |
| Data Visualization      | Plotly, Matplotlib        |
| Model Persistence       | Joblib                    |
| Web Application         | Streamlit                 |
| Development Environment | Google Colab              |
| Version Control         | Git, GitHub               |
| Deployment              | Streamlit Community Cloud |

---

## 📁 Repository Structure

```text
CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction/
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

| File                                 | Description                                      |
| ------------------------------------ | ------------------------------------------------ |
| `app.py`                             | Main Streamlit web application                   |
| `final_catboost_model.joblib`        | Serialized CatBoost classification pipeline      |
| `catboost_config.json`               | Saved model configuration and decision threshold |
| `advanced_model_comparison.csv`      | Machine learning model comparison results        |
| `catboost_feature_importance.csv`    | Feature importance values                        |
| `optimized_threshold_comparison.csv` | Decision threshold evaluation results            |
| `requirements.txt`                   | Required Python packages                         |

---

## 🚀 Installation & Local Setup

Follow these instructions to run CREDISENSE locally.

### 1. Clone the Repository

```bash
git clone https://github.com/anshulagg2730/CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd CREDISENSE-Credit-Risk-Analytics-and-Default-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## ☁️ Deployment

CREDISENSE is deployed on **Streamlit Community Cloud** and connected to its GitHub repository.

Deployment configuration:

- Main application file: `app.py`
- Dependency file: `requirements.txt`
- Python runtime: 3.11
- Scikit-learn: 1.6.1
- Saved CatBoost model and configuration files are loaded during application startup.

🌐 **Live Demo:** [https://credisense-credit-risk.streamlit.app/](https://credisense-credit-risk.streamlit.app/)

---

## 🧪 Testing & Validation

The deployed application was tested using two sample customer profiles.

| Test Case        | Default Probability | Risk Category | Predicted Class |
| ---------------- | ------------------: | ------------- | --------------- |
| High-risk sample |              92.88% | High Risk     | 1 – Default     |
| Second sample    |              29.12% | Medium Risk   | 0 – No Default  |

Both test cases successfully generated predictions using the deployed CatBoost pipeline and configured decision threshold.

---

## 🔐 Model & Deployment Integrity

The deployed application preserves the original trained model and its configuration.

- Original CatBoost pipeline is used for predictions.
- Original feature order and feature engineering are preserved.
- Decision threshold remains fixed at 0.62.
- Probability calibration is not applied.
- The saved model is loaded using Joblib.
- The model is not retrained during normal application usage.

---

## ⚠️ Disclaimer

CREDISENSE is an educational and analytical machine learning project developed for demonstration and learning purposes.

The predictions represent model-generated estimates and should not be considered professional financial advice or used as the sole basis for real-world lending or credit approval decisions.

---

## 👨‍💻 Project Developer

**Anshul Aggarwal**

B.Tech — Computer Science & Engineering
Specialization: Artificial Intelligence & Machine Learning

**Role:** Machine Learning & Application Developer

[GitHub Profile](https://github.com/anshulagg2730)

---

\<p align="center">   \<strong>CREDISENSE\</strong>   \<br/>   \<em>Understand Risk. Make Smarter Decisions.\</em>   \<br/>\<br/>   Built with Python, Machine Learning & Streamlit. \</p>
