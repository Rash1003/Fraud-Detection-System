# Intelligent Financial Fraud Detection and Explainable Anomaly Analysis
## 🚀 Live Demo

Try the deployed application here:

**[Open Fraud Detection System](https://intelligent-fraud-analysis.streamlit.app/)**

The application allows users to:
- Upload transaction CSV files.
- Analyse transactions using three machine learning models.
- Identify potentially fraudulent transactions and unusual patterns.
- Compare model predictions.
- Filter and download analysis results.

## 1. Project Overview

The **Intelligent Financial Fraud Detection System** is a machine learning-based application designed to analyse financial transaction data and identify potentially fraudulent transactions and unusual patterns.

The application allows users to upload a transaction dataset in CSV format and analyse it using three machine learning algorithms: Random Forest, Gradient Boosting and Isolation Forest.

It also uses SHAP (SHapley Additive exPlanations) to explain the predictions made by the Random Forest model.

The results are presented through an interactive Streamlit dashboard, where users can view predictions, filter suspicious transactions and download analysis reports.

## 2. Problem Statement

Financial transaction datasets may contain a large number of transactions, making it difficult to manually identify suspicious patterns.

This project aims to use machine learning techniques to analyse transaction data, identify potentially fraudulent transactions and detect unusual transaction behaviour.

## 3. Objectives

- Develop a machine learning-based fraud detection application.
- Identify potentially fraudulent transactions using supervised learning.
- Detect unusual transaction patterns using unsupervised learning.
- Compare the performance of different machine learning algorithms.
- Explain model predictions using SHAP.
- Provide an interactive dashboard for analysing results.
- Allow users to filter and download transaction analysis results.

## 4. Key Features

- **CSV Upload:** Upload financial transaction datasets.
- **Data Validation:** Check required columns, missing values and numeric data.
- **Fraud Prediction:** Analyse transactions using three machine learning models.
- **Anomaly Detection:** Identify unusual transaction patterns.
- **Model Comparison:** Compare model performance using evaluation metrics.
- **SHAP Explainability:** Understand which features influence Random Forest predictions.
- **Interactive Dashboard:** View transaction statistics and prediction summaries.
- **Transaction Filtering:** Filter transactions flagged by individual models or at least two models.
- **CSV Download:** Download filtered transaction analysis results.

## 5. Machine Learning Algorithms

### Random Forest
A supervised machine learning algorithm that uses multiple decision trees to classify transactions as legitimate or potentially fraudulent.

### Gradient Boosting
A supervised learning algorithm that builds models sequentially, with each new model attempting to improve upon previous predictions.

### Isolation Forest
An unsupervised anomaly detection algorithm that identifies unusual data points by isolating them from other observations.

### SHAP Explainability
SHAP is used to explain Random Forest predictions by showing how individual input features contribute towards a prediction.

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| SHAP | Model explainability |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Streamlit | Web application |
| Joblib | Saving and loading trained models |
| Jupyter Notebook | Data exploration and model development |
| Git and GitHub | Version control |

## 7. Dataset Information

This project uses the **ULB Credit Card Fraud Detection Dataset** available on Kaggle.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The original dataset contains:

- 284,807 transactions.
- 492 fraud-labelled transactions.
- 284,315 legitimate transactions.
- 31 columns, including Time, V1–V28, Amount and Class.

The `Class` column represents the actual dataset label:

- `0` – Legitimate transaction
- `1` – Fraud-labelled transaction

The V1–V28 columns contain anonymised PCA-transformed features.

The dataset is highly imbalanced, so evaluation considers precision, recall and F1-score rather than accuracy alone.

## 8. Model Performance

The following results were obtained using the held-out test dataset.

| Evaluation Metric | Random Forest | Gradient Boosting | Isolation Forest |
|---|---:|---:|---:|
| Accuracy | 99.95% | 99.82% | 96.07% |
| Precision | 97.10% | 47.83% | 3.28% |
| Recall | 70.53% | 81.05% | 78.95% |
| F1-Score | 81.71% | 60.16% | 6.30% |

**Note:** These are evaluation results from the project's test dataset. They are not guaranteed performance results for every newly uploaded dataset.

## 9. Project Structure

```text
Fraud Detection System/
│
├── data/
│   └── README.md
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│
├── models/
│   ├── random_forest.joblib
│   ├── gradient_boosting.joblib
│   └── isolation_forest.joblib
│
├── reports/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 10. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/Rash1003/Fraud-Detection-System
```

### Step 2: Navigate to the project folder

```bash
cd "Fraud Detection System"
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 6: Prepare the dataset and trained models

Download the Kaggle dataset and place `creditcard.csv` inside the `data/` folder.

Run the project notebooks in sequence to train the models and generate the required `.joblib` files inside the `models/` folder.

### Step 7: Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 11. Limitations

- The application analyses uploaded CSV transaction data; it does not connect directly to banks or payment gateways.
- It does not block or prevent transactions in real time.
- An anomaly detected by Isolation Forest is not necessarily fraudulent.
- The dataset contains anonymised features, limiting the interpretation of individual transaction attributes.
- The models' performance may vary with different datasets.
- The dataset represents a limited time period and may not represent all modern transaction patterns.

## 12. Future Scope

- Improve model performance through hyperparameter tuning.
- Explore additional anomaly detection techniques.
- Improve explainability across multiple models.
- Add more detailed transaction-level visualisations.
- Evaluate the system on additional datasets.
- Improve input validation and support for compatible transaction datasets.

## 13. Disclaimer

This project is developed for academic and educational purposes. Model predictions are indicators for further review and should not be treated as confirmation of financial fraud.

---

**Developed as an MCA academic project.**
