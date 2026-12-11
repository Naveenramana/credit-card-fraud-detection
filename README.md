# Credit Card Fraud Detection System

## 1. Project Overview

The Credit Card Fraud Detection System is a machine learning project that identifies potentially fraudulent credit card transactions.

The system uses machine learning classification algorithms to classify transactions as legitimate or fraudulent. A Streamlit web application allows users to analyze transactions, view predictions, and access recent prediction history.

## 2. Project Objectives

- Develop a machine learning model to detect potentially fraudulent transactions.
- Classify transactions as legitimate or fraudulent.
- Handle the imbalance between legitimate and fraudulent transactions.
- Evaluate model performance using precision, recall, F1-score, and Average Precision.
- Build a web application to analyze transactions.
- Store prediction history using an SQLite database.

## 3. Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

Dataset source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- Original transactions: 284,807
- Input features: 30
- Target column: Class
- Class 0: Legitimate transaction
- Class 1: Fraudulent transaction

After removing duplicate records, the dataset contains 283,726 transactions.

## 4. Technologies Used

- Python: Main programming language.
- Pandas: Dataset loading and preprocessing.
- Scikit-learn: Machine learning and model evaluation.
- Matplotlib: Data visualization.
- Joblib: Saving and loading trained models.
- Streamlit: Web application interface.
- SQLite: Storing prediction history.

## 5. Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the dataset using Pandas.
2. Checked for missing values.
3. Identified and removed duplicate records.
4. Separated input features (X) and target variable (y).
5. Split the dataset into training and testing sets using an 80:20 ratio.
6. Used stratified splitting to preserve the class distribution.
7. Applied StandardScaler to the Time and Amount features.
8. Used class weights to address the imbalanced dataset.

## 6. Machine Learning Models

Two classification algorithms were trained.

### Logistic Regression

Logistic Regression was used to classify transactions. Class weighting was applied to help handle the imbalanced dataset.

### Random Forest

Random Forest combines multiple decision trees to make predictions. Class weighting was also applied to help handle class imbalance.

## 7. Model Evaluation

The models were evaluated using:

- Precision: Measures how many transactions predicted as fraud were actually fraudulent.
- Recall: Measures how many actual fraudulent transactions were correctly detected.
- F1-score: Balances precision and recall.
- Average Precision (PR-AUC): Evaluates performance across different precision-recall thresholds.
- Confusion Matrix: Shows correct and incorrect classifications.

### Model Performance Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision | 0.06 | 0.99 |
| Recall | 0.87 | 0.72 |
| F1-score | 0.11 | 0.83 |
| Average Precision | 0.6719 | 0.8119 |

Random Forest achieved a better balance between precision and recall, with a higher F1-score and Average Precision. Therefore, Random Forest was selected for the web application.

### Random Forest Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,650 | 1 |
| Actual Fraud | 27 | 68 |

## 8. Web Application

The project includes a Streamlit web application with the following features:

- Enter a transaction row number.
- Analyze a transaction using the trained Random Forest model.
- Display the predicted transaction category.
- Display the estimated fraud probability.
- Show the actual dataset label for comparison.
- Store prediction results in an SQLite database.
- Display recent prediction history.

## 9. Database

SQLite is used to store prediction records.

The database stores:

- Transaction ID
- Transaction amount
- Predicted class
- Fraud probability
- Actual transaction class
- Prediction date and time

## 10. Visualizations

The project generates the following visualizations:

- Transaction class distribution.
- Transaction class distribution in percentages.
- Logistic Regression confusion matrix.
- Random Forest confusion matrix.
- Model performance comparison using precision, recall, and F1-score.

The visualizations are saved in the outputs folder.

## 11. Project Structure

    Credit_Card_Fradulant/
    |
    |-- dataset/
    |   |-- creditcard.csv
    |
    |-- notebooks/
    |   |-- exploration.py
    |   |-- visualizations.py
    |
    |-- src/
    |   |-- train_model.py
    |   |-- database.py
    |
    |-- models/
    |   |-- logistic_regression.joblib
    |   |-- random_forest.joblib
    |
    |-- database/
    |   |-- fraud_alerts.db
    |
    |-- outputs/
    |   |-- class_distribution.png
    |   |-- class_distribution_percentage.png
    |   |-- logistic_regression_confusion_matrix.png
    |   |-- random_forest_confusion_matrix.png
    |   |-- model_comparison.png
    |
    |-- app.py
    |-- requirements.txt
    |-- README.md

## 12. How to Run the Project

### Step 1: Open the project folder

Open the project folder in your terminal.

### Step 2: Activate the virtual environment

For the existing WSL environment:

    source .venv-linux/bin/activate

### Step 3: Install dependencies

    pip install -r requirements.txt

### Step 4: Run the Streamlit application

    streamlit run app.py

### Step 5: Open the application

Streamlit will provide a local URL, usually:

    http://localhost:8501

Open this URL in your browser.

## 13. Conclusion

This project demonstrates how machine learning can be used to identify potentially fraudulent credit card transactions.

Both Logistic Regression and Random Forest were trained and evaluated. Based on the evaluation results, Random Forest was selected for the application because it achieved stronger precision, F1-score, and Average Precision.

The Streamlit application allows users to analyze transactions, view predictions, and store prediction history using SQLite.

This project provides practical experience in data preprocessing, handling imbalanced datasets, machine learning classification, model evaluation, data visualization, and web application development.

## 14. Screenshots

### Transaction Class Distribution
![Transaction Class Distribution](screenshots/class_distribution.png)

### Transaction Class Distribution (Percentage)
![Transaction Class Distribution Percentage](screenshots/class_distribution_percentage.png)

### Logistic Regression Confusion Matrix
![Logistic Regression Confusion Matrix](screenshots/logistic_regression_confusion_matrix.png)

### Random Forest Confusion Matrix
![Random Forest Confusion Matrix](screenshots/random_forest_confusion_matrix.png)

### Model Performance Comparison
![Model Performance Comparison](screenshots/model_comparison.png)
