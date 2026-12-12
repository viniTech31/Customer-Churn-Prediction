# Customer Churn Prediction Using Feature Engineering

## Project Overview

This project implements a custom feature engineering and machine learning pipeline for predicting customer churn.

The system processes customer demographic information, usage patterns, payment delays, subscription details, and customer interactions to predict whether a customer is likely to leave a service.

## Objectives

- Analyze customer churn data.
- Perform custom feature engineering.
- Build a Scikit-learn machine learning pipeline.
- Apply numerical and categorical preprocessing.
- Perform feature selection.
- Train a Logistic Regression model.
- Evaluate performance using cross-validation.
- Save and reuse the trained model using Joblib.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   └── customer_churn.csv
│
├── models/
│   └── churn_pipeline.joblib
│
├── outputs/
│   ├── confusion_matrix.png
│   └── evaluation_results.txt
│
├── src/
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
└── requirements.txt
```

## Dataset Information

The dataset contains 20,991 customer records and 12 original columns.

It includes:
- Customer demographics
- Subscription information
- Usage frequency
- Support calls
- Payment delays
- Total spending
- Last interaction
- Churn status

Target variable: `Churn`

- 0 = Not Churn
- 1 = Churn

## Feature Engineering

Four additional features are created:

1. Average Spend: Calculates customer spending relative to tenure.
2. Usage Per Tenure: Measures customer usage relative to tenure.
3. Support Call Ratio: Measures support calls relative to tenure.
4. Customer Inactivity: Identifies customers with more than 15 days since their last interaction.

## Machine Learning Pipeline

The project uses a Scikit-learn pipeline containing:

1. Missing value imputation.
2. Numerical feature scaling.
3. Categorical feature encoding.
4. Feature selection using SelectKBest.
5. Logistic Regression classification.

## Model Evaluation

The model is evaluated using 5-fold Stratified Cross-Validation.

| Metric | Mean Score |
|---|---:|
| Accuracy | 96.52% |
| F1 Score | 98.20% |
| ROC AUC | 95.77% |

The dataset is imbalanced, so the classification report and confusion matrix are also considered when interpreting model performance.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Train the model

```bash
python src/train.py
```

### 2. Evaluate the model

```bash
python src/evaluate.py
```

### 3. Predict customer churn

```bash
python src/predict.py
```

## Model Saving

The trained machine learning pipeline is saved using Joblib:

`models/churn_pipeline.joblib`

The saved pipeline can be loaded and applied to new customer records without repeating the training process.

## Conclusion

This project demonstrates a complete feature engineering and machine learning workflow for customer churn prediction.

It combines data preprocessing, custom feature creation, feature selection, classification, cross-validation, model evaluation, and model persistence into a reusable pipeline.