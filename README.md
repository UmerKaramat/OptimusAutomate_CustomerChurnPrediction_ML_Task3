# Customer Churn Prediction using Machine Learning

## Overview

This project was developed as part of the Optimus Automate Machine Learning Internship.

The objective is to predict whether a customer is likely to leave (churn) using historical customer information. The project includes data preprocessing, handling class imbalance using SMOTE, training a Random Forest classifier, evaluating the model, and visualizing the results.

---

## Dataset

Dataset: Telco Customer Churn Dataset

The dataset contains customer information such as:

- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Internet Service
- Online Security
- Contract Type
- Payment Method
- Monthly Charges
- Total Charges

Target Variable:

- Churn (Yes / No)

---

## Project Workflow

1. Load the dataset
2. Perform Exploratory Data Analysis (EDA)
3. Handle missing values
4. Remove duplicate records
5. Encode categorical variables
6. Split the dataset into training and testing sets
7. Handle class imbalance using SMOTE
8. Scale numerical features
9. Train a Random Forest Classifier
10. Evaluate the model
11. Visualize the results
12. Display feature importance

---

## Machine Learning Algorithm

- Random Forest Classifier

---

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

---

## Visualizations

The project includes:

- Customer Churn Distribution
- Class Distribution Before and After SMOTE
- Confusion Matrix
- Top 10 Important Features

---

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Imbalanced-learn (SMOTE)

---

## Project Structure

```
OptimusAutomate_CustomerChurnPrediction
│
├── customer_churn_prediction.py
├── Telco_Customer_Churn.csv
├── README.md
├── requirements.txt
├── .gitignore
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python customer_churn_prediction.py
```

---

## Author

Umer Karamat

Machine Learning Virtual Internship

Optimus Automate