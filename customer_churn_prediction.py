# =========================
# Import Required Libraries
# =========================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE

# =========================
# Load Dataset
# =========================

df = pd.read_csv("Telco_Customer_Churn.csv")

pd.set_option("display.max_columns", None)

print("=" * 60)
print("TELCO CUSTOMER CHURN PREDICTION")
print("=" * 60)

# Display dataset information
print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

# =========================
# Exploratory Data Analysis
# =========================

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

plt.figure(figsize=(6, 4))
df["Churn"].value_counts().plot(kind="bar")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# =========================
# Data Cleaning
# =========================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"],errors="coerce")

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"],errors="coerce")

df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].median())

df["PaymentMethod"] = df["PaymentMethod"].fillna(df["PaymentMethod"].mode()[0])

# Remove duplicate rows
df = df.drop_duplicates()

print("\nDataset Shape After Cleaning:")
print(df.shape)

# =========================
# Encode Categorical Features
# =========================

encoder = LabelEncoder()

categorical_columns = [
    "gender","Partner","Dependents","PhoneService","MultipleLines","InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies","Contract","PaperlessBilling","PaymentMethod","Churn"
]

for column in categorical_columns:
    df[column] = encoder.fit_transform(df[column])

# =========================
# Features and Target
# =========================

X = df.drop(columns=["customerID","Churn"])

y = df["Churn"]

# =========================
# Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42)

print("\nClass Distribution Before SMOTE")

print(y_train.value_counts())

# =========================
# Handle Class Imbalance
# =========================

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(
    X_train,
    y_train
)

print("\nClass Distribution After SMOTE")

print(y_train.value_counts())

# Visualize Before and After SMOTE

plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
y.value_counts().plot(kind="bar")
plt.title("Original Classes")

plt.subplot(1,2,2)
y_train.value_counts().plot(kind="bar")
plt.title("After SMOTE")

plt.tight_layout()
plt.show()

# =========================
# Feature Scaling
# =========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# =========================
# Train Random Forest Model
# =========================

rf = RandomForestClassifier(n_estimators=100,random_state=42)

rf.fit(X_train,y_train)

# Predict Test Data

rf_predictions = rf.predict(X_test)

# =========================
# Model Evaluation
# =========================

accuracy = accuracy_score(y_test,rf_predictions)

precision = precision_score(y_test,rf_predictions)

recall = recall_score(y_test,rf_predictions)

f1 = f1_score(y_test,rf_predictions)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# =========================
# Confusion Matrix
# =========================

cm = confusion_matrix(y_test,rf_predictions)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test,rf_predictions))

# =========================
# Feature Importance
# =========================

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance_df = importance_df.sort_values(by="Importance",ascending=False)

print("\n" + "=" * 60)
print("TOP 10 IMPORTANT FEATURES")
print("=" * 60)

print(importance_df.head(10))

# =========================
# Confusion Matrix Plot
# =========================

disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["No", "Yes"])

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.show()

# =========================
# Feature Importance Plot
# =========================

top_features = importance_df.head(10)

plt.figure(figsize=(8,5))

plt.bar(top_features["Feature"],top_features["Importance"])

plt.title("Top 10 Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.show()
