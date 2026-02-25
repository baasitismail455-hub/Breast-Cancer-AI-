import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
#data = pd.read("C:/Users/user/Downloads/data.csv")
data = pd.read_csv("C:/Users/user/Downloads/data.csv")

# Clean columns
data = data.drop(columns=["id", "Unnamed: 32"], errors="ignore")
data.columns = data.columns.str.lower().str.replace(" ", "_")

# Encode target
data["diagnosis"] = data["diagnosis"].map({"B": 0, "M": 1})

# Top 7 selected features
top7_features = [
    "area_worst",
    "perimeter_worst",
    "concave_points_mean",
    "concave_points_worst",
    "radius_worst",
    "perimeter_mean",
    "concavity_mean"
]

X = data[top7_features]
y = data["diagnosis"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.18, random_state=42, stratify=y
)

# Scale features
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train_scaled, y_train)

# Evaluate
y_pred = rf.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model & scaler
joblib.dump(rf, "wdbc_top7_rf_model.pkl")
joblib.dump(scaler, "wdbc_top7_scaler.pkl")

print("\n Top-7 Random Forest model saved successfully!")
