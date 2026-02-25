# Step 1: Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler # to normalize the data
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib  # for saving the model

# Step 2: Load the dataset (same CSV)
wdbc_data = pd.read_csv("C:/Users/user/Downloads/data.csv")

# Step 3: Drop unwanted columns
wdbc_data = wdbc_data.drop(columns=['id', wdbc_data.columns[-1]])

# Step 4: Clean column names
wdbc_data.columns = wdbc_data.columns.str.lower().str.replace(' ', '_').str.replace('(', '').str.replace(')', '')

# Step 5: the diagnosis column
wdbc_data['diagnosis'] = wdbc_data['diagnosis'].map({'B':'Benign', 'M':'Malignant'})

# Step 6: Split features and target
X = wdbc_data.drop('diagnosis', axis=1) 
y = wdbc_data['diagnosis']

# Step 7: Normalize features using MinMaxScaler (like your R normalization)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Step 8: Split dataset into train and test
X_train, X_test = X_scaled[:469], X_scaled[469:]
y_train, y_test = y[:469], y[469:]

# Step 9: Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

# Step 10: Make predictions
y_pred = rf_model.predict(X_test)

# Step 11: Evaluate model performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 12: Save the trained model and scaler
joblib.dump(rf_model, "wdbc_rf_model.pkl")
joblib.dump(scaler, "wdbc_scaler.pkl")

print("Random Forest model and scaler saved successfully!")