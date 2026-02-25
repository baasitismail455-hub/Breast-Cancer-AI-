import joblib
import numpy as np

# Load model and scaler
model = joblib.load("wdbc_top7_rf_model.pkl")
scaler = joblib.load("wdbc_top7_scaler.pkl")

features = [
    "area_worst",
    "perimeter_worst",
    "concave_points_mean",
    "concave_points_worst",
    "radius_worst",
    "perimeter_mean",
    "concavity_mean"
]

def predict():
    print("\nEnter breast cancer screening values:")
    values = []

    for f in features:
        val = float(input(f"{f}: "))
        values.append(val)

    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled).max()

    label = "Malignant" if pred == 1 else "Benign"
    return label, prob

if __name__ == "__main__":
    label, confidence = predict()
    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence:.2f}")
