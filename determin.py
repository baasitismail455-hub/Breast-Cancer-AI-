import joblib
import pandas as pd
import matplotlib.pyplot as plt


# Load model and feature names
rf_model = joblib.load("wdbc_rf_model.pkl")

feature_names = [
    'radius_mean','texture_mean','perimeter_mean','area_mean','smoothness_mean',
    'compactness_mean','concavity_mean','concave_points_mean','symmetry_mean','fractal_dimension_mean',
    'radius_se','texture_se','perimeter_se','area_se','smoothness_se',
    'compactness_se','concavity_se','concave_points_se','symmetry_se','fractal_dimension_se',
    'radius_worst','texture_worst','perimeter_worst','area_worst','smoothness_worst',
    'compactness_worst','concavity_worst','concave_points_worst','symmetry_worst','fractal_dimension_worst'
]

# Get feature importances
importances = rf_model.feature_importances_
feat_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_imp = feat_imp.sort_values(by='Importance', ascending=False)

# Top 7 features
top7 = feat_imp.head(7)
print(top7)

# Optional: visualize
plt.figure(figsize=(8,6))
plt.barh(top7['Feature'], top7['Importance'])
plt.gca().invert_yaxis()
plt.title("Top 7 Features Determining Breast Cancer Outcome")
plt.show()