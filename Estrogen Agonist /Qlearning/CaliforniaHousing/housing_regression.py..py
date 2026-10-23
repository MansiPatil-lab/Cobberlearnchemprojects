
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import subprocess
import sys

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance

# STEP 1: Load the dataset
housing = fetch_california_housing(as_frame=True)

X = housing.data
y = housing.target

print("California Housing Dataset Loaded!")
print("Dataset Shape:", X.shape)

# STEP 2: Split the dataset
# Keep test data separate from model selection
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, random_state=42
)

# STEP 3: Create machine learning models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Support Vector Regression": make_pipeline(
        StandardScaler(),
        SVR()
    )
}

# STEP 4: Train and compare models
scores = {}

for name, model in models.items():
    print("\nTraining:", name)

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    score = r2_score(y_val, predictions)
    scores[name] = score

    print(f"Validation R² Score: {score:.4f}")

# STEP 5: Find the best model
best_name = max(scores, key=scores.get)
best_model = models[best_name]

print("\nBEST MODEL:", best_name)

# Retrain using all training/validation data
best_model.fit(X_train_val, y_train_val)

# Predict on the separate test set
y_pred = best_model.predict(X_test)

test_score = r2_score(y_test, y_pred)
print(f"Test R² Score: {test_score:.4f}")

# Find output folder
output_folder = Path(__file__).resolve().parent

# STEP 6: Enhancement 1
# Predicted vs Actual Prices

actual_prices = y_test.to_numpy() * 100000
predicted_prices = y_pred * 100000

fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(
    actual_prices,
    predicted_prices,
    alpha=0.25,
    color="steelblue",
    s=12
)

minimum = min(actual_prices.min(), predicted_prices.min())
maximum = max(actual_prices.max(), predicted_prices.max())

ax.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect Prediction"
)

ax.set_title("Actual vs Predicted Housing Prices")
ax.set_xlabel("Actual Housing Value ($)")
ax.set_ylabel("Predicted Housing Value ($)")
ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()

scatter_file = (
    output_folder / "California_Actual_vs_Predicted.png"
)

fig.savefig(scatter_file, dpi=300, format="png")
plt.close(fig)

print("\nScatter plot saved successfully!")

# STEP 7: Enhancement 2
# Identify important features

# Use a reproducible sample to keep calculation manageable
X_sample = X_test.sample(
    n=min(500, len(X_test)),
    random_state=42
)

y_sample = y_test.loc[X_sample.index]

importance = permutation_importance(
    best_model,
    X_sample,
    y_sample,
    n_repeats=3,
    random_state=42,
    scoring="r2"
)

feature_importance = pd.Series(
    importance.importances_mean,
    index=X.columns
).sort_values()

print("\nFEATURE IMPORTANCE:")
print(feature_importance.sort_values(ascending=False))

# Create feature importance graph
fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    feature_importance.index,
    feature_importance.values,
    color="seagreen"
)

ax.set_title("California Housing Feature Importance")
ax.set_xlabel("Decrease in R² When Feature Is Shuffled")
ax.set_ylabel("Housing Features")
ax.grid(axis="x", alpha=0.3)

fig.tight_layout()

importance_file = (
    output_folder / "California_Feature_Importance.png"
)

fig.savefig(importance_file, dpi=300, format="png")
plt.close(fig)

print("\nFeature importance graph saved successfully!")

print("\nALL FILES SAVED:")
print(scatter_file)
print(importance_file)

# STEP 8: Open images automatically on Mac
if sys.platform == "darwin":
    subprocess.run(["open", str(scatter_file)])
    subprocess.run(["open", str(importance_file)])

print("\nProgram completed successfully!")
