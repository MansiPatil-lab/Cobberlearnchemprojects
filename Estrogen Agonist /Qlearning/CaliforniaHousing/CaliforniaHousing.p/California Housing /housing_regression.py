
# ==========================================
# STEP 2: LOAD AND EXPLORE THE DATASET
# ==========================================

# Import necessary libraries
import pandas as pd
from sklearn.datasets import fetch_california_housing

# Load the California Housing dataset
housing = fetch_california_housing()

# Convert dataset into a Pandas DataFrame
df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

# Add the target variable (house price)
df["MedHouseValue"] = housing.target

# 1. Display feature descriptions
print("\n========== FEATURE DESCRIPTIONS ==========")

for feature, description in zip(
    housing.feature_names,
    housing.DESCR.split("Attribute Information:")[1].split("Missing Attribute Values:")[0].split("\n")
):
    if description.strip():
        print(description.strip())

# 2. Display basic dataset information
print("\n========== DATASET INFORMATION ==========")
print(df.info())

# 3. Display basic statistics
print("\n========== BASIC STATISTICS ==========")
print(df.describe())

# 4. Display the first five rows
print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

# 5. Display dataset dimensions
print("\n========== DATASET SHAPE ==========")
print("Rows and Columns:", df.shape)

# 6. Check for missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# ==========================================
# STEP 3: TRAIN AND COMPARE REGRESSION MODELS
# ==========================================

# Import necessary libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

# Separate features (X) and target variable (y)
X = df.drop("MedHouseValue", axis=1)
y = df["MedHouseValue"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Create the four regression models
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
        SVR(kernel="rbf", C=10, epsilon=0.1)
    )
}

# Train each model and calculate its R-squared score
results = {}

print("\n========== REGRESSION MODEL RESULTS ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions using test data
    predictions = model.predict(X_test)

    # Calculate R-squared score
    score = r2_score(y_test, predictions)

    # Save the result
    results[name] = score

    print(f"{name} R-squared: {score:.4f}")

# Compare all model results
print("\n========== MODEL COMPARISON ==========")

for name, score in sorted(
    results.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{name}: {score:.4f}")

# Identify the best-performing model
best_model = max(results, key=results.get)

print("\n========== BEST MODEL ==========")
print("Best Performing Model:", best_model)
print("Best R-squared Score:", round(results[best_model], 4))

# ==========================================
# STEP 4: DATA VISUALIZATION
# ==========================================

import os
import matplotlib.pyplot as plt
import seaborn as sns

# Save images in the same folder as this Python file
output_dir = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------
# 1. CREATE HISTOGRAMS FOR EACH FEATURE
# ------------------------------------------

print("\n========== CREATING FEATURE HISTOGRAMS ==========")

# Include all 8 features and the target variable
columns = df.columns

# Create a 3x3 grid for the 9 histograms
fig, axes = plt.subplots(3, 3, figsize=(16, 12))

for i, column in enumerate(columns):

    sns.histplot(
        data=df,
        x=column,
        kde=True,
        ax=axes.flat[i]
    )

    axes.flat[i].set_title(f"Distribution of {column}")
    axes.flat[i].set_xlabel(column)
    axes.flat[i].set_ylabel("Frequency")

plt.tight_layout()

# Save histogram visualization as PNG
histogram_path = os.path.join(
    output_dir,
    "housing_feature_histograms.png"
)

plt.savefig(histogram_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Histograms saved:", histogram_path)


# ------------------------------------------
# 2. CREATE CORRELATION HEATMAP
# ------------------------------------------

print("\n========== CREATING CORRELATION HEATMAP ==========")

# Calculate correlation between all numeric variables
correlation_matrix = df.corr(numeric_only=True)

# Create the heatmap
plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0
)

plt.title("California Housing Feature Correlation Heatmap")
plt.tight_layout()

# Save heatmap as PNG
heatmap_path = os.path.join(
    output_dir,
    "housing_correlation_heatmap.png"
)

plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("Correlation heatmap saved:", heatmap_path)


# ------------------------------------------
# 3. FIND FEATURES MOST RELATED TO HOUSE PRICE
# ------------------------------------------

print("\n========== CORRELATION WITH HOUSE PRICES ==========")

price_correlation = correlation_matrix["MedHouseValue"].drop(
    "MedHouseValue"
)

# Sort features by absolute correlation strength
price_correlation = price_correlation.reindex(
    price_correlation.abs().sort_values(ascending=False).index
)

print(price_correlation)

# ==========================================
# STEP 5: PREDICT PRICES FOR NEW HOUSES
# ==========================================

print("\n========== STEP 5: NEW HOUSE PREDICTIONS ==========")

# Identify the best-performing model from Step 3
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("Best Model Selected:", best_model_name)

# Create four made-up housing examples
# Feature order:
# MedInc, HouseAge, AveRooms, AveBedrms,
# Population, AveOccup, Latitude, Longitude

new_house_data = [
    [8.0, 20, 7.0, 1.2, 1200, 3.0, 37.8, -122.4],
    [4.0, 35, 5.0, 1.0, 1500, 3.2, 36.7, -119.8],
    [6.5, 10, 6.5, 1.1, 900, 2.8, 34.0, -118.2],
    [10.0, 15, 8.0, 1.3, 800, 2.5, 37.7, -122.0]
]

# Convert new examples into a DataFrame
new_houses = pd.DataFrame(
    new_house_data,
    columns=X.columns
)

# Predict house values
predictions = best_model.predict(new_houses)

# Convert predictions into dollars
predicted_prices = predictions * 100000

# Display predictions
print("\n========== PREDICTED HOUSE PRICES ==========")

for i, price in enumerate(predicted_prices):
    print(f"House {i + 1}: ${price:,.2f}")

# Display complete prediction table
prediction_results = new_houses.copy()
prediction_results["PredictedPrice_USD"] = predicted_prices

print("\nComplete Prediction Results:")
print(prediction_results.to_string(index=False))

# ==========================================
# STEP 5: PREDICT PRICES FOR NEW HOUSES
# ==========================================

print("\n========== STEP 5: NEW HOUSE PREDICTIONS ==========")

# Identify the best-performing model from Step 3
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("Best Model Selected:", best_model_name)

# Create four made-up housing examples
# Feature order:
# MedInc, HouseAge, AveRooms, AveBedrms,
# Population, AveOccup, Latitude, Longitude

new_house_data = [
    [8.0, 20, 7.0, 1.2, 1200, 3.0, 37.8, -122.4],
    [4.0, 35, 5.0, 1.0, 1500, 3.2, 36.7, -119.8],
    [6.5, 10, 6.5, 1.1, 900, 2.8, 34.0, -118.2],
    [10.0, 15, 8.0, 1.3, 800, 2.5, 37.7, -122.0]
]

# Convert new examples into a DataFrame
new_houses = pd.DataFrame(
    new_house_data,
    columns=X.columns
)

# Predict house values
predictions = best_model.predict(new_houses)

# Convert predictions into dollars
predicted_prices = predictions * 100000

# Display predictions
print("\n========== PREDICTED HOUSE PRICES ==========")

for i, price in enumerate(predicted_prices):
    print(f"House {i + 1}: ${price:,.2f}")

# Display complete prediction table
prediction_results = new_houses.copy()
prediction_results["PredictedPrice_USD"] = predicted_prices

print("\nComplete Prediction Results:")
print(prediction_results.to_string(index=False))

# ==========================================
# STEP 6A: CROSS-VALIDATION
# ==========================================

from sklearn.model_selection import cross_val_score

print("\n========== 5-FOLD CROSS-VALIDATION ==========")

# Perform 5-fold cross-validation on training data
cv_scores = cross_val_score(
    best_model,
    X_train,
    y_train,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

# Display individual scores
for i, score in enumerate(cv_scores):
    print(f"Fold {i + 1}: R-squared = {score:.4f}")

# Calculate average cross-validation score
mean_cv_score = cv_scores.mean()

print("\nAverage Cross-Validation R-squared:",
      round(mean_cv_score, 4))

print("Standard Deviation:",
      round(cv_scores.std(), 4))

# ==========================================
# STEP 6B: FEATURE IMPORTANCE
# ==========================================

from sklearn.inspection import permutation_importance

print("\n========== FEATURE IMPORTANCE ==========")

# Calculate permutation importance
importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=5,
    random_state=42,
    scoring="r2",
    n_jobs=-1
)

# Organize results into a DataFrame
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean
})

# Sort features from most to least important
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df)

# Create feature importance visualization
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance for California Housing Predictions")
plt.xlabel("Mean Decrease in R-squared After Permutation")
plt.ylabel("Housing Features")

plt.tight_layout()

# Save visualization
importance_path = os.path.join(
    output_dir,
    "housing_feature_importance.png"
)

plt.savefig(
    importance_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nFeature importance chart saved:", importance_path)



