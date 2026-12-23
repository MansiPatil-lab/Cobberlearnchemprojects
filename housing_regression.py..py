"""California Housing predictor: an introductory Tkinter GUI.

The regression model is retrained once on startup. This means the GUI does not
need to import variables from another .py script (which may run unrelated code).
"""

import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


# Each entry uses one of the eight features from the California Housing dataset.
# The income field is entered in dollars for convenience, then converted below.
FIELDS = [
    ("MedInc", "Median income ($ per year)", "45000"),
    ("HouseAge", "Median house age (years)", "25"),
    ("AveRooms", "Average rooms per household", "5.2"),
    ("AveBedrms", "Average bedrooms per household", "1.1"),
    ("Population", "Block-group population", "1200"),
    ("AveOccup", "Average people per household", "2.8"),
    ("Latitude", "Latitude", "34.05"),
    ("Longitude", "Longitude", "-118.25"),
]


def build_model():
    """Train the same type of Random Forest used in the earlier regression lab."""
    print("Loading California Housing data...", flush=True)
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training Random Forest once. The GUI will open after training...", flush=True)
    model = RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    test_r2 = r2_score(y_test, model.predict(X_test))
    print(f"Random Forest test R²: {test_r2:.3f}", flush=True)
    return model, list(X.columns), test_r2


def main():
    model, feature_names, test_r2 = build_model()

    window = tk.Tk()
    window.title("California Housing Price Predictor")
    window.geometry("530x560")
    window.minsize(510, 540)

    panel = ttk.Frame(window, padding=20)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure(1, weight=1)

    ttk.Label(
        panel, text="California Housing Price Predictor", font=("Arial", 17, "bold")
    ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

    ttk.Label(
        panel,
        text="Enter the details of a fictional California neighborhood.",
        wraplength=480,
    ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 14))

    inputs = {}
    for index, (feature, label, default) in enumerate(FIELDS, start=2):
        ttk.Label(panel, text=label).grid(
            row=index, column=0, sticky="w", padx=(0, 14), pady=5
        )
        entry = ttk.Entry(panel, width=20)
        entry.insert(0, default)
        entry.grid(row=index, column=1, sticky="ew", pady=5)
        inputs[feature] = entry

    result = tk.StringVar(value="Predicted housing value: —")

    def predict():
        """Read the eight fields, get a model prediction, and display dollars."""
        values = {}
        try:
            for feature, entry in inputs.items():
                raw = entry.get().strip().replace("$", "").replace(",", "")
                values[feature] = float(raw)

            # MedInc is stored in $10,000 units in the dataset.
            values["MedInc"] /= 10000.0

            # Basic checks help catch typing mistakes.
            for feature in ("MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"):
                if values[feature] <= 0:
                    raise ValueError("Income, age, rooms, bedrooms, population, and occupancy must be positive.")
            if values["AveBedrms"] > values["AveRooms"]:
                raise ValueError("Average bedrooms cannot exceed average rooms.")
            if not (-90 <= values["Latitude"] <= 90 and -180 <= values["Longitude"] <= 180):
                raise ValueError("Latitude or longitude is outside valid coordinates.")

            # Use exactly the feature columns and order seen during model training.
            new_data = pd.DataFrame([values], columns=feature_names)
            prediction = float(model.predict(new_data)[0]) * 100000
            result.set(f"Predicted housing value: ${prediction:,.0f}")
        except ValueError as error:
            messagebox.showerror("Check your entries", f"Enter valid numbers.\n\n{error}")

    ttk.Button(panel, text="Predict Housing Value", command=predict).grid(
        row=10, column=0, columnspan=2, sticky="ew", pady=(20, 16)
    )

    ttk.Label(
        panel, textvariable=result, font=("Arial", 14, "bold"),
        wraplength=470,
    ).grid(row=11, column=0, columnspan=2, sticky="w")

    ttk.Label
        panel,
        text=f"Random Forest test R²: {test_r2:.3f}\n"
             "This estimates historical census block-group median value, not today's individual home price.",
        wraplength=480,
        foreground="gray",
