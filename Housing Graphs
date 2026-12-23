"""Simple California Housing GUI using a Random Forest regressor.

Inputs describe a census block group, not an individual house.
"""
import tkinter as tk
from tkinter import messagebox

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor

# Load data and train the model once, when the application launches.
housing = fetch_california_housing(as_frame=True)
model = RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1)
model.fit(housing.data, housing.target)

# Each entry is: dataset column, user-facing label, example value.
fields = [
    ("MedInc", "Median income ($ per year)", "45000"),
    ("HouseAge", "Median house age (years)", "25"),
    ("AveRooms", "Average rooms per household", "5.2"),
    ("AveBedrms", "Average bedrooms per household", "1.1"),
    ("Population", "Population", "1200"),
    ("AveOccup", "Average occupancy", "2.8"),
    ("Latitude", "Latitude", "34.05"),
    ("Longitude", "Longitude", "-118.25"),
]

root = tk.Tk()
root.title("California Housing Price Predictor")
root.geometry("530x455")
root.resizable(False, False)

tk.Label(root, text="California Housing Predictor", font=("Arial", 17, "bold")).grid(
    row=0, column=0, columnspan=2, pady=(15, 5)
)
tk.Label(root, text="Enter neighborhood details and click Predict.").grid(
    row=1, column=0, columnspan=2, pady=(0, 10)
)

entries = {}
for row_number, (name, label, default) in enumerate(fields, start=2):
    tk.Label(root, text=label, anchor="w").grid(
        row=row_number, column=0, sticky="w", padx=18, pady=5
    )
    entry = tk.Entry(root, width=23)
    entry.insert(0, default)
    entry.grid(row=row_number, column=1, padx=18, pady=5)
    entries[name] = entry

result_label = tk.Label(root, text="Predicted value will appear here", font=("Arial", 12, "bold"))

def predict_value():
    """Read input, match training feature order, and make a prediction."""
    try:
        values = {}
        for name, _, _ in fields:
            raw = entries[name].get().replace("$", "").replace(",", "").strip()
            values[name] = float(raw)
        # Dataset MedInc values are expressed in units of $10,000.
        values["MedInc"] /= 10000
        if values["MedInc"] <= 0 or values["HouseAge"] <= 0:
            raise ValueError("Income and house age must be positive numbers.")
        if values["AveRooms"] <= 0 or values["AveBedrms"] <= 0:
            raise ValueError("Average room counts must be positive.")
        if values["Population"] <= 0 or values["AveOccup"] <= 0:
            raise ValueError("Population and occupancy must be positive.")
        if not (32 <= values["Latitude"] <= 42 and -125 <= values["Longitude"] <= -114):
            raise ValueError("Please enter coordinates within California.")

        row = pd.DataFrame([values], columns=housing.feature_names)
        predicted_dollars = float(model.predict(row)[0]) * 100000
        result_label.config(text=f"Estimated median housing value: ${predicted_dollars:,.0f}")
    except ValueError as exc:
        messagebox.showerror("Invalid input", f"Please check your entries.\n{exc}")


tk.Button(root, text="Predict", command=predict_value, width=18).grid(
    row=10, column=0, columnspan=2, pady=(14, 10)
)
result_label.grid(row=11, column=0, columnspan=2, pady=5)
tk.Label(
    root,
    text="Historical neighborhood-level estimate, not a current individual-home price.",
    font=("Arial", 9),
).grid(row=12, column=0, columnspan=2, pady=5)

root.mainloop()
