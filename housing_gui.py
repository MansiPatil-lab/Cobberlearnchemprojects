import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor


# =========================================
# STEP 1: LOAD THE CALIFORNIA HOUSING DATA
# =========================================

print("Loading California Housing dataset...")

housing = fetch_california_housing(as_frame=True)

# Use the six features requested in the assignment
feature_names = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup"
]

X = housing.data[feature_names]
y = housing.target


# =========================================
# STEP 2: TRAIN THE RANDOM FOREST MODEL
# =========================================

print("Training the housing price prediction model...")

model = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

print("Model trained successfully!")


# =========================================
# STEP 3: CREATE THE TKINTER WINDOW
# =========================================

root = tk.Tk()

root.title("California Housing Price Predictor")
root.geometry("650x620")
root.resizable(False, False)

style = ttk.Style()
style.theme_use("clam")


# =========================================
# STEP 4: CREATE THE WINDOW TITLE
# =========================================

title_label = ttk.Label(
    root,
    text="California Housing Price Predictor",
    font=("Arial", 20, "bold")
)

title_label.pack(pady=(20, 5))

subtitle = ttk.Label(
    root,
    text="Enter housing information to estimate the median house value.",
    font=("Arial", 10)
)

subtitle.pack(pady=(0, 15))


# =========================================
# STEP 5: CREATE INPUT FIELDS
# =========================================

input_frame = ttk.Frame(root, padding=20)

input_frame.pack(fill="x", padx=30)

# Descriptive labels for the six features
field_labels = {
    "MedInc": "Median Income ($10,000 units)",
    "HouseAge": "House Age (years)",
    "AveRooms": "Average Rooms per Household",
    "AveBedrms": "Average Bedrooms per Household",
    "Population": "Population",
    "AveOccup": "Average Occupancy"
}

# Use dataset medians as starting values
default_values = X.median().to_dict()

entries = {}

for row, feature in enumerate(feature_names):

    label = ttk.Label(
        input_frame,
        text=field_labels[feature],
        font=("Arial", 11)
    )

    label.grid(
        row=row,
        column=0,
        padx=10,
        pady=9,
        sticky="w"
    )

    entry = ttk.Entry(
        input_frame,
        width=25,
        font=("Arial", 11)
    )

    entry.grid(
        row=row,
        column=1,
        padx=10,
        pady=9
    )

    # Insert a reasonable starting value
    entry.insert(0, f"{default_values[feature]:.2f}")

    entries[feature] = entry


# =========================================
# STEP 6: CREATE THE PREDICTION FUNCTION
# =========================================

def predict_price():

    try:

        # Collect values from all six input fields
        input_values = []

        for feature in feature_names:

            value = float(entries[feature].get().strip())

            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    "Please enter valid non-negative numbers."
                )

            if feature in ["AveRooms", "AveBedrms", "AveOccup"] and value == 0:
                raise ValueError(
                    "Average rooms, bedrooms, and occupancy must be greater than zero."
                )

            input_values.append(value)

        # Convert input values into a DataFrame
        input_data = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        # Send the information to the trained model
        prediction = model.predict(input_data)[0]

        # California Housing target is measured in $100,000 units
        predicted_price = prediction * 100000

        # Display the predicted price
        result_label.config(
            text=f"Estimated House Price: ${predicted_price:,.0f}"
        )

        status_label.config(
            text="Prediction completed successfully.",
            foreground="green"
        )

    except ValueError as error:

        messagebox.showerror(
            "Invalid Input",
            str(error) if str(error) else
            "Please enter valid numerical values in all fields."
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            f"Something went wrong:\n{error}"
        )


# =========================================
# STEP 7: CREATE THE PREDICT PRICE BUTTON
# =========================================

predict_button = ttk.Button(
    root,
    text="Predict Price",
    command=predict_price
)

predict_button.pack(pady=15)


# =========================================
# STEP 8: DISPLAY THE PREDICTION RESULT
# =========================================

result_label = ttk.Label(
    root,
    text="Estimated House Price: --",
    font=("Arial", 15, "bold")
)

result_label.pack(pady=10)


status_label = ttk.Label(
    root,
    text="Enter the housing details above.",
    font=("Arial", 10)
)

status_label.pack(pady=5)


# =========================================
# STEP 9: ADD A CLEAR BUTTON
# =========================================

def clear_fields():

    for feature in feature_names:

        entries[feature].delete(0, tk.END)

        entries[feature].insert(
            0,
            f"{default_values[feature]:.2f}"
        )

    result_label.config(
        text="Estimated House Price: --"
    )

    status_label.config(
        text="Fields reset successfully.",
        foreground="green"
    )


clear_button = ttk.Button(
    root,
    text="Clear Fields",
    command=clear_fields
)

clear_button.pack(pady=5)


# =========================================
# STEP 10: DISPLAY A SMALL DESCRIPTION
# =========================================

footer = ttk.Label(
    root,
    text="Educational prediction using the California Housing dataset.",
    font=("Arial", 9)
)

footer.pack(side="bottom", pady=15)


# =========================================
# STEP 11: START THE GUI
# =========================================

print("Opening California Housing Price Predictor...")

root.mainloop()
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor


# ==========================================
# STEP 1: LOAD DATA AND TRAIN THE MODEL
# ==========================================

print("Loading California Housing dataset...")

housing = fetch_california_housing(as_frame=True)

# Select the six features required by the assignment
feature_names = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup"
]

X = housing.data[feature_names]
y = housing.target

# Train a Random Forest model
print("Training the prediction model...")

model = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

print("Model trained successfully!")


# ==========================================
# STEP 2: CREATE THE TKINTER WINDOW
# ==========================================

root = tk.Tk()

root.title("California Housing Price Predictor")
root.geometry("700x680")
root.resizable(False, False)

style = ttk.Style()
style.theme_use("clam")


# ==========================================
# STEP 3: ADD THE TITLE
# ==========================================

title_label = ttk.Label(
    root,
    text="California Housing Price Predictor",
    font=("Arial", 20, "bold")
)

title_label.pack(pady=(20, 5))

subtitle = ttk.Label(
    root,
    text="Enter housing information to estimate the house price.",
    font=("Arial", 10)
)

subtitle.pack(pady=(0, 15))


# ==========================================
# STEP 4: CREATE INPUT FIELDS
# ==========================================

input_frame = ttk.Frame(root, padding=15)

input_frame.pack(fill="x", padx=30)

field_labels = {
    "MedInc": "Median Income ($10,000 units)",
    "HouseAge": "House Age (years)",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Occupancy"
}

# Default values based on the dataset medians
default_values = X.median().to_dict()

entries = {}

# Helpful descriptions for each input
tooltips = {
    "MedInc": "Median household income in units of $10,000.",
    "HouseAge": "Median age of houses in the area.",
    "AveRooms": "Average number of rooms per household.",
    "AveBedrms": "Average number of bedrooms per household.",
    "Population": "Population of the neighborhood block group.",
    "AveOccup": "Average number of household members per household."
}


# ==========================================
# STEP 5: CREATE TOOLTIP CLASS
# ==========================================

class ToolTip:

    def __init__(self, widget, message):

        self.widget = widget
        self.message = message
        self.tip_window = None

        widget.bind("<Enter>", self.show_tip)
        widget.bind("<Leave>", self.hide_tip)

    def show_tip(self, event=None):

        if self.tip_window:
            return

        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + 25

        self.tip_window = tk.Toplevel(self.widget)
        self.tip_window.wm_overrideredirect(True)

        self.tip_window.wm_geometry(f"+{x}+{y}")

        label = tk.Label(
            self.tip_window,
            text=self.message,
            background="#fff4cc",
            relief="solid",
            borderwidth=1,
            font=("Arial", 9),
            padx=6,
            pady=4
        )

        label.pack()

    def hide_tip(self, event=None):

        if self.tip_window:

            self.tip_window.destroy()
            self.tip_window = None


# Create labels and entry boxes

for row, feature in enumerate(feature_names):

    label = ttk.Label(
        input_frame,
        text=field_labels[feature],
        font=("Arial", 11)
    )

    label.grid(
        row=row,
        column=0,
        padx=10,
        pady=10,
        sticky="w"
    )

    entry = ttk.Entry(
        input_frame,
        width=25,
        font=("Arial", 11)
    )

    entry.grid(
        row=row,
        column=1,
        padx=10,
        pady=10
    )

    # Insert default values
    entry.insert(0, f"{default_values[feature]:.2f}")

    entries[feature] = entry

    # Add an explanatory tooltip
    ToolTip(label, tooltips[feature])


# ==========================================
# STEP 6: CREATE THE RESULT DISPLAY
# ==========================================

result_label = ttk.Label(
    root,
    text="Estimated House Price: --",
    font=("Arial", 16, "bold"),
    foreground="blue"
)

result_label.pack(pady=15)


status_label = ttk.Label(
    root,
    text="Enter the values and click Predict Price.",
    font=("Arial", 10)
)

status_label.pack(pady=5)


# ==========================================
# STEP 7: CREATE THE PREDICTION FUNCTION
# ==========================================

def predict_price():

    try:

        input_values = []

        # Collect and convert all input values
        for feature in feature_names:

            user_input = entries[feature].get().strip()

            # Check for empty fields
            if not user_input:

                raise ValueError(
                    f"Please enter a value for {field_labels[feature]}."
                )

            # Convert text into a floating-point number
            try:
                value = float(user_input)

            except ValueError:

                raise ValueError(
                    f"{field_labels[feature]} must be a valid number."
                )

            # Reject invalid numerical values
            if not np.isfinite(value):

                raise ValueError(
                    f"{field_labels[feature]} must be a finite number."
                )

            if value < 0:

                raise ValueError(
                    f"{field_labels[feature]} cannot be negative."
                )

            if feature != "HouseAge" and value == 0:

                raise ValueError(
                    f"{field_labels[feature]} must be greater than zero."
                )

            input_values.append(value)

        # Check that bedrooms do not exceed rooms
        if input_values[3] > input_values[2]:

            raise ValueError(
                "Average bedrooms cannot be greater than average rooms."
            )

        # Convert input into a DataFrame
        input_data = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        # Send the inputs to the trained model
        prediction = model.predict(input_data)[0]

        # Convert dataset units into dollars
        predicted_price = prediction * 100000

        # Display the price in a readable format
        result_label.config(
            text=f"Estimated House Price: ${predicted_price:,.0f}",
            foreground="blue"
        )

        status_label.config(
            text="Prediction completed successfully!",
            foreground="green"
        )

    except ValueError as error:

        # Display helpful input error messages
        messagebox.showerror(
            "Invalid Input",
            str(error)
        )

        status_label.config(
            text="Please correct the highlighted input problem.",
            foreground="red"
        )

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            f"Unable to make prediction:\n{error}"
        )


# ==========================================
# STEP 8: CREATE THE PREDICT PRICE BUTTON
# ==========================================

predict_button = ttk.Button(
    root,
    text="Predict Price",
    command=predict_price
)

predict_button.pack(pady=10)


# ==========================================
# STEP 9: CREATE THE CLEAR BUTTON
# ==========================================

def clear_fields():

    for feature in feature_names:

        entries[feature].delete(0, tk.END)

        entries[feature].insert(
            0,
            f"{default_values[feature]:.2f}"
        )

    result_label.config(
        text="Estimated House Price: --",
        foreground="blue"
    )

    status_label.config(
        text="All fields have been reset.",
        foreground="green"
    )


clear_button = ttk.Button(
    root,
    text="Clear Fields",
    command=clear_fields
)

clear_button.pack(pady=5)


# ==========================================
# STEP 10: ADD A FOOTER
# ==========================================

footer = ttk.Label(
    root,
    text="Educational California Housing Prediction Model",
    font=("Arial", 9)
)

footer.pack(side="bottom", pady=15)


# ==========================================
# STEP 11: START THE APPLICATION
# ==========================================

print("Opening California Housing Price Predictor...")

root.mainloop()