import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------------------
# STEP 1: CREATE THE CHEMISTRY DATASET
# -----------------------------------------

data = {
    "Compound": [
        "Methane",
        "Water",
        "Propane",
        "Ethanol",
        "Formic Acid",
        "Acetic Acid",
        "Butane",
        "Acetone",
        "Benzene",
        "Toluene",
        "Octane"
    ],

    "MW": [
        16, 18, 44, 46, 46, 60, 58, 58, 78, 92, 114
    ],

    "BoilingPoint": [
        -161, 100, -42, 78, 101, 118, -1, 56, 80, 111, 125
    ]
}

# Convert the data into a pandas DataFrame
df = pd.DataFrame(data)

print("\nCHEMISTRY DATASET")
print("=" * 60)
print(df.to_string(index=False))


# -----------------------------------------
# STEP 2: SELECT INPUT AND TARGET VARIABLES
# -----------------------------------------

# X contains molecular weight
X = df[["MW"]]

# y contains boiling point
y = df["BoilingPoint"]


# -----------------------------------------
# STEP 3: TRAIN LINEAR REGRESSION MODEL
# -----------------------------------------

# Create the regression model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Predict boiling points
y_predicted = model.predict(X)

# Calculate residuals
residuals = y - y_predicted


# -----------------------------------------
# STEP 4: DISPLAY MODEL PARAMETERS
# -----------------------------------------

slope = model.coef_[0]
intercept = model.intercept_

print("\nLINEAR REGRESSION RESULTS")
print("=" * 60)

print("Slope:", round(slope, 4))
print("Intercept:", round(intercept, 4))

print("\nBest-Fit Equation:")
print(f"Boiling Point = {slope:.4f} * MW + ({intercept:.4f})")


# -----------------------------------------
# STEP 5: CALCULATE ERROR METRICS
# -----------------------------------------

mae = mean_absolute_error(y, y_predicted)
mse = mean_squared_error(y, y_predicted)
r2 = r2_score(y, y_predicted)

print("\nMODEL PERFORMANCE")
print("=" * 60)

print("Mean Absolute Error (MAE):", round(mae, 4))
print("Mean Squared Error (MSE):", round(mse, 4))
print("R-squared (R2):", round(r2, 4))


# -----------------------------------------
# STEP 6: DISPLAY PREDICTIONS AND RESIDUALS
# -----------------------------------------

results = pd.DataFrame({
    "Compound": df["Compound"],
    "Actual BP": y,
    "Predicted BP": np.round(y_predicted, 2),
    "Residual": np.round(residuals, 2)
})

print("\nPREDICTION RESULTS")
print("=" * 75)
print(results.to_string(index=False))


# -----------------------------------------
# STEP 7: CREATE PROJECT OUTPUT DIRECTORY
# -----------------------------------------

output_folder = Path(__file__).resolve().parent


# -----------------------------------------
# STEP 8: CREATE REGRESSION SCATTERPLOT
# -----------------------------------------

plt.figure(figsize=(10, 6))

# Plot actual data points
plt.scatter(
    X["MW"],
    y,
    color="blue",
    s=80,
    label="Actual Data"
)

# Generate points for the best-fit line
x_line = np.linspace(
    X["MW"].min(),
    X["MW"].max(),
    200
).reshape(-1, 1)

y_line = model.predict(x_line)

# Plot the regression line
plt.plot(
    x_line,
    y_line,
    color="red",
    linewidth=2,
    label="Best-Fit Regression Line"
)

plt.title("Molecular Weight vs. Boiling Point")
plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Boiling Point (°C)")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the regression scatterplot
plt.savefig(
    output_folder / "boiling_point_regression.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nRegression scatterplot saved successfully!")


# -----------------------------------------
# STEP 9: CREATE RESIDUAL PLOT
# -----------------------------------------

plt.figure(figsize=(10, 6))

# Plot residuals
plt.scatter(
    X["MW"],
    residuals,
    color="purple",
    s=80,
    label="Residuals"
)

# Add horizontal zero line
plt.axhline(
    y=0,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Zero Error Line"
)

plt.title("Residual Plot - Linear Regression")
plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Residuals (Actual BP - Predicted BP)")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the residual plot
plt.savefig(
    output_folder / "boiling_point_residuals.png",
    dpi=300,
    bbox_inches="tight"
)

print("Residual plot saved successfully!")


# -----------------------------------------
# STEP 10: FINISH
# -----------------------------------------

print("\n" + "=" * 60)
print("CHEMISTRY REGRESSION ANALYSIS COMPLETED!")
print("=" * 60)

print("\nSaved files:")
print("1. boiling_point_regression.png")
print("2. boiling_point_residuals.png")

# Display the graphs
plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# -----------------------------------------
# STEP 1: CREATE THE CHEMISTRY DATASET
# -----------------------------------------

data = {
    "Compound": [
        "Methane", "Water", "Propane", "Ethanol",
        "Formic Acid", "Acetic Acid", "Butane",
        "Acetone", "Benzene", "Toluene", "Octane"
    ],

    "MW": [
        16, 18, 44, 46, 46, 60, 58, 58, 78, 92, 114
    ],

    "BoilingPoint": [
        -161, 100, -42, 78, 101, 118,
        -1, 56, 80, 111, 125
    ]
}

df = pd.DataFrame(data)

print("\nCHEMISTRY DATASET")
print("=" * 60)
print(df.to_string(index=False))


# X = Input feature
# y = Target variable

X = df[["MW"]]
y = df["BoilingPoint"]


# Create folder for saving graphs
output_folder = Path(__file__).resolve().parent


# -----------------------------------------
# STEP 2: TRAIN LINEAR REGRESSION
# -----------------------------------------

linear_model = LinearRegression()

linear_model.fit(X, y)

linear_predictions = linear_model.predict(X)

linear_residuals = y - linear_predictions


# Calculate Linear Regression metrics

linear_mae = mean_absolute_error(y, linear_predictions)
linear_mse = mean_squared_error(y, linear_predictions)
linear_r2 = r2_score(y, linear_predictions)

print("\nLINEAR REGRESSION RESULTS")
print("=" * 55)

print("Slope:", round(linear_model.coef_[0], 4))
print("Intercept:", round(linear_model.intercept_, 4))

print("MAE:", round(linear_mae, 4))
print("MSE:", round(linear_mse, 4))
print("R2 Score:", round(linear_r2, 4))


# -----------------------------------------
# STEP 3: CREATE REGRESSION SCATTERPLOT
# -----------------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    X["MW"],
    y,
    color="blue",
    label="Actual Data",
    s=70
)

x_line = np.linspace(
    X["MW"].min(),
    X["MW"].max(),
    200
)

y_line = linear_model.predict(
    pd.DataFrame({"MW": x_line})
)

plt.plot(
    x_line,
    y_line,
    color="red",
    linewidth=2,
    label="Linear Regression"
)

plt.title("Molecular Weight vs Boiling Point")
plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Boiling Point (C)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "boiling_point_regression.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nRegression plot saved!")

# Close this plot window to continue
plt.show()
plt.close()


# -----------------------------------------
# STEP 4: CREATE RESIDUAL PLOT
# -----------------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    X["MW"],
    linear_residuals,
    color="purple",
    s=70
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title("Residual Plot - Linear Regression")
plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Residuals")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "boiling_point_residuals.png",
    dpi=300,
    bbox_inches="tight"
)

print("Residual plot saved!")

# Close this plot window to continue
plt.show()
plt.close()


# -----------------------------------------
# STEP 5: TRAIN NEURAL NETWORK
# -----------------------------------------

def create_neural_network():

    nn = TransformedTargetRegressor(

        regressor=Pipeline([
            ("feature_scaler", StandardScaler()),

            ("neural_network", MLPRegressor(

                hidden_layer_sizes=(10, 10),

                activation="relu",

                solver="adam",

                max_iter=5000,

                early_stopping=False,

                # Prevent convergence-based stopping
                # before all 5000 iterations are used
                n_iter_no_change=5001,

                tol=0.0,

                random_state=42
            ))
        ]),

        # Scale the boiling point target too
        transformer=StandardScaler()
    )

    return nn


def train_neural_network(model, X_train, y_train):

    # Capture convergence warnings without stopping the program
    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always", ConvergenceWarning)

        model.fit(X_train, y_train)

    fitted_mlp = model.regressor_.named_steps["neural_network"]

    print("Neural Network training completed.")
    print("Training epochs:", fitted_mlp.n_iter_)

    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        print(
            "Note: All requested iterations were completed, "
            "but the optimizer had not fully converged."
        )

    return model


# Train a Neural Network on all 11 compounds

neural_model = create_neural_network()

train_neural_network(neural_model, X, y)

neural_predictions = neural_model.predict(X)


# Calculate full-data training metrics

nn_mae = mean_absolute_error(y, neural_predictions)
nn_mse = mean_squared_error(y, neural_predictions)
nn_r2 = r2_score(y, neural_predictions)

print("\nNEURAL NETWORK TRAINING RESULTS")
print("=" * 55)

print("Hidden layers: 10 and 10 neurons")
print("Activation: ReLU")
print("Requested epochs: 5000")

print("MAE:", round(nn_mae, 4))
print("MSE:", round(nn_mse, 4))
print("R2 Score:", round(nn_r2, 4))


# -----------------------------------------
# STEP 6: REMOVE BUTANE FROM TRAINING DATA
# -----------------------------------------

# Save Butane separately for testing
test_data = df[df["Compound"] == "Butane"]

# Use all other compounds for training
train_data = df[df["Compound"] != "Butane"]

X_train = train_data[["MW"]]
y_train = train_data["BoilingPoint"]

X_test = test_data[["MW"]]

actual_bp = float(test_data["BoilingPoint"].iloc[0])
compound_name = test_data["Compound"].iloc[0]

print("\nHOLDOUT TEST")
print("=" * 55)

print("Removed Compound:", compound_name)
print("Actual Boiling Point:", actual_bp)
print("Training Compounds:", len(train_data))


# -----------------------------------------
# STEP 7: RETRAIN LINEAR REGRESSION
# -----------------------------------------

linear_test_model = LinearRegression()

linear_test_model.fit(X_train, y_train)

linear_test_prediction = float(
    linear_test_model.predict(X_test)[0]
)


# -----------------------------------------
# STEP 8: RETRAIN NEURAL NETWORK
# -----------------------------------------

neural_test_model = create_neural_network()

train_neural_network(
    neural_test_model,
    X_train,
    y_train
)

neural_test_prediction = float(
    neural_test_model.predict(X_test)[0]
)


# -----------------------------------------
# STEP 9: CALCULATE PREDICTION ERRORS
# -----------------------------------------

# Prediction error = predicted value - actual value

linear_error = linear_test_prediction - actual_bp

neural_error = neural_test_prediction - actual_bp

linear_absolute_error = abs(linear_error)

neural_absolute_error = abs(neural_error)


print("\nBUTANE PREDICTION COMPARISON")
print("=" * 60)

print("Actual Boiling Point:", actual_bp)

print("\nLinear Regression:")
print("Predicted:", round(linear_test_prediction, 2))
print("Prediction Error:", round(linear_error, 2))
print("Absolute Error:", round(linear_absolute_error, 2))

print("\nNeural Network:")
print("Predicted:", round(neural_test_prediction, 2))
print("Prediction Error:", round(neural_error, 2))
print("Absolute Error:", round(neural_absolute_error, 2))


# Identify the more accurate model

if linear_absolute_error < neural_absolute_error:

    better_model = "Linear Regression"

elif neural_absolute_error < linear_absolute_error:

    better_model = "Neural Network"

else:

    better_model = "Both models performed equally"


print("\nMore Accurate Model:", better_model)


# -----------------------------------------
# STEP 10: CREATE PREDICTION COMPARISON PLOT
# -----------------------------------------

plt.figure(figsize=(9, 6))

names = [
    "Actual Butane",
    "Linear Regression",
    "Neural Network"
]

values = [
    actual_bp,
    linear_test_prediction,
    neural_test_prediction
]

bars = plt.bar(
    names,
    values,
    color=["green", "blue", "orange"]
)

plt.axhline(
    actual_bp,
    color="green",
    linestyle="--",
    label="Actual Boiling Point"
)

plt.title("Butane: Actual vs Predicted Boiling Point")
plt.ylabel("Boiling Point (C)")

plt.grid(axis="y", alpha=0.3)
plt.legend()

# Add values above each bar
for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    output_folder / "butane_prediction_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nPrediction comparison plot saved!")

# Close this plot window to finish
plt.show()
plt.close()


# -----------------------------------------
# STEP 11: FINAL SUMMARY
# -----------------------------------------

print("\n" + "=" * 60)
print("CHEMISTRY REGRESSION PROJECT COMPLETED!")
print("=" * 60)

print("\nSaved Images:")

print("1. boiling_point_regression.png")
print("2. boiling_point_residuals.png")
print("3. butane_prediction_comparison.png")

print("\nAll analysis completed successfully!")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.exceptions import ConvergenceWarning


# =========================================
# 1. CREATE THE CHEMISTRY DATASET
# =========================================

data = {
    "Compound": [
        "Methane", "Water", "Propane", "Ethanol",
        "Formic Acid", "Acetic Acid", "Butane",
        "Acetone", "Benzene", "Toluene", "Octane"
    ],

    "MW": [
        16, 18, 44, 46, 46, 60, 58, 58, 78, 92, 114
    ],

    "BoilingPoint": [
        -161, 100, -42, 78, 101, 118,
        -1, 56, 80, 111, 125
    ]
}

df = pd.DataFrame(data)

X = df[["MW"]]
y = df["BoilingPoint"]

output_folder = Path(__file__).resolve().parent

print("\nCHEMISTRY DATASET")
print("=" * 60)
print(df.to_string(index=False))


# =========================================
# 2. CREATE A FUNCTION FOR MODEL METRICS
# =========================================

def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted)
    }


def print_metrics(model_name, metrics):

    print("\n" + model_name)
    print("-" * 45)
    print("MAE:", round(metrics["MAE"], 4))
    print("MSE:", round(metrics["MSE"], 4))
    print("R2 Score:", round(metrics["R2"], 4))


# =========================================
# 3. TRAIN LINEAR REGRESSION
# =========================================

linear_model = LinearRegression()

linear_model.fit(X, y)

linear_predictions = linear_model.predict(X)

linear_metrics = calculate_metrics(
    y, linear_predictions
)

print("\nLINEAR REGRESSION RESULTS")
print_metrics("Linear Regression", linear_metrics)


# =========================================
# 4. CREATE THE NEURAL NETWORK
# =========================================

def create_neural_network(hidden_layers):

    neural_network = TransformedTargetRegressor(

        regressor=Pipeline([

            ("scaler", StandardScaler()),

            ("mlp", MLPRegressor(

                hidden_layer_sizes=hidden_layers,

                activation="relu",

                solver="adam",

                max_iter=5000,

                early_stopping=False,

                n_iter_no_change=5001,

                tol=0.0,

                random_state=42
            ))

        ]),

        transformer=StandardScaler()
    )

    return neural_network


# Function to train the neural network
def train_network(network, X_train, y_train):

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always", ConvergenceWarning)

        network.fit(X_train, y_train)

    trained_mlp = (
        network.regressor_.named_steps["mlp"]
    )

    epochs = trained_mlp.n_iter_

    print("\nNeural Network Training Completed!")
    print("Actual Training Epochs:", epochs)

    if any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    ):
        print(
            "Warning: The maximum iterations were reached "
            "before the optimizer fully converged."
        )

    return epochs


# =========================================
# 5. TRAIN THE ORIGINAL 2-LAYER NETWORK
# =========================================

baseline_model = create_neural_network((10, 10))

baseline_epochs = train_network(
    baseline_model, X, y
)

baseline_predictions = baseline_model.predict(X)

baseline_metrics = calculate_metrics(
    y, baseline_predictions
)

print_metrics("Neural Network (10, 10)", baseline_metrics)


# =========================================
# 6. COMPARE BOTH MODELS
# =========================================

print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 55)

comparison_metrics = pd.DataFrame([

    {
        "Model": "Linear Regression",
        **linear_metrics,
        "Epochs": "N/A"
    },

    {
        "Model": "Neural Network (10,10)",
        **baseline_metrics,
        "Epochs": baseline_epochs
    }

])

print(comparison_metrics.round(4).to_string(index=False))

# Save metric results
comparison_metrics.to_csv(
    output_folder / "model_metrics.csv",
    index=False
)


# =========================================
# 7. PLOT BOTH MODELS ON THE SAME GRAPH
# =========================================

x_line = pd.DataFrame({

    "MW": np.linspace(
        X["MW"].min(),
        X["MW"].max(),
        200
    )

})

linear_line = linear_model.predict(x_line)

neural_line = baseline_model.predict(x_line)

plt.figure(figsize=(10, 6))

# Actual chemical data
plt.scatter(
    X["MW"],
    y,
    color="black",
    s=80,
    label="Actual Data"
)

# Linear Regression line
plt.plot(
    x_line["MW"],
    linear_line,
    color="blue",
    linewidth=2,
    label="Linear Regression"
)

# Neural Network line
plt.plot(
    x_line["MW"],
    neural_line,
    color="red",
    linewidth=2,
    label="Neural Network (10,10)"
)

plt.title("Linear Regression vs Neural Network")
plt.xlabel("Molecular Weight (g/mol)")
plt.ylabel("Boiling Point (°C)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "linear_vs_neural_network.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nModel comparison plot saved!")

plt.show()
plt.close()


# =========================================
# 8. PLOT THE RELU ACTIVATION FUNCTION
# =========================================

def relu(values):

    return np.maximum(0, values)


mw_values = X["MW"].to_numpy()

relu_outputs = relu(mw_values)

activation_x = np.linspace(
    0,
    max(mw_values) * 1.1,
    200
)

activation_y = relu(activation_x)

plt.figure(figsize=(9, 6))

plt.plot(
    activation_x,
    activation_y,
    color="red",
    linewidth=2,
    label="ReLU(x) = max(0, x)"
)

plt.scatter(
    mw_values,
    relu_outputs,
    color="blue",
    s=70,
    label="Molecular Weight Inputs"
)

plt.title("ReLU Activation Function Applied to Molecular Weight")
plt.xlabel("Input (Molecular Weight)")
plt.ylabel("ReLU Output")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "relu_activation.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nReLU activation plot saved!")

print(
    "Number of raw inputs set to zero by ReLU:",
    np.sum(relu_outputs == 0)
)

plt.show()
plt.close()


# =========================================
# 9. INTERACTIVE NEURAL NETWORK ARCHITECTURE
# =========================================

architecture_results = []

sample_output = []

sample_output.append("CHEMISTRY REGRESSION PROJECT")
sample_output.append("\nOriginal Model Comparison")
sample_output.append(
    comparison_metrics.round(4).to_string(index=False)
)

sample_output.append(
    f"\nBaseline Neural Network Epochs: {baseline_epochs}"
)


# Function to ask for valid integer input
def ask_integer(prompt, minimum, maximum, allow_quit=False):

    while True:

        value = input(prompt).strip()

        if allow_quit and value.lower() in ["q", "quit"]:
            return None

        try:
            number = int(value)

            if minimum <= number <= maximum:
                return number

            print(
                f"Please enter a number between "
                f"{minimum} and {maximum}."
            )

        except ValueError:

            print("Please enter a valid whole number.")


# Keep asking for new architectures
while True:

    print("\n" + "=" * 55)
    print("CUSTOM NEURAL NETWORK BUILDER")
    print("=" * 55)

    layer_count = ask_integer(
        "How many hidden layers do you want (1-4), or Q to quit? ",
        1,
        4,
        allow_quit=True
    )

    if layer_count is None:
        break

    hidden_sizes = []

    # Ask for neurons in each layer
    for layer in range(1, layer_count + 1):

        neurons = ask_integer(
            f"How many neurons in layer {layer} (1-10)? ",
            1,
            10,
            allow_quit=True
        )

        if neurons is None:
            break

        hidden_sizes.append(neurons)

    if len(hidden_sizes) != layer_count:
        print("Experiment cancelled.")
        break

    architecture = tuple(hidden_sizes)

    print("\nYour selected architecture:", architecture)

    # Create and train the new model
    custom_model = create_neural_network(architecture)

    custom_epochs = train_network(
        custom_model,
        X,
        y
    )

    custom_predictions = custom_model.predict(X)

    custom_metrics = calculate_metrics(
        y,
        custom_predictions
    )

    print_metrics(
        f"Custom Neural Network {architecture}",
        custom_metrics
    )

    # Compare custom and baseline models
    print("\nCOMPARISON WITH ORIGINAL NETWORK")
    print("-" * 45)

    print(
        "Original (10,10) MAE:",
        round(baseline_metrics["MAE"], 4)
    )

    print(
        "Custom Architecture MAE:",
        round(custom_metrics["MAE"], 4)
    )

    # Save experiment results
    result = {
        "Architecture": str(architecture),
        "Layers": layer_count,
        "Neurons": str(hidden_sizes),
        "Epochs": custom_epochs,
        **custom_metrics
    }

    architecture_results.append(result)

    experiment_df = pd.DataFrame(architecture_results)

    experiment_df.to_csv(
        output_folder / "architecture_experiments.csv",
        index=False
    )

    # =====================================
    # 10. COMPARE THE TWO NETWORKS GRAPHICALLY
    # =====================================

    custom_line = custom_model.predict(x_line)

    baseline_line = baseline_model.predict(x_line)

    plt.figure(figsize=(10, 6))

    plt.scatter(
        X["MW"],
        y,
        color="black",
        s=75,
        label="Actual Data"
    )

    plt.plot(
        x_line["MW"],
        baseline_line,
        color="blue",
        linewidth=2,
        label="Original Network (10,10)"
    )

    plt.plot(
        x_line["MW"],
        custom_line,
        color="orange",
        linewidth=2,
        linestyle="--",
        label=f"Custom Network {architecture}"
    )

    plt.title(
        f"Neural Network Architecture Comparison {architecture}"
    )

    plt.xlabel("Molecular Weight (g/mol)")
    plt.ylabel("Boiling Point (°C)")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    architecture_name = "_".join(
        str(n) for n in architecture
    )

    image_name = (
        f"architecture_comparison_{architecture_name}.png"
    )

    plt.savefig(
        output_folder / image_name,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nArchitecture comparison plot saved:", image_name)

    plt.show()
    plt.close()

    sample_output.append(
        f"\nCustom Architecture: {architecture}"
    )

    sample_output.append(
        f"Training Epochs: {custom_epochs}"
    )

    sample_output.append(
        str(pd.DataFrame([custom_metrics]).round(4))
    )


# =========================================
# 11. SAVE FINAL SAMPLE OUTPUT
# =========================================

sample_output.append("\nArchitecture Experiments:")

if architecture_results:

    sample_output.append(
        pd.DataFrame(architecture_results)
        .round(4)
        .to_string(index=False)
    )

else:

    sample_output.append("No custom architectures tested.")

with open(
    output_folder / "sample_output.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(sample_output))


print("\n" + "=" * 60)
print("CHEMISTRY REGRESSION PROJECT COMPLETED!")
print("=" * 60)

print("\nAll results and plots saved in:")
print(output_folder)

print("\nThank you for using the Chemistry Regression program!")
