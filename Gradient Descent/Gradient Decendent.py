import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression


# -----------------------------------------
# 1. GENERATE A NOISY DATASET
# -----------------------------------------

# Create x values between 0 and 10
np.random.seed(42)

x = np.linspace(0, 10, 50)

# Define the true line: y = 2x + 5
true_slope = 2
true_intercept = 5

true_y = true_slope * x + true_intercept

# Add random noise to simulate real-world data
noise = np.random.normal(0, 2, size=len(x))

y = true_y + noise


# -----------------------------------------
# 2. TRAIN THE LINEAR REGRESSION MODEL
# -----------------------------------------

# Reshape x into a 2D array
X = x.reshape(-1, 1)

# Create and train the model
model = LinearRegression()

model.fit(X, y)

# Get the learned slope and intercept
learned_slope = model.coef_[0]
learned_intercept = model.intercept_

print("\n" + "=" * 50)
print("       LINEAR REGRESSION RESULTS")
print("=" * 50)

print("True Slope:", true_slope)
print("Learned Slope:", round(learned_slope, 4))

print("True Intercept:", true_intercept)
print("Learned Intercept:", round(learned_intercept, 4))


# -----------------------------------------
# 3. CALCULATE PREDICTIONS
# -----------------------------------------

y_predicted = model.predict(X)

print("\nModel Training Completed!")

print("Is the slope close to 2?",
      abs(learned_slope - 2) < 0.5)

print("Is the intercept close to 5?",
      abs(learned_intercept - 5) < 1)


# -----------------------------------------
# 4. FIT A POLYNOMIAL LINE
# -----------------------------------------

# Fit a degree-2 polynomial
polynomial_coefficients = np.polyfit(x, y, 2)

polynomial = np.poly1d(polynomial_coefficients)

polynomial_y = polynomial(x)


# -----------------------------------------
# 5. CREATE THE REGRESSION SCATTERPLOT
# -----------------------------------------

plt.figure(figsize=(10, 6))

# Show noisy data points
plt.scatter(
    x, y,
    color="blue",
    label="Noisy Data",
    alpha=0.7
)

# Show the true line
plt.plot(
    x, true_y,
    color="green",
    linewidth=2,
    label="True Line (y = 2x + 5)"
)

# Show the learned best-fit line
plt.plot(
    x, y_predicted,
    color="red",
    linewidth=2,
    label="Best-Fit Linear Regression"
)

# Show polynomial fit
plt.plot(
    x, polynomial_y,
    color="orange",
    linestyle="--",
    label="Polynomial Fit (Degree 2)"
)

plt.title("Linear Regression and Polynomial Fit")
plt.xlabel("X Values")
plt.ylabel("Y Values")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()


# -----------------------------------------
# 6. SAVE THE REGRESSION SCATTERPLOT
# -----------------------------------------

output_folder = Path(__file__).resolve().parent

plt.savefig(
    output_folder / "regression_scatterplot.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nRegression scatterplot saved successfully!")


# -----------------------------------------
# 7. CREATE A FUNCTION TO CALCULATE MSE
# -----------------------------------------

def calculate_mse(slope, intercept):

    # Calculate predictions using the selected slope
    # and intercept
    predicted_y = slope * x + intercept

    # Calculate Mean Squared Error
    mse = np.mean((y - predicted_y) ** 2)

    return mse


# Ask the user to enter a slope and intercept

print("\n" + "=" * 50)
print("          MSE CALCULATOR")
print("=" * 50)

try:
    slope_input = input(
        "Enter a slope (or press Enter for learned slope): "
    ).strip()

    if slope_input:
        user_slope = float(slope_input)
    else:
        user_slope = learned_slope

    intercept_input = input(
        "Enter an intercept (or press Enter for learned intercept): "
    ).strip()

    if intercept_input:
        user_intercept = float(intercept_input)
    else:
        user_intercept = learned_intercept

except ValueError:
    print("Invalid input. Using the learned slope and intercept.")
    user_slope = learned_slope
    user_intercept = learned_intercept


user_mse = calculate_mse(user_slope, user_intercept)

print("\nYour Selected Slope:", user_slope)
print("Your Selected Intercept:", user_intercept)
print("Mean Squared Error:", round(user_mse, 4))


# -----------------------------------------
# 8. CREATE THE LOSS LANDSCAPE
# -----------------------------------------

# Create a range of possible slopes
slopes = np.linspace(0, 4, 120)

# Create a range of possible intercepts
intercepts = np.linspace(0, 10, 120)

# Build a grid of slope and intercept combinations
slope_grid, intercept_grid = np.meshgrid(
    slopes,
    intercepts
)

# Calculate MSE for every point in the grid
predictions_grid = (
    slope_grid[:, :, np.newaxis] * x
    + intercept_grid[:, :, np.newaxis]
)

mse_grid = np.mean(
    (y - predictions_grid) ** 2,
    axis=2
)


# -----------------------------------------
# 9. DISPLAY THE LOSS LANDSCAPE
# -----------------------------------------

plt.figure(figsize=(10, 7))

contour = plt.contourf(
    slope_grid,
    intercept_grid,
    mse_grid,
    levels=60,
    cmap="plasma_r"
)

# Add a colorbar
plt.colorbar(contour, label="Mean Squared Error (MSE)")

# Mark the true parameters
plt.scatter(
    true_slope,
    true_intercept,
    color="cyan",
    marker="*",
    s=200,
    edgecolors="black",
    label="True Parameters"
)

# Mark the learned parameters
plt.scatter(
    learned_slope,
    learned_intercept,
    color="red",
    marker="*",
    s=200,
    edgecolors="black",
    label="Best-Fit Parameters"
)

# Mark the user's selected parameters
plt.scatter(
    user_slope,
    user_intercept,
    color="white",
    marker="x",
    s=100,
    linewidths=3,
    label="Your Selected Parameters"
)

plt.title("Loss Landscape: Slope vs. Intercept")
plt.xlabel("Slope")
plt.ylabel("Intercept")

plt.legend()
plt.tight_layout()


# -----------------------------------------
# 10. SAVE THE LOSS LANDSCAPE IMAGE
# -----------------------------------------

plt.savefig(
    output_folder / "loss_landscape.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nLoss landscape saved successfully!")

print("\n" + "=" * 50)
print("ALL ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 50)


# Display both graphs
plt.show()
