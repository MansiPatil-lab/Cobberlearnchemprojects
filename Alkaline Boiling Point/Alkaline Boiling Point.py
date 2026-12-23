import matplotlib.pyplot as plt

# Number of carbon atoms in the first 10 linear alkanes
carbon_numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Corresponding normal boiling points in Celsius
boiling_points = [
    -161.5, -88.6, -42.1, -0.5, 36.1,
    68.7, 98.4, 125.7, 150.8, 174.1
]

# Create a scatterplot
plt.figure(figsize=(9, 6))

plt.scatter(
    carbon_numbers,
    boiling_points,
    color="blue",
    marker="o",
    s=80
)

# Add a title and axis labels
plt.title("Boiling Point vs. Number of Carbon Atoms in Linear Alkanes")
plt.xlabel("Number of Carbon Atoms")
plt.ylabel("Boiling Point (°C)")

# Display all carbon numbers on the x-axis
plt.xticks(carbon_numbers)

# Add grid lines
plt.grid(True, linestyle="--", alpha=0.5)

# Improve plot layout
plt.tight_layout()

# Display the graph
plt.show()
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from pathlib import Path

# Number of carbon atoms in the first 10 linear alkanes
carbon_numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# Corresponding boiling points in Celsius
boiling_points = [
    -161.5, -88.6, -42.1, -0.5, 36.1,
    68.7, 98.4, 125.7, 150.8, 174.1
]

# Create the scatterplot
plt.figure(figsize=(9, 6))

plt.scatter(
    carbon_numbers,
    boiling_points,
    color="blue",
    marker="o",
    s=80
)

# Add graph title and axis labels
plt.title(
    "Boiling Point vs. Number of Carbon Atoms in Linear Alkanes",
    fontsize=14
)

plt.xlabel("Number of Carbon Atoms", fontsize=12)
plt.ylabel("Boiling Point (°C)", fontsize=12)

# Display carbon numbers on the x-axis
plt.xticks(carbon_numbers)

# Add grid lines
plt.grid(True, linestyle="--", alpha=0.5)

# Adjust graph layout
plt.tight_layout()

# Automatically save the graph in the project directory
output_path = (
    Path(__file__).resolve().parent / "alkane_boiling_points.png"
)

plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("Plot saved successfully!")
print("Saved location:", output_path)

# Display the scatterplot
plt.show()
