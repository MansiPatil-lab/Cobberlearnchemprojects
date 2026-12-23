import numpy as np
from scipy.signal import convolve2d


# -----------------------------------------
# STEP 1: CREATE A 5x5 BLACK AND WHITE IMAGE
# -----------------------------------------

# 1 represents the foreground (white)
# 0 represents the background (black)

image = np.array([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [1, 1, 1, 1, 1],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0]
])

print("ORIGINAL 5x5 IMAGE")
print(image)

print("\nImage Shape:", image.shape)


# -----------------------------------------
# STEP 2: CREATE A 3x3 HORIZONTAL EDGE FILTER
# -----------------------------------------

edge_filter = np.array([
    [1, 1, 1],
    [0, 0, 0],
    [-1, -1, -1]
])

print("\nHORIZONTAL EDGE DETECTOR")
print(edge_filter)

print("\nFilter Shape:", edge_filter.shape)


# -----------------------------------------
# STEP 3: APPLY THE FILTER TO THE IMAGE
# -----------------------------------------

feature_map = convolve2d(
    image,
    edge_filter,
    mode="same",
    boundary="fill",
    fillvalue=0
)

print("\nFEATURE MAP AFTER CONVOLUTION")
print(feature_map)

print("\nFeature Map Shape:", feature_map.shape)


# -----------------------------------------
# STEP 4: FIND HIGHEST AND LOWEST VALUES
# -----------------------------------------

highest_value = np.max(feature_map)
lowest_value = np.min(feature_map)

highest_locations = np.argwhere(
    feature_map == highest_value
)

lowest_locations = np.argwhere(
    feature_map == lowest_value
)

print("\nEDGE DETECTION RESULTS")

print("Highest Value:", highest_value)
print("Highest Value Locations (row, column):")
print(highest_locations)

print("\nLowest Value:", lowest_value)
print("Lowest Value Locations (row, column):")
print(lowest_locations)


# -----------------------------------------
# STEP 5: DISPLAY THE IMAGE USING SYMBOLS
# -----------------------------------------

print("\nVISUAL REPRESENTATION OF ORIGINAL IMAGE")

for row in image:
    print(" ".join("■" if pixel == 1 else " " for pixel in row))


print("\nIMAGE CONVOLUTION COMPLETED SUCCESSFULLY!")
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import convolve2d
from pathlib import Path


# =========================================
# STEP 1: CREATE THE ORIGINAL 5x5 IMAGE
# =========================================

image = np.array([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [1, 1, 1, 1, 1],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0]
])

print("\nORIGINAL IMAGE")
print(image)
print("Image Shape:", image.shape)


# =========================================
# STEP 2: CREATE DIFFERENT FILTERS
# =========================================

# Horizontal edge detector
horizontal_filter = np.array([
    [1, 1, 1],
    [0, 0, 0],
    [-1, -1, -1]
])

# Vertical edge detector
vertical_filter = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

# Diagonal filter 1
diagonal_filter_1 = np.array([
    [2, 1, 0],
    [1, 0, -1],
    [0, -1, -2]
])

# Diagonal filter 2
diagonal_filter_2 = np.array([
    [0, 1, 2],
    [-1, 0, 1],
    [-2, -1, 0]
])


print("\nHORIZONTAL FILTER")
print(horizontal_filter)

print("\nVERTICAL FILTER")
print(vertical_filter)

print("\nDIAGONAL FILTER 1")
print(diagonal_filter_1)

print("\nDIAGONAL FILTER 2")
print(diagonal_filter_2)


# =========================================
# STEP 3: APPLY CONVOLUTION
# =========================================

def apply_filter(image, kernel):

    result = convolve2d(
        image,
        kernel,
        mode="same",
        boundary="fill",
        fillvalue=0
    )

    return result


# Apply each filter
horizontal_map = apply_filter(
    image, horizontal_filter
)

vertical_map = apply_filter(
    image, vertical_filter
)

diagonal_map_1 = apply_filter(
    image, diagonal_filter_1
)

diagonal_map_2 = apply_filter(
    image, diagonal_filter_2
)


# =========================================
# STEP 4: PRINT FEATURE MAPS
# =========================================

print("\nHORIZONTAL FEATURE MAP")
print(horizontal_map)

print("\nVERTICAL FEATURE MAP")
print(vertical_map)

print("\nDIAGONAL FEATURE MAP 1")
print(diagonal_map_1)

print("\nDIAGONAL FEATURE MAP 2")
print(diagonal_map_2)


# =========================================
# STEP 5: ANALYZE HORIZONTAL FILTER
# =========================================

highest = np.max(horizontal_map)
lowest = np.min(horizontal_map)

highest_locations = np.argwhere(
    horizontal_map == highest
)

lowest_locations = np.argwhere(
    horizontal_map == lowest
)

print("\nHORIZONTAL FILTER ANALYSIS")

print("Highest Value:", highest)
print("Highest Value Locations:")
print(highest_locations)

print("\nLowest Value:", lowest)
print("Lowest Value Locations:")
print(lowest_locations)


# =========================================
# STEP 6: VISUALIZE IMAGE AND FEATURE MAPS
# =========================================

fig, axes = plt.subplots(2, 3, figsize=(13, 9))

images = [
    (image, "Original Image", "gray"),
    (horizontal_map, "Horizontal Filter", "coolwarm"),
    (vertical_map, "Vertical Filter", "coolwarm"),
    (diagonal_map_1, "Diagonal Filter 1", "coolwarm"),
    (diagonal_map_2, "Diagonal Filter 2", "coolwarm")
]

for ax, (data, title, cmap) in zip(axes.flat, images):

    max_value = np.max(np.abs(data))

    if max_value == 0:
        max_value = 1

    if title == "Original Image":
        plot = ax.imshow(
            data,
            cmap=cmap,
            vmin=0,
            vmax=1
        )

    else:
        plot = ax.imshow(
            data,
            cmap=cmap,
            vmin=-max_value,
            vmax=max_value
        )

    ax.set_title(title, fontsize=12)

    ax.set_xticks(range(data.shape[1]))
    ax.set_yticks(range(data.shape[0]))

    # Display numerical values inside each cell
    for row in range(data.shape[0]):
        for col in range(data.shape[1]):

            ax.text(
                col,
                row,
                str(int(data[row, col])),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(plot, ax=ax, shrink=0.75)


# Hide the unused subplot
axes.flat[5].axis("off")

plt.suptitle(
    "Image Convolution and Edge Detection",
    fontsize=16
)

plt.tight_layout()


# =========================================
# STEP 7: SAVE THE IMAGE
# =========================================

output_folder = Path(__file__).resolve().parent

image_path = (
    output_folder / "convolution_feature_maps.png"
)

plt.savefig(
    image_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFeature map visualization saved successfully!")
print("Saved at:", image_path)


# =========================================
# STEP 8: SAVE SAMPLE OUTPUT
# =========================================

output_path = output_folder / "sample_output.txt"

with open(output_path, "w") as file:

    file.write("IMAGE CONVOLUTION PROJECT\n\n")

    file.write("Original Image:\n")
    file.write(str(image) + "\n\n")

    file.write("Horizontal Feature Map:\n")
    file.write(str(horizontal_map) + "\n\n")

    file.write("Vertical Feature Map:\n")
    file.write(str(vertical_map) + "\n\n")

    file.write("Diagonal Feature Map 1:\n")
    file.write(str(diagonal_map_1) + "\n\n")

    file.write("Diagonal Feature Map 2:\n")
    file.write(str(diagonal_map_2) + "\n\n")

    file.write(f"Highest Horizontal Response: {highest}\n")
    file.write(f"Lowest Horizontal Response: {lowest}\n")

    file.write("\nImage Shape: " + str(image.shape))

print("Sample output saved successfully!")

print("\nIMAGE CONVOLUTION PROJECT COMPLETED!")

# Display visualization
plt.show()