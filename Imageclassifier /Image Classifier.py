
# ==============================================
# CHAPTER 19: VGG16 IMAGE CLASSIFIER
# Includes Top 5 Predictions and 70% Threshold
# ==============================================

import matplotlib

# Fix plotting issues on macOS
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import csv

from pathlib import Path
from tkinter import Tk, filedialog

from tensorflow.keras.applications.vgg16 import (
    VGG16,
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.preprocessing.image import (
    load_img,
    img_to_array
)


# ==============================================
# STEP 1: SET CONFIDENCE THRESHOLD
# ==============================================

confidence_threshold = 0.70

print("VGG16 Image Classification")
print("Confidence Threshold: 70%")


# ==============================================
# STEP 2: SELECT AN IMAGE
# ==============================================

print("\nPlease select an image.")

root = Tk()
root.withdraw()
root.attributes("-topmost", True)

image_file = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
        ("All Files", "*.*")
    ]
)

root.destroy()

if not image_file:
    raise SystemExit("No image selected.")

image_path = Path(image_file)

print("Selected image:", image_path)


# ==============================================
# STEP 3: LOAD AND RESIZE IMAGE
# ==============================================

img = load_img(
    str(image_path),
    target_size=(224, 224),
    color_mode="rgb"
)

print("\nImage loaded successfully!")


# ==============================================
# STEP 4: CONVERT IMAGE TO NUMPY ARRAY
# ==============================================

img_array = img_to_array(img)

print("Image array shape:", img_array.shape)


# ==============================================
# STEP 5: ADD BATCH DIMENSION
# ==============================================

img_batch = np.expand_dims(img_array, axis=0)

print("Batch shape:", img_batch.shape)


# ==============================================
# STEP 6: PREPROCESS IMAGE
# ==============================================

processed_img = preprocess_input(
    img_batch.copy()
)

print("Preprocessed shape:", processed_img.shape)


# ==============================================
# STEP 7: LOAD PRE-TRAINED VGG16 MODEL
# ==============================================

print("\nLoading VGG16 model...")

model = VGG16(weights="imagenet")

print("Model loaded successfully!")


# ==============================================
# STEP 8: MAKE PREDICTIONS
# ==============================================

predictions = model.predict(
    processed_img,
    verbose=0
)

print("Prediction shape:", predictions.shape)


# ==============================================
# STEP 9: GET TOP 5 PREDICTIONS
# ==============================================

results = decode_predictions(
    predictions,
    top=5
)[0]

print("\n========== TOP 5 PREDICTIONS ==========")

for i, (class_id, label, score) in enumerate(
    results, start=1
):
    print(
        f"{i}. {label}: {score * 100:.2f}%"
    )


# ==============================================
# STEP 10: CHECK 70% CONFIDENCE THRESHOLD
# ==============================================

best_label = results[0][1]
best_score = float(results[0][2])

print("\n========== CONFIDENCE CHECK ==========")

print("Predicted Object:", best_label)

print(
    f"Confidence Score: {best_score * 100:.2f}%"
)

print("Required Confidence: 70%")

if best_score >= confidence_threshold:
    status = "ACCEPTED"

    print("Result: ACCEPTED")
    print("Prediction meets the confidence threshold.")

else:
    status = "UNCERTAIN"

    print("Result: UNCERTAIN")
    print("Prediction is below the threshold.")
    print("Further review is recommended.")


# ==============================================
# STEP 11: SAVE RESULTS TO CSV
# ==============================================

output_folder = Path(__file__).resolve().parent

csv_path = (
    output_folder / "VGG16_Prediction_Results.csv"
)

with open(
    csv_path,
    mode="w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Rank",
        "Predicted Class",
        "Confidence (%)",
        "Threshold (%)",
        "Status"
    ])

    for i, (class_id, label, score) in enumerate(
        results, start=1
    ):

        writer.writerow([
            i,
            label,
            round(float(score) * 100, 2),
            confidence_threshold * 100,
            status if i == 1 else "Not evaluated"
        ])

print("\nCSV results saved successfully!")


# ==============================================
# STEP 12: DISPLAY IMAGE AND PREDICTION
# ==============================================

plt.figure(figsize=(8, 6))

plt.imshow(img)

plt.title(
    f"VGG16 Prediction: {best_label}\n"
    f"Confidence: {best_score * 100:.2f}%\n"
    f"Threshold Result: {status}"
)

plt.axis("off")
plt.tight_layout()


# ==============================================
# STEP 13: SAVE PREDICTION IMAGE
# ==============================================

image_output = (
    output_folder / "VGG16_Confidence_Threshold.png"
)

plt.savefig(
    image_output,
    dpi=200,
    bbox_inches="tight"
)

# Close without opening the macOS plot window
plt.close()

print("Prediction image saved successfully!")


# ==============================================
# STEP 14: FINAL OUTPUT
# ==============================================

print("\n========== FINAL SUMMARY ==========")

print("Image:", image_path.name)

print("Best Prediction:", best_label)

print(
    f"Confidence: {best_score * 100:.2f}%"
)

print("Threshold Result:", status)

print("\nSaved files:")
print("1.", csv_path)
print("2.", image_output)

print("\nImage classification completed successfully!")
