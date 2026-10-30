
import numpy as np
import matplotlib.pyplot as plt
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

# STEP 1: Select an image
print("Choose an image to classify.")

root = Tk()
root.withdraw()
root.attributes("-topmost", True)

image_file = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.bmp"),
        ("All files", "*.*")
    ]
)

root.destroy()

if not image_file:
    raise SystemExit("No image selected.")

print("Selected image:", image_file)

# STEP 2: Load and resize image
img = load_img(
    image_file,
    target_size=(224, 224),
    color_mode="rgb"
)

# STEP 3: Convert image to NumPy array
img_array = img_to_array(img)
print("Image array shape:", img_array.shape)

# STEP 4: Add batch dimension
img_batch = np.expand_dims(img_array, axis=0)
print("Batch shape:", img_batch.shape)

# STEP 5: Preprocess image
processed_img = preprocess_input(img_batch.copy())
print("Preprocessed shape:", processed_img.shape)

# STEP 6: Load the VGG16 model
print("\nLoading VGG16 model...")
model = VGG16(weights="imagenet")
print("Model loaded successfully!")

# STEP 7: Make predictions
predictions = model.predict(
    processed_img,
    verbose=0
)

print("Prediction shape:", predictions.shape)

# STEP 8: Get the top 5 predictions
results = decode_predictions(predictions, top=5)[0]

print("\n===== TOP 5 PREDICTIONS =====")

for i, (class_id, label, score) in enumerate(results, 1):
    print(f"{i}. {label}: {score * 100:.2f}%")

# STEP 9: Display the image
best_label = results[0][1]
best_score = results[0][2] * 100

plt.figure(figsize=(7, 6))
plt.imshow(img)

plt.title(
    f"Prediction: {best_label}\n"
    f"Confidence: {best_score:.2f}%"
)

plt.axis("off")
plt.tight_layout()

# STEP 10: Save prediction image
output_path = (
    Path(__file__).resolve().parent
    / "VGG16_Prediction.png"
)

plt.savefig(output_path, dpi=200)
plt.show()

print("\nPrediction saved to:", output_path)
print("Image classification completed!")
