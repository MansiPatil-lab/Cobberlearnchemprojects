# ============================================================
# Decision Tree Classifier: Predicting Water Solubility
# ============================================================
# Step 1: Put this file inside a folder named "DecisionTreeClassifier".
# Images are saved next to this script, so they end up in that folder.

import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text

# Folder where this script lives (images will be saved here)
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------
# 2. CREATE THE DATAFRAME
# ------------------------------------------------------------
data = {
    "Molecular Weight": [180, 250, 80, 300, 150, 400, 90, 200, 130, 275, 135, 220],
    "Hydrogen Bond Donors": [5, 2, 1, 1, 4, 3, 0, 2, 3, 1, 1, 3],
    "Hydrogen Bond Acceptors": [6, 3, 2, 2, 5, 4, 1, 3, 4, 2, 3, 2],
    "Water Solubility": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1],
}

molecule_names = [f"Molecule {i}" for i in range(1, 13)]
df = pd.DataFrame(data, index=molecule_names)

print("=" * 60)
print("DATASET")
print("=" * 60)
print(df)

# ------------------------------------------------------------
# 4. SPLIT INTO FEATURES (X) AND TARGET (y)
# ------------------------------------------------------------
feature_names = ["Molecular Weight", "Hydrogen Bond Donors", "Hydrogen Bond Acceptors"]
class_names = ["Not Soluble", "Soluble"]

X = df[feature_names]
y = df["Water Solubility"]

# ------------------------------------------------------------
# 5. CREATE AND TRAIN THE MODEL
# ------------------------------------------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# ------------------------------------------------------------
# 6. READABLE OUTPUT
# ------------------------------------------------------------
predictions = model.predict(X)

results = pd.DataFrame(
    {
        "Actual": y.map({0: "Not Soluble", 1: "Soluble"}),
        "Predicted": pd.Series(predictions, index=df.index).map(
            {0: "Not Soluble", 1: "Soluble"}
        ),
    }
)
accuracy = model.score(X, y)

print("\n" + "=" * 60)
print("MODEL RESULTS")
print("=" * 60)
print(results)
print(f"\nTraining accuracy: {accuracy:.0%}")

print("\nFeature importances:")
for name, importance in zip(feature_names, model.feature_importances_):
    print(f"  {name:<26} {importance:.3f}")

print("\nTree rules as text:")
print(export_text(model, feature_names=feature_names))


# ------------------------------------------------------------
# Helper: draw a tree, save it, and keep the figure open
# ------------------------------------------------------------
def draw_tree(trained_model, features, title, filename,
              fontsize=10, figsize=(14, 8)):
    plt.figure(figsize=figsize)
    plot_tree(
        trained_model,
        feature_names=features,
        class_names=class_names,
        filled=True,       # color nodes by majority class
        rounded=True,      # rounded boxes
        fontsize=fontsize,
    )
    plt.title(title, fontsize=14)
    path = os.path.join(SAVE_DIR, filename)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    print(f"Saved: {path}")


# ------------------------------------------------------------
# 7 & 9. VISUALIZE AND SAVE THE MAIN TREE
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("SAVING TREE IMAGES")
print("=" * 60)

draw_tree(model, feature_names,
          "Decision Tree: All Features",
          "tree_all_features.png")

# ------------------------------------------------------------
# 8. WHAT THE TERMS IN THE TREE MEAN
# ------------------------------------------------------------
# Each box (node) shows:
#   - A condition like "Molecular Weight <= 165.0": the question asked.
#     "True" goes to the left branch, "False" to the right.
#   - gini: impurity score. 0.0 = all samples in the node are the same
#     class (pure). 0.5 = a perfect 50/50 mix (maximum impurity).
#   - samples: how many molecules reached this node.
#   - value = [a, b]: how many are Not Soluble (a) and Soluble (b).
#   - class: the majority class, which is the prediction at this node.
#   - Color: orange = Not Soluble, blue = Soluble. Darker = purer.
#   - Leaf node: a box with no question; it gives the final prediction.

# ------------------------------------------------------------
# 10. TAKE IT FURTHER
# ------------------------------------------------------------

# (a) Train on Hydrogen Bond Donors only
X_donors = df[["Hydrogen Bond Donors"]]
model_donors = DecisionTreeClassifier(random_state=42)
model_donors.fit(X_donors, y)
print(f"\nDonors-only accuracy: {model_donors.score(X_donors, y):.0%}")

draw_tree(model_donors, ["Hydrogen Bond Donors"],
          "Decision Tree: Hydrogen Bond Donors Only",
          "tree_donors_only.png",
          fontsize=12, figsize=(12, 7))

# (b) Maximum depth limit (and bigger font)
model_depth = DecisionTreeClassifier(max_depth=2, random_state=42)
model_depth.fit(X, y)
print(f"max_depth=2 accuracy: {model_depth.score(X, y):.0%}")

draw_tree(model_depth, feature_names,
          "Decision Tree: max_depth = 2",
          "tree_max_depth_2.png",
          fontsize=14, figsize=(12, 7))

# (c) Deliberately change one solubility and see how the tree adapts
df_modified = df.copy()
df_modified.loc["Molecule 1", "Water Solubility"] = 0   # was 1

X_mod = df_modified[feature_names]
y_mod = df_modified["Water Solubility"]

model_modified = DecisionTreeClassifier(random_state=42)
model_modified.fit(X_mod, y_mod)
print(f"Modified-data accuracy: {model_modified.score(X_mod, y_mod):.0%}")
print("\nModified tree rules (Molecule 1 changed from Soluble to Not Soluble):")
print(export_text(model_modified, feature_names=feature_names))

draw_tree(model_modified, feature_names,
          "Decision Tree: Molecule 1 Changed to Not Soluble",
          "tree_modified_data.png")

print("\nAll decision tree images have been saved!")
print("Check your DecisionTreeClassifier folder.")

# Show every figure at the end
plt.show()
