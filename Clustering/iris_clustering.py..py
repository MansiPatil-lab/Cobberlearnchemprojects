import pandas as pd

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# =========================================
# STEP 1: LOAD THE IRIS DATASET
# =========================================

iris = load_iris(as_frame=True)

print("\nIRIS FLOWER DATASET")
print("=" * 55)


# =========================================
# STEP 2: EXPLORE THE DATASET
# =========================================

# Display the four feature names
print("\nFour Features:")
for feature in iris.feature_names:
    print("-", feature)

# Display the number of samples and features
print("\nNumber of Samples:", iris.data.shape[0])
print("Number of Features:", iris.data.shape[1])

print("\nNumber of Species:", len(iris.target_names))

print("\nSpecies Names:")
print(iris.target_names)


# Display the first five rows
print("\nFIRST FIVE FLOWER SAMPLES")
print(iris.data.head())


# Display basic statistical information
print("\nDATASET DESCRIPTION")
print(iris.data.describe())


# =========================================
# STEP 3: PREPARE DATA FOR UNSUPERVISED LEARNING
# =========================================

# Create a DataFrame containing ONLY the four features
# Do not include the target or species names

df = iris.data.copy()

# X contains the input features
X = df[
    [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)"
    ]
]

print("\nFEATURE DATAFRAME")
print("=" * 55)

print(X.head())

print("\nDataFrame Shape:", X.shape)

print("\nDataFrame Columns:")
print(X.columns.tolist())


# =========================================
# STEP 4: STANDARDIZE THE FEATURES
# =========================================

# Scale the features so that they have
# comparable numerical ranges

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFEATURE STANDARDIZATION COMPLETED")
print("Scaled Data Shape:", X_scaled.shape)


# =========================================
# STEP 5: APPLY K-MEANS CLUSTERING
# =========================================

# Create a K-Means model with 3 clusters

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train the model and assign each flower to a cluster
cluster_labels = kmeans.fit_predict(X_scaled)


# =========================================
# STEP 6: DISPLAY THE CLUSTER RESULTS
# =========================================

print("\nK-MEANS CLUSTERING RESULTS")
print("=" * 55)

# Add cluster assignments to a separate results table
results = X.copy()

results["Cluster"] = cluster_labels

print(results.head(15).to_string(index=False))


# Display the number of flowers in each cluster
print("\nFLOWERS IN EACH CLUSTER")

print(
    results["Cluster"]
    .value_counts()
    .sort_index()
)


# Display cluster centers in original measurement units
cluster_centers = scaler.inverse_transform(
    kmeans.cluster_centers_
)

centers_df = pd.DataFrame(
    cluster_centers,
    columns=X.columns
)

print("\nCLUSTER CENTERS")
print(centers_df.round(2))


# =========================================
# STEP 7: FINAL SUMMARY
# =========================================

print("\n" + "=" * 55)
print("IRIS CLUSTERING PROJECT COMPLETED!")
print("=" * 55)

print("Total Flowers Analyzed:", len(X))
print("Number of Features:", X.shape[1])
print("Number of Clusters:", kmeans.n_clusters)

print("\nEvery flower has been assigned to a cluster.")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score


# =========================================
# STEP 1: LOAD THE IRIS DATASET
# =========================================

iris = load_iris(as_frame=True)

# Get the four measurement features
X = iris.data.copy()

# Keep actual species names separately.
# These labels will NOT be used to train K-Means.
species = pd.Series(
    iris.target_names[iris.target.to_numpy()],
    name="Species"
)

print("\nIRIS FLOWER DATASET")
print("=" * 55)

print("Number of Flowers:", len(X))
print("Number of Features:", X.shape[1])

print("\nFeature Names:")
print(X.columns.tolist())

print("\nFirst Five Samples:")
print(X.head())


# =========================================
# STEP 2: PREPARE THE DATA
# =========================================

# Standardize the four features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFEATURE STANDARDIZATION COMPLETED")
print("Scaled Data Shape:", X_scaled.shape)


# =========================================
# STEP 3: ASK USER FOR NUMBER OF CLUSTERS
# =========================================

print("\n" + "=" * 55)
print("K-MEANS CLUSTERING")
print("=" * 55)

while True:

    cluster_input = input(
        "Choose number of clusters (2-10, press Enter for 3): "
    ).strip()

    if cluster_input == "":
        n_clusters = 3
        break

    try:
        n_clusters = int(cluster_input)

        if 2 <= n_clusters <= 10:
            break

        print("Please enter a number between 2 and 10.")

    except ValueError:
        print("Please enter a valid whole number.")


# =========================================
# STEP 4: APPLY K-MEANS CLUSTERING
# =========================================

kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init=10
)

# Train the model and assign each flower to a cluster
cluster_labels = kmeans.fit_predict(X_scaled)

print("\nCLUSTERING COMPLETED!")
print("Number of Clusters:", n_clusters)


# =========================================
# STEP 5: DISPLAY CLUSTER ASSIGNMENTS
# =========================================

results = X.copy()

results["Cluster"] = cluster_labels

# Add real species names only for comparison
results["Actual Species"] = species.to_numpy()

print("\nCLUSTER ASSIGNMENTS")
print("=" * 65)

print(results.head(15).to_string(index=False))

print("\nNUMBER OF FLOWERS IN EACH CLUSTER")

print(
    results["Cluster"]
    .value_counts()
    .sort_index()
)


# =========================================
# STEP 6: COMPARE CLUSTERS WITH REAL SPECIES
# =========================================

# Display the number of each species in each cluster
species_counts = pd.crosstab(
    results["Cluster"],
    results["Actual Species"]
)

print("\nSPECIES DISTRIBUTION BY CLUSTER")
print("=" * 65)

print(species_counts)


# Calculate percentages of species within each cluster
cluster_percentages = pd.crosstab(
    results["Cluster"],
    results["Actual Species"],
    normalize="index"
) * 100

print("\nPERCENTAGE OF EACH SPECIES IN EACH CLUSTER")
print("=" * 65)

print(cluster_percentages.round(2))


# Calculate percentage of each species assigned to each cluster
species_percentages = pd.crosstab(
    results["Actual Species"],
    results["Cluster"],
    normalize="index"
) * 100

print("\nPERCENTAGE OF EACH SPECIES ASSIGNED TO EACH CLUSTER")
print("=" * 65)

print(species_percentages.round(2))


# =========================================
# STEP 7: EVALUATE CLUSTERING QUALITY
# =========================================

# Adjusted Rand Index compares the cluster assignments
# with the real species labels.
# The species labels are used ONLY after clustering.

ari = adjusted_rand_score(
    iris.target,
    cluster_labels
)

silhouette = silhouette_score(
    X_scaled,
    cluster_labels
)

print("\nCLUSTERING PERFORMANCE")
print("=" * 55)

print("Adjusted Rand Index:", round(ari, 4))
print("Silhouette Score:", round(silhouette, 4))

print("\nAdjusted Rand Index Interpretation:")
print("1 = Perfect agreement with actual species.")
print("0 = Similar to random grouping.")
print("Negative = Poor agreement.")


# =========================================
# STEP 8: TRY DIFFERENT NUMBERS OF CLUSTERS
# =========================================

cluster_options = [2, 3, 4, 5, 7]

# Include the user's selected number too
cluster_options = sorted(
    set(cluster_options + [n_clusters])
)

silhouette_results = []

print("\nCOMPARING DIFFERENT CLUSTER NUMBERS")
print("=" * 55)

for k in cluster_options:

    test_model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    test_labels = test_model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        test_labels
    )

    silhouette_results.append({
        "Number of Clusters": k,
        "Silhouette Score": score
    })

    print(
        f"Clusters: {k} | "
        f"Silhouette Score: {score:.4f}"
    )

silhouette_df = pd.DataFrame(silhouette_results)

best_k = int(
    silhouette_df.loc[
        silhouette_df["Silhouette Score"].idxmax(),
        "Number of Clusters"
    ]
)

print("\nBest cluster count among tested options:", best_k)


# =========================================
# STEP 9: VISUALIZE CLUSTERS AND SPECIES
# =========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

# LEFT GRAPH: K-Means cluster assignments

cluster_colors = plt.get_cmap(
    "tab10", n_clusters
)

for cluster in range(n_clusters):

    mask = cluster_labels == cluster

    axes[0].scatter(
        X.loc[mask, "petal length (cm)"],
        X.loc[mask, "petal width (cm)"],
        color=cluster_colors(cluster),
        label=f"Cluster {cluster}",
        s=55,
        alpha=0.8
    )

axes[0].set_title("Iris Flowers - K-Means Clusters")
axes[0].set_xlabel("Petal Length (cm)")
axes[0].set_ylabel("Petal Width (cm)")
axes[0].legend()
axes[0].grid(alpha=0.3)


# RIGHT GRAPH: Actual species labels

species_colors = plt.get_cmap("tab10")

for species_id, species_name in enumerate(iris.target_names):

    mask = iris.target.to_numpy() == species_id

    axes[1].scatter(
        X.loc[mask, "petal length (cm)"],
        X.loc[mask, "petal width (cm)"],
        color=species_colors(species_id),
        label=species_name,
        s=55,
        alpha=0.8
    )

axes[1].set_title("Iris Flowers - Actual Species")
axes[1].set_xlabel("Petal Length (cm)")
axes[1].set_ylabel("Petal Width (cm)")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.suptitle(
    "Comparison of K-Means Clusters and Actual Iris Species",
    fontsize=14
)

plt.tight_layout()

output_folder = Path(__file__).resolve().parent

plt.savefig(
    output_folder / "iris_cluster_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nCluster comparison graph saved!")

plt.show()
plt.close()


# =========================================
# STEP 10: VISUALIZE DIFFERENT CLUSTER COUNTS
# =========================================

plt.figure(figsize=(9, 5))

plt.plot(
    silhouette_df["Number of Clusters"],
    silhouette_df["Silhouette Score"],
    marker="o",
    linewidth=2
)

plt.title("Comparison of Different K-Means Cluster Numbers")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")

plt.xticks(cluster_options)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "iris_cluster_count_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("Cluster count comparison graph saved!")

plt.show()
plt.close()


# =========================================
# STEP 11: SAVE RESULTS
# =========================================

results.to_csv(
    output_folder / "iris_cluster_assignments.csv",
    index=False
)

cluster_percentages.round(2).to_csv(
    output_folder / "iris_species_percentages.csv"
)

silhouette_df.to_csv(
    output_folder / "iris_cluster_metrics.csv",
    index=False
)


# Save a sample output summary
with open(
    output_folder / "sample_output.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("IRIS CLUSTERING PROJECT RESULTS\n\n")

    file.write("Cluster Assignments:\n")
    file.write(results.to_string(index=False))

    file.write("\n\nSpecies Percentages by Cluster:\n")
    file.write(cluster_percentages.round(2).to_string())

    file.write("\n\nClustering Performance:\n")
    file.write(f"Adjusted Rand Index: {ari:.4f}\n")
    file.write(f"Silhouette Score: {silhouette:.4f}\n")

    file.write("\n\nCluster Count Comparison:\n")
    file.write(silhouette_df.to_string(index=False))


# =========================================
# STEP 12: FINISH
# =========================================

print("\n" + "=" * 60)
print("IRIS CLUSTERING PROJECT COMPLETED!")
print("=" * 60)

print("Selected Number of Clusters:", n_clusters)
print("Adjusted Rand Index:", round(ari, 4))
print("Silhouette Score:", round(silhouette, 4))

print("\nAll graphs and results were saved in:")
print(output_folder)