

from pathlib import Path
import subprocess

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors

# Suppress RDKit error messages for invalid SMILES
RDLogger.DisableLog("rdApp.error")

# 1. Find the project folder
folder = Path(__file__).resolve().parent

# 2. Locate and validate the input dataset
input_file = folder / "ERa_BLA_Morgan_fingerprints.csv"

if not input_file.exists():
    raise FileNotFoundError(f"Cannot find input file:\n{input_file}")

# Inspect headers before selecting columns
available_columns = pd.read_csv(input_file, nrows=0).columns.tolist()

if not {"SMILES", "CANONICAL_SMILES"}.intersection(available_columns):
    raise ValueError(
        "The dataset must contain a SMILES or CANONICAL_SMILES column.\n"
        f"Available columns: {available_columns}"
    )

if not {"LABEL_BINARY", "ASSAY_OUTCOME"}.intersection(available_columns):
    raise ValueError(
        "The dataset must contain LABEL_BINARY or ASSAY_OUTCOME.\n"
        f"Available columns: {available_columns}"
    )

wanted_columns = [
    "SMILES",
    "CANONICAL_SMILES",
    "SAMPLE_NAME",
    "ASSAY_OUTCOME",
    "LABEL_BINARY",
]

use_columns = [
    col for col in wanted_columns
    if col in available_columns
]

print("Loading estrogen agonist assay data...")
df = pd.read_csv(
    input_file,
    usecols=use_columns,
    low_memory=False,
)

print("Available columns:", df.columns.tolist())

# 3. Prepare binary activity labels
if "LABEL_BINARY" in df.columns:
    labels = pd.to_numeric(
        df["LABEL_BINARY"], errors="coerce"
    )
else:
    labels = pd.Series(float("nan"), index=df.index)

# Fill missing binary labels from the assay outcome
if "ASSAY_OUTCOME" in df.columns:
    outcomes = (
        df["ASSAY_OUTCOME"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    outcome_labels = outcomes.map({
        "active agonist": 1,
        "active": 1,
        "inactive": 0,
    })

    labels = labels.fillna(outcome_labels)

df["LABEL_BINARY"] = labels

# Keep only valid binary labels: 0 = inactive, 1 = active
df = df[df["LABEL_BINARY"].isin([0, 1])].copy()
df["LABEL_BINARY"] = df["LABEL_BINARY"].astype(int)

if df.empty:
    raise ValueError(
        "No compounds have valid binary activity labels. "
        "Check LABEL_BINARY and ASSAY_OUTCOME values."
    )

# 4. Select a molecular structure for each row
# Prefer CANONICAL_SMILES, falling back to SMILES if needed.
if (
    "CANONICAL_SMILES" in df.columns
    and "SMILES" in df.columns
):
    canonical_input = (
        df["CANONICAL_SMILES"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    regular_input = (
        df["SMILES"].fillna("").astype(str).str.strip()
    )

    df["_STRUCTURE"] = canonical_input.where(
        canonical_input.ne(""),
        regular_input,
    )

elif "CANONICAL_SMILES" in df.columns:
    df["_STRUCTURE"] = (
        df["CANONICAL_SMILES"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
else:
    df["_STRUCTURE"] = (
        df["SMILES"].fillna("").astype(str).str.strip()
    )

# Remove missing molecular structures
df = df[df["_STRUCTURE"].ne("")].copy()

# 5. Parse structures and normalize them using RDKit
molecules = []
canonical_keys = []

for smiles in df["_STRUCTURE"]:
    mol = Chem.MolFromSmiles(smiles)

    molecules.append(mol)

    if mol is None:
        canonical_keys.append(None)
    else:
        canonical_keys.append(
            Chem.MolToSmiles(mol, canonical=True)
        )

df["_MOL"] = molecules
df["_CANONICAL_KEY"] = canonical_keys

invalid_count = int(df["_MOL"].isna().sum())
df = df[df["_MOL"].notna()].copy()

print("Invalid structures skipped:", invalid_count)

if df.empty:
    raise ValueError(
        "No valid chemical structures were found."
    )

# Remove structures associated with conflicting activity labels
label_counts = (
    df.groupby("_CANONICAL_KEY")["LABEL_BINARY"].nunique()
)

conflict_keys = label_counts[
    label_counts > 1
].index

conflict_count = int(
    df["_CANONICAL_KEY"].isin(conflict_keys).sum()
)

df = df[
    ~df["_CANONICAL_KEY"].isin(conflict_keys)
].copy()

# Keep one record per unique standardized molecular structure
df = df.drop_duplicates(
    subset="_CANONICAL_KEY"
).reset_index(drop=True)

print("Conflicting records removed:", conflict_count)
print("Unique compounds to analyze:", len(df))

if df.empty:
    raise ValueError(
        "No compounds remain after filtering invalid structures "
        "and conflicting activity labels."
    )

# 6. Calculate chemical features
results = []

for _, row in df.iterrows():
    mol = row["_MOL"]
    label = int(row["LABEL_BINARY"])

    sample_name = row.get("SAMPLE_NAME", "")
    if pd.isna(sample_name):
        sample_name = ""

    results.append({
        "Chemical_Name": sample_name,
        "SMILES": row["_CANONICAL_KEY"],
        "Activity": (
            "Active agonist" if label == 1 else "Inactive"
        ),
        "LABEL_BINARY": label,
        "Molecular_Weight": Descriptors.MolWt(mol),
        "LogP": Crippen.MolLogP(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "H_Bond_Donors": Lipinski.NumHDonors(mol),
        "H_Bond_Acceptors": Lipinski.NumHAcceptors(mol),
        "Number_of_Rings": rdMolDescriptors.CalcNumRings(mol),
        "Rotatable_Bonds": Lipinski.NumRotatableBonds(mol),
    })

features = pd.DataFrame(results)

if features.empty:
    raise ValueError(
        "No valid chemical features were calculated."
    )

# 7. Save the chemical feature table
features_file = folder / "ERa_BLA_Chemical_Features.csv"

features.to_csv(features_file, index=False)

# 8. Compare active and inactive compounds
properties = [
    "Molecular_Weight",
    "LogP",
    "TPSA",
    "H_Bond_Donors",
    "H_Bond_Acceptors",
    "Number_of_Rings",
    "Rotatable_Bonds",
]

comparison = features.groupby("Activity")[properties].agg(
    ["count", "mean", "median"]
)

comparison_file = (
    folder / "ERa_BLA_Active_Inactive_Comparison.csv"
)

comparison.to_csv(comparison_file)

print("\n========== ACTIVE VS INACTIVE ==========")
print(comparison.round(3).to_string())

print("\nFiles saved:")
print(features_file)
print(comparison_file)

# 9. Open the comparison table on macOS
print("\nOpening the comparison table...")

subprocess.run(
    ["open", str(comparison_file)],
    check=False,
)

print("\nDONE! Check the table that opened on your Mac.")
