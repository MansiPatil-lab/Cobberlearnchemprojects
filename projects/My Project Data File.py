import pandas as pd
import numpy as np
import pubchempy as pcp
import time

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.error")
# STEP 2: CREATE A SMALL TEST LIST OF MOLECULES

molecule_names = [
    "ethanol",
    "acetone",
    "caffeine",
    "aspirin",
    "ibuprofen"
]

print("Total starting molecules:", len(molecule_names))


# STEP 3: DOWNLOAD MOLECULAR DATA

molecule_data = []

for name in molecule_names:

    print("Downloading:", name)

    compounds = pcp.get_compounds(name, "name")

    if compounds:

        compound = compounds[0]

        smiles = (
            getattr(compound, "isomeric_smiles", None)
            or getattr(compound, "smiles", None)
            or getattr(compound, "canonical_smiles", None)
        )

        if not smiles:
            continue

        mol = Chem.MolFromSmiles(smiles)

        if mol is not None:

            data = {
                "Molecule": name,
                "SMILES": smiles,
                "XLogP": compound.xlogp,
                "Molecular_Weight": Descriptors.MolWt(mol),
                "Hydrogen_Bond_Donors": Descriptors.NumHDonors(mol),
                "Hydrogen_Bond_Acceptors": Descriptors.NumHAcceptors(mol),
                "TPSA": Descriptors.TPSA(mol),
                "Rotatable_Bonds": Descriptors.NumRotatableBonds(mol)
            }

            molecule_data.append(data)


# STEP 4: ORGANIZE DATA

df = pd.DataFrame(molecule_data)

print("\nMolecular Dataset:")
print(df)


# STEP 5: CLEAN MISSING DATA

df = df.dropna(subset=["XLogP"])

df = df.drop_duplicates(subset=["SMILES"])

print("\nCleaned Dataset:")
print(df)


# STEP 6: SAVE AS CSV

df.to_csv("my_project_dataset.csv", index=False)

print("\nDataset saved successfully!")
print("Total molecules:", len(df))