
from pathlib import Path
from tkinter import Tk, filedialog

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import csv

from Bio.PDB import PDBParser, Superimposer, PDBIO
from Bio.SeqUtils import seq1

# STEP 1: Set up project folder
folder = (
    Path.home()
    / "PycharmProjects"
    / "Cobberlearnchemprojects"
    / "StructureComparison"
)

folder.mkdir(parents=True, exist_ok=True)

# STEP 2: Choose the protein files
root = Tk()
root.withdraw()
root.attributes("-topmost", True)

experimental_path = folder / "1TRZ_chain_A_cleaned.pdb"

if not experimental_path.exists():
    print("Select experimental insulin PDB file")

    filename = filedialog.askopenfilename(
        title="Select 1TRZ_chain_A_cleaned.pdb",
        filetypes=[("PDB files", "*.pdb")]
    )

    if not filename:
        root.destroy()
        raise SystemExit("No experimental PDB selected")

    experimental_path = Path(filename)

print("Now choose your ColabFold rank 001 PDB file")

prediction_path = filedialog.askopenfilename(
    title="Select AlphaFold rank 001 PDB",
    initialdir=str(Path.home() / "Downloads"),
    filetypes=[("PDB files", "*.pdb")]
)

root.destroy()

if not prediction_path:
    raise SystemExit("No prediction selected")

# STEP 3: Load the structures
parser = PDBParser(QUIET=True)

experimental = parser.get_structure(
    "Experimental",
    str(experimental_path)
)

predicted = parser.get_structure(
    "AlphaFold",
    prediction_path
)

# STEP 4: Obtain protein C-alpha atoms
def get_ca_atoms(structure):
    model = next(structure.get_models())

    chain = (
        model["A"]
        if "A" in model
        else next(model.get_chains())
    )

    residues = [
        residue for residue in chain
        if residue.id[0] == " " and "CA" in residue
    ]

    atoms = [residue["CA"] for residue in residues]

    sequence = "".join(
        seq1(residue.resname)
        for residue in residues
    )

    return atoms, sequence

exp_atoms, exp_sequence = get_ca_atoms(experimental)
pred_atoms, pred_sequence = get_ca_atoms(predicted)

print("\nExperimental sequence:", exp_sequence)
print("Predicted sequence:", pred_sequence)

# Make sure the same residues are compared
if exp_sequence != pred_sequence or len(exp_atoms) < 3:
    raise ValueError(
        "Protein sequences do not match. "
        "Check that you selected insulin Chain A "
        "for both structures."
    )

# STEP 5: Calculate RMSD after alignment
superimposer = Superimposer()

superimposer.set_atoms(
    exp_atoms,
    pred_atoms
)

rmsd = superimposer.rms

# Align the complete predicted structure
superimposer.apply(list(predicted.get_atoms()))

print("\n===== STRUCTURE COMPARISON =====")
print(f"RMSD: {rmsd:.3f} Angstroms")

# STEP 6: Calculate per-residue differences
distances = []

for exp_atom, pred_atom in zip(exp_atoms, pred_atoms):
    distance = np.linalg.norm(
        exp_atom.coord - pred_atom.coord
    )
    distances.append(float(distance))

# STEP 7: Save results as CSV
csv_path = folder / "per_residue_distances.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Residue",
        "Amino Acid",
        "Distance (Angstroms)"
    ])

    for i, (aa, distance) in enumerate(
        zip(exp_sequence, distances), 1
    ):
        writer.writerow([i, aa, distance])

# STEP 8: Create comparison graph
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(distances) + 1),
    distances,
    marker="o"
)

plt.xlabel("Residue Position")
plt.ylabel("C-alpha Distance (Angstroms)")
plt.title(
    f"Insulin A-Chain Structure Comparison\n"
    f"RMSD = {rmsd:.3f} Angstroms"
)

plt.grid(True)
plt.tight_layout()

plot_path = folder / "per_residue_distances.png"

plt.savefig(plot_path, dpi=200)
plt.close()

# STEP 9: Save aligned AlphaFold structure
io = PDBIO()
io.set_structure(predicted)

aligned_path = folder / "AlphaFold_aligned_to_1TRZ.pdb"

io.save(str(aligned_path))

print("\nResults saved successfully!")
print("Graph:", plot_path)
print("CSV:", csv_path)
print("Aligned PDB:", aligned_path)
print("\nComparison completed!")
