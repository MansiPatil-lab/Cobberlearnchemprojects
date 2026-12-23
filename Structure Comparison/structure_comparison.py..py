import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
import csv

from tkinter import filedialog, messagebox
from pathlib import Path

from Bio.PDB import (
    PDBParser,
    PDBIO,
    Superimposer,
    is_aa
)

from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner


# ==========================================
# STEP 1: SET UP PROJECT DIRECTORY
# ==========================================

output_folder = Path(__file__).resolve().parent

parser = PDBParser(QUIET=True)


# ==========================================
# STEP 2: SELECT PDB FILES
# ==========================================

root = tk.Tk()
root.withdraw()

print("\nPROTEIN STRUCTURE COMPARISON")
print("=" * 55)

print("\nSelect the experimental PDB file.")

experimental_file = filedialog.askopenfilename(
    title="Select Experimental Protein Structure",
    filetypes=[
        ("PDB Files", "*.pdb"),
        ("All Files", "*.*")
    ]
)

if not experimental_file:
    messagebox.showwarning(
        "File Missing",
        "Please select the experimental PDB file."
    )
    root.destroy()
    raise SystemExit

print("\nSelect the AlphaFold predicted PDB file.")

alphafold_file = filedialog.askopenfilename(
    title="Select AlphaFold Protein Structure",
    filetypes=[
        ("PDB Files", "*.pdb"),
        ("All Files", "*.*")
    ]
)

if not alphafold_file:
    messagebox.showwarning(
        "File Missing",
        "Please select the AlphaFold PDB file."
    )
    root.destroy()
    raise SystemExit


# ==========================================
# STEP 3: LOAD THE TWO STRUCTURES
# ==========================================

experimental_structure = parser.get_structure(
    "Experimental",
    experimental_file
)

alphafold_structure = parser.get_structure(
    "AlphaFold",
    alphafold_file
)

print("\nBoth protein structures loaded successfully!")


# ==========================================
# STEP 4: IDENTIFY PROTEIN CHAINS
# ==========================================

def get_protein_chain(structure):

    # Use the first model in the PDB file
    model = next(structure.get_models())

    chains = []

    for chain in model:

        residues = [
            residue
            for residue in chain.get_residues()
            if is_aa(residue, standard=False)
            and "CA" in residue
        ]

        if residues:
            chains.append((chain, residues))

    if not chains:
        raise ValueError(
            "No protein chain with C-alpha atoms was found."
        )

    # Automatically select the chain with the most protein residues
    return max(chains, key=lambda item: len(item[1]))


exp_chain, exp_residues = get_protein_chain(
    experimental_structure
)

af_chain, af_residues = get_protein_chain(
    alphafold_structure
)


# ==========================================
# STEP 5: CALCULATE BASIC STRUCTURE STATISTICS
# ==========================================

def get_sequence(residues):

    sequence = ""

    for residue in residues:

        amino_acid = seq1(
            residue.resname,
            custom_map={"MSE": "M"}
        )

        sequence += amino_acid

    return sequence


def display_statistics(name, filename, chain, residues):

    sequence = get_sequence(residues)

    atom_count = sum(
        1 for atom in chain.get_atoms()
    )

    print("\n" + "=" * 55)
    print(name, "STRUCTURE STATISTICS")
    print("=" * 55)

    print("File:", Path(filename).name)
    print("Selected Chain:", chain.id)

    print("Number of Protein Residues:", len(residues))

    print("Number of C-alpha Atoms:",
          sum("CA" in residue for residue in residues))

    print("Number of Atoms in Selected Chain:", atom_count)

    print("Protein Sequence:", sequence)


display_statistics(
    "EXPERIMENTAL",
    experimental_file,
    exp_chain,
    exp_residues
)

display_statistics(
    "ALPHAFOLD",
    alphafold_file,
    af_chain,
    af_residues
)


# ==========================================
# STEP 6: ALIGN PROTEIN SEQUENCES
# ==========================================

experimental_sequence = get_sequence(exp_residues)

alphafold_sequence = get_sequence(af_residues)

aligner = PairwiseAligner()

aligner.mode = "global"

aligner.match_score = 2

aligner.mismatch_score = -1

aligner.open_gap_score = -10

aligner.extend_gap_score = -0.5

alignment = aligner.align(
    experimental_sequence,
    alphafold_sequence
)[0]


print("\nSEQUENCE ALIGNMENT")
print("=" * 55)

print(alignment)

print("Sequence Alignment Score:", alignment.score)


# ==========================================
# STEP 7: FIND MATCHING C-ALPHA ATOMS
# ==========================================

experimental_atoms = []

alphafold_atoms = []

matched_exp_residues = []

matched_af_residues = []

# Use aligned sequence blocks to match corresponding residues
exp_blocks, af_blocks = alignment.aligned

for exp_block, af_block in zip(exp_blocks, af_blocks):

    exp_start, exp_end = exp_block

    af_start, af_end = af_block

    block_length = min(
        exp_end - exp_start,
        af_end - af_start
    )

    for offset in range(block_length):

        exp_res = exp_residues[exp_start + offset]

        af_res = af_residues[af_start + offset]

        if "CA" not in exp_res or "CA" not in af_res:
            continue

        experimental_atoms.append(
            exp_res["CA"]
        )

        alphafold_atoms.append(
            af_res["CA"]
        )

        matched_exp_residues.append(exp_res)

        matched_af_residues.append(af_res)


matched_count = len(experimental_atoms)

print("\nMATCHING RESIDUES")
print("=" * 55)

print("Matching C-alpha Atoms:", matched_count)

if matched_count < 3:

    raise ValueError(
        "At least three matching C-alpha atoms are "
        "needed for structural alignment."
    )


# ==========================================
# STEP 8: ALIGN THE ALPHAFOLD STRUCTURE
# ==========================================

superimposer = Superimposer()

# Experimental structure is the reference
# AlphaFold structure will be moved onto it

superimposer.set_atoms(
    experimental_atoms,
    alphafold_atoms
)

# Apply the rotation and translation to the
# entire AlphaFold structure

superimposer.apply(
    list(alphafold_structure.get_atoms())
)

print("\nSTRUCTURAL ALIGNMENT COMPLETED!")


# ==========================================
# STEP 9: CALCULATE RMSD
# ==========================================

# RMSD after optimal structural alignment
rmsd = superimposer.rms

# Calculate individual C-alpha distances
residue_distances = []

for exp_atom, af_atom in zip(
    experimental_atoms,
    alphafold_atoms
):

    distance = np.linalg.norm(
        exp_atom.coord - af_atom.coord
    )

    residue_distances.append(distance)


residue_distances = np.array(
    residue_distances
)

# Confirm RMSD from individual distances
calculated_rmsd = np.sqrt(
    np.mean(residue_distances ** 2)
)


print("\nSTRUCTURAL COMPARISON RESULTS")
print("=" * 55)

print("RMSD:", round(rmsd, 3), "Angstroms")

print("Calculated RMSD:", round(calculated_rmsd, 3),
      "Angstroms")

print("Average Residue Distance:",
      round(np.mean(residue_distances), 3),
      "Angstroms")

print("Maximum Residue Distance:",
      round(np.max(residue_distances), 3),
      "Angstroms")

print("Minimum Residue Distance:",
      round(np.min(residue_distances), 3),
      "Angstroms")


# ==========================================
# STEP 10: FIND THE MOST DIFFERENT RESIDUES
# ==========================================

largest_difference = np.argmax(
    residue_distances
)

print("\nLARGEST STRUCTURAL DIFFERENCE")

print(
    "Experimental Residue:",
    matched_exp_residues[largest_difference].id[1]
)

print(
    "AlphaFold Residue:",
    matched_af_residues[largest_difference].id[1]
)

print(
    "Distance:",
    round(
        residue_distances[largest_difference],
        3
    ),
    "Angstroms"
)


# ==========================================
# STEP 11: PLOT PER-RESIDUE DISTANCES
# ==========================================

residue_positions = np.arange(
    1,
    matched_count + 1
)

plt.figure(figsize=(12, 6))

plt.plot(
    residue_positions,
    residue_distances,
    marker="o",
    markersize=5,
    color="blue",
    linewidth=1.5,
    label="C-alpha Distance"
)

plt.axhline(
    y=rmsd,
    color="red",
    linestyle="--",
    label=f"Overall RMSD = {rmsd:.3f} Å"
)

plt.title(
    "Per-Residue Structural Differences: "
    "Experimental vs AlphaFold"
)

plt.xlabel("Matched Residue Position")

plt.ylabel("C-alpha Distance (Angstroms)")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

distance_plot = (
    output_folder / "per_residue_distances.png"
)

plt.savefig(
    distance_plot,
    dpi=300,
    bbox_inches="tight"
)

print("\nPer-residue distance plot saved!")

plt.show()

plt.close()


# ==========================================
# STEP 12: SAVE ALIGNED PDB FILES
# ==========================================

# Save experimental reference structure

experimental_output = (
    output_folder / "aligned_experimental.pdb"
)

io = PDBIO()

io.set_structure(
    experimental_structure
)

io.save(
    str(experimental_output)
)


# Save transformed AlphaFold structure

alphafold_output = (
    output_folder / "aligned_alphafold.pdb"
)

io = PDBIO()

io.set_structure(
    alphafold_structure
)

io.save(
    str(alphafold_output)
)


print("\nALIGNED PDB FILES SAVED!")
print("Experimental:", experimental_output)

print("AlphaFold:", alphafold_output)


# ==========================================
# STEP 13: SAVE PER-RESIDUE DISTANCES
# ==========================================

csv_output = (
    output_folder / "residue_distances.csv"
)

with open(
    csv_output,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Position",
        "Experimental Residue",
        "AlphaFold Residue",
        "C-alpha Distance (Angstroms)"
    ])

    for i, distance in enumerate(residue_distances):

        writer.writerow([
            i + 1,
            matched_exp_residues[i].id[1],
            matched_af_residues[i].id[1],
            round(float(distance), 4)
        ])


# ==========================================
# STEP 14: FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)

print("PROTEIN STRUCTURE COMPARISON COMPLETED!")

print("=" * 60)

print("\nFinal RMSD:", round(rmsd, 3), "Angstroms")

print("\nAll output files saved in:")

print(output_folder)

print("\nThank you for using Structure Comparison!")


messagebox.showinfo(
    "Analysis Completed",
    f"Protein comparison completed!\n\n"
    f"RMSD: {rmsd:.3f} Angstroms\n\n"
    f"Your distance plot and aligned PDB files "
    f"have been saved in:\n{output_folder}"
)

root.destroy()
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
import csv
import json

from pathlib import Path
from tkinter import filedialog, messagebox

from Bio.PDB import (
    PDBParser,
    PDBIO,
    Superimposer,
    Select,
    is_aa
)

from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner


# ==========================================
# STEP 1: SET UP PROJECT
# ==========================================

output_folder = Path(__file__).resolve().parent

parser = PDBParser(QUIET=True)

print("\nPROTEIN STRUCTURE COMPARISON")
print("=" * 60)


# ==========================================
# STEP 2: SELECT THE TWO PDB FILES
# ==========================================

root = tk.Tk()
root.withdraw()

experimental_path = filedialog.askopenfilename(
    title="Select Experimental PDB Structure",
    initialdir=str(output_folder),
    filetypes=[("PDB Files", "*.pdb")]
)

if not experimental_path:
    root.destroy()
    raise SystemExit("Experimental PDB file was not selected.")

alphafold_path = filedialog.askopenfilename(
    title="Select AlphaFold PDB Structure",
    initialdir=str(output_folder),
    filetypes=[("PDB Files", "*.pdb")]
)

if not alphafold_path:
    root.destroy()
    raise SystemExit("AlphaFold PDB file was not selected.")

root.destroy()

experimental_path = Path(experimental_path)
alphafold_path = Path(alphafold_path)


# ==========================================
# STEP 3: LOAD BOTH STRUCTURES
# ==========================================

experimental_structure = parser.get_structure(
    "Experimental",
    str(experimental_path)
)

alphafold_structure = parser.get_structure(
    "AlphaFold",
    str(alphafold_path)
)

print("\nBoth structures loaded successfully!")


# ==========================================
# STEP 4: IDENTIFY PROTEIN CHAINS
# ==========================================

def get_protein_chain(structure):

    model = next(structure.get_models())

    available_chains = []

    for chain in model:

        residues = [
            residue
            for residue in chain.get_residues()
            if is_aa(residue, standard=False)
            and "CA" in residue
        ]

        if residues:
            available_chains.append((chain, residues))

    if not available_chains:
        raise ValueError(
            "No protein chain containing C-alpha atoms was found."
        )

    # Select the chain with the most protein residues
    return model, max(
        available_chains,
        key=lambda item: len(item[1])
    )[0], max(
        available_chains,
        key=lambda item: len(item[1])
    )[1]


exp_model, exp_chain, exp_residues = get_protein_chain(
    experimental_structure
)

af_model, af_chain, af_residues = get_protein_chain(
    alphafold_structure
)


# ==========================================
# STEP 5: EXTRACT PROTEIN SEQUENCES
# ==========================================

def get_sequence(residues):

    return "".join(
        seq1(
            residue.resname,
            custom_map={"MSE": "M"}
        )
        for residue in residues
    )


experimental_sequence = get_sequence(exp_residues)

alphafold_sequence = get_sequence(af_residues)


# ==========================================
# STEP 6: DISPLAY BASIC STATISTICS
# ==========================================

def display_statistics(name, filename, chain, residues):

    atom_count = sum(
        1 for atom in chain.get_atoms()
    )

    print("\n" + "=" * 55)
    print(name, "STRUCTURE STATISTICS")
    print("=" * 55)

    print("File:", filename.name)
    print("Chain:", chain.id)
    print("Protein Residues:", len(residues))
    print("Number of Atoms:", atom_count)
    print("Sequence:", get_sequence(residues))


display_statistics(
    "EXPERIMENTAL",
    experimental_path,
    exp_chain,
    exp_residues
)

display_statistics(
    "ALPHAFOLD",
    alphafold_path,
    af_chain,
    af_residues
)


# ==========================================
# STEP 7: ALIGN THE PROTEIN SEQUENCES
# ==========================================

# Local alignment allows a short experimental chain
# to match a section within a longer AlphaFold protein.

aligner = PairwiseAligner()

aligner.mode = "local"
aligner.match_score = 2
aligner.mismatch_score = -1
aligner.open_gap_score = -10
aligner.extend_gap_score = -0.5

alignment = aligner.align(
    experimental_sequence,
    alphafold_sequence
)[0]

print("\nSEQUENCE ALIGNMENT")
print("=" * 55)

print(alignment)

print("Alignment Score:", alignment.score)


# ==========================================
# STEP 8: MATCH CORRESPONDING RESIDUES
# ==========================================

experimental_atoms = []
alphafold_atoms = []

matched_exp_residues = []
matched_af_residues = []

matched_exp_indices = []
matched_af_indices = []

alignment_blocks = alignment.aligned

for exp_block, af_block in zip(
    alignment_blocks[0],
    alignment_blocks[1]
):

    exp_start, exp_end = exp_block
    af_start, af_end = af_block

    for exp_index, af_index in zip(
        range(exp_start, exp_end),
        range(af_start, af_end)
    ):

        # Compare only identical amino acids
        if (
            experimental_sequence[exp_index]
            != alphafold_sequence[af_index]
        ):
            continue

        exp_residue = exp_residues[exp_index]
        af_residue = af_residues[af_index]

        experimental_atoms.append(
            exp_residue["CA"]
        )

        alphafold_atoms.append(
            af_residue["CA"]
        )

        matched_exp_residues.append(exp_residue)
        matched_af_residues.append(af_residue)

        matched_exp_indices.append(exp_index)
        matched_af_indices.append(af_index)


matched_count = len(experimental_atoms)

coverage = matched_count / len(exp_residues) * 100

print("\nRESIDUE MATCHING RESULTS")
print("=" * 55)

print("Matching C-alpha Atoms:", matched_count)
print("Experimental Sequence Coverage:", round(coverage, 2), "%")

if matched_count < 3:

    raise ValueError(
        "Not enough matching residues. Check that the "
        "two PDB files contain the same protein region."
    )

if coverage < 80:

    print(
        "WARNING: Less than 80% of the experimental "
        "residues matched. Check the alignment carefully."
    )


# ==========================================
# STEP 9: STRUCTURAL ALIGNMENT
# ==========================================

superimposer = Superimposer()

superimposer.set_atoms(
    experimental_atoms,
    alphafold_atoms
)

# Move the entire AlphaFold model onto the experimental structure
superimposer.apply(
    list(alphafold_structure.get_atoms())
)

print("\nSTRUCTURAL ALIGNMENT COMPLETED!")


# ==========================================
# STEP 10: CALCULATE RESIDUE DISTANCES
# ==========================================

residue_distances = []

for exp_atom, af_atom in zip(
    experimental_atoms,
    alphafold_atoms
):

    distance = np.linalg.norm(
        exp_atom.coord - af_atom.coord
    )

    residue_distances.append(distance)


residue_distances = np.array(residue_distances)

rmsd = np.sqrt(
    np.mean(residue_distances ** 2)
)

print("\nSTRUCTURAL COMPARISON")
print("=" * 55)

print("RMSD:", round(rmsd, 3), "Angstroms")
print(
    "Average Residue Distance:",
    round(np.mean(residue_distances), 3),
    "Angstroms"
)

print(
    "Maximum Residue Distance:",
    round(np.max(residue_distances), 3),
    "Angstroms"
)


# ==========================================
# STEP 11: EXTRACT ALPHAFOLD PLDDT SCORES
# ==========================================

# AlphaFold stores pLDDT in the PDB B-factor column.
# We read the B-factor from each residue's C-alpha atom.

all_af_plddt = np.array([
    residue["CA"].get_bfactor()
    for residue in af_residues
])

matched_plddt = np.array([
    residue["CA"].get_bfactor()
    for residue in matched_af_residues
])

af_residue_positions = np.array([
    residue.id[1]
    for residue in af_residues
])

matched_af_positions = np.array([
    residue.id[1]
    for residue in matched_af_residues
])

print("\nALPHAFOLD CONFIDENCE RESULTS")
print("=" * 55)

print("Average pLDDT:", round(np.mean(matched_plddt), 2))
print("Highest pLDDT:", round(np.max(matched_plddt), 2))
print("Lowest pLDDT:", round(np.min(matched_plddt), 2))

print(
    "pLDDT below 50:",
    np.sum(matched_plddt < 50),
    "residues"
)

print(
    "pLDDT between 50 and 70:",
    np.sum((matched_plddt >= 50) & (matched_plddt < 70)),
    "residues"
)

print(
    "pLDDT between 70 and 90:",
    np.sum((matched_plddt >= 70) & (matched_plddt <= 90)),
    "residues"
)

print(
    "pLDDT above 90:",
    np.sum(matched_plddt > 90),
    "residues"
)

if np.allclose(matched_plddt, 0):
    print(
        "WARNING: All pLDDT values are zero. "
        "Check whether this PDB actually contains AlphaFold confidence scores."
    )


# ==========================================
# STEP 12: VISUALIZE PLDDT ALONG THE SEQUENCE
# ==========================================

plt.figure(figsize=(12, 6))

# Confidence categories
plt.axhspan(
    0, 50,
    color="red",
    alpha=0.10,
    label="Very Low Confidence"
)

plt.axhspan(
    50, 70,
    color="orange",
    alpha=0.10,
    label="Low Confidence"
)

plt.axhspan(
    70, 90,
    color="yellow",
    alpha=0.10,
    label="Confident"
)

plt.axhspan(
    90, 100,
    color="green",
    alpha=0.10,
    label="Very High Confidence"
)

plt.plot(
    np.arange(1, len(all_af_plddt) + 1),
    all_af_plddt,
    color="gray",
    marker="o",
    markersize=4,
    label="AlphaFold pLDDT"
)

# Highlight the matched experimental region
plt.scatter(
    np.array(matched_af_indices) + 1,
    matched_plddt,
    color="blue",
    s=35,
    label="Matched Experimental Region"
)

plt.axhline(50, color="red", linestyle="--", alpha=0.6)
plt.axhline(70, color="orange", linestyle="--", alpha=0.6)
plt.axhline(90, color="green", linestyle="--", alpha=0.6)

plt.title("AlphaFold Confidence Scores Along the Protein Sequence")
plt.xlabel("AlphaFold Sequence Position")
plt.ylabel("pLDDT Confidence Score")
plt.ylim(0, 100)

plt.legend(loc="best", fontsize=8)
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    output_folder / "alphafold_plddt_confidence.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfidence plot saved!")

plt.show()
plt.close()


# ==========================================
# STEP 13: PLOT PER-RESIDUE DISTANCES
# ==========================================

residue_positions = np.arange(
    1,
    matched_count + 1
)

plt.figure(figsize=(12, 6))

plt.plot(
    residue_positions,
    residue_distances,
    color="blue",
    marker="o",
    linewidth=1.5,
    label="Residue Distance"
)

plt.axhline(
    y=rmsd,
    color="red",
    linestyle="--",
    label=f"Overall RMSD = {rmsd:.3f} Å"
)

plt.title("Per-Residue Structural Differences")
plt.xlabel("Matched Residue Position")
plt.ylabel("C-alpha Distance (Å)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "per_residue_distances.png",
    dpi=300,
    bbox_inches="tight"
)

print("Per-residue distance plot saved!")

plt.show()
plt.close()


# ==========================================
# STEP 14: CORRELATION BETWEEN PLDDT AND DISTANCE
# ==========================================

# Pearson correlation measures whether pLDDT and
# structural distance have a linear relationship.

if (
    len(matched_plddt) >= 2
    and np.std(matched_plddt) > 0
    and np.std(residue_distances) > 0
):

    correlation = np.corrcoef(
        matched_plddt,
        residue_distances
    )[0, 1]

else:

    correlation = np.nan


plt.figure(figsize=(9, 6))

plt.scatter(
    matched_plddt,
    residue_distances,
    color="purple",
    s=65,
    alpha=0.8,
    label="Matched Residues"
)

if np.std(matched_plddt) > 0:

    slope, intercept = np.polyfit(
        matched_plddt,
        residue_distances,
        1
    )

    x_fit = np.linspace(
        matched_plddt.min(),
        matched_plddt.max(),
        100
    )

    y_fit = slope * x_fit + intercept

    plt.plot(
        x_fit,
        y_fit,
        color="red",
        linewidth=2,
        label="Linear Trend"
    )

plt.title("AlphaFold Confidence vs Structural Difference")
plt.xlabel("AlphaFold pLDDT Score")
plt.ylabel("C-alpha Distance (Å)")

if np.isfinite(correlation):

    plt.text(
        0.05,
        0.95,
        f"Pearson Correlation = {correlation:.3f}",
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox=dict(
            facecolor="white",
            alpha=0.8
        )
    )

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_folder / "plddt_vs_distance_correlation.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nCorrelation plot saved!")
print("pLDDT-Distance Correlation:", correlation)

plt.show()
plt.close()


# ==========================================
# STEP 15: IDENTIFY IMPORTANT RESIDUES
# ==========================================

print("\nRESIDUE-LEVEL ANALYSIS")
print("=" * 65)

print(
    f"{'Residue':<12}"
    f"{'Distance (Å)':<18}"
    f"{'pLDDT':<12}"
    f"{'Confidence':<18}"
)

for i, distance in enumerate(residue_distances):

    score = matched_plddt[i]

    if score < 50:
        confidence = "Very Low"

    elif score < 70:
        confidence = "Low"

    elif score <= 90:
        confidence = "Confident"

    else:
        confidence = "Very High"

    residue_name = (
        matched_exp_residues[i].resname
        + str(matched_exp_residues[i].id[1])
    )

    print(
        f"{residue_name:<12}"
        f"{distance:<18.3f}"
        f"{score:<12.2f}"
        f"{confidence:<18}"
    )


# Identify residues with the largest differences
largest_indices = np.argsort(
    residue_distances
)[-5:][::-1]

print("\nTOP FIVE LARGEST STRUCTURAL DIFFERENCES")

for index in largest_indices:

    print(
        f"Residue {matched_exp_residues[index].id[1]}: "
        f"Distance = {residue_distances[index]:.3f} Å, "
        f"pLDDT = {matched_plddt[index]:.2f}"
    )


# ==========================================
# STEP 16: SAVE RESIDUE DATA TO CSV
# ==========================================

csv_path = output_folder / "structure_confidence_results.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Matched Position",
        "Experimental Residue",
        "AlphaFold Residue",
        "C-alpha Distance (Angstroms)",
        "AlphaFold pLDDT"
    ])

    for i in range(matched_count):

        writer.writerow([
            i + 1,
            matched_exp_residues[i].id[1],
            matched_af_residues[i].id[1],
            round(float(residue_distances[i]), 4),
            round(float(matched_plddt[i]), 2)
        ])

print("\nResidue confidence CSV saved!")


# ==========================================
# STEP 17: SAVE ALIGNED PDB FILES
# ==========================================

class ResidueSelection(Select):

    def __init__(self, model_id, chain_id, residue_ids):

        self.model_id = model_id
        self.chain_id = chain_id
        self.residue_ids = set(residue_ids)

    def accept_model(self, model):

        return model.id == self.model_id

    def accept_chain(self, chain):

        return chain.id == self.chain_id

    def accept_residue(self, residue):

        return residue.id in self.residue_ids


def save_selected_residues(
    structure,
    model_id,
    chain_id,
    residues,
    filename
):

    io = PDBIO()

    io.set_structure(structure)

    selection = ResidueSelection(
        model_id,
        chain_id,
        [residue.id for residue in residues]
    )

    io.save(
        str(filename),
        selection
    )


experimental_aligned_path = (
    output_folder / "aligned_experimental_matched.pdb"
)

alphafold_aligned_path = (
    output_folder / "aligned_alphafold_matched.pdb"
)

save_selected_residues(
    experimental_structure,
    exp_model.id,
    exp_chain.id,
    matched_exp_residues,
    experimental_aligned_path
)

save_selected_residues(
    alphafold_structure,
    af_model.id,
    af_chain.id,
    matched_af_residues,
    alphafold_aligned_path
)


# Also save the complete transformed AlphaFold model
io = PDBIO()

io.set_structure(alphafold_structure)

io.save(
    str(output_folder / "aligned_alphafold_full.pdb")
)

print("\nAligned PDB files saved!")


# ==========================================
# STEP 18: GENERATE PYMOL SCRIPT
# ==========================================

pymol_content = f'''# Protein Structure Comparison
# Experimental structure = Blue
# AlphaFold prediction = Red

reinitialize

cd "{output_folder.as_posix()}"

load aligned_experimental_matched.pdb, experimental

load aligned_alphafold_matched.pdb, alphafold

hide everything

show cartoon, experimental
show cartoon, alphafold

color blue, experimental
color red, alphafold

set cartoon_transparency, 0.35, alphafold

bg_color white

set cartoon_smooth_loops, 1

orient

zoom experimental or alphafold

'''

pymol_path = output_folder / "visualize_alignment.pml"

pymol_path.write_text(
    pymol_content,
    encoding="utf-8"
)

print("\nPyMOL visualization script generated!")


# ==========================================
# STEP 19: GENERATE BROWSER-BASED NGL VIEWER
# ==========================================

# Both aligned structures are embedded directly inside
# the HTML file, so it does not need the original PDB paths.

experimental_pdb_text = experimental_aligned_path.read_text(
    encoding="utf-8"
)

alphafold_pdb_text = alphafold_aligned_path.read_text(
    encoding="utf-8"
)

ngl_template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">

<title>Experimental vs AlphaFold Structure</title>

<script src="https://unpkg.com/ngl/dist/ngl.js"></script>

<style>

body {
    font-family: Arial, sans-serif;
    margin: 20px;
    background: #f5f5f5;
}

h2 {
    text-align: center;
}

#viewport {
    width: 100%;
    height: 650px;
    background: white;
    border: 1px solid #ccc;
}

#status {
    text-align: center;
    margin: 12px;
}

</style>
</head>

<body>

<h2>Experimental vs AlphaFold Protein Structure</h2>

<p style="text-align:center">
    <b style="color:blue">Blue:</b> Experimental structure
    &nbsp;&nbsp;
    <b style="color:red">Red:</b> AlphaFold prediction
</p>

<div id="status">Loading protein structures...</div>

<div id="viewport"></div>

<script>

const experimentalPDB = __EXPERIMENTAL_PDB__;

const alphafoldPDB = __ALPHAFOLD_PDB__;

document.addEventListener("DOMContentLoaded", async function () {

    const stage = new NGL.Stage("viewport", {
        backgroundColor: "white"
    });

    window.addEventListener("resize", function () {
        stage.handleResize();
    });

    try {

        const [experimental, alphafold] = await Promise.all([

            stage.loadFile(
                new Blob([experimentalPDB], {type: "text/plain"}),
                {ext: "pdb"}
            ),

            stage.loadFile(
                new Blob([alphafoldPDB], {type: "text/plain"}),
                {ext: "pdb"}
            )

        ]);

        experimental.addRepresentation(
            "cartoon",
            {color: "blue"}
        );

        alphafold.addRepresentation(
            "cartoon",
            {color: "red", opacity: 0.55}
        );

        stage.autoView();

        document.getElementById("status").innerText =
            "Both aligned protein structures loaded successfully.";

    }

    catch (error) {

        document.getElementById("status").innerText =
            "Unable to load structures: " + error.message;

    }

});

</script>

</body>
</html>
"""

ngl_html = (
    ngl_template
    .replace(
        "__EXPERIMENTAL_PDB__",
        json.dumps(experimental_pdb_text)
    )
    .replace(
        "__ALPHAFOLD_PDB__",
        json.dumps(alphafold_pdb_text)
    )
)

html_path = output_folder / "ngl_structure_comparison.html"

html_path.write_text(
    ngl_html,
    encoding="utf-8"
)

print("\nBrowser-based NGL visualization generated!")


# ==========================================
# STEP 20: FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)

print("STRUCTURE COMPARISON COMPLETED!")

print("=" * 65)

print("Matching Residues:", matched_count)

print("Experimental Coverage:", round(coverage, 2), "%")

print("Overall RMSD:", round(rmsd, 3), "Å")

print("Average pLDDT:", round(np.mean(matched_plddt), 2))

print("pLDDT-Distance Correlation:", correlation)

print("\nGENERATED FILES:")

files = [
    "aligned_experimental_matched.pdb",
    "aligned_alphafold_matched.pdb",
    "aligned_alphafold_full.pdb",
    "alphafold_plddt_confidence.png",
    "per_residue_distances.png",
    "plddt_vs_distance_correlation.png",
    "structure_confidence_results.csv",
    "visualize_alignment.pml",
    "ngl_structure_comparison.html"
]

for filename in files:

    print("-", filename)

print("\nAll files saved in:")
print(output_folder)

print("\nANALYSIS FINISHED SUCCESSFULLY!")
