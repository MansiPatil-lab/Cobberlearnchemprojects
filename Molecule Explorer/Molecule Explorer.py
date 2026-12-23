from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


# Function to analyze a molecule
def analyze_molecule(name, smiles):

    # Convert the SMILES string into an RDKit molecule object
    mol = Chem.MolFromSmiles(smiles)

    # Check whether the SMILES string is valid
    if mol is None:
        print("\nInvalid SMILES string. Please try again.")
        return

    # Calculate the required molecular descriptors
    exact_weight = Descriptors.ExactMolWt(mol)
    hydrogen_bond_donors = Lipinski.NumHDonors(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)

    # Display the results
    print("\n" + "=" * 45)
    print("       MOLECULAR ANALYSIS RESULTS")
    print("=" * 45)

    print("Molecule Name:", name)
    print("SMILES:", smiles)
    print("Molecular Formula:", rdMolDescriptors.CalcMolFormula(mol))

    print("-" * 45)
    print("Exact Molecular Weight:", round(exact_weight, 5), "g/mol")
    print("Hydrogen Bond Donors:", hydrogen_bond_donors)
    print("TPSA:", round(tpsa, 2), "A^2")

    print("=" * 45)


# Main program
print("WELCOME TO THE MOLECULE EXPLORER")

while True:

    name = input("\nEnter molecule name (or Q to quit): ")

    if name.lower() == "q":
        print("Thank you for using Molecule Explorer!")
        break

    smiles = input("Enter SMILES string: ")

    analyze_molecule(name, smiles)
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


    # Function to analyze a molecule
    def analyze_molecule(name, smiles):

        # Create an RDKit molecule object
        mol = Chem.MolFromSmiles(smiles)

        # Check if the SMILES string is valid
        if mol is None:
            print("Invalid SMILES string. Please try again.")
            return

        # Calculate molecular descriptors
        exact_weight = Descriptors.ExactMolWt(mol)
        h_bond_donors = Lipinski.NumHDonors(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)

        # Display molecular information
        print("\n" + "=" * 50)
        print("       MOLECULAR ANALYSIS RESULTS")
        print("=" * 50)

        print("Molecule Name:", name)
        print("SMILES String:", smiles)
        print("Molecular Formula:", formula)

        print("-" * 50)
        print("Exact Molecular Weight:", round(exact_weight, 5), "g/mol")
        print("Hydrogen Bond Donors:", h_bond_donors)
        print("TPSA:", round(tpsa, 2), "A^2")

        print("=" * 50)


    # Main program
    print("WELCOME TO MOLECULE EXPLORER")

    while True:

        name = input("\nEnter Molecule Name (or Q to quit): ")

        if name.lower() == "q":
            print("Thank you for using Molecule Explorer!")
            break

        smiles = input("Enter SMILES String: ")

        analyze_molecule(name, smiles)
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


        # Function to analyze a molecule
        def analyze_molecule(name, smiles):

            # Convert SMILES string into an RDKit molecule object
            mol = Chem.MolFromSmiles(smiles)

            # Check whether the SMILES string is valid
            if mol is None:
                print("\nInvalid SMILES string!")
                print("Please check the chemical notation and try again.")
                return

            # Calculate the three required descriptors
            exact_weight = Descriptors.ExactMolWt(mol)
            h_bond_donors = Lipinski.NumHDonors(mol)
            tpsa = rdMolDescriptors.CalcTPSA(mol)

            # Calculate two additional descriptors
            logp = Descriptors.MolLogP(mol)
            h_bond_acceptors = Lipinski.NumHAcceptors(mol)

            # Calculate molecular formula
            formula = rdMolDescriptors.CalcMolFormula(mol)

            # Display molecular analysis results
            print("\n" + "=" * 55)
            print("             MOLECULAR ANALYSIS")
            print("=" * 55)

            print("Molecule Name:", name)
            print("Input SMILES:", smiles)
            print("Canonical SMILES:", Chem.MolToSmiles(mol))
            print("Molecular Formula:", formula)

            print("-" * 55)
            print("Exact Molecular Weight:", round(exact_weight, 5), "g/mol")
            print("Hydrogen Bond Donors:", h_bond_donors)
            print("TPSA:", round(tpsa, 2), "A^2")

            print("-" * 55)
            print("Additional Descriptors")
            print("LogP:", round(logp, 4))
            print("Hydrogen Bond Acceptors:", h_bond_acceptors)

            print("=" * 55)


        # Main program
        print("WELCOME TO MOLECULE EXPLORER")

        while True:

            # Ask for molecule name
            name = input("\nEnter Molecule Name (or Q to quit): ").strip()

            if name.lower() == "q":
                print("Thank you for using Molecule Explorer!")
                break

            if not name:
                print("Please enter a molecule name.")
                continue

            # Ask for SMILES string
            smiles = input("Enter SMILES String: ").strip()

            # Analyze the molecule
            analyze_molecule(name, smiles)

            print("\nMolecule analysis completed!")
            from rdkit import Chem
            from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors


            # Function to analyze a molecule
            def analyze_molecule(name, smiles):

                # Convert SMILES string into an RDKit molecule object
                mol = Chem.MolFromSmiles(smiles)

                # Check whether the SMILES string is valid
                if mol is None:
                    print("\nInvalid SMILES string!")
                    print("Please check the chemical notation and try again.")
                    return

                # Calculate the three required descriptors
                exact_weight = Descriptors.ExactMolWt(mol)
                h_bond_donors = Lipinski.NumHDonors(mol)
                tpsa = rdMolDescriptors.CalcTPSA(mol)

                # Calculate two additional descriptors
                logp = Descriptors.MolLogP(mol)
                h_bond_acceptors = Lipinski.NumHAcceptors(mol)

                # Calculate molecular formula
                formula = rdMolDescriptors.CalcMolFormula(mol)

                # Display molecular analysis results
                print("\n" + "=" * 55)
                print("             MOLECULAR ANALYSIS")
                print("=" * 55)

                print("Molecule Name:", name)
                print("Input SMILES:", smiles)
                print("Canonical SMILES:", Chem.MolToSmiles(mol))
                print("Molecular Formula:", formula)

                print("-" * 55)
                print("Exact Molecular Weight:", round(exact_weight, 5), "g/mol")
                print("Hydrogen Bond Donors:", h_bond_donors)
                print("TPSA:", round(tpsa, 2), "A^2")

                print("-" * 55)
                print("Additional Descriptors")
                print("LogP:", round(logp, 4))
                print("Hydrogen Bond Acceptors:", h_bond_acceptors)

                print("=" * 55)


            # Main program
            print("WELCOME TO MOLECULE EXPLORER")

            while True:

                # Ask for molecule name
                name = input("\nEnter Molecule Name (or Q to quit): ").strip()

                if name.lower() == "q":
                    print("Thank you for using Molecule Explorer!")
                    break

                if not name:
                    print("Please enter a molecule name.")
                    continue

                # Ask for SMILES string
                smiles = input("Enter SMILES String: ").strip()

                # Analyze the molecule
                analyze_molecule(name, smiles)

                print("\nMolecule analysis completed!")
