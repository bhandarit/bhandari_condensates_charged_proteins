# bhandari_condensates_charged_proteins (HOOMD-Blue Based Condensate Simulation Workflow)

This repository provides the workflow for performing single-chain and condensate simulations using the HOOMD-Blue simulation engine. It includes sequence preparation, coordinate extraction, simulation initialization using Signac, condensate simulations, trajectory analysis, and manuscript figure generation.

The workflow is designed to investigate different protein/peptide sequences and simulation conditions, including variations in the interaction parameter κ (kappa) at a given temperature.
Workflow
1. HOOMD-Blue Environment Setup

Set up the necessary computational environment for running simulations using the HOOMD-Blue engine.

Install all required dependencies and ensure that HOOMD-Blue is properly configured before proceeding with the simulations.

2. Single-Chain Simulation

Run a single-chain simulation using the desired amino acid sequence.

The purpose of this step is to generate an single-chain conformation that can be used as the initial configuration for subsequent condensate simulations.

3. Extraction of Single-Chain Coordinates

Extract a reliable chain conformation from the single-chain simulation.

    Use the coordinates.py scripts located inside the Slab_condensates_simulation folder.
    Extract a representative conformation from the simulation.
    Ensure that the extracted coordinates are properly positioned inside the simulation box.
    Samples coordinates data files are in MPI_keeper link

These coordinates will serve as the initial configuration for the condensate simulations.
4. Sequence Modification and Metadata Generation

Use metadata.ipynb to generate the corresponding project_metadata.pickle file.

The amino acid sequence can be modified depending on the biological system or research question being investigated.

For each new sequence:

    Update the amino acid sequence in metadata.ipynb.
    Generate the corresponding project metadata.
    Save the generated project_metadata.pickle file for the subsequent simulation steps.

5. Simulation Conditions and Signac Workflow

Different simulation conditions can be defined and modified through the init.py file using the Signac workflow.

The simulation parameters can be adjusted depending on the system under investigation.

In our study: We performed simulations at a given temperature while varying the interaction parameter κ (kappa).

Ensure that the corresponding simulation conditions are correctly defined before initializing the simulation jobs.
6. Condensate Simulations

Once the coordinates, project metadata, and simulation conditions are prepared, run the condensate simulations using HOOMD-Blue.

The simulations use:

    Extracted single-chain coordinates and replicate for condensates.
    Sequence-dependent project metadata.
    Simulation parameters defined through init.py.
    Signac-based workflow for managing different simulation conditions.

Run the simulations for all desired parameter combinations.
7. Trajectory Data Extraction and Analysis

After completing the condensate simulations, extract the required information from the generated trajectories.

Use the provided analysis from MPI_Keeper link scripts for:

    Density analysis: Extract density profiles and perform density fitting.
    Contact analysis: Calculate and analyze molecular contact data.

These analyses provide the structural and physical information required to characterize the condensate systems.
8. Manuscript Figure Generation

Use the provided analysis codes to process the extracted data and generate the plots presented in the manuscripts.

The analysis scripts can be used to generate the relevant figures for comparing different sequences and simulation conditions
