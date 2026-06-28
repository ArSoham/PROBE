# PROBE

## Overview

PROBE is a research-oriented Python project designed for the analysis of multilingual tokenization behavior and the probing of transformer-based representations. The repository is organized around three main stages: data extraction, probing experiments, and analytical evaluation.

The project is particularly focused on comparing Nepali and English tokenization behavior, investigating fragmentation patterns, and studying how model representations respond to linguistic structure.

## Project Purpose

This repository supports the following activities:

- tokenization diagnostics for Nepali and English text
- extraction of token-level and representation-level outputs from transformer models
- training and evaluation of probing experiments
- analysis and visualization of experimental results

## Repository Structure

The main directories in this repository are organized as follows:

- extraction/: scripts for tokenization and model-based extraction
- probing/: training, evaluation, and probe-related utilities
- analysis/: analysis and plotting scripts
- data/: raw data, splits, and tokenized datasets
- results/: generated activations, probes, reports, and plots
- notebooks/: exploratory notebooks and diagnostics
- config.yaml: configuration file for project settings
- run_pipeline.sh: shell entry point for running the workflow

## Prerequisites

Before cloning and running the project, ensure that the following are available:

- Python 3.9 or newer
- Git
- A working Python environment with pip
- Optional but strongly recommended: a CUDA-enabled GPU for faster model inference

## Installation

To clone and set up the project locally, use the following commands:

```bash
git clone <repository-url>
cd PROBE

python -m venv .venv
source .venv/bin/activate
# On Windows PowerShell, use:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

The repository also includes an environment file for reference. However, the primary dependency list is maintained in requirements.txt.

## Why the Shell Script Is Used

The file [run_pipeline.sh](run_pipeline.sh) is a convenience script that runs the project workflow with a single command. It is useful because it avoids repeating long terminal commands and helps make the process easier to reproduce. On Windows, this script can be run through Git Bash, WSL, or by executing the same commands manually in the terminal.

## Data Files and Dataset Placement

For this project, data should be organized in the following order:

1. Place the original dataset in [data/raw](data/raw).
2. If you create train, validation, or test splits, place them in [data/splits](data/splits).
3. After tokenization or preprocessing, store the generated files in [data/tokenized](data/tokenized).

In simple terms, start with the raw data first, then create or store tokenized outputs. This is the preferred workflow for the repository.

Large data files are usually not pushed to GitHub by default. This repository already contains rules in [.gitignore](.gitignore) that exclude common dataset and tokenized file patterns, which is why some files may not appear on GitHub even if they exist locally. If you want to share large datasets, use Git LFS, a cloud storage service, or include a download link in the documentation.

## Configuration

After cloning the repository, configure the project as follows:

1. Review the settings in config.yaml and adjust any paths, model identifiers, or experiment parameters as needed.
2. Place the required input data in the appropriate folders under data/.
3. Ensure that any external model resources used by the extraction scripts are accessible from your environment.

Some workflows may depend on Hugging Face models and tokenizers. In such cases, internet access and, where required, Hugging Face authentication may be necessary.

## Running the Project

The project is organized as a modular workflow. A typical execution sequence is:

1. Run the extraction scripts in the extraction/ directory to generate tokenized data or model outputs.
2. Execute the probing workflow in the probing/ directory for training and evaluation.
3. Use the analysis scripts in the analysis/ directory to generate reports and visualizations.

A shell entry point is provided in run_pipeline.sh. To begin the workflow, run:

```bash
bash run_pipeline.sh
```

If the repository is used in a different environment or with custom data, update run_pipeline.sh and config.yaml to reflect the appropriate execution order and paths.

## Expected Output

When the workflow is executed successfully, generated artifacts are typically written to the following directories:

- results/activations
- results/probes
- results/reports
- results/plots

## Notes

- This repository is intended for research and experimental use.
- Large-scale model extraction and probing tasks may require substantial computational resources.
- The availability of datasets and pretrained model access may affect whether the full workflow can be executed without modification.

## Contact

For questions, issues, or contribution requests, please contact the repository maintainer.
