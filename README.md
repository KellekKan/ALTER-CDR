# ALTER-CDR

Antibody Loop Topology Engineering and Remodeling

ALTER-CDR adapts ProteinMPNN for structure-conditioned
antibody CDR sequence redesign. This repository provides
source code, trained checkpoints, and basic inference
examples for VH/VL and VHH antibody formats.

## Installation

The basic inference examples were validated on Linux
using Python 3.13.12, PyTorch 2.11.0+cu130 and NumPy 2.4.4.

Create an environment:

    conda env create -f environment.yml
    conda activate alter-cdr
    python -m pip install numpy==2.4.4
    python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130

A compatible NVIDIA driver is required for this CUDA build.
See the official PyTorch installation instructions for
alternative hardware configurations.

## Model checkpoints

| Antibody format | Checkpoint |
| --- | --- |
| VH/VL | epoch31_step62341.pt |
| VHH | epoch_best.pt |

## Basic inference

From the repository root, run the VH/VL example:

    bash 4-Basic-Inference/run-smoke-test.sh VH-VL

Run the VHH example:

    bash 4-Basic-Inference/run-smoke-test.sh VHH

Each example generates ten sequences and checks the
sequence counts, lengths and preservation of fixed residues.

The examples use prepared structural JSONL inputs.
Outputs are written to numbered run directories within
each example's 2-output directory.

## Training source code

Training source code is included for methodological
transparency. Training datasets are not included in this
distribution.

## Validation scope

Basic inference for both antibody formats passed quality
control in the authors' Linux computing environment.
Installation in an independent environment has not
yet been validated.

## Acknowledgements and licensing

ALTER-CDR is derived from ProteinMPNN:
https://github.com/dauparas/ProteinMPNN

The original ProteinMPNN MIT license is preserved in
3-Shared-Core/LICENSE.

