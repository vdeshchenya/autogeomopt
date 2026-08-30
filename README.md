# AutoGeomOpt

AutoGeomOpt contains AutoSella, a family of molecular geometry optimizers
discovered through evaluator-grounded LLM autoresearch. The optimizers retain
Sella's redundant-internal-coordinate foundation while reducing the number of
expensive energy-and-force evaluations needed to reach a local minimum.

The accompanying manuscript is titled *Optimizing the Optimizer: Language*  
*Models Discover Faster Molecular Relaxation*.

## Optimizers

The repository includes three frozen paper-selected implementations:


| Name        | File                        | Origin                                         |
| ----------- | --------------------------- | ---------------------------------------------- |
| AutoSella-O | `minimizers/autosella_o.py` | Opus 5 autoresearch result                     |
| AutoSella-S | `minimizers/autosella_s.py` | GPT-5.6 Sol autoresearch result                |
| AutoSella-H | `minimizers/autosella_h.py` | Opus-preferred merge of both selected programs |


`minimizers/sella_wrapper.py` provides the Sella 2.5.0 reference using the same callback, unit, convergence, and force-call accounting contract.

## Installation

The checked-in Conda environment covers the complete repository, including the
molecule preparation pipeline and the evaluation dependencies:

```bash
conda env create -f environment.yml
conda activate autogeomopt
```

For an existing environment:

```bash
conda env update -f environment.yml --prune
```

The lock file records the resolved environment used for reproducibility:

```bash
conda-lock install --name autogeomopt conda-lock.yml
```

`autogeomopt-environment.yml` records the fully resolved Linux x86-64
environment represented by `conda-lock.yml`. Use `environment.yml` as the
readable environment specification and the lock file for exact reproduction.

## Quick start

The included example optimizes a molecular geometry with
AutoSella-H and GFN2-xTB:

```bash
python examples/optimize_molecule.py \
  examples/mol.xyz \
  --optimizer h \
  --output examples/mol_optimized.xyz
```

Select `o`, `s`, or `sella` to run another implementation under the same
200-force-call budget:

```bash
python examples/optimize_molecule.py \
  examples/mol.xyz \
  --optimizer sella \
  --output examples/mol_sella_optimized.xyz
```

The XYZ comment line must contain the signed integer molecular charge in the
exact form `charge=<integer>`. Coordinates in XYZ files are in angstrom; the
optimizer callback uses nm, kJ/mol, and kJ/(mol·nm).

## Repository layout

```text
.
├── minimizers/       # Frozen AutoSella implementations and Sella reference
├── molecules/        # Molecule construction, manifests, and baseline data
├── examples/         # Runnable single-molecule example and small XYZ input
├── environment.yml                # Readable complete Conda environment
├── autogeomopt-environment.yml    # Fully resolved environment
├── conda-lock.yml                 # Exact Linux x86-64 environment lock
├── LICENSE                        # Project license summary
├── COPYING                        # GNU GPL v3 license text
├── COPYING.LESSER                 # GNU LGPL v3 additional terms
└── NOTICE                         # Attribution and third-party notices
```

The publication repository has five branches:

- `main`: stable optimizers, benchmark construction, and documentation;
- `autoresearch/gpt-5.6-sol`: GPT-5.6 Sol run artifacts and recorded results;
- `autoresearch/opus-5`: Opus 5 run artifacts and recorded results;
- `evaluation/xtb-ff`: held-out GFN2-xTB, OpenFF, and Amber evaluation;
- `evaluation/dft`: ORCA/OPI r2SCAN-3c evaluation.

## Molecule data and benchmark construction

The shared molecule pipeline is documented in
`molecules/README.md`. It covers SPICE and RowanSci
preparation, OpenMM pre-minimization, charge-preserving XYZ generation, the
Sella/GFN2-xTB baseline, and deterministic train/validation manifests.

## Results

The study evaluates the selected optimizers on out-of-domain drug-like  
molecules and dipeptides using GFN2-xTB, molecular mechanics, and r2SCAN-3c DFT.  
Summary and per-molecule evaluation records are provided on the evaluation
branches.

## Reproducibility

- Every optimizer exposes the same `minimize_func` entry point.
- One force call is one callback invocation returning energy and forces.
- The default hard budget is 200 force calls.

## License and attribution

The repository's software is distributed under the GNU Lesser General Public
License v3.0 only. See `LICENSE`, `COPYING`, and
`COPYING.LESSER`.

The optimizer implementations are derived from and substantially modify Sella  
2.5.0. Upstream attribution and a summary of modifications are provided in  
`NOTICE`. Dataset artifacts retain their respective upstream terms;  
the software license does not relicense SPICE, RowanSci, or other third-party  
data.
