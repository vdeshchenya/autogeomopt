# xTB and force-field evaluation inputs

This directory contains the four fixed geometry sets and serialized OpenMM
assets. All XYZ files store the signed integer molecular charge on the
second line as `charge=<integer>`.

## Directory mapping

| Directory | Molecules | Geometry | Main-branch source |
| --------- | --------: | -------- | ------------------ |
| `test/` | 1,000 | Selected initial conformer | `molecules/evaluation/test/xyz_init/` |
| `test_mm/` | 1,000 | OpenMM-relaxed counterpart | `molecules/evaluation/test/xyz/` |
| `dipeptides/` | 676 | Selected initial conformer | `molecules/evaluation/dipeptides/xyz_init/` |
| `dipeptides_mm/` | 676 | OpenMM-relaxed counterpart | `molecules/evaluation/dipeptides/xyz/` |

The complete selection and preparation code is maintained in the
`main`-branch molecule evaluation pipeline

Each `openmm/` directory contains the serialized system needed by the
force-field backend. Amber systems include `*_topology_to_canonical.npy`
atom-order maps. Starting coordinates always come from the dataset's XYZ files;
OpenMM assets never override them. `forcefield.json` records the backend and
portable source provenance.

## Dipeptides

The pipeline discovers 676 lowercase `residue-residue` SPICE keys and chooses
one conformer per molecule deterministically with selection seed 42.

The relaxed `dipeptides_mm` structures were prepared with Amber ff14SB from
`amber14-all.xml`, `NoCutoff`, no constraints, no rigid water, and no
center-of-mass motion remover. OpenMM's Reference platform minimized each
structure with a tolerance of 10 kJ/(mol nm) and at most 1,000 iterations.

## Out-of-domain test set

The main-branch pipeline ranks parseable SPICE PubChem molecules by maximum
Morgan-fingerprint Tanimoto similarity to the combined train and validation
reference population. It selects the first 1,000 lowest-similarity candidates
that can be parameterized by OpenFF 2.3.0 using
`openff_unconstrained-2.3.0.offxml`.

The relaxed `test_mm` structures were minimized on OpenMM's Reference platform
with a tolerance of 10 kJ/(mol nm) and at most 1,000 iterations. The selected
test seeds do not overlap the numeric train/validation seeds.

## Dataset licensing and citation

SPICE distributes its data under CC0. The AutoGeomOpt software license does
not replace the upstream dataset terms or citation request.

- Eastman et al., *SPICE, A Dataset of Drug-like Molecules and Peptides for
  Training Machine Learning Potentials*, Scientific Data 10, 11 (2023),
  <https://doi.org/10.1038/s41597-022-01882-6>.
- Eastman et al., *Nutmeg and SPICE: Models and Data for Biomolecular Machine
  Learning*, Journal of Chemical Theory and Computation 20, 8583–8593 (2024),
  <https://doi.org/10.1021/acs.jctc.4c00794>.
- SPICE 2.0.1 archive, <https://doi.org/10.5281/zenodo.10975225>.
