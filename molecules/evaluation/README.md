# Evaluation molecule sets

This directory contains the fixed molecular inputs shared by the evaluation
branches. It does not contain optimizer results. The checked-in data comprise
676 SPICE dipeptides and 1,000 out-of-domain SPICE PubChem molecules.

## Reproducible upstream inputs

All molecule pipelines use the same upstream-data directory:
`molecules/data/spice/`. The downloader in `../download_spice.py` places the
required files there when they are missing and verifies their checksums before
they are used. Individual pipelines do not choose their own download paths.


| Input              | Pinned source                                                            | Checksum                                                                   |
| ------------------ | ------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| `SPICE-2.0.1.hdf5` | Zenodo record `10975225`                                                 | MD5 `bfba2224b6540e1390a579569b475510`                                     |
| `sorted.txt`       | `openmm/spice-dataset` commit `ba0f39939376b8526559cd7088fe2acbd65f403a` | SHA-256 `0e74de633e6193170cc31fefbfd75587734d267f583de25ffde4d9e0b3fa6dbb` |


The downloaded files are ignored by Git. The pinned `sorted.txt` contains
456,253 input lines; 456,249 parseable molecules are written to
`test/ood_scores_vs_reference.csv`.

## Dipeptides

`dipeptides/run_pipeline.sh` performs three deterministic stages:

1. download and verify SPICE 2.0.1 when necessary, discover the 676
  lowercase `residue-residue` keys, and select one conformer per molecule
   with the repository-wide hash selection seed 42;
2. construct unconstrained Amber ff14SB systems from `amber14-all.xml`, using
  `NoCutoff`, no rigid water, and no center-of-mass motion remover;
3. minimize on the OpenMM Reference platform with a tolerance of
  10 kJ/(mol nm) and at most 1,000 minimizer iterations.

Important files:

- `selected_conformers.json`: SPICE key to zero-based conformer index;
- `prepared_systems.json`: canonical molecule identifiers successfully
prepared as Amber systems;
- `xyz_init/`: selected charge-tagged SPICE geometries before force-field minimization;
- `openmm/`: serialized systems, positions, atomic numbers, atom-order maps,
and force-field metadata;
- `xyz/`: charge-tagged, OpenMM-minimized evaluation geometries.

## Out-of-domain PubChem test set

`test/run_pipeline.sh` first downloads and verifies the pinned `sorted.txt`.
It then computes Morgan fingerprints (radius 2, 2,048 bits) and ranks every
parseable PubChem molecule by its maximum Tanimoto similarity to the combined
250-entry train and 250-entry validation manifests. Lower similarity means
farther out of domain.

Candidates are considered in ascending similarity order. The first 1,000
SPICE records that can be parameterized with
`openff_unconstrained-2.3.0.offxml` form the fixed test set. The selected seeds
do not overlap the numeric train/validation seeds.

Important files:

- `ood_scores_vs_reference.csv`: complete deterministic OOD ranking;
- `selected_systems.json`: authoritative ordered list of the 1,000 selected SPICE seeds;
- `openmm/conf_indices_1.json`: deterministic conformer choice for each seed;
- `xyz_init/`: selected charge-tagged SPICE geometries before force-field minimization;
- `openmm/`: serialized OpenFF systems, conformations, and atomic numbers;
- `xyz/`: charge-tagged geometries minimized on the OpenMM Reference platform  
with a tolerance of 10 kJ/(mol nm) and at most 1,000 iterations.

## Dataset citation

The geometries are derived from SPICE 2.0.1:

- Eastman et al., *SPICE, A Dataset of Drug-like Molecules and Peptides for
Training Machine Learning Potentials*, Scientific Data 10, 11 (2023),
[https://doi.org/10.1038/s41597-022-01882-6](https://doi.org/10.1038/s41597-022-01882-6);
- Eastman et al., *Nutmeg and SPICE: Models and Data for Biomolecular Machine
Learning*, J. Chem. Theory Comput. 20, 8583–8593 (2024),
[https://doi.org/10.1021/acs.jctc.4c00794](https://doi.org/10.1021/acs.jctc.4c00794);
- SPICE 2.0.1 archive: [https://doi.org/10.5281/zenodo.10975225](https://doi.org/10.5281/zenodo.10975225).

The SPICE project distributes its data under CC0. The AutoGeomOpt software
license does not replace the upstream dataset terms or citation request.