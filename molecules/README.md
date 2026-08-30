# Molecule benchmark data pipeline

This directory prepares the SPICE and Rowansci molecules used to build the
Sella/GFN2-xTB baseline. Every generated XYZ stores the molecule's signed
integer net charge on its second line using the format `charge=<integer>`.
For a molecule with charge +1:

```text
charge=1
```

Neutral molecules are written explicitly as `charge=0`. Geometry and charge
therefore remain one artifact; there is no separate charge map.

Activate the `autogeomopt` environment, then run the pipeline from this
directory:

```bash
conda activate autogeomopt
./run_pipeline.sh
```

Baselines are generated with Sella 2.5.0 and GFN2-xTB.

## SPICE train/validation pool preparation



### `01_prepare.py`

Downloads `sorted.txt` and `SPICE-2.0.1.hdf5` to the `data/spice/` directory, 
selects conformers deterministically with seed 42, and attempts OpenFF 2.3.0
parameterization for the first 750 candidate systems. Parameterization failures
are skipped, so the generated pool can contain slightly fewer than 750 systems.
Existing OpenMM artifacts are reused so the step can be restarted.

For every successful molecule it stores:

- `openmm/mol_{seed}_confs.npy`: conformations in nm;
- `openmm/mol_{seed}_system.xml`: serialized OpenMM system;
- `openmm/mol_{seed}_numbers.npy`: atomic numbers.

`openmm/conf_indices_1.json` records the selected conformation for each
molecule. It is consumed by `02_openmm.py`; later stages discover the generated
XYZ files directly.

### `02_openmm.py`

Deserializes each OpenMM system, takes the selected conformation, and runs
`LocalEnergyMinimizer` on the Reference platform with a tolerance of
10 kJ/(mol nm) and at most 1,000 minimizer iterations. It writes
`xyz/{seed}_{conf_id}_mm.xyz`.

Before writing an XYZ, the script sums all of particle partial charges in 
elementary-charge units, and requires the result to be within `1e-6` of an integer.
A missing/duplicate nonbonded force or non-integral sum is an error. 
The validated integer is written as the XYZ charge comment.

### OpenMM setup for pre-minimization

The serialized SPICE pool systems were inspected directly:

- every system is isolated and non-periodic;
- every system has one `NonbondedForce` configured with `NoCutoff`;
- Coulomb and Lennard-Jones interactions are therefore evaluated for all atom
pairs, subject to the force field's bonded exceptions;
- the stored 0.9 nm cutoff property is inactive under `NoCutoff`;
- PME, Ewald, and PPPM are not used;
- summed OpenFF partial charges match integer molecular formal charges. No
mismatch was found, and the largest numerical deviation was about `3e-14 e`.

The Reference platform controls the computation implementation; it does not
change the nonbonded method or molecular charge.

### `03_sella.py` and `04_rowansci_sella.py`

`03_sella.py` generates the Sella/GFN2-xTB baseline for the SPICE pool from its
XYZ files. `04_rowansci_sella.py` is the corresponding Rowansci path. When
Rowansci geometries are generated, their source charge returned by `xyz2mol`
is preserved through OpenMM minimization and written to the output XYZ.
Both scripts use the single Sella reference adapter at
`../minimizers/sella_wrapper.py`.
If the 25 upstream RowanSci inputs are absent, `04_rowansci_sella.py` downloads
them into the ignored `xyz_rowansci_benchmark/` directory before processing.

Every Sella baseline optimization has one hard budget of exactly 200 force
calls. One force call is one callback invocation that reaches xTB and returns
energy plus forces. The wrapper rejects an attempted call 201 before invoking
the backend, and baseline JSON entries store the actual count as `force_calls`.
ASE's `steps=` value is only a secondary optimizer-iteration ceiling; it is not
used as benchmark accounting.

### `05_train_valid_split.py`

Reads `baseline_XTB.json` and `baseline_XTB_rowansci.json`, applies the common
minimum-improvement filter, and deterministically creates:

- `train_XTB.json`: Sella/GFN2-xTB baseline results for 225 SPICE pool
molecules plus all 25 RowanSci molecules;
- `valid_XTB.json`: Sella/GFN2-xTB baseline results for the next 250 SPICE
pool molecules.

These generated split files are checked in so both the selected molecules and
their baseline results are explicit and reproducible.

## Final evaluation data

Final-algorithm evaluation data live outside the train/validation split
workflow. See [`evaluation/README.md`](evaluation/README.md) for their pinned
inputs, selection rules, force fields, directory layout, and citations:

```text
evaluation/
  dipeptides/
    run_pipeline.sh
    xyz_init/
    xyz/
  test/                 # PubChem out-of-domain evaluation set
    run_pipeline.sh
    xyz_init/
    xyz/
```

`evaluation/dipeptides/run_pipeline.sh` selects the SPICE dipeptides, prepares
Amber ff14SB/OpenMM systems from `amber14-all.xml`, and writes 676 minimized
XYZs.

`evaluation/test/run_pipeline.sh` ranks PubChem molecules against the combined
train and validation reference population, selects the first 1,000 candidates
that can be parameterized with OpenFF 2.3.0 using
`openff_unconstrained-2.3.0.offxml`, and writes their OpenMM-minimized XYZs.

Neither evaluation directory contains or generates a Sella baseline JSON.
Sella and the final candidate optimizer are run on demand by the repository's
folder-based scoring command.

## Generated and tracked artifacts

```text
molecules/
  download_spice.py            # pinned, checksum-verified SPICE downloads
  data/spice/                  # shared downloaded inputs; ignored
    SPICE-2.0.1.hdf5
    sorted.txt
  openmm/                      # generated SPICE pool OpenMM systems; ignored
    conf_indices_1.json        # selected conformer IDs
  xyz/                         # OpenMM-minimized SPICE pool and Rowansci XYZs
  baseline_XTB.json            # SPICE pool Sella results
  baseline_XTB_rowansci.json   # Rowansci Sella results
  train_XTB.json               # training split with Sella/GFN2-xTB results
  valid_XTB.json               # validation split with Sella/GFN2-xTB results
  evaluation/
    README.md                   # selection, force fields, and data provenance
    dipeptides/                # preparation scripts and minimized XYZs
    test/                      # preparation scripts and minimized XYZs
```
