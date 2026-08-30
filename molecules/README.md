# Molecule benchmark data pipeline

This directory prepares the SPICE and RowanSci molecules used to build the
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
cd molecules
python 01_prepare.py
python 02_openmm.py
python 03_sella.py
python 04_rowansci_sella.py
python 05_train_valid_split.py
```

Baselines are generated with Sella 2.5.0 and GFN2-xTB.

## SPICE train/validation pool preparation

### `01_prepare.py`

Downloads `sorted.txt` and `SPICE-2.0.1.hdf5`, selects conformers
deterministically with seed 42, and attempts OpenFF 2.3.0 parameterization for
the first 750 candidate systems. Parameterization failures are skipped, so the
generated pool can contain slightly fewer than 750 systems. Existing OpenMM
artifacts are reused so the step can be restarted.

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

Before writing an XYZ, the script requires exactly one `NonbondedForce`, sums
all of its particle partial charges in elementary-charge units, and requires
the result to be within `1e-6` of an integer. A missing/duplicate nonbonded force
or non-integral sum is an error. The validated integer is written as the XYZ
charge comment.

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
XYZ files. `04_rowansci_sella.py` is the corresponding RowanSci path. When
RowanSci geometries are generated, their source charge returned by `xyz2mol`
is preserved through OpenMM minimization and written to the output XYZ.

If the 25 upstream RowanSci source geometries are absent,
`04_rowansci_sella.py` downloads them into the ignored
`xyz_rowansci_benchmark/` directory. The committed metadata records the hashes
of the historical source files; compare a fresh download with those hashes
before claiming an exact regeneration. The resulting pre-minimized XYZ files
used by this benchmark are committed under `xyz/`.

Every Sella baseline optimization has one hard budget of exactly 200 force
calls. One force call is one callback invocation that reaches xTB and returns
energy plus forces. The wrapper rejects an attempted call 201 before invoking
the backend, and baseline JSON entries store the actual count as `force_calls`.
ASE's `steps=` value is only a secondary optimizer-iteration ceiling; it is not
used as benchmark accounting.

### `05_train_valid_split.py`

Reads `baseline_XTB.json` and `baseline_XTB_rowansci.json`, applies the common
minimum-improvement filter, and deterministically creates:

- `train_XTB.json`: 225 SPICE pool entries plus all 25 RowanSci entries;
- `valid_XTB.json`: the next 250 SPICE pool entries.


## Generated and tracked artifacts

```text
molecules/
  SPICE-2.0.1.hdf5             # downloaded; ignored
  sorted.txt                   # downloaded; ignored
  openmm/                      # generated SPICE pool OpenMM systems; ignored
    conf_indices_1.json        # selected conformer IDs
  xyz/                         # OpenMM-minimized SPICE pool and RowanSci XYZs
  baseline_XTB.json            # SPICE pool Sella results
  baseline_XTB_rowansci.json   # RowanSci Sella results
  train_XTB.json               # generated; committed benchmark split
  valid_XTB.json               # generated; committed benchmark split
```
