# xTB and force-field minimizer evaluation

This branch contains scripts, input geometries, and result summaries for
evaluating molecular geometry minimizers on the **xTB** and **force-field**
potentials.

The included minimizers are frozen as follows:


| Public name | File                          | SHA-256                                                            |
| ----------- | ----------------------------- | ------------------------------------------------------------------ |
| AutoSella-O | `minimizers/autosella_o.py`   | `dd294e965a189d02bf5dc2ce3bbea85063112d034d744118fad6663f8713b874` |
| AutoSella-S | `minimizers/autosella_s.py`   | `31abbec67bc68bccf17d0a51068ed25f5eb7e5752c203a3b39dbf70779508b06` |
| AutoSella-H | `minimizers/autosella_h.py`   | `62f50df76da9054fdf2cd31f4a8c00755dfd9294e4f568884d363472ebb19b96` |
| Sella       | `minimizers/sella_wrapper.py` | `c77cd5260d0fe00dff5582dc7d3df309b12f9b20c165d380360dcae6c6322095` |


## Potentials

Two potentials are available through `--potential`.

`xtb` — GFN2-xTB energies and gradients from the standalone `xtb` 6.6.1
binary (`--grad --acc 0.2`), one molecule per process. The molecular charge is
taken from the input XYZ. Convergence uses the GeomeTRIC/Gaussian-style test on
energy change, gradient RMS/max, and displacement RMS/max.

`ff` — energies and gradients from a pre-parameterized, serialized OpenMM
`System` per molecule, evaluated on the `Reference` platform. The force field
is baked into that XML at preparation time and differs per dataset:


| Dataset                       | Force field                                            |
| ----------------------------- | ------------------------------------------------------ |
| `test`, `test_mm`             | OpenFF `openff_unconstrained-2.3.0.offxml`             |
| `dipeptides`, `dipeptides_mm` | Amber `amber14-all.xml` (`amber14/protein.ff14SB.xml`) |


Convergence uses the OpenMM force-norm test. Both convergence criteria live in  
`convergence.py`.

## Benchmark results

Sella 2.5.0, executed through `sella_wrapper.py`, is the baseline.
Relative force-call values below 100% indicate
savings: `Pooled` weights molecules by optimization cost, while `Per-mol.`
weights molecules equally. `Energy` is the mean ratio of recovered energy
decrease relative to Sella. `Err. b/a` means baseline errors / algorithm
errors, counting failures and exhausted 200-call budgets, and `N` is the
full benchmark size. “Same min.” requires heavy-atom RMSD < 0.1 Å and |ΔE| < 0.1 kcal/mol.


| Dataset    | Potential    | Geometry | N    | Method      | Err. b/a | Pooled (%) ↓ | Per-mol. (%) ↓ | Energy ↑     | Same min. (%) ↑ |
| ---------- | ------------ | -------- | ---- | ----------- | -------- | ------------ | -------------- | ------------ | --------------- |
| Test       | OpenFF 2.3.0 | initial  | 1000 | AutoSella-S | 0/0      | 91.51        | 92.24          | 1.000058     | **98.9**        |
|            |              |          |      | AutoSella-O | 0/0      | 92.05        | 92.69          | 1.000013     | 98.4            |
|            |              |          |      | AutoSella-H | 0/0      | **91.12**    | **91.82**      | **1.000089** | 98.4            |
| Dipeptides | Amber ff14SB | initial  | 676  | AutoSella-S | 0/0      | 86.90        | 89.93          | 1.000294     | **94.4**        |
|            |              |          |      | AutoSella-O | 0/0      | 70.65        | 75.78          | 1.000203     | 91.9            |
|            |              |          |      | AutoSella-H | 0/0      | **70.27**    | **75.38**      | **1.000491** | 92.3            |
| Test       | GFN2-xTB     | relaxed  | 1000 | AutoSella-S | 1/1      | 87.29        | 89.24          | **0.999869** | **98.2**        |
|            |              |          |      | AutoSella-O | 1/1      | 86.73        | 89.12          | 0.999778     | 97.9            |
|            |              |          |      | AutoSella-H | 1/1      | **85.68**    | **87.80**      | 0.999643     | 97.8            |
| Test       | GFN2-xTB     | initial  | 1000 | AutoSella-S | 2/2      | 86.65        | 87.61          | **0.999925** | **98.8**        |
|            |              |          |      | AutoSella-O | 2/2      | 85.72        | 86.95          | 0.999771     | 98.4            |
|            |              |          |      | AutoSella-H | 2/2      | **84.20**    | **85.60**      | 0.999779     | 98.5            |
| Dipeptides | GFN2-xTB     | relaxed  | 676  | AutoSella-S | 1/0      | 83.08        | 84.46          | 1.001159     | **97.9**        |
|            |              |          |      | AutoSella-O | 1/0      | 75.89        | 77.12          | 1.001212     | 97.3            |
|            |              |          |      | AutoSella-H | 1/1      | **73.80**    | **75.17**      | **1.001252** | 97.3            |
| Dipeptides | GFN2-xTB     | initial  | 676  | AutoSella-S | 0/0      | 82.99        | 84.57          | 1.000366     | **97.3**        |
|            |              |          |      | AutoSella-O | 0/0      | 78.08        | 79.87          | 1.000651     | 96.2            |
|            |              |          |      | AutoSella-H | 0/0      | **76.40**    | **78.26**      | **1.000927** | 96.2            |




## Repository layout

```text
.
├── minimizers/
│   ├── autosella_s.py
│   ├── autosella_o.py
│   ├── autosella_h.py
│   └── sella_wrapper.py
├── inputs/
│   ├── README.md
│   ├── test/
│   │   ├── *.xyz
│   │   └── openmm/
│   │       ├── *_system.xml
│   │       └── forcefield.json
│   ├── test_mm/
│   │   ├── *_mm.xyz
│   │   └── openmm/
│   │       ├── *_system.xml
│   │       └── forcefield.json
│   ├── dipeptides/
│   │   ├── *.xyz
│   │   └── openmm/
│   │       ├── *_system.xml
│   │       ├── *_topology_to_canonical.npy
│   │       └── forcefield.json
│   └── dipeptides_mm/
│       ├── *_mm.xyz
│       └── openmm/
│           ├── *_system.xml
│           ├── *_topology_to_canonical.npy
│           └── forcefield.json
├── results/
│   └── <dataset>/<potential>/<minimizer>/
│       ├── summary.tsv
│       ├── *_info.txt
│       └── *_final.xyz
├── minimize_folder.py         the evaluator
├── ff_molecular_system.py     OpenMM potential
├── xtb_molecular_system.py    xTB potential
├── convergence.py             convergence criteria for both potentials
├── utils.py                   units, element tables, XYZ I/O
├── analyze_results.py         builds the benchmark tables above
├── environment.yml               readable complete Conda environment
├── autogeomopt-environment.yml   fully resolved Linux x86-64 environment
├── conda-lock.yml                exact Linux x86-64 environment lock
└── run.sh                      evaluation wrapper
```

Inputs are stored flat. No batch manifests or separate position arrays are
bundled: the evaluator always processes every top-level XYZ file, and those XYZ
coordinates are the sole starting geometries.

The `test` and `dipeptides` XYZ inputs were copied from the selected initial
conformer folders in the `main`-branch input-generation pipeline,
under `molecules/evaluation/{test,dipeptides}/xyz_init`. The
corresponding OpenMM-minimized `test_mm` and `dipeptides_mm` structures come
from `molecules/evaluation/{test,dipeptides}/xyz`. They are byte-identical to
the DFT-evaluation inputs, so results are directly
comparable across the two branches.

The checked-in serialized OpenMM systems and Amber atom-order maps were copied
byte-for-byte from the matching assets in the `main` branch. Relaxed `_mm` XYZ inputs
resolve the base molecule asset name by stripping their `_mm` suffix. Amber
systems also carry the atom-order mapping needed to run in the OpenMM System
order and write the final geometry back in XYZ order.

Each result directory contains:

- `summary.tsv`: a 10-column tab-separated table containing molecule, charge,
status, convergence, force-call count, energies in kcal/mol, and timing.
- `*_info.txt`: detailed metadata for one molecule, including the force field or
xTB Hamiltonian used and energies in kJ/mol and — for xTB — Hartree.
- `*_final.xyz`: final optimized geometry in the **input file's** atom order.

## Requirements

The scripts expect a Python environment with:

- `numpy`, `scipy`
- `ase`
- `jax` (used by `sella_wrapper.py`)
- `sella==2.5.0`
- `openmm` 8.5 — for `--potential ff`
- the `xtb` 6.6.1 binary on `$PATH` (override with `$XTB_BIN`) — for
`--potential xtb`

`conda-lock.yml` is a Linux x86-64 (`linux-64`) lock. Other platforms should
create an environment from `environment.yml`; they are not covered by the
checked-in lock.

> **BLAS caveat.** Sella's optimization path is BLAS-sensitive. The cluster  
> environment pins MKL; a macOS runner gets Accelerate/OpenBLAS. Individual  
> force-call counts can therefore differ by a step or two between machines.  
> Keep a benchmark block on one machine.

## Running an evaluation

```bash
./run.sh DATASET POTENTIAL [MINIMIZER] [-- extra minimize_folder.py args]
```

```bash
./run.sh test ff sella              # OpenFF, Sella baseline, 1000 molecules
./run.sh dipeptides ff o            # Amber ff14SB, AutoSella-O
./run.sh test xtb s                 # GFN2-xTB, AutoSella-S
./run.sh test_mm ff h -- --procs 8  # relaxed input, AutoSella-H
```

`DATASET` is `test`, `test_mm`, `dipeptides` or `dipeptides_mm`; `POTENTIAL` is
`xtb` or `ff`; `MINIMIZER` is `autosella_h`/`h` (default), `autosella_s`/`s`,
`autosella_o`/`o`, `sella`, or an explicit minimizer Python file path. Results are written to
`results/<dataset>/<potential>/<minimizer>/`.

Or call the evaluator directly:

```bash
python minimize_folder.py inputs/dipeptides \
  --potential ff \
  --output-dir results/dipeptides/ff/sella \
  --minimizer-path minimizers/sella_wrapper.py \
  --procs 10
```

`--procs` sets the number of worker processes (default: `cpu_count - 2`); each
worker runs one molecule at a time on one thread.

Then build the comparison tables:

```bash
python analyze_results.py --format markdown
```

## Atom order

The OpenFF systems for `test`/`test_mm` are built directly from the mapped
SMILES, so their particle order is the XYZ order. The Amber systems for
`dipeptides`/`dipeptides_mm` are built from an Amber `Topology`, whose particle
order differs; `<mol>_topology_to_canonical.npy` carries the permutation.

## License and attribution

The repository's software is distributed under the GNU Lesser General Public
License v3.0 only. See `LICENSE`, `COPYING`, and
`COPYING.LESSER`.

The optimizer implementations are derived from and substantially modify Sella  
2.5.0. Upstream attribution and a summary of modifications are provided in  
`NOTICE`. Dataset artifacts retain their respective upstream terms;  
the software license does not relicense SPICE, RowanSci, or other third-party  
data.
