# AutoGeomOpt DFT evaluation

This branch contains scripts, input geometries, and result summaries for
evaluating molecular geometry minimizers with DFT forces.

The included minimizers are frozen as follows:


| Public name | File                          | SHA-256                                                            |
| ----------- | ----------------------------- | ------------------------------------------------------------------ |
| AutoSella-O | `minimizers/autosella_o.py`   | `dd294e965a189d02bf5dc2ce3bbea85063112d034d744118fad6663f8713b874` |
| AutoSella-S | `minimizers/autosella_s.py`   | `31abbec67bc68bccf17d0a51068ed25f5eb7e5752c203a3b39dbf70779508b06` |
| AutoSella-H | `minimizers/autosella_h.py`   | `62f50df76da9054fdf2cd31f4a8c00755dfd9294e4f568884d363472ebb19b96` |
| Sella       | `minimizers/sella_wrapper.py` | `c77cd5260d0fe00dff5582dc7d3df309b12f9b20c165d380360dcae6c6322095` |


DFT single-point energies and gradients are computed through ORCA/OPI using
the `r2SCAN-3c` composite method with ORCA `ENGRAD` and `TightSCF` jobs.

## Benchmark results

Sella 2.5.0, executed through `sella_wrapper.py`, is the baseline.
Relative force-call values below 100% indicate
savings: `Pooled` weights molecules by optimization cost, while `Per-mol.`
weights molecules equally. `Energy` is the mean ratio of recovered energy
decrease relative to Sella. `Err. b/a` means baseline errors / algorithm
errors, counting failures and exhausted 200-call budgets, and `N` is the
full benchmark size.

`Pooled`, `Per-mol.`, and `Energy` are calculated over mutually converged
baseline/candidate pairs. Error counts and the percentage-based energy and
geometry agreement metrics below use the full benchmark size `N`, so failed or
non-converged runs cannot improve those percentages.


| Benchmark  | Geometry | N    | Method      | Err. b/a ↓ | Pooled (%) ↓ | Per-mol. (%) ↓ | Energy ↑     |
| ---------- | -------- | ---- | ----------- | ---------- | ------------ | -------------- | ------------ |
| Test       | relaxed  | 1000 | AutoSella-S | 1/1        | 89.89        | 91.57          | **1.000139** |
|            |          |      | AutoSella-O | 1/1        | 89.49        | 92.03          | 0.999976     |
|            |          |      | AutoSella-H | 1/1        | **87.07**    | **89.65**      | 0.999828     |
| Test       | initial  | 1000 | AutoSella-S | 1/2        | 89.81        | 90.91          | 1.000135     |
|            |          |      | AutoSella-O | 1/1        | 89.19        | 90.34          | 1.000122     |
|            |          |      | AutoSella-H | 1/1        | **87.43**    | **88.81**      | **1.000137** |
| Dipeptides | relaxed  | 676  | AutoSella-S | 0/0        | 82.97        | 83.94          | 0.999997     |
|            |          |      | AutoSella-O | 0/0        | 74.82        | 75.65          | 1.000705     |
|            |          |      | AutoSella-H | 0/0        | **72.62**    | **73.47**      | **1.000734** |
| Dipeptides | initial  | 676  | AutoSella-S | 0/0        | 83.53        | 84.29          | 1.000003     |
|            |          |      | AutoSella-O | 0/0        | 76.76        | 77.51          | 1.000066     |
|            |          |      | AutoSella-H | 0/0        | **74.49**    | **75.29**      | **1.000119** |


The individual errors are:


| Benchmark | Geometry | Method      | Molecule         | Error details                                                                         |
| --------- | -------- | ----------- | ---------------- | ------------------------------------------------------------------------------------- |
| Test      | relaxed  | Sella       | `135125478_7_mm` | Failed when the geometry-update ODE timed out; completed-call count was not retained. |
| Test      | relaxed  | AutoSella-S | `135125478_7_mm` | Failed when the geometry-update ODE timed out; completed-call count was not retained. |
| Test      | relaxed  | AutoSella-O | `135125478_7_mm` | Reached the 200-call limit without converging.                                        |
| Test      | relaxed  | AutoSella-H | `135125478_7_mm` | Reached the 200-call limit without converging.                                        |
| Test      | initial  | AutoSella-S | `135125478_7`    | Reached the 200-call limit in the known dissociative system.                          |
| Test      | initial  | Sella       | `135125478_7`    | Failed when the geometry-update ODE timed out; completed-call count was not retained. |
| Test      | initial  | AutoSella-S | `135236601_26`   | Stopped after 31 calls without convergence; its energy increased by 0.853935 Eh.      |
| Test      | initial  | AutoSella-O | `135125478_7`    | Reached the 200-call limit in the same dissociative system.                           |
| Test      | initial  | AutoSella-H | `135125478_7`    | Reached the 200-call limit in the same dissociative system.                           |




### Final-energy differences

`ΔE = E_final(method) - E_final(Sella)` in kcal/mol; stored Hartree values are
converted using 627.509474 kcal/mol per Hartree. Negative values indicate that
the method found a lower-energy minimum than Sella. Mean, median, maximum, and
minimum use molecules for which both optimizers converged. `Deeper` is the
fraction of the full benchmark reaching a strictly lower energy, while `>0.1`
and `>1.0` are the fractions finishing more than those kcal/mol thresholds
above Sella. The thresholds use signed ΔE, so deeper minima are not errors.
Blank metric cells denote results not yet available for the full block.


| Benchmark  | Geometry | Method      | Mean ΔE     | Median ΔE     | Max ΔE   | Min ΔE     | Deeper (%) ↑ | > 0.1 kcal/mol (%) ↓ | > 1.0 kcal/mol (%) ↓ |
| ---------- | -------- | ----------- | ----------- | ------------- | -------- | ---------- | ------------ | -------------------- | -------------------- |
| Test       | relaxed  | AutoSella-S | 0.0013      | -0.000007     | **3.58** | -2.26      | 55.20        | **0.40**             | **0.10**             |
|            |          | AutoSella-O | **-0.0119** | -0.000008     | 53.28    | **-64.03** | **56.80**    | 0.50                 | **0.10**             |
|            |          | AutoSella-H | -0.0098     | **-0.000010** | 53.28    | **-64.03** | 56.50        | 0.50                 | 0.20                 |
| Test       | initial  | AutoSella-S | 0.0006      | **-0.000014** | **4.04** | -1.60      | **56.60**    | **0.30**             | **0.20**             |
|            |          | AutoSella-O | 0.0048      | -0.000007     | 6.33     | **-3.17**  | 52.50        | 0.80                 | 0.40                 |
|            |          | AutoSella-H | **-0.0016** | -0.000011     | **4.04** | **-3.17**  | 55.00        | 0.70                 | 0.40                 |
| Dipeptides | relaxed  | AutoSella-S | 0.0006      | -0.000011     | **3.32** | -3.71      | **53.25**    | **0.59**             | 0.59                 |
|            |          | AutoSella-O | -0.0071     | **-0.000024** | **3.32** | -3.71      | 52.51        | **0.59**             | **0.44**             |
|            |          | AutoSella-H | **-0.0075** | -0.000019     | **3.32** | **-3.74**  | 52.51        | **0.59**             | **0.44**             |
| Dipeptides | initial  | AutoSella-S | 0.0036      | 0.000016      | **3.33** | **-3.63**  | 47.93        | **1.33**             | **0.89**             |
|            |          | AutoSella-O | 0.0069      | -0.000025     | 3.51     | **-3.63**  | **52.07**    | 2.22                 | 1.18                 |
|            |          | AutoSella-H | **0.0022**  | **-0.000033** | 3.51     | **-3.63**  | **52.07**    | 2.07                 | 1.04                 |




### Agreement with the Sella minimum

Heavy-atom RMSD is calculated between the final method and Sella geometries
after optimal rigid-body superposition. Energy agreement uses
`ΔE = E_final(method) - E_final(Sella)`. A molecule reaches the same minimum
when both `RMSD < 0.1 Å` and `|ΔE| < 0.1 kcal/mol`. Median RMSD uses molecules
for which both optimizers produced usable final geometries; percentages use
the full benchmark size `N`, so failed optimizations cannot improve the
agreement rate. Blank metric cells denote results not yet available for the
full block.


| Benchmark  | Geometry | N    | Method      | Median RMSD (Å) ↓ | RMSD < 0.1 Å (%) ↑ | |ΔE| < 0.1 kcal/mol (%) ↑ | Same min. (%) ↑ |
| ---------- | -------- | ---- | ----------- | ----------------- | ------------------ | ------------------------- | --------------- |
| Test       | relaxed  | 1000 | AutoSella-S | 0.0004            | 98.6               | **99.1**                  | 98.4            |
|            |          |      | AutoSella-O | 0.0004            | **98.7**           | **99.0**                  | **98.5**        |
|            |          |      | AutoSella-H | **0.0003**        | **98.7**           | **99.0**                  | **98.5**        |
| Test       | initial  | 1000 | AutoSella-S | **0.0004**        | **98.7**           | **98.9**                  | **98.6**        |
|            |          |      | AutoSella-O | 0.0004            | 97.9               | 98.2                      | 97.8            |
|            |          |      | AutoSella-H | 0.0004            | 98.0               | 98.1                      | 97.9            |
| Dipeptides | relaxed  | 676  | AutoSella-S | **0.0009**        | **97.6**           | **98.2**                  | **97.5**        |
|            |          |      | AutoSella-O | 0.0010            | 97.5               | 98.1                      | 97.3            |
|            |          |      | AutoSella-H | 0.0010            | **97.6**           | 98.1                      | **97.5**        |
| Dipeptides | initial  | 676  | AutoSella-S | **0.0009**        | **97.2**           | **97.0**                  | **96.6**        |
|            |          |      | AutoSella-O | 0.0011            | 95.9               | 95.6                      | 95.1            |
|            |          |      | AutoSella-H | 0.0011            | 96.0               | 95.7                      | 95.3            |




## Repository layout

```text
.
├── minimizers/
│   ├── autosella_s.py
│   ├── autosella_h.py
│   ├── autosella_o.py
│   └── sella_wrapper.py
├── inputs/
│   ├── README.md
│   ├── test/*.xyz
│   ├── test_mm/*_mm.xyz
│   ├── dipeptides/*.xyz
│   └── dipeptides_mm/*_mm.xyz
├── results/
│   ├── test/
│   │   ├── summary.csv
│   │   ├── sella/
│   │   ├── autosella_s/
│   │   ├── autosella_o/
│   │   └── autosella_h/
│   ├── test_mm/
│   │   ├── summary.csv
│   │   ├── sella/
│   │   ├── autosella_s/
│   │   ├── autosella_o/
│   │   └── autosella_h/
│   ├── dipeptides/
│   │   ├── summary.csv
│   │   ├── sella/
│   │   ├── autosella_s/
│   │   ├── autosella_o/
│   │   └── autosella_h/
│   └── dipeptides_mm/
│       ├── summary.csv
│       ├── sella/
│       ├── autosella_s/
│       ├── autosella_o/
│       └── autosella_h/
├── minimize_dft_folder.py
├── dft_molecular_system.py
├── convergence.py
├── utils.py
├── environment.yml
├── autogeomopt-environment.yml
├── conda-lock.yml
├── LICENSE
├── COPYING
├── COPYING.LESSER
├── NOTICE
└── run.sh
```

The `test` and `test_mm` input sets contain 1,000 XYZ files each. The
`dipeptides` and `dipeptides_mm` input sets contain 676 XYZ files each. Every
dataset is stored as one flat directory and is processed in deterministic
filename order.

The `test` and `dipeptides` inputs were copied from the selected initial
conformer folders in
`(main)/molecules/evaluation/{test,dipeptides}/xyz_init`. The
corresponding OpenMM-minimized `test_mm` and `dipeptides_mm` structures come
from `(main)/molecules/evaluation/{test,dipeptides}/xyz`.

The reproducible selection and input-generation pipelines live on the `main` branch.
The geometries are derived from the CC0 SPICE 2.0.1 dataset; full provenance,
checksums, preparation details, and citations are provided in
`inputs/README.md`.

Each `results/<dataset>/<optimizer>/` directory contains:

- `summary.tsv`: one tab-separated table with 10 columns: `mol`, `charge`,
`status`, `converged`, `n_calls`, `initial_Eh`, `final_Eh`, `delta_Eh`,
`elapsed_s`, and `elapsed_s_per_step`; all three energy columns are in
Hartree;
- `*_info.txt`: detailed metadata for one molecule.
- `*_final.xyz`: final optimized geometry, when the run produced one.

Each dataset-level `results/<dataset>/summary.csv` joins the Sella and three
AutoSella summaries by molecule. Its `delta_E_*` columns contain
`E_final - E_initial` in kcal/mol, so negative values indicate an energy
decrease. The suffixes `b`, `s`, `o`, and `h` denote Sella, AutoSella-S,
AutoSella-O, and AutoSella-H, respectively. These combined CSVs are the direct
source for the force-call and final-energy tables above.

## Requirements

The scripts expect a Python environment with:

- `numpy`
- `scipy`
- `ase`
- `jax`
- `sella==2.5.0`
- `orca-pi==2.0.0` (imported as `opi`)
- a working ORCA 6.1.1-or-newer installation available to OPI

The stored calculations used singlet multiplicity (`multiplicity=1`), 48 ORCA
cores per single-point calculation (`ncores=48`), and a hard limit of 200
evaluator calls per optimization. OPI 2.x requires ORCA 6.1.1 or newer;
ORCA itself
is not installed by the Conda environment and must be obtained and configured
separately.

`conda-lock.yml` is a Linux x86-64 (`linux-64`) lock. Other platforms should
create an environment from `environment.yml`; they are not covered by the
checked-in lock.

`dft_molecular_system.py` does not assume an ORCA installation path. Configure
ORCA using one of the following mechanisms, in priority order:

1. set `OPI_ORCA` to the executable;
2. set `ORCA_BINARY`, `ORCA_BIN`, or `ORCA_PATH`;
3. place `orca` on `PATH`;
4. set `ORCA_ENV_FILE` to a local ORCA environment file containing simple
  `export NAME=value` declarations.

For example:

```bash
conda activate autogeomopt
source /path/to/orca/orca_env.sh
export OPI_ORCA="$(command -v orca)"
```



## Running an evaluation

Run the complete test set with the Sella baseline:

```bash
python minimize_dft_folder.py \
  inputs/test \
  --output-dir results/test/sella \
  --minimizer-path minimizers/sella_wrapper.py
```

Run the complete dipeptide set with AutoSella-H:

```bash
python minimize_dft_folder.py \
  inputs/dipeptides \
  --output-dir results/dipeptides/autosella_h \
  --minimizer-path minimizers/autosella_h.py
```

`run.sh` is a convenience wrapper for complete datasets. It assumes that the
Conda environment and ORCA have already been configured, and uses AutoSella-H
by default:

```bash
./run.sh dipeptides
./run.sh dipeptides_mm autosella_s
./run.sh test autosella_o
./run.sh test autosella_h
./run.sh test sella
```

The supported dataset names are `test`, `test_mm`, `dipeptides`, and
`dipeptides_mm`. Direct `minimize_dft_folder.py` invocations write to the
explicit `--output-dir`; `run.sh` writes under the matching dataset name in
`results/`.

The optional second argument accepts `autosella_s`, `autosella_o`,
`autosella_h`, `sella`, or an explicit minimizer Python file
path. Short aliases `s`, `o`, and `h` are also accepted. Results are written
below `results/<dataset>/<canonical-alias>/`.

Every invocation processes the complete dataset from the beginning and
rewrites `summary.tsv` together with the per-molecule output files.

## License and attribution

The repository's software is distributed under the GNU Lesser General Public
License v3.0 only. See `LICENSE`, `COPYING`, and
`COPYING.LESSER`.

The optimizer implementations are derived from and substantially modify Sella  
2.5.0. Upstream attribution and a summary of modifications are provided in  
`NOTICE`. Dataset artifacts retain their respective upstream terms;  
the software license does not relicense SPICE, RowanSci, or other third-party  
data.
