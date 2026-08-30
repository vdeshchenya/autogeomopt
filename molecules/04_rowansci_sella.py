minimize_mols = True

import os
import sys
import json
import traceback
import multiprocessing as mp
import concurrent.futures as cf
import tarfile
from io import BytesIO
from pathlib import Path
import numpy as np
import openmm
import requests
from openmm import unit as omm_unit
if minimize_mols:
    from openff.toolkit import Molecule, ForceField
    from rdkit import Chem
    from xyz2mol import read_xyz_file, xyz2mol
from tqdm import tqdm

from importlib import import_module

# Make utils at repo root importable when running from molecules/.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import ANGSTROM_TO_NM
from provenance import write_baseline_metadata

_openmm_pipeline = import_module("02_openmm")
_sella = import_module("03_sella")

integer_charge_from_openmm = _openmm_pipeline.integer_charge_from_openmm
write_charged_xyz = _openmm_pipeline.write_charged_xyz

MOLECULES_DIR = _sella.MOLECULES_DIR
INPUT_XYZ_DIR = os.path.join(MOLECULES_DIR, "xyz_rowansci_benchmark")
OUTPUT_XYZ_DIR = os.path.join(MOLECULES_DIR, "xyz")
OUTPUT_JSON = "baseline_XTB_rowansci.json"
TOLERANCE = _openmm_pipeline.TOLERANCE
MAX_ITERATIONS = _openmm_pipeline.MAX_ITERATIONS
N_WORKERS = _sella.N_WORKERS
ROWANSCI_ARCHIVE_URL = (
    "https://github.com/rowansci/benchmark-structures/"
    "archive/refs/heads/master.tar.gz"
)
EXPECTED_ROWANSCI_XYZ_FILES = 25


def ensure_rowansci_inputs() -> list[str]:
    """Download the upstream optimization XYZ set when it is not local."""
    input_dir = Path(INPUT_XYZ_DIR)
    existing = sorted(path.name for path in input_dir.glob("*.xyz"))
    if len(existing) == EXPECTED_ROWANSCI_XYZ_FILES:
        return existing

    print("Downloading Rowansci optimization structures ...", flush=True)
    response = requests.get(ROWANSCI_ARCHIVE_URL, timeout=60)
    response.raise_for_status()
    with tarfile.open(fileobj=BytesIO(response.content), mode="r:gz") as archive:
        members = sorted(
            (
                member for member in archive.getmembers()
                if member.isfile()
                and Path(member.name).parent.name == "optimization"
                and member.name.endswith(".xyz")
            ),
            key=lambda member: member.name,
        )
        if len(members) != EXPECTED_ROWANSCI_XYZ_FILES:
            raise RuntimeError(f"Expected 25 XYZ files, found {len(members)}")
        input_dir.mkdir(parents=True, exist_ok=True)
        for member in members:
            data = archive.extractfile(member).read()
            (input_dir / Path(member.name).name).write_bytes(data)
    return [Path(member.name).name for member in members]


def create_openmm_system_from_xyz(xyz_path):
    atomicNumList, charge, coords_ang = read_xyz_file(xyz_path)
    mol = xyz2mol(atomicNumList, coords_ang, charge=charge)[0]
    Chem.SanitizeMol(mol)

    off_mol = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
    topology = off_mol.to_topology()
    ff = ForceField("openff_unconstrained-2.3.0.offxml")
    system = ff.create_openmm_system(topology)
    system_charge = integer_charge_from_openmm(system)
    if system_charge != charge:
        raise ValueError(
            f"XYZ charge {charge} does not match OpenMM charge {system_charge} "
            f"for {xyz_path}"
        )

    atomic_numbers = [at.atomic_number for at in topology.atoms]
    return (
        system,
        np.asarray(coords_ang, dtype=float) * ANGSTROM_TO_NM,
        np.array(atomic_numbers, dtype=int),
        system_charge,
    )


def minimize(system, positions_nm, tolerance, max_iterations):
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, integrator, platform)
    context.setPositions(positions_nm)

    state_before = context.getState(getEnergy=True)
    energy_before = state_before.getPotentialEnergy().value_in_unit(
        omm_unit.kilojoule_per_mole
    )

    openmm.LocalEnergyMinimizer.minimize(context, tolerance, max_iterations)

    state_after = context.getState(getPositions=True, getEnergy=True)
    energy_after = state_after.getPotentialEnergy().value_in_unit(
        omm_unit.kilojoule_per_mole
    )
    final_positions = np.array(
        state_after.getPositions(asNumpy=True).value_in_unit(omm_unit.nanometer),
        dtype=np.float64,
    )
    del context
    del integrator

    return final_positions, energy_before, energy_after


def run_one(filename):
    name = os.path.splitext(filename)[0]

    try:
        if minimize_mols:
            xyz_path = os.path.join(INPUT_XYZ_DIR, filename)
            system, initial_positions, atomic_numbers, charge = (
                create_openmm_system_from_xyz(xyz_path)
            )
            mm_positions, _, _ = minimize(
                system, initial_positions, TOLERANCE, MAX_ITERATIONS
            )

        out_xyz = os.path.join(OUTPUT_XYZ_DIR, f"{name}_mm.xyz")
        if minimize_mols:
            write_charged_xyz(atomic_numbers, mm_positions, out_xyz, charge)

        return name, _sella.run_one(out_xyz), None

    except Exception:
        return name, None, traceback.format_exc()


def main():
    os.makedirs(OUTPUT_XYZ_DIR, exist_ok=True)

    if minimize_mols:
        xyz_files = ensure_rowansci_inputs()
        print(f"Found {len(xyz_files)} XYZ files in {INPUT_XYZ_DIR}")
    else:
        xyz_files = sorted(f.replace('_mm', '') for f in os.listdir(OUTPUT_XYZ_DIR) if (f.endswith(".xyz") and not f[0].isdigit()))

    baselines = {}
    failures = []
    total = len(xyz_files)
    print(f"Starting {total} Rowansci optimizations with {N_WORKERS} workers ...", flush=True)

    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    lock = ctx.Lock()
    with cf.ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx,
        initializer=_sella._worker_init,
        initargs=(counter, lock),
    ) as pool:
        futures = {pool.submit(run_one, filename): filename for filename in xyz_files}
        for fut in tqdm(cf.as_completed(futures), total=total, desc="Rowansci benchmark"):
            name, res, err = fut.result()
            if err:
                print(f"ERROR for {name}:\n{err}", flush=True)
                failures.append((name, err))
                continue
            if res:
                baselines[name] = res

    output_path = os.path.join(MOLECULES_DIR, OUTPUT_JSON)
    with open(output_path, "w") as f:
        json.dump(
            baselines,
            f,
            indent=2,
            sort_keys=True,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x,
        )
    metadata_path = write_baseline_metadata(
        output_path,
        input_paths=[INPUT_XYZ_DIR],
        code_paths=[
            __file__,
            os.path.join(os.path.dirname(__file__), "02_openmm.py"),
            os.path.join(os.path.dirname(__file__), "03_sella.py"),
            os.path.join(os.path.dirname(__file__), "sella_wrapper.py"),
            os.path.join(os.path.dirname(__file__), "provenance.py"),
            os.path.join(os.path.dirname(__file__), "..", "convergence.py"),
            os.path.join(os.path.dirname(__file__), "..", "utils.py"),
            os.path.join(os.path.dirname(__file__), "..", "xtb_molecular_system.py"),
        ],
        failures=failures,
        configuration={
            "method": "GFN2-xTB",
            "xtb_accuracy": 0.2,
            "xtb_threads_per_process": 1,
            "workers": N_WORKERS,
            "max_force_calls": _sella.MAX_FORCE_CALLS,
            "openmm_platform": "Reference",
            "openmm_tolerance": TOLERANCE,
            "openmm_max_iterations": MAX_ITERATIONS,
            "minimize_molecules": minimize_mols,
        },
    )
    print(f"Saved baselines for {len(baselines)} molecules -> {output_path}")
    print(f"Saved provenance -> {metadata_path}")


if __name__ == "__main__":
    main()
