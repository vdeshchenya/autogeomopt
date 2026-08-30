import csv
import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import openmm
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
MOLECULES_DIR = BASE_DIR.parents[1]
sys.path.insert(0, str(MOLECULES_DIR.parent))


def load_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


spice_prepare = load_module("spice_prepare", MOLECULES_DIR / "01_prepare.py")
openmm_pipeline = load_module("openmm_pipeline", MOLECULES_DIR / "02_openmm.py")

from molecules.download_spice import ensure_spice_inputs

OUTPUT_DIR = BASE_DIR
OOD_SCORES_CSV = BASE_DIR / "ood_scores_vs_reference.csv"
SELECTED_SYSTEMS_PATH = BASE_DIR / "selected_systems.json"

N_CONFS_PER_MOL = spice_prepare.N_CONFS_PER_MOL
N_PARAMETERIZED = 1000

create_openff_systems = spice_prepare.create_openff_systems
create_conf_indices = spice_prepare.create_conf_indices
has_charge_comment = openmm_pipeline.has_charge_comment
integer_charge_from_openmm = openmm_pipeline.integer_charge_from_openmm
write_charged_xyz = openmm_pipeline.write_charged_xyz


def iter_spice_systems(ood_scores_csv, hdf5_path):
    with h5py.File(hdf5_path, "r") as f:
        with open(ood_scores_csv, newline="") as fin:
            reader = csv.DictReader(fin)
            for row in reader:
                seed = row["seed"]
                smiles = row["smiles"]
                try:
                    mapped_smiles = f[seed]["smiles"][0].decode()
                except KeyError:
                    continue

                yield {
                    "seed": seed,
                    "smiles": smiles,
                    "mapped_smiles": mapped_smiles,
                }


def load_spice_systems(ood_scores_csv, hdf5_path, max_systems):
    systems = []
    for system in tqdm(
        iter_spice_systems(ood_scores_csv, hdf5_path),
        desc="Loading SPICE systems",
        total=max_systems,
    ):
        systems.append(system)
        if len(systems) == max_systems:
            break

    return systems


def create_initial_xyzs(output_dir, n_confs_per_mol):
    """Export the selected, unminimized conformers as charge-tagged XYZs."""
    output_dir = Path(output_dir)
    openmm_dir = output_dir / "openmm"
    xyz_init_dir = output_dir / "xyz_init"
    xyz_init_dir.mkdir(parents=True, exist_ok=True)

    conf_indices_path = openmm_dir / f"conf_indices_{n_confs_per_mol}.json"
    with conf_indices_path.open() as fin:
        conf_indices = json.load(fin)

    written = 0
    for seed, conf_ids in tqdm(
        conf_indices.items(), desc="Writing initial XYZ files"
    ):
        system_path = openmm_dir / f"mol_{seed}_system.xml"
        with system_path.open() as fin:
            system = openmm.XmlSerializer.deserialize(fin.read())
        charge = integer_charge_from_openmm(system)

        conformations = np.load(openmm_dir / f"mol_{seed}_confs.npy")
        atomic_numbers = np.load(openmm_dir / f"mol_{seed}_numbers.npy")

        for conf_id in conf_ids:
            if not 0 <= conf_id < len(conformations):
                raise IndexError(
                    f"Conformer index {conf_id} is out of range for {seed} "
                    f"({len(conformations)} conformers)"
                )
            xyz_path = xyz_init_dir / f"{seed}_{conf_id}.xyz"
            if not xyz_path.exists() or not has_charge_comment(xyz_path):
                write_charged_xyz(
                    atomic_numbers,
                    conformations[conf_id],
                    xyz_path,
                    charge,
                )
            written += 1

    print(f"Done! Saved {written} initial XYZ files to {xyz_init_dir}")


def write_selected_systems(path, seeds):
    """Write the authoritative, ordered list of selected test systems."""
    seed_list = [str(seed) for seed in seeds]
    if len(seed_list) != len(set(seed_list)):
        raise ValueError("selected system seeds must be unique")
    payload = {
        "schema_version": 1,
        "count": len(seed_list),
        "seeds": seed_list,
    }
    with Path(path).open("w") as fout:
        json.dump(payload, fout, indent=2)
        fout.write("\n")


def read_selected_systems(path):
    payload = json.loads(Path(path).read_text())
    seeds = payload.get("seeds")
    if payload.get("schema_version") != 1 or not isinstance(seeds, list):
        raise ValueError(f"Invalid selected-systems manifest: {path}")
    if payload.get("count") != len(seeds) or len(seeds) != len(set(seeds)):
        raise ValueError(f"Inconsistent selected-systems manifest: {path}")
    return [str(seed) for seed in seeds]


def main():
    inputs = ensure_spice_inputs(
        include_sorted=False,
        include_hdf5=True,
    )
    spice_hdf5_path = inputs["spice_hdf5"]

    systems = iter_spice_systems(OOD_SCORES_CSV, spice_hdf5_path)
    successful_seeds = create_openff_systems(
        systems, OUTPUT_DIR, spice_hdf5_path, N_PARAMETERIZED
    )
    if len(successful_seeds) != N_PARAMETERIZED:
        raise RuntimeError(
            f"Expected {N_PARAMETERIZED} parameterized systems, got "
            f"{len(successful_seeds)}"
        )

    write_selected_systems(SELECTED_SYSTEMS_PATH, successful_seeds)
    selected_seeds = read_selected_systems(SELECTED_SYSTEMS_PATH)
    create_conf_indices(OUTPUT_DIR, N_CONFS_PER_MOL, seeds=selected_seeds)
    create_initial_xyzs(OUTPUT_DIR, N_CONFS_PER_MOL)


if __name__ == "__main__":
    main()
