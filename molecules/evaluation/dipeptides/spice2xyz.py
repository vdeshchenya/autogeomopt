import importlib.util
import json
import os
import re
import sys
from pathlib import Path
import numpy as np
import h5py
from rdkit import Chem

BASE_DIR = Path(__file__).resolve().parent
MOLECULES_DIR = BASE_DIR.parents[1]
sys.path.insert(0, str(MOLECULES_DIR.parent))
from molecules.download_spice import ensure_spice_inputs

OUTPUT_DIR = BASE_DIR / "xyz_init"
KEYS_PATH = BASE_DIR / "keys.txt"
SELECTION_PATH = BASE_DIR / "selected_conformers.json"


def load_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


spice_prepare = load_module("spice_prepare", MOLECULES_DIR / "01_prepare.py")
select_conf_indices = spice_prepare.select_conf_indices

ATOMIC_NUMBERS_TO_ELEMENT = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O",
    9: "F", 10: "Ne", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P",
    16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca", 25: "Mn", 26: "Fe",
    27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 34: "Se", 35: "Br", 53: "I",
}

BOHR_TO_ANGSTROM = 0.529177249


def find_dipeptide_keys(hdf5_path):
    if not os.path.exists(KEYS_PATH):
        with h5py.File(hdf5_path, "r") as f, open(KEYS_PATH, "w") as out:
            out.write("\n".join(f.keys()) + "\n")
    with open(KEYS_PATH) as f:
        return sorted(
            k.strip() for k in f if re.match(r"^[a-z]+-[a-z]+$", k.strip())
        )


def save_xyz_from_spice(hdf5_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    keys = find_dipeptide_keys(hdf5_path)
    print(f"Found {len(keys)} dipeptide keys in SPICE")

    selection = {}
    with h5py.File(hdf5_path, "r") as f:
        for key in keys:
            g = f[key]
            mapped_smiles = g["smiles"][0].decode()
            molecule = Chem.MolFromSmiles(mapped_smiles)
            if molecule is None:
                raise ValueError(f"RDKit could not parse mapped SMILES for {key}")
            charge = Chem.GetFormalCharge(molecule)
            atomic_numbers = g["atomic_numbers"][:]
            conformations = np.asarray(g["conformations"][:], dtype=np.float64) * BOHR_TO_ANGSTROM
            n_confs = conformations.shape[0]

            conf_idx = select_conf_indices(key, n_confs, 1)[0]
            selection[key] = conf_idx
            coords = conformations[conf_idx]
            elements = [ATOMIC_NUMBERS_TO_ELEMENT.get(int(z), f"X{z}") for z in atomic_numbers]

            # Keep the zero-based SPICE conformer index in the molecule ID.
            # This matches the naming used by the other conformer datasets
            # (for example, ``135159295_38.xyz``).
            xyz_path = os.path.join(output_dir, f"{key}_{conf_idx}.xyz")
            with open(xyz_path, "w") as fout:
                fout.write(f"{len(elements)}\n")
                fout.write(f"charge={charge}\n")
                for elem, (x, y, z) in zip(elements, coords):
                    fout.write(f"{elem:2s}  {x: 12.8f}  {y: 12.8f}  {z: 12.8f}\n")

    with open(SELECTION_PATH, "w") as fout:
        json.dump(selection, fout, indent=2, sort_keys=True)
        fout.write("\n")

    selected_files = {f"{key}_{conf_idx}.xyz" for key, conf_idx in selection.items()}
    for xyz_path in OUTPUT_DIR.glob("*.xyz"):
        if xyz_path.name not in selected_files:
            xyz_path.unlink()

    print(f"Saved {len(keys)} xyz files to {output_dir}")


if __name__ == "__main__":
    inputs = ensure_spice_inputs(
        include_sorted=False,
        include_hdf5=True,
    )
    save_xyz_from_spice(inputs["spice_hdf5"], OUTPUT_DIR)
