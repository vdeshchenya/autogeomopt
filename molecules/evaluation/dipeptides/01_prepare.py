import json
import os
import sys
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import h5py, numpy as np, openmm
from openff.toolkit import Molecule
from tqdm import tqdm

from amber_utils import (
    SYSTEM_SUFFIXES,
    create_forcefield,
    create_system,
    metadata_matches,
    write_metadata,
)

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ),
)
from molecules.download_spice import SPICE_HDF5_PATH
from molecules.utils import SYMBOL_TO_Z

BASE_DIR = Path(__file__).resolve().parent
XYZ_DIR = BASE_DIR / "xyz_init"
OPENMM_DIR = BASE_DIR / "openmm"
SELECTION_PATH = BASE_DIR / "selected_conformers.json"
PREPARED_PATH = BASE_DIR / "prepared_systems.json"
FORCEFIELD_METADATA_PATH = OPENMM_DIR / "forcefield.json"


def read_xyz(path):
    lines = open(path).readlines()
    z, xyz = [], []
    for ln in lines[2 : 2 + int(lines[0])]:
        p = ln.split(); z.append(SYMBOL_TO_Z[p[0]]); xyz.append([float(x) for x in p[1:4]])
    return np.array(z, int), np.array(xyz, float)


def spice_key_from_filename(filename):
    """Return the HDF5 molecule key from ``<key>_<conf_id>.xyz``."""
    stem = os.path.splitext(filename)[0]
    key, separator, conformer_id = stem.rpartition("_")
    if separator and conformer_id.isdigit():
        return key
    return stem


def main():
    os.makedirs(OPENMM_DIR, exist_ok=True)
    ff = create_forcefield()
    cache_is_current = metadata_matches(FORCEFIELD_METADATA_PATH)
    with open(SELECTION_PATH) as fin:
        selection = json.load(fin)
    filenames = sorted(f"{key}_{conf_id}.xyz" for key, conf_id in selection.items())
    prepared = []
    errors = []
    log = open(BASE_DIR / "log.txt", "w")
    with h5py.File(SPICE_HDF5_PATH) as h5:
        for fn in tqdm(filenames):
            output_key = fn[:-4]
            spice_key = spice_key_from_filename(fn)
            try:
                base = os.path.join(OPENMM_DIR, output_key)
                if cache_is_current and all(
                    os.path.exists(base + suffix) for suffix in SYSTEM_SUFFIXES
                ):
                    prepared.append(output_key)
                    continue
                nums, xyz_ang = read_xyz(os.path.join(XYZ_DIR, fn))
                mol = Molecule.from_mapped_smiles(
                    h5[spice_key]["smiles"][0].decode(),
                    allow_undefined_stereo=True,
                )
                system, positions_nm, mol_nums, mapping = create_system(
                    ff, spice_key, mol, xyz_ang
                )
                if not np.array_equal(nums, mol_nums):
                    raise ValueError("XYZ and mapped SMILES atom orders differ")
                open(base + "_system.xml", "w").write(openmm.XmlSerializer.serialize(system))
                np.save(base + "_positions.npy", positions_nm)
                np.save(base + "_numbers.npy", nums)
                np.save(base + "_topology_to_canonical.npy", mapping)
                log.write(f"{output_key}\t{len(nums)}\n"); log.flush()
                prepared.append(output_key)
            except Exception as e:
                print(f"Error {output_key}: {e}")
                errors.append((output_key, str(e)))
    log.close()
    with open(PREPARED_PATH, "w") as fout:
        json.dump(sorted(prepared), fout, indent=2)
        fout.write("\n")
    if errors:
        raise RuntimeError(f"Failed to prepare {len(errors)} Amber system(s)")
    write_metadata(FORCEFIELD_METADATA_PATH)


if __name__ == "__main__":
    main()
