import json
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import openmm
from tqdm import tqdm

from amber_utils import metadata_matches, to_canonical_order

MOLECULES_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MOLECULES_DIR))
_openmm_pipeline = import_module("02_openmm")

has_charge_comment = _openmm_pipeline.has_charge_comment
integer_charge_from_openmm = _openmm_pipeline.integer_charge_from_openmm
minimize = _openmm_pipeline.minimize
write_charged_xyz = _openmm_pipeline.write_charged_xyz

BASE_DIR = Path(__file__).resolve().parent
OPENMM_DIR = BASE_DIR / "openmm"
XYZ_DIR = BASE_DIR / "xyz"
PREPARED_PATH = BASE_DIR / "prepared_systems.json"
FORCEFIELD_METADATA_PATH = OPENMM_DIR / "forcefield.json"
TOLERANCE = 10.0
MAX_ITERATIONS = 1000


def main():
    os.makedirs(XYZ_DIR, exist_ok=True)
    output_is_current = metadata_matches(FORCEFIELD_METADATA_PATH)
    with open(PREPARED_PATH) as fin:
        files = json.load(fin)
    expected_outputs = {key + "_mm.xyz" for key in files}
    errors = []
    for xyz_path in XYZ_DIR.glob("*_mm.xyz"):
        if xyz_path.name not in expected_outputs:
            xyz_path.unlink()
    for key in tqdm(files, desc="OpenMM minimization"):
        try:
            out = os.path.join(XYZ_DIR, key + "_mm.xyz")
            if output_is_current and os.path.exists(out) and has_charge_comment(out):
                continue
            system = openmm.XmlSerializer.deserialize(open(os.path.join(OPENMM_DIR, key + "_system.xml")).read())
            charge = integer_charge_from_openmm(system)
            pos = minimize(
                system,
                np.load(os.path.join(OPENMM_DIR, key + "_positions.npy")),
                TOLERANCE,
                MAX_ITERATIONS,
            )
            mapping = np.load(os.path.join(OPENMM_DIR, key + "_topology_to_canonical.npy"))
            canonical_pos = to_canonical_order(pos, mapping)
            write_charged_xyz(
                np.load(os.path.join(OPENMM_DIR, key + "_numbers.npy")),
                canonical_pos,
                out,
                charge,
            )
        except Exception as e:
            print(f"Error {key}: {e}")
            errors.append((key, str(e)))
    if errors:
        raise RuntimeError(f"Failed to minimize {len(errors)} Amber system(s)")


if __name__ == "__main__":
    main()
