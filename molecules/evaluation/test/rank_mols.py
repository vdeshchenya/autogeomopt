#!/usr/bin/env python
"""
Rank molecules from the shared SPICE sorted.txt by out-of-domain score
relative to the combined train_XTB.json and valid_XTB.json reference sets.

Score = max Tanimoto similarity to any reference molecule (Morgan r=2, 2048 bits).
Lower score = more out of domain.
"""

import csv
import json
import sys
import time
import numpy as np
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from xyz2mol import read_xyz_file, xyz2mol


RDLogger.logger().setLevel(RDLogger.ERROR)
RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).parent.resolve()
MOLECULES_DIR = BASE_DIR.parents[1]
sys.path.insert(0, str(MOLECULES_DIR.parent))
from molecules.download_spice import ensure_spice_inputs
from molecules.utils import read_xyz_charge

TRAIN_JSON_PATH = MOLECULES_DIR / "train_XTB.json"
VALID_JSON_PATH = MOLECULES_DIR / "valid_XTB.json"
REFERENCE_JSON_PATHS = (TRAIN_JSON_PATH, VALID_JSON_PATH)
XYZ_DIR = MOLECULES_DIR / "xyz"
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048
BATCH_SIZE = 10000
gen = AllChem.GetMorganGenerator(radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS)


def get_mol_from_xyz(xyz_path):
    declared_charge = read_xyz_charge(str(xyz_path))
    atomic_num_list, charge, coords_ang = read_xyz_file(str(xyz_path))
    if charge != declared_charge:
        raise ValueError(
            f"XYZ charge parser mismatch for {xyz_path}: "
            f"{charge} != {declared_charge}"
        )
    mol = xyz2mol(atomic_num_list, coords_ang, charge=charge)[0]
    Chem.SanitizeMol(mol)
    return mol


def fp_from_mol(mol):
    return np.array(gen.GetFingerprintAsNumPy(mol), dtype=np.uint8)


def mol_from_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    return mol


def compute_max_tanimoto(query_fps, ref_fps):
    """query_fps: (m, d) uint8, ref_fps: (n, d) uint8. Returns (m,) float.
    Uses matrix multiplication: inter = Q @ R.T, union = |Q| + |R| - inter."""
    Q = query_fps.astype(np.float32)
    R = ref_fps.astype(np.float32)
    inter = Q @ R.T
    q_sum = Q.sum(axis=1, keepdims=True)
    r_sum = R.sum(axis=1, keepdims=True).T
    union = q_sum + r_sum - inter
    union[union == 0] = 1
    tani = inter / union
    return np.max(tani, axis=1)


def score_queries(queries, ref_fps):
    q_fps = np.array([q[2] for q in queries], dtype=np.uint8)
    scores = compute_max_tanimoto(q_fps, ref_fps)
    return [(seed, sm, float(score)) for (seed, sm, _), score in zip(queries, scores)]


def load_reference_smiles(sorted_txt_path):
    with Path(sorted_txt_path).open() as f:
        seed_to_smiles = {
            parts[0]: parts[1]
            for line in f
            if len(parts := line.strip().split("\t")) >= 2
        }
    ref_smiles = set()
    total_keys = 0
    total_xyz_count = 0

    for json_path in REFERENCE_JSON_PATHS:
        xtb_results = json.loads(json_path.read_text())
        xyz_count = 0

        for key in xtb_results:
            seed = key.split("_")[0]
            if seed in seed_to_smiles:
                ref_smiles.add(seed_to_smiles[seed])
            else:
                mol = get_mol_from_xyz(XYZ_DIR / f"{key}_mm.xyz")
                ref_smiles.add(Chem.MolToSmiles(mol))
                xyz_count += 1

        total_keys += len(xtb_results)
        total_xyz_count += xyz_count
        print(f"  {json_path}: {len(xtb_results)} entries, {xyz_count} loaded from XYZ")

    print(
        f"Reference SMILES: {len(ref_smiles)} unique from {total_keys} "
        f"train/valid entries",
        flush=True,
    )
    print(f"  Loaded from XYZ: {total_xyz_count}")
    return ref_smiles


def main():
    t_start = time.time()
    inputs = ensure_spice_inputs(
        include_sorted=True,
        include_hdf5=False,
    )
    sorted_txt_path = inputs["sorted_txt"]

    ref_smiles = load_reference_smiles(sorted_txt_path)
    ref_fps = []
    for sm in sorted(ref_smiles):
        ref_fps.append(fp_from_mol(mol_from_smiles(sm)))
    ref_fps = np.asarray(ref_fps, dtype=np.uint8)
    print(f"Reference FPs: {ref_fps.shape}")

    total_lines = 456253  # known for current sorted.txt
    results = []

    queries = []
    for line in sorted_txt_path.open():
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        seed, sm = parts[0], parts[1]
        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            continue
        queries.append((seed, sm, fp_from_mol(mol)))

        if len(queries) >= BATCH_SIZE:
            results.extend(score_queries(queries, ref_fps))
            processed = len(results)
            elapsed = time.time() - t_start
            print(f"  {processed} / ~{total_lines}  ({elapsed:.0f}s)")
            queries = []

    if queries:
        results.extend(score_queries(queries, ref_fps))

    t_total = time.time() - t_start
    print(f"\nDone in {t_total:.0f}s — {len(results)} molecules scored")

    results.sort(key=lambda x: x[2])

    out_path = BASE_DIR / "ood_scores_vs_reference.csv"
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "smiles", "max_tanimoto_to_reference"])
        for seed, sm, score in results:
            writer.writerow([seed, sm, f"{score:.6f}"])
    print(f"Saved to {out_path}")

    print(f"\nTop 30 OUT-OF-DOMAIN (lowest max Tanimoto):")
    for seed, sm, score in results[:30]:
        print(f"  {score:.4f}  [{seed}]  {sm}")

    print(f"\nTop 30 IN-DOMAIN (highest max Tanimoto):")
    for seed, sm, score in results[-30:]:
        print(f"  {score:.4f}  [{seed}]  {sm}")


if __name__ == "__main__":
    main()
