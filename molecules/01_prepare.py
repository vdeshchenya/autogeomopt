import os
import sys
import json
import hashlib
import numpy as np
import h5py
from tqdm import tqdm
import openmm
from openff.toolkit import Molecule, ForceField

# Make the molecules package importable when running this file directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from molecules.utils import BOHR_PER_NM
from molecules.download_spice import ensure_spice_inputs


OUTPUT_DIR = "./"

N_CONFS_PER_MOL = 1
N_CANDIDATES = 750
CONF_SELECTION_SEED = 42
BOHR_TO_NM = 1.0 / BOHR_PER_NM


def load_spice_systems(sorted_txt_path, hdf5_path, max_systems):
    spice_sorted = np.loadtxt(sorted_txt_path, dtype=str, comments=None)
    systems = []
    with h5py.File(hdf5_path, "r") as f:
        for seed, smiles in tqdm(spice_sorted, desc="Loading SPICE systems"):
            try:
                mapped_smiles = f[seed]["smiles"][0].decode()
                systems.append(
                    {"seed": seed, "smiles": smiles, "mapped_smiles": mapped_smiles}
                )
                if len(systems) == max_systems:
                    break
            except:
                pass

    return systems


def create_openff_systems(systems, output_dir, hdf5_path, max_parameterized):
    os.makedirs(output_dir, exist_ok=True)
    openmm_dir = os.path.join(output_dir, "openmm")
    os.makedirs(openmm_dir, exist_ok=True)

    log_path = os.path.join(output_dir, "log.txt")
    flog = open(log_path, "a")
    if flog.tell() == 0:
        flog.write("seed\tn_atoms\tn_heavy_atoms\tn_confs\tsmiles\tmapped_smiles\n")

    n_success = 0
    successful_seeds = []
    with h5py.File(hdf5_path, "r") as f:
        for system in tqdm(systems, desc="Creating OpenFF systems"):
            try:
                seed = str(system["seed"])
                smiles = system["smiles"]
                mapped_smiles = system["mapped_smiles"]

                confs_path = os.path.join(openmm_dir, f"mol_{seed}_confs.npy")
                system_path = os.path.join(openmm_dir, f"mol_{seed}_system.xml")
                numbers_path = os.path.join(openmm_dir, f"mol_{seed}_numbers.npy")

                if (
                    os.path.exists(confs_path)
                    and os.path.exists(system_path)
                    and os.path.exists(numbers_path)
                ):
                    n_success += 1
                    successful_seeds.append(seed)
                    if n_success >= max_parameterized:
                        break
                    continue

                g = f[seed]

                conformations = (
                    np.asarray(g["conformations"][:], dtype=np.float64) * BOHR_TO_NM
                )
                n_confs = conformations.shape[0]

                molecule = Molecule.from_mapped_smiles(
                    mapped_smiles, allow_undefined_stereo=True
                )
                topology = molecule.to_topology()
                n_atoms = topology.n_atoms
                n_heavy_atoms = sum([at.atomic_number != 1 for at in topology.atoms])

                forcefield = ForceField("openff_unconstrained-2.3.0.offxml")
                openmm_system = forcefield.create_openmm_system(topology)

                np.save(confs_path, conformations)

                with open(system_path, "w") as fout:
                    fout.write(openmm.XmlSerializer.serialize(openmm_system))

                np.save(
                    numbers_path,
                    np.array([at.atomic_number for at in topology.atoms], dtype=int),
                )

                flog.write(
                    f"{seed}\t{n_atoms}\t{n_heavy_atoms}\t{n_confs}\t{smiles}\t{mapped_smiles}\n"
                )
                flog.flush()
                os.fsync(flog.fileno())

                n_success += 1
                successful_seeds.append(seed)
                if n_success >= max_parameterized:
                    break

            except Exception as e:
                flog.write(f"# {system['seed']}\terror\n")
                print(f"Error with {system['seed']}: {e}")

    flog.close()
    print(f"Done! Saved {n_success} systems to {openmm_dir}")
    return successful_seeds


def select_conf_indices(seed, n_confs, n_confs_per_mol):
    """Select a stable, molecule-local pseudo-random subset of conformers.

    Hash ranking makes the selection independent of molecule/log ordering and
    of NumPy's RNG implementation. Sorting the selected indices also gives the
    output a canonical order when more than one conformer is requested.
    """
    if n_confs < 0:
        raise ValueError("n_confs must be non-negative")
    if n_confs_per_mol < 0:
        raise ValueError("n_confs_per_mol must be non-negative")
    if n_confs <= n_confs_per_mol:
        return list(range(n_confs))

    def rank(conf_index):
        key = f"{CONF_SELECTION_SEED}\0{seed}\0{conf_index}".encode("utf-8")
        return hashlib.sha256(key).digest()

    selected = sorted(range(n_confs), key=rank)[:n_confs_per_mol]
    return sorted(selected)


def create_conf_indices(output_dir, n_confs_per_mol, seeds):
    """Create conformer selections from explicit seeds and cached arrays."""
    seed_list = [str(seed) for seed in seeds]
    if len(seed_list) != len(set(seed_list)):
        raise ValueError("seeds must not contain duplicates")
    conf_indices = {}
    for seed in seed_list:
        conformations_path = os.path.join(
            output_dir, "openmm", f"mol_{seed}_confs.npy"
        )
        conformations = np.load(
            conformations_path, mmap_mode="r", allow_pickle=False
        )
        n_confs = len(conformations)
        conf_indices[seed] = select_conf_indices(seed, n_confs, n_confs_per_mol)

    conf_indices_path = os.path.join(
        output_dir,
        "openmm",
        f"conf_indices_{n_confs_per_mol}.json",
    )
    with open(conf_indices_path, "w") as f:
        json.dump(conf_indices, f, sort_keys=True)
    print(
        f"Created conf_indices with {len(conf_indices)} molecules -> {conf_indices_path}"
    )


def main():
    inputs = ensure_spice_inputs()
    sorted_txt_path = inputs["sorted_txt"]
    spice_hdf5_path = inputs["spice_hdf5"]

    systems = load_spice_systems(
        sorted_txt_path, spice_hdf5_path, N_CANDIDATES
    )
    print(f"Loaded {len(systems)} systems from SPICE")

    successful_seeds = create_openff_systems(
        systems, OUTPUT_DIR, spice_hdf5_path, N_CANDIDATES
    )

    create_conf_indices(OUTPUT_DIR, N_CONFS_PER_MOL, seeds=successful_seeds)


if __name__ == "__main__":
    main()
