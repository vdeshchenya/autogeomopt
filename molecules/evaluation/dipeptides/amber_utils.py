"""Amber ff14SB construction and atom-order helpers for SPICE dipeptides."""

import json
from pathlib import Path

import networkx as nx
import numpy as np
from openmm import app


FORCEFIELD_NAME = "amber14-all.xml"
FORCEFIELD_METADATA = {
    "forcefield": FORCEFIELD_NAME,
    "protein_parameters": "amber14/protein.ff14SB.xml",
    "nonbonded_method": "NoCutoff",
    "constraints": None
}
SYSTEM_SUFFIXES = (
    "_system.xml",
    "_positions.npy",
    "_numbers.npy",
    "_topology_to_canonical.npy",
)

_VARIANT_TO_AMBER = {"cyx": "CYM"}


def create_forcefield():
    return app.ForceField(FORCEFIELD_NAME)


def _add_template_residue(topology, chain, forcefield, name):
    template = forcefield._templates[name]
    residue = topology.addResidue(name, chain)
    atoms = [topology.addAtom(atom.name, atom.element, residue) for atom in template.atoms]
    for atom1, atom2 in template.bonds:
        topology.addBond(atoms[atom1], atoms[atom2])
    return atoms


def _atom_named(atoms, name):
    return next(atom for atom in atoms if atom.name == name)


def _build_topology(spice_key, forcefield):
    first, second = spice_key.split("-")
    names = [
        "ACE",
        _VARIANT_TO_AMBER.get(first, first.upper()),
        _VARIANT_TO_AMBER.get(second, second.upper()),
        "NME",
    ]
    topology = app.Topology()
    chain = topology.addChain()
    residues = [
        _add_template_residue(topology, chain, forcefield, name) for name in names
    ]
    topology.addBond(_atom_named(residues[0], "C"), _atom_named(residues[1], "N"))
    topology.addBond(_atom_named(residues[1], "C"), _atom_named(residues[2], "N"))
    topology.addBond(_atom_named(residues[2], "C"), _atom_named(residues[3], "N"))
    return topology


def _topology_to_molecule_mapping(topology, molecule):
    topology_graph = nx.Graph()
    for atom in topology.atoms():
        topology_graph.add_node(atom.index, atomic_number=atom.element.atomic_number)
    for bond in topology.bonds():
        topology_graph.add_edge(bond.atom1.index, bond.atom2.index)

    molecule_graph = nx.Graph()
    for atom in molecule.atoms:
        molecule_graph.add_node(atom.molecule_atom_index, atomic_number=atom.atomic_number)
    for bond in molecule.bonds:
        molecule_graph.add_edge(bond.atom1_index, bond.atom2_index)

    matcher = nx.algorithms.isomorphism.GraphMatcher(
        topology_graph,
        molecule_graph,
        node_match=lambda left, right: left["atomic_number"] == right["atomic_number"],
    )
    try:
        mapping = next(matcher.isomorphisms_iter())
    except StopIteration as exc:
        raise ValueError("Amber topology does not match the SPICE molecular graph") from exc
    return np.asarray([mapping[index] for index in range(len(mapping))], dtype=int)


def create_system(forcefield, spice_key, molecule, xyz_angstrom):
    """Create an unconstrained ff14SB system and Amber-ordered positions."""
    atomic_numbers = np.asarray([atom.atomic_number for atom in molecule.atoms])
    topology = _build_topology(spice_key, forcefield)
    mapping = _topology_to_molecule_mapping(topology, molecule)
    system = forcefield.createSystem(
        topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    positions_nm = np.asarray(xyz_angstrom, dtype=float)[mapping] * 0.1
    return system, positions_nm, atomic_numbers, mapping


def to_canonical_order(amber_positions, topology_to_canonical):
    canonical = np.empty_like(amber_positions)
    canonical[topology_to_canonical] = amber_positions
    return canonical


def metadata_matches(path):
    try:
        return json.loads(Path(path).read_text()) == FORCEFIELD_METADATA
    except (OSError, json.JSONDecodeError):
        return False


def write_metadata(path):
    with open(path, "w") as fout:
        json.dump(FORCEFIELD_METADATA, fout, indent=2, sort_keys=True)
        fout.write("\n")
