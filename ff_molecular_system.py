"""
OpenMM force-field molecular system for energy and force calculations.

Each dataset ships a pre-parameterized, serialized OpenMM ``System`` per
molecule under ``inputs/<dataset>/openmm/``. The force field is baked into
that XML at preparation time and is *not* selectable here:

- ``test`` / ``test_mm``            OpenFF ``openff_unconstrained-2.3.0.offxml``
- ``dipeptides`` / ``dipeptides_mm`` Amber ``amber14-all.xml`` (ff14SB proteins)

Atom order
----------
The OpenFF systems are built directly from the mapped SMILES, so their particle
order is the XYZ (canonical) order. The Amber systems are built from an Amber
``Topology``, whose particle order differs; ``<mol>_topology_to_canonical.npy``
carries the permutation. This class runs the optimizer in the **System's** atom
order -- matching the production FF scorer -- and exposes
:meth:`to_canonical_order` to map a geometry back for XYZ output.

Units match the other MolecularSystem implementations:
energy in kJ/mol, forces in kJ/(mol*nm), positions in nm.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import openmm
from openmm import app as omm_app
from openmm import unit as omm_unit

from utils import parse_xyz, read_xyz_charge


DEFAULT_PLATFORM = os.environ.get("OPENMM_PLATFORM", "Reference")
CHARGE_TOLERANCE = 1e-6


def integer_charge_from_openmm(system, tolerance: float = CHARGE_TOLERANCE) -> int:
    """Return the integer net charge encoded by an OpenMM NonbondedForce."""
    nonbonded_forces = [
        force
        for force in system.getForces()
        if isinstance(force, openmm.NonbondedForce)
    ]
    if len(nonbonded_forces) != 1:
        raise ValueError(
            f"Expected exactly one OpenMM NonbondedForce, found {len(nonbonded_forces)}"
        )

    nonbonded = nonbonded_forces[0]
    if nonbonded.getNumParticles() != system.getNumParticles():
        raise ValueError(
            "OpenMM NonbondedForce particle count does not match the system: "
            f"{nonbonded.getNumParticles()} != {system.getNumParticles()}"
        )

    total_charge = sum(
        nonbonded.getParticleParameters(index)[0].value_in_unit(
            omm_unit.elementary_charge
        )
        for index in range(nonbonded.getNumParticles())
    )
    integer_charge = round(total_charge)
    if abs(total_charge - integer_charge) > tolerance:
        raise ValueError(
            "OpenMM particle charges do not sum to an integer molecular charge: "
            f"{total_charge:.12g} e"
        )
    return int(integer_charge)


def atom_order_mismatches(system, numbers) -> list[int]:
    """Indices where the System's particle masses disagree with ``numbers``.

    The OpenMM System carries a mass per particle, so comparing masses element
    by element is an exact, order-sensitive check: any permutation that puts a
    carbon where the System expects a hydrogen shows up immediately. This
    replaces the covalent-graph heuristic used elsewhere in the project, which
    both false-positives on strained starting conformers and cannot see a
    permutation that is applied consistently but in the wrong direction.
    """
    z = np.asarray(numbers, dtype=int)
    bad: list[int] = []
    for index, atomic_number in enumerate(z):
        expected = omm_app.Element.getByAtomicNumber(int(atomic_number)).mass
        expected_da = expected.value_in_unit(omm_unit.dalton)
        actual_da = system.getParticleMass(index).value_in_unit(omm_unit.dalton)
        # Virtual sites and massless particles are not present in these systems;
        # a half-dalton window is far tighter than the gap between any two
        # elements here (H 1.008, C 12.011, N 14.007, O 15.999, ...).
        if abs(actual_da - expected_da) > 0.5:
            bad.append(index)
    return bad


class FFMolecularSystem:
    """
    OpenMM-based molecular system for energy and force calculations.

    Args:
        xyz_path: Path to a charge-tagged XYZ file. Coordinates are read in
            Angstrom and converted to nm; the molecular charge is read from an
            exact ``charge=<integer>`` declaration on the second line.
        system_xml_path: Path to the serialized OpenMM System for this molecule.
        mapping_path: Optional ``*_topology_to_canonical.npy`` permutation. When
            given, ``canonical[mapping] == system_order``; when omitted the
            System is assumed to already use the XYZ atom order.
        platform: OpenMM platform name. Defaults to ``Reference``, matching the
            production FF scorer -- do not change it for benchmark runs.
        check_atom_order: Verify the XYZ elements against the System's
            per-particle masses, so a missing or wrongly-directed permutation is
            caught before any energy is computed.
    """

    def __init__(
        self,
        xyz_path: str,
        system_xml_path: str,
        mapping_path: str | None = None,
        platform: str = DEFAULT_PLATFORM,
        check_atom_order: bool = True,
    ):
        self._charge = read_xyz_charge(xyz_path)
        canonical_numbers, canonical_positions = parse_xyz(xyz_path)
        n_atoms = len(canonical_numbers)

        if mapping_path is None:
            self._mapping = None
            numbers = canonical_numbers
            positions = canonical_positions
        else:
            mapping = np.asarray(np.load(mapping_path), dtype=int)
            if mapping.shape != (n_atoms,):
                raise ValueError(
                    f"{mapping_path}: mapping has shape {mapping.shape}, "
                    f"expected {(n_atoms,)}"
                )
            if not np.array_equal(np.sort(mapping), np.arange(n_atoms)):
                raise ValueError(f"{mapping_path}: mapping is not a permutation")
            self._mapping = mapping
            numbers = canonical_numbers[mapping]
            positions = canonical_positions[mapping]

        with open(system_xml_path) as fh:
            system = openmm.XmlSerializer.deserialize(fh.read())

        if system.getNumParticles() != n_atoms:
            raise ValueError(
                f"{system_xml_path} has {system.getNumParticles()} particles, "
                f"but {xyz_path} has {n_atoms} atoms"
            )

        system_charge = integer_charge_from_openmm(system)
        if system_charge != self._charge:
            raise ValueError(
                f"charge mismatch: {xyz_path} declares {self._charge}, "
                f"{system_xml_path} encodes {system_charge}"
            )

        if check_atom_order:
            bad = atom_order_mismatches(system, numbers)
            if bad:
                raise ValueError(
                    f"{xyz_path}: {len(bad)}/{n_atoms} atoms have a particle mass in "
                    f"{system_xml_path} that does not match their element "
                    f"(first at index {bad[0]}). The XYZ and the OpenMM System are in "
                    "different atom orders"
                    + (
                        f"; check {mapping_path}."
                        if mapping_path is not None
                        else " and no *_topology_to_canonical.npy mapping was supplied."
                    )
                )

        self._atomic_numbers = numbers
        self._canonical_atomic_numbers = canonical_numbers
        self._initial_positions = positions
        self.platform_name = platform

        integrator = openmm.VerletIntegrator(0.001)
        self._context = openmm.Context(
            system, integrator, openmm.Platform.getPlatformByName(platform)
        )

    @property
    def atomic_numbers(self) -> np.ndarray:
        """Atomic numbers in the OpenMM System's atom order."""
        return self._atomic_numbers

    @property
    def canonical_atomic_numbers(self) -> np.ndarray:
        """Atomic numbers in the XYZ (canonical) atom order."""
        return self._canonical_atomic_numbers

    @property
    def initial_positions(self) -> np.ndarray:
        """Starting geometry (nm) in the OpenMM System's atom order."""
        return self._initial_positions

    @property
    def charge(self) -> int:
        return self._charge

    @property
    def mapping(self) -> np.ndarray | None:
        """``canonical[mapping] == system_order``, or None for identity."""
        return self._mapping

    def to_canonical_order(self, positions) -> np.ndarray:
        """Map a System-ordered geometry back to the XYZ (canonical) order."""
        positions = np.asarray(positions, dtype=float)
        if self._mapping is None:
            return positions
        canonical = np.empty_like(positions)
        canonical[self._mapping] = positions
        return canonical

    def compute(self, positions, **kwargs) -> tuple[float, np.ndarray]:
        """
        Compute energy and forces with OpenMM.

        Args:
            positions: array-like (N, 3) in nm, in the System's atom order.

        Returns:
            (energy, forces): energy in kJ/mol, forces in kJ/(mol*nm).
        """
        del kwargs
        positions_arr = np.asarray(positions, dtype=float)
        if positions_arr.shape != self._initial_positions.shape:
            raise ValueError(
                f"position shape {positions_arr.shape} does not match "
                f"{self._initial_positions.shape}"
            )

        self._context.setPositions(positions_arr)
        state = self._context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(omm_unit.kilojoule_per_mole)
        forces = state.getForces(asNumpy=True).value_in_unit(
            omm_unit.kilojoule_per_mole / omm_unit.nanometer
        )
        energy = float(energy)
        forces = np.array(forces, dtype=float)
        if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
            raise RuntimeError("OpenMM produced non-finite energy or forces")
        return energy, forces


def resolve_assets(input_dir, mol_id: str) -> dict:
    """Locate the OpenMM assets for one input molecule.

    Assets live in ``<input_dir>/openmm/``. Initial-geometry inputs use the XYZ
    stem directly. Relaxed ``*_mm.xyz`` inputs reuse the same molecular system
    under its base stem, so ``inputs/test_mm/103147721_22_mm.xyz`` pairs with
    ``inputs/test_mm/openmm/103147721_22_system.xml``. Amber datasets also use
    the corresponding ``*_topology_to_canonical.npy`` mapping.
    """
    input_dir = Path(input_dir)
    asset_id = mol_id
    if input_dir.name.endswith("_mm") and mol_id.endswith("_mm"):
        asset_id = mol_id[: -len("_mm")]

    openmm_dir = input_dir / "openmm"
    system_xml = openmm_dir / f"{asset_id}_system.xml"
    if not system_xml.is_file():
        raise FileNotFoundError(f"missing OpenMM system: {system_xml}")
    mapping = openmm_dir / f"{asset_id}_topology_to_canonical.npy"
    return {
        "system_xml_path": str(system_xml),
        "mapping_path": str(mapping) if mapping.is_file() else None,
    }


# Alias so callers can do: from ff_molecular_system import MolecularSystem
MolecularSystem = FFMolecularSystem
