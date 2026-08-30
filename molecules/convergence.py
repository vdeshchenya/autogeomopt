from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from molecules.utils import BOHR_PER_NM, FORCE_CONV, HARTREE_TO_KJ, ANGSTROM_TO_NM

# ── GeomeTRIC-style thresholds ─────────────────────────────
# https://geometric.readthedocs.io/en/latest/how-it-works.html#equation-rmsd

GAU_TOL_E = 1.0e-6  # Eh
GAU_TOL_RMS_G = 3.0e-4  # Eh/Bohr
GAU_TOL_MAX_G = 4.5e-4  # Eh/Bohr
GAU_TOL_RMS_D = 1.2e-3 * ANGSTROM_TO_NM * BOHR_PER_NM  # A -> bohr
GAU_TOL_MAX_D = 1.8e-3 * ANGSTROM_TO_NM * BOHR_PER_NM  # A -> bohr

OPENMM_TOL_RMSF = 10.0  # kJ/mol/nm

# some code from geomeTRIC
def build_correlation(x, y):
    """
    Build the 3x3 correlation matrix given by the sum over all atoms k:
    xk_i * yk_j
    
    Parameters
    ----------
    x : numpy.ndarray
        Trial coordinates, dimensionality (number of atoms) x 3
    y : numpy.ndarray
        Target coordinates, dimensionalty must match trial coordinates

    Returns
    -------
    numpy.ndarray
        3x3 correlation matrix

    """
    if not (x.ndim == 2 and y.ndim == 2 and x.shape[1] == 3 and y.shape[1] == 3 and x.shape[0] == y.shape[0]):
        raise ValueError("Input dimensions not (any_same_value, 3): x ({}), y ({})".format(x.shape, y.shape))
    xmat = x.T
    ymat = y.T
    return np.dot(xmat, ymat.T)

def build_F(x, y, r=np.array([0.0, 0.0, 0.0, 0.0])):
    """
    Build the 4x4 F-matrix used in constructing the rotation quaternion
    given by Equation 10 of Reference 1
    
    Parameters
    ----------
    x : numpy.ndarray
        Trial coordinates, dimensionality (number of atoms) x 3
    y : numpy.ndarray
        Target coordinates, dimensionalty must match trial coordinates
    r : numpy.ndarray
        Regularization, introduces a term in the quadratic form that drives the solution
        toward the direction of r.  Intended to lift degeneracies in the case of linear molecules.
    """
    R = build_correlation(x, y)
    F = np.zeros((4,4),dtype=float)
    R11 = R[0,0]
    R12 = R[0,1]
    R13 = R[0,2]
    R21 = R[1,0]
    R22 = R[1,1]
    R23 = R[1,2]
    R31 = R[2,0]
    R32 = R[2,1]
    R33 = R[2,2]
    F[0,0] = R11 + R22 + R33
    F[0,1] = R23 - R32
    F[0,2] = R31 - R13
    F[0,3] = R12 - R21
    F[1,0] = R23 - R32
    F[1,1] = R11 - R22 - R33
    F[1,2] = R12 + R21
    F[1,3] = R13 + R31
    F[2,0] = R31 - R13
    F[2,1] = R12 + R21
    F[2,2] = R22 - R33 - R11
    F[2,3] = R23 + R32
    F[3,0] = R12 - R21
    F[3,1] = R13 + R31
    F[3,2] = R23 + R32
    F[3,3] = R33 - R22 - R11
    for i in range(4):
        F[i,i] += r[i]
    return F

def al(p):
    """
    Given a quaternion p, return the 4x4 matrix A_L(p)
    which when multiplied with a column vector q gives
    the quaternion product pq.
    
    Parameters
    ----------
    p : numpy.ndarray
        4 elements, represents quaternion
    
    Returns
    -------
    numpy.ndarray
        4x4 matrix describing action of quaternion multiplication

    """
    # Given a quaternion p, return the 4x4 matrix A_L(p)
    # which when multiplied with a column vector q gives
    # the quaternion product pq.
    return np.array([[ p[0], -p[1], -p[2], -p[3]],
                     [ p[1],  p[0], -p[3],  p[2]],
                     [ p[2],  p[3],  p[0], -p[1]],
                     [ p[3], -p[2],  p[1],  p[0]]])
     
def ar(p):
    """
    Given a quaternion p, return the 4x4 matrix A_R(p)
    which when multiplied with a column vector q gives
    the quaternion product qp.
    
    Parameters
    ----------
    p : numpy.ndarray
        4 elements, represents quaternion
    
    Returns
    -------
    numpy.ndarray
        4x4 matrix describing action of quaternion multiplication

    """
    return np.array([[ p[0], -p[1], -p[2], -p[3]],
                     [ p[1],  p[0],  p[3], -p[2]],
                     [ p[2], -p[3],  p[0],  p[1]],
                     [ p[3],  p[2], -p[1],  p[0]]])

def conj(q):
    """
    Given a quaternion p, return its conjugate, simply the second
    through fourth elements changed in sign.
    
    Parameters
    ----------
    q : numpy.ndarray
        4 elements, represents quaternion
    
    Returns
    -------
    numpy.ndarray
        New array representing conjugate of q
    """
    assert q.ndim == 1
    assert q.shape[0] == 4
    qc = np.zeros_like(q)
    qc[0] =  q[0]
    qc[1] = -q[1]
    qc[2] = -q[2]
    qc[3] = -q[3]
    return qc

def sorted_eigh(mat, asc=False):
    """ 
    Return eigenvalues and eigenvectors of a symmetric matrix 
    in descending order and associated eigenvectors. 

    This is just a convenience function to get eigenvectors
    in descending or ascending order as desired.
    """
    L, Q = np.linalg.eigh(mat)
    if asc:
        idx = L.argsort()
    else:
        idx = L.argsort()[::-1]   
    L = L[idx]
    Q = Q[:,idx]
    return L, Q

def get_quat(x, y, eig=False, r=np.array([0.0, 0.0, 0.0, 0.0])):
    """
    Calculate the quaternion that rotates x into maximal coincidence with y
    to minimize the RMSD, following the algorithm in Reference 1.
    
    Parameters
    ----------
    x : numpy.ndarray
        Trial coordinates, dimensionality (number of atoms) x 3
    y : numpy.ndarray
        Target coordinates, dimensionalty must match trial coordinates

    Returns
    -------
    numpy.ndarray
        4-element array representing quaternion
    """
    x = x - np.mean(x,axis=0)
    y = y - np.mean(y,axis=0)
    L, Q = sorted_eigh(build_F(x, y, r=r))
    q = Q[:,0]
    # Standardize the orientation somewhat
    if q[0] < 0:
        q *= -1
    if eig:
        return q, L[0]
    else:
        return q

def form_rot(q):
    """
    Given a quaternion p, form a rotation matrix from it.
    
    Parameters
    ----------
    q : numpy.ndarray
        4 elements, represents quaternion
    
    Returns
    -------
    numpy.array
        3x3 rotation matrix
    """
    qc = conj(q)
    R4 = np.dot(al(q),ar(qc))
    return R4[1:, 1:]

def get_rot(x, y, r=np.array([0.0, 0.0, 0.0, 0.0])):
    """
    Calculate the rotation matrix that brings x into maximal coincidence with y
    to minimize the RMSD, following the algorithm in Reference 1.  Mainly
    used to check the correctness of the quaternion.
    
    Parameters
    ----------
    x : numpy.ndarray
        Trial coordinates, dimensionality (number of atoms) x 3
    y : numpy.ndarray
        Target coordinates, dimensionalty must match trial coordinates

    Returns
    -------
    numpy.array
        3x3 rotation matrix

    """
    x = x - np.mean(x,axis=0)
    y = y - np.mean(y,axis=0)
    q = get_quat(x, y, r=r)
    U = form_rot(q)
    return U
# 

@dataclass
class ConvergenceState:
    criterion: str
    position_norm: float
    prev_pos: np.ndarray | None = None
    prev_energy: float | None = None
    converged: bool = False


def init_convergence_state(criterion: str, initial_pos: np.ndarray) -> ConvergenceState:
    pos = np.asarray(initial_pos, dtype=float)
    position_norm = float(max(1.0, np.sqrt(3 * np.square(pos).mean())))
    return ConvergenceState(criterion=criterion, position_norm=position_norm)


def _calc_displacement_bohr(
    Xnew: np.ndarray, Xold: np.ndarray, align: bool = True
) -> tuple[float, float]:
    centroid_old = np.mean(Xold, axis=0)
    centroid_new = np.mean(Xnew, axis=0)
    P = Xold - centroid_old
    Q = Xnew - centroid_new

    if align:
        U = get_rot(Q, P)
        Xrot = np.dot(U, Q.T).T
        displacement = np.sqrt(np.sum(((Xrot - P)**2), axis=1))
    else:
        displacement = np.sqrt(np.sum(((Q - P)**2), axis=1))
    return float(np.max(displacement)), float(np.sqrt(np.mean(displacement**2)))

def update_geometric_convergence(
    state: ConvergenceState,
    pos: np.ndarray,
    energy: float,
    forces: np.ndarray,
) -> bool:
    pos_arr = np.asarray(pos, dtype=float).copy()
    forces_arr = np.asarray(forces, dtype=float) / FORCE_CONV  # (N, 3) in Eh/Bohr

    atom_force_norms = np.sqrt(np.sum(forces_arr ** 2, axis=1))
    g_max_eh = float(np.max(atom_force_norms))
    g_rms_eh = float(np.sqrt(np.mean(atom_force_norms ** 2)))

    if state.prev_pos is not None:
        pos_bohr_new = pos_arr * BOHR_PER_NM
        pos_bohr_old = state.prev_pos * BOHR_PER_NM
        d_max_bohr, d_rms_bohr = _calc_displacement_bohr(pos_bohr_new, pos_bohr_old)
    else:
        d_max_bohr = float("inf")
        d_rms_bohr = float("inf")

    state.converged = False
    if state.prev_energy is not None:
        state.converged = (
            abs(energy - state.prev_energy) / HARTREE_TO_KJ < GAU_TOL_E
            and g_max_eh < GAU_TOL_MAX_G
            and g_rms_eh < GAU_TOL_RMS_G
            and d_max_bohr < GAU_TOL_MAX_D
            and d_rms_bohr < GAU_TOL_RMS_D
        )

    state.prev_pos = pos_arr
    state.prev_energy = float(energy)
    return state.converged


def update_openmm_convergence(
    state: ConvergenceState,
    pos: np.ndarray,
    energy: float,
    forces: np.ndarray,
) -> bool:
    del energy
    pos_arr = np.asarray(pos, dtype=float)
    forces_arr = np.asarray(forces, dtype=float)
    state.converged = (
        np.linalg.norm(forces_arr) / max(1.0, np.linalg.norm(pos_arr))
        < OPENMM_TOL_RMSF / state.position_norm
    )
    return state.converged


def update_convergence_state(
    state: ConvergenceState,
    pos: np.ndarray,
    energy: float,
    forces: np.ndarray,
) -> bool:
    if state.criterion == "geometric":
        return update_geometric_convergence(state, pos, energy, forces)
    if state.criterion == "openmm":
        return update_openmm_convergence(state, pos, energy, forces)
    raise ValueError(f"Invalid convergence criterion: {state.criterion}")


def is_converged(state: ConvergenceState) -> bool:
    return state.converged
