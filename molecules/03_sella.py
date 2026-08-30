from __future__ import annotations

import os

for _var, _val in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("BLIS_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("OMP_THREAD_LIMIT", "1"),
    ("OMP_WAIT_POLICY", "PASSIVE"),
    ("OMP_DYNAMIC", "FALSE"),
    ("MKL_DYNAMIC", "FALSE"),
    ("GOMP_SPINCOUNT", "0"),
    ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"),
):
    os.environ.setdefault(_var, _val)

import concurrent.futures as cf
import ctypes
import json
import multiprocessing as mp
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from convergence import init_convergence_state, update_convergence_state
from utils import ATOM_ENERGIES_KJ, HARTREE_TO_KJ, MAX_FORCE_CALLS
from xtb_molecular_system import XTBMolecularSystem
from sella_wrapper import minimize_func
from provenance import write_baseline_metadata

MOLECULES_DIR = "./"
OUTPUT_JSON = "baseline_XTB.json"

N_WORKERS = 46


def _formation_hartree(energy_kj: float, atomic_numbers: np.ndarray) -> float:
    ref_kj = float(sum(ATOM_ENERGIES_KJ[int(z)] for z in atomic_numbers))
    return (float(energy_kj) - ref_kj) / HARTREE_TO_KJ


def run_one(xyz_path: str) -> dict:
    system = XTBMolecularSystem(xyz_path, method="GFN2-xTB", num_threads=1)
    atomic_numbers = system.atomic_numbers
    initial_pos = system.initial_positions.copy()

    state = init_convergence_state("geometric", initial_pos)
    energies_kj: list[float] = []
    ever_converged = False
    force_calls = 0

    def calc(pos):
        nonlocal force_calls, ever_converged
        if force_calls >= MAX_FORCE_CALLS:
            raise RuntimeError("Sella exceeded the force-call budget")
        pos_arr = np.asarray(pos, dtype=float)
        energy, forces = system.compute(pos_arr)
        force_calls += 1
        if not np.isfinite(energy) or not np.all(np.isfinite(forces)):
            raise RuntimeError("xTB returned non-finite energy or forces")
        energies_kj.append(float(energy))

        if update_convergence_state(state, pos_arr, energy, forces):
            ever_converged = True
        return energy, forces

    def check_converged() -> bool:
        return ever_converged

    _, wrapper_force_calls = minimize_func(
        initial_pos,
        atomic_numbers,
        calc,
        max_force_calls=MAX_FORCE_CALLS,
        converged=check_converged,
    )
    if wrapper_force_calls != force_calls:
        raise RuntimeError(
            "Sella force-call accounting mismatch: "
            f"wrapper={wrapper_force_calls}, callback={force_calls}"
        )

    if not energies_kj:
        raise RuntimeError("Sella made zero force calls")

    energies_hartree = [_formation_hartree(e, atomic_numbers) for e in energies_kj]

    return {
        "n_atoms": int(len(atomic_numbers)),
        "initial_energy": energies_hartree[0],
        "converged": ever_converged,
        "force_calls": force_calls,
        "final_energy": energies_hartree[-1],
    }


def _cap_in_process_threads() -> None:
    _RTLD_NOLOAD = 0x00004
    loaded: dict[str, list[str]] = {"gomp": [], "openblas": [], "mkl": []}
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                parts = line.strip().split()
                if not parts or not parts[-1].startswith("/"):
                    continue
                p = parts[-1]
                if "libgomp" in p or "libomp" in p:
                    if p not in loaded["gomp"]:
                        loaded["gomp"].append(p)
                elif "libopenblas" in p:
                    if p not in loaded["openblas"]:
                        loaded["openblas"].append(p)
                elif "libmkl" in p:
                    if p not in loaded["mkl"]:
                        loaded["mkl"].append(p)
    except OSError:
        return

    for path in loaded["gomp"]:
        try:
            ctypes.CDLL(path, mode=_RTLD_NOLOAD).omp_set_num_threads(1)
        except (OSError, AttributeError):
            pass
    for path in loaded["openblas"]:
        try:
            ctypes.CDLL(path, mode=_RTLD_NOLOAD).openblas_set_num_threads(1)
        except (OSError, AttributeError):
            pass
    for path in loaded["mkl"]:
        try:
            ctypes.CDLL(path, mode=_RTLD_NOLOAD).mkl_set_num_threads(
                ctypes.byref(ctypes.c_int(1))
            )
        except (OSError, AttributeError):
            pass

    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(1)
    except Exception:
        pass


def _worker_init(counter, lock) -> None:
    _cap_in_process_threads()
    if hasattr(os, "sched_setaffinity"):
        try:
            allowed = sorted(os.sched_getaffinity(0))
        except OSError:
            allowed = list(range(os.cpu_count() or 1))
        if allowed:
            with lock:
                idx = counter.value
                counter.value = idx + 1
            cpu = allowed[idx % len(allowed)]
            try:
                os.sched_setaffinity(0, {cpu})
            except OSError:
                pass


def _worker(job: tuple[str, str]) -> tuple[str, dict | None, str | None]:
    mol_id, xyz_path = job
    if not os.path.isfile(xyz_path):
        return mol_id, None, f"missing xyz {xyz_path}"
    try:
        return mol_id, run_one(xyz_path), None
    except Exception:
        return mol_id, None, traceback.format_exc()


def main():
    xyz_dir = os.path.join(MOLECULES_DIR, "xyz")

    baselines = {}

    jobs = [
        (filename.removesuffix("_mm.xyz"), os.path.join(xyz_dir, filename))
        for filename in sorted(os.listdir(xyz_dir))
        if filename[0].isdigit() and filename.endswith("_mm.xyz")
    ]
    total = len(jobs)
    if not jobs:
        raise RuntimeError(f"No numeric *_mm.xyz files found in {xyz_dir}")

    print(f"Starting {total} optimizations with {N_WORKERS} workers ...", flush=True)

    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    lock = ctx.Lock()
    failures: list[tuple[str, str]] = []
    with cf.ProcessPoolExecutor(
        max_workers=min(N_WORKERS, total),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(counter, lock),
    ) as pool:
        futures = {pool.submit(_worker, job): job[0] for job in jobs}
        for fut in cf.as_completed(futures):
            mol_id_r, res, err = fut.result()
            if err:
                print(f"SKIPPING {mol_id_r}:\n{err}", flush=True)
                failures.append((mol_id_r, err))
            elif res is None:
                err = "worker returned no result"
                print(f"SKIPPING {mol_id_r}: {err}", flush=True)
                failures.append((mol_id_r, err))
            else:
                baselines[mol_id_r] = res

    if not baselines:
        raise RuntimeError(
            f"All {total} baseline optimizations failed; no output was written"
        )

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
        input_paths=[xyz_path for _, xyz_path in jobs],
        code_paths=[
            __file__,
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
            "max_force_calls": MAX_FORCE_CALLS,
        },
    )

    print(f"Saved baselines for {len(baselines)} molecules -> {output_path}")
    print(f"Saved provenance -> {metadata_path}")
    if failures:
        failed_ids = ", ".join(mol_id for mol_id, _ in failures)
        print(
            f"Skipped {len(failures)}/{total} failed molecules: {failed_ids}",
            flush=True,
        )


if __name__ == "__main__":
    main()
