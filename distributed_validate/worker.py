from __future__ import annotations

import argparse
import ctypes
import importlib
import logging
import math
import multiprocessing as mp
import operator
import os
import queue
import signal
import sys
import time
import traceback
from datetime import datetime

# Cap in-process threading libraries BEFORE numpy/openmm pull libgomp /
# openblas / MKL into the address space. Pool sizes and the wait policy
# are baked in at library load time; once loaded, OMP_NUM_THREADS env
# changes are ignored and only a runtime ctypes hack can resize them.
# OMP_WAIT_POLICY=PASSIVE / GOMP_SPINCOUNT=0 prevent idle OpenMP threads
# from busy-waiting and burning CPU.
for _var, _val in (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OMP_WAIT_POLICY", "PASSIVE"),
    ("OMP_DYNAMIC", "FALSE"),
    ("MKL_DYNAMIC", "FALSE"),
    ("GOMP_SPINCOUNT", "0"),
):
    os.environ.setdefault(_var, _val)

# Force JAX to enable x64. Algorithms in algo.py request float64 explicitly
# (e.g. jnp.asarray(..., dtype=np.float64)); without this JAX silently
# downcasts to float32, which corrupts the optimizer's numerics.
# Set unconditionally (overwriting any user value) so workers always run
# in the float64 regime regardless of the launching shell.
os.environ["JAX_ENABLE_X64"] = "1"

import numpy as np

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

from convergence import init_convergence_state, is_converged, update_convergence_state
from distributed_validate.optimizer import (
    describe_optimizer_spec,
    load_minimize_func,
    optimizer_cache_key,
)
from distributed_validate.protocol import (
    load_next_optimization_task,
    store_optimization_result,
)


def str_to_bool(value):
    if value.lower() in ("true", "yes", "1"):
        return True
    elif value.lower() in ("false", "no", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected (true/false).")


def setup_logging(component_name, verbose=False, log_dir="logs", log_file=None):
    """Configure logging with file handler."""
    logger = logging.getLogger(component_name)
    logger.handlers = []
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if log_file is None:
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"{component_name}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)
    return logger


def get_time():
    return datetime.now().strftime("%H:%M:%S")


# Exact by definition (thermochemical calorie), so a literal here carries no
# rounding risk -- unlike a derived constant. Deliberately NOT added to utils.py:
# that file is taken verbatim from sella-baseline and its sha256 is recorded in
# molecules/*.meta.json, so editing it would invalidate the baseline provenance.
KCAL_TO_KJ = 4.184

logger = logging.getLogger("validate_worker")
_SYSTEM_CACHE: dict[tuple[str, str, str, int], object] = {}
_OPTIMIZER_CACHE: dict[tuple[str, str | None, str, bool], object] = {}
DEFAULT_TASK_TIMEOUT_SECONDS = 2100.0
DEFAULT_MAX_TASK_RSS_GB = 32.0
DEFAULT_GUARD_POLL_SECONDS = 1.0
DEFAULT_KILL_GRACE_SECONDS = 5.0


def _backend_module_name(mode: str) -> str:
    if mode == "xtb":
        return "xtb_molecular_system"
    if mode == "ff":
        return "molecular_system"
    raise ValueError(f"Invalid mode: {mode}")


def _build_system(mode: str, baseline: dict, num_threads: int):
    module_name = _backend_module_name(mode)
    module = importlib.import_module(module_name)
    if mode == "xtb":
        return module.MolecularSystem(baseline["xyz_path"], num_threads=num_threads)
    return module.MolecularSystem(baseline["system_xml_path"])


def _get_system(mode: str, baseline: dict, num_threads: int):
    cache_key = (mode, baseline["xyz_path"], int(num_threads))
    system = _SYSTEM_CACHE.get(cache_key)
    if system is None:
        system = _build_system(mode, baseline, num_threads)
        _SYSTEM_CACHE[cache_key] = system
    return system


def _cap_in_process_threads(num_threads: int) -> None:
    """Resize libgomp / openblas / MKL thread pools loaded in this process.

    OMP_NUM_THREADS only takes effect at library *load* time. Once
    libgomp is mapped (e.g. by openmm or numpy via openblas), env var
    changes are ignored — we have to call the runtime APIs via ctypes
    on the already-loaded handles. /proc/self/maps tells us which paths
    are loaded; RTLD_NOLOAD reuses the existing handles instead of
    re-dlopen'ing fresh copies.
    """
    num_threads = max(1, int(num_threads))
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
        return  # /proc not available (e.g., macOS); env vars at load are all we get

    for path in loaded["gomp"]:
        try:
            lib = ctypes.CDLL(path, mode=_RTLD_NOLOAD)
            lib.omp_set_num_threads(num_threads)
        except (OSError, AttributeError):
            pass

    for path in loaded["openblas"]:
        try:
            lib = ctypes.CDLL(path, mode=_RTLD_NOLOAD)
            lib.openblas_set_num_threads(num_threads)
        except (OSError, AttributeError):
            pass

    for path in loaded["mkl"]:
        try:
            lib = ctypes.CDLL(path, mode=_RTLD_NOLOAD)
            lib.mkl_set_num_threads(ctypes.byref(ctypes.c_int(num_threads)))
        except (OSError, AttributeError):
            pass


def _preflight_backend_import(mode: str) -> None:
    module_name = _backend_module_name(mode)
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import backend module {module_name!r} for mode {mode!r} "
            f"with interpreter {sys.executable}: {exc}"
        ) from exc
    if mode == "xtb":
        try:
            module._resolve_xtb_binary()
        except Exception as exc:
            raise RuntimeError(
                f"xtb binary not available for mode {mode!r}: {exc}"
            ) from exc


def _get_minimize_func(optimizer_spec: dict) -> object:
    cache_key = optimizer_cache_key(optimizer_spec)
    minimize_func = _OPTIMIZER_CACHE.get(cache_key)
    if minimize_func is None:
        minimize_func = load_minimize_func(optimizer_spec)
        _OPTIMIZER_CACHE[cache_key] = minimize_func
    return minimize_func


def _run_optimization_task(task: dict) -> dict:
    mode = task["mode"]
    mol_name = task["mol_name"]
    baseline = task["baseline"]
    max_steps = int(task["max_steps"])
    optimizer_spec = task["optimizer_spec"]
    num_threads = int(task.get("num_threads", 1))

    system = _get_system(mode=mode, baseline=baseline, num_threads=num_threads)
    # Building the system (esp. openmm in FF mode) may dlopen new
    # threading libs; cap them now before any compute runs.
    _cap_in_process_threads(num_threads)
    minimize_func = _get_minimize_func(optimizer_spec)

    if mode == "xtb":
        atomic_numbers = system.atomic_numbers
        conf_pos = system.initial_positions
    else:
        from utils import parse_xyz
        atomic_numbers, conf_pos = parse_xyz(baseline["xyz_path"])

    initial_energy = system.compute(conf_pos)[0]
    criterion = "geometric" if mode == "xtb" else "openmm"
    state = init_convergence_state(criterion, conf_pos)
    n_steps = 0
    last_calc_pos: np.ndarray | None = None
    last_calc_energy: float | None = None
    last_calc_converged: bool | None = None

    def calc(pos: np.ndarray, conv_check: bool = False):
        nonlocal n_steps, last_calc_pos, last_calc_energy, last_calc_converged
        if conv_check:
            return is_converged(state)

        if n_steps >= max_steps:
            raise RuntimeError(
                f"Optimizer exceeded budget of {max_steps} force calls"
            )
        n_steps += 1
        pos_arr = np.asarray(pos, dtype=float).copy()
        energy, forces = system.compute(pos_arr)
        update_convergence_state(state, pos_arr, energy, forces)
        last_calc_pos = pos_arr
        last_calc_energy = float(energy)
        last_calc_converged = bool(is_converged(state))
        return energy, forces

    def converged_from_calc(*_a, **_k):
        return is_converged(state)

    opt_pos, n_steps_func = minimize_func(
        conf_pos.copy(),
        atomic_numbers,
        calc,
        max_force_calls=max_steps,
        converged=converged_from_calc,
    )

    opt_pos_arr = np.asarray(opt_pos, dtype=float)
    if opt_pos_arr.ndim != 2 or opt_pos_arr.shape != conf_pos.shape:
        raise ValueError("Wrong number of atoms or coordinates")
    if not np.all(np.isfinite(opt_pos_arr)):
        raise ValueError("Final positions are not finite")
    if last_calc_pos is None:
        raise RuntimeError(
            "returned_geometry_mismatch:no_successful_force_call"
        )
    if not np.array_equal(opt_pos_arr, last_calc_pos):
        raise RuntimeError(
            "returned_geometry_mismatch:last_evaluated_geometry_required"
        )

    if isinstance(n_steps_func, (bool, np.bool_)):
        raise RuntimeError(
            "force_call_count_mismatch:reported_count_is_not_an_integer"
        )
    try:
        reported_n_steps = operator.index(n_steps_func)
    except TypeError as exc:
        raise RuntimeError(
            "force_call_count_mismatch:reported_count_is_not_an_integer"
        ) from exc
    if reported_n_steps != n_steps:
        raise RuntimeError(
            "force_call_count_mismatch:"
            f"measured={n_steps}:reported={reported_n_steps}"
        )

    assert last_calc_energy is not None
    assert last_calc_converged is not None
    final_energy = last_calc_energy
    if not math.isfinite(final_energy):
        raise ValueError("Final energy is not finite")

    energy_improvement = initial_energy - final_energy
    baseline_improvement = baseline["improvement"]
    baseline_final_energy = initial_energy - baseline_improvement
    baseline_steps = baseline["n_steps"]

    rel_energy = energy_improvement / baseline_improvement
    energy_delta_kcal_mol = (final_energy - baseline_final_energy) / KCAL_TO_KJ
    rel_steps = n_steps / baseline_steps

    return {
        "result": {
            "mol_name": mol_name,
            "converged": last_calc_converged,
            "max_steps": max_steps,
            "n_steps": n_steps,
            "rel_energy": rel_energy,
            "energy_delta_kcal_mol": energy_delta_kcal_mol,
            "rel_steps": rel_steps,
        },
        "error": None,
    }


def _read_rss_bytes(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return 0
    return 0


def _pids_in_process_group(pgid: int) -> list[int]:
    proc_dir = "/proc"
    try:
        names = os.listdir(proc_dir)
    except OSError:
        return [pgid]

    pids: list[int] = []
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(os.path.join(proc_dir, name, "stat")) as fh:
                stat = fh.read()
            rest = stat.rsplit(") ", 1)[1].split()
            proc_pgrp = int(rest[2])
        except (OSError, ValueError, IndexError):
            continue
        if proc_pgrp == pgid:
            pids.append(pid)
    return pids or [pgid]


def _process_group_rss_bytes(pgid: int) -> int:
    return sum(_read_rss_bytes(pid) for pid in _pids_in_process_group(pgid))


def _gib(value: int | float) -> float:
    return float(value) / (1024 ** 3)


def _kill_task_process_group(proc: mp.Process, *, grace_seconds: float) -> None:
    if proc.pid is None:
        return

    pgid = proc.pid
    for sig, wait_seconds in (
        (signal.SIGTERM, max(0.0, grace_seconds)),
        (signal.SIGKILL, 1.0),
    ):
        if not proc.is_alive():
            return
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        except OSError:
            # Fall back to the direct child if it died before setsid() or if
            # process groups are unavailable on this platform.
            if sig == signal.SIGTERM:
                proc.terminate()
            else:
                proc.kill()
        proc.join(timeout=wait_seconds)


def _task_child_main(task: dict, result_queue: mp.Queue) -> None:
    try:
        os.setsid()
    except OSError:
        pass

    try:
        result = _run_optimization_task(task)
    except BaseException as exc:
        result = {
            "result": None,
            "error": str(exc),
            "worker_guard": {
                "kind": "child_exception",
                "traceback": traceback.format_exc(),
            },
        }
    result_queue.put(result)


def _run_optimization_task_guarded(
    task: dict,
    *,
    task_timeout_seconds: float,
    max_task_rss_bytes: int,
    guard_poll_seconds: float = DEFAULT_GUARD_POLL_SECONDS,
    kill_grace_seconds: float = DEFAULT_KILL_GRACE_SECONDS,
) -> dict:
    """Run one task in a killable child process with wall/RSS guards."""
    if task_timeout_seconds <= 0 and max_task_rss_bytes <= 0:
        return _run_optimization_task(task)

    start_time = time.monotonic()
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    result_queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_task_child_main, args=(task, result_queue))
    proc.start()

    max_seen_rss = 0
    kill_reason: str | None = None
    guard_poll_seconds = max(0.1, float(guard_poll_seconds))

    try:
        while proc.is_alive():
            elapsed = time.monotonic() - start_time

            if max_task_rss_bytes > 0 and proc.pid is not None:
                rss = _process_group_rss_bytes(proc.pid)
                max_seen_rss = max(max_seen_rss, rss)
                if rss > max_task_rss_bytes:
                    kill_reason = (
                        "worker_guard_rss: task exceeded RSS limit "
                        f"rss={_gib(rss):.2f}GiB limit={_gib(max_task_rss_bytes):.2f}GiB "
                        f"elapsed={elapsed:.1f}s"
                    )
                    break

            if task_timeout_seconds > 0 and elapsed > task_timeout_seconds:
                kill_reason = (
                    "worker_guard_timeout: task exceeded wall-clock limit "
                    f"elapsed={elapsed:.1f}s limit={task_timeout_seconds:.1f}s "
                    f"max_rss={_gib(max_seen_rss):.2f}GiB"
                )
                break

            time.sleep(guard_poll_seconds)

        if kill_reason is not None:
            _kill_task_process_group(proc, grace_seconds=kill_grace_seconds)
            proc.join(timeout=1.0)
            return {
                "result": None,
                "error": kill_reason,
                "worker_guard": {
                    "kind": kill_reason.split(":", 1)[0],
                    "elapsed_seconds": time.monotonic() - start_time,
                    "max_rss_bytes": max_seen_rss,
                    "max_task_rss_bytes": max_task_rss_bytes,
                    "task_timeout_seconds": task_timeout_seconds,
                },
            }

        proc.join(timeout=1.0)
        try:
            return result_queue.get_nowait()
        except queue.Empty:
            return {
                "result": None,
                "error": (
                    "worker_child_exit: child exited without returning a result "
                    f"exitcode={proc.exitcode} max_rss={_gib(max_seen_rss):.2f}GiB"
                ),
                "worker_guard": {
                    "kind": "worker_child_exit",
                    "exitcode": proc.exitcode,
                    "max_rss_bytes": max_seen_rss,
                },
            }
    finally:
        if proc.is_alive():
            _kill_task_process_group(proc, grace_seconds=kill_grace_seconds)
        result_queue.close()
        result_queue.join_thread()


def start_worker(
    redis_host: str,
    redis_port: int,
    supported_modes: list[str],
    num_threads: int = 1,
    poll_interval_seconds: float = 1.0,
    verbose: bool = False,
    log_dir: str = "logs",
    worker_name: str | None = None,
    max_tasks: int = 0,
    task_timeout_seconds: float = DEFAULT_TASK_TIMEOUT_SECONDS,
    max_task_rss_gb: float = DEFAULT_MAX_TASK_RSS_GB,
    guard_poll_seconds: float = DEFAULT_GUARD_POLL_SECONDS,
    kill_grace_seconds: float = DEFAULT_KILL_GRACE_SECONDS,
) -> None:
    global logger
    worker_name = worker_name or f"validate_worker_{os.uname().nodename}_{os.getpid()}"
    logger = setup_logging(worker_name, verbose=verbose, log_dir=log_dir)

    try:
        import redis
    except ImportError as exc:
        raise RuntimeError(
            "redis package is required for distributed validation"
        ) from exc

    redis_conn = redis.Redis(host=redis_host, port=redis_port)
    try:
        redis_conn.ping()
    except redis.exceptions.RedisError as exc:
        raise RuntimeError(
            f"Redis is unavailable at {redis_host}:{redis_port}"
        ) from exc

    logger.info(
        "Starting validate worker %s for modes=%s",
        worker_name,
        ",".join(supported_modes),
    )
    logger.info("Python executable: %s", sys.executable)
    logger.info("Configured xTB threads per worker: %s", num_threads)
    max_task_rss_bytes = (
        int(max_task_rss_gb * (1024 ** 3)) if max_task_rss_gb > 0 else 0
    )
    logger.info(
        "Task guard: timeout=%ss max_rss=%sGiB poll=%ss kill_grace=%ss",
        task_timeout_seconds if task_timeout_seconds > 0 else "disabled",
        max_task_rss_gb if max_task_rss_bytes > 0 else "disabled",
        guard_poll_seconds,
        kill_grace_seconds,
    )

    # Override the conservative module-top defaults with the user-requested
    # thread count. Subprocesses (e.g. xtb) inherit these.
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)

    for mode in supported_modes:
        _preflight_backend_import(mode)
        logger.info("Backend import check passed for mode=%s", mode)

    # Resize thread pools that were already loaded by the imports above.
    # Without this, openmm / openblas keep their default (CPU count) pools
    # alive and burn cores busy-waiting between tasks.
    _cap_in_process_threads(num_threads)

    tasks_done = 0
    while True:
        task_id, task = load_next_optimization_task(redis_conn, supported_modes)
        if task_id is None or task is None:
            time.sleep(poll_interval_seconds)
            continue

        logger.info(
            "Processing optimization task %s for %s %s using %s (xtb_threads=%s)",
            task_id,
            task["mode"],
            task["mol_name"],
            describe_optimizer_spec(task["optimizer_spec"]),
            num_threads,
        )

        task_error_logged = False
        try:
            task = {**task, "num_threads": num_threads}
            result = _run_optimization_task_guarded(
                task,
                task_timeout_seconds=task_timeout_seconds,
                max_task_rss_bytes=max_task_rss_bytes,
                guard_poll_seconds=guard_poll_seconds,
                kill_grace_seconds=kill_grace_seconds,
            )
        except Exception as exc:
            logger.error("Task %s failed: %s", task_id, exc)
            logger.debug(traceback.format_exc())
            task_error_logged = True
            result = {
                "result": None,
                "error": str(exc),
            }
        if result.get("error") and not task_error_logged:
            logger.error("Task %s failed: %s", task_id, result["error"])

        store_optimization_result(redis_conn, task_id, result)

        # Bound native-memory growth by exiting cleanly after a fixed
        # number of tasks; the launcher respawns us.
        tasks_done += 1
        if max_tasks and tasks_done >= max_tasks:
            logger.info(
                "Processed %d tasks (limit %d); exiting for respawn.",
                tasks_done,
                max_tasks,
            )
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distributed validation worker")
    parser.add_argument(
        "--redis-host", type=str, default="localhost", help="Redis hostname or IP"
    )
    parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["ff", "xtb", "both"],
        default="both",
        help="Worker backend to serve",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=1,
        help="xTB threads to use per worker process",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=1.0,
        help="Sleep duration when no tasks are available",
    )
    parser.add_argument(
        "--verbose",
        type=str_to_bool,
        default=False,
        help="Enable verbose (debug) logging (true/false)",
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs", help="Directory to store log files"
    )
    parser.add_argument("--worker-name", type=str, default=None, help="Worker name")
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help=(
            "Exit cleanly after processing this many tasks "
            "(0 = unbounded). Used with a launcher-side restart loop to "
            "bound per-worker memory."
        ),
    )
    parser.add_argument(
        "--task-timeout",
        type=float,
        default=DEFAULT_TASK_TIMEOUT_SECONDS,
        help=(
            "Kill a single optimization task after this many seconds "
            f"(default: {DEFAULT_TASK_TIMEOUT_SECONDS}; 0 = disabled)"
        ),
    )
    parser.add_argument(
        "--max-rss-gb",
        type=float,
        default=DEFAULT_MAX_TASK_RSS_GB,
        help=(
            "Kill a single optimization task when its process group exceeds "
            f"this RSS in GiB (default: {DEFAULT_MAX_TASK_RSS_GB}; 0 = disabled)"
        ),
    )
    parser.add_argument(
        "--guard-poll-interval",
        type=float,
        default=DEFAULT_GUARD_POLL_SECONDS,
        help=(
            "Seconds between task guard checks "
            f"(default: {DEFAULT_GUARD_POLL_SECONDS})"
        ),
    )
    parser.add_argument(
        "--kill-grace",
        type=float,
        default=DEFAULT_KILL_GRACE_SECONDS,
        help=(
            "Seconds to wait after SIGTERM before SIGKILL "
            f"(default: {DEFAULT_KILL_GRACE_SECONDS})"
        ),
    )

    args = parser.parse_args()
    supported_modes = ["ff", "xtb"] if args.mode == "both" else [args.mode]
    start_worker(
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        supported_modes=supported_modes,
        num_threads=args.num_threads,
        poll_interval_seconds=args.poll_interval,
        verbose=args.verbose,
        log_dir=args.log_dir,
        worker_name=args.worker_name,
        max_tasks=args.max_tasks,
        task_timeout_seconds=args.task_timeout,
        max_task_rss_gb=args.max_rss_gb,
        guard_poll_seconds=args.guard_poll_interval,
        kill_grace_seconds=args.kill_grace,
    )
