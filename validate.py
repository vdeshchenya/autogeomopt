from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from distributed_validate.client import RemoteOptimizationClient
from distributed_validate.optimizer import (
    describe_optimizer_spec,
    load_minimize_func,
    normalize_optimizer_spec,
)
from utils import HARTREE_TO_KJ, MAX_FORCE_CALLS

REPO_ROOT = Path(__file__).resolve().parent

# Exact by definition (thermochemical calorie), so a literal here carries no
# rounding risk -- unlike a derived constant. Deliberately NOT added to utils.py:
# that file is taken verbatim from sella-baseline and its sha256 is recorded in
# molecules/*.meta.json, so editing it would invalidate the baseline provenance.
KCAL_TO_KJ = 4.184
# Validity is gated on the AGGREGATE relative energy: a candidate is valid only if, on
# average, it relaxes at least as deep as the baseline (mean_rel_energy >= 1.0). Because
# rel_energy = (candidate energy drop) / (baseline energy drop), any under-relaxed geometry
# (the failure mode behind displacement-cap / "convergence polishing" gaming) drives
# rel_energy below 1.0 and fails the gate. max_final_energy_delta_kcal_mol is still computed
# and reported, but as a diagnostic only — it no longer gates validity.
ENERGY_VALIDITY_MIN_MEAN_REL_ENERGY = 1.0
# Float tolerance: the unmodified baseline reproduces every molecule exactly (each rel_energy == 1.0),
# but the mean of 250 such values sums to 1.0 - ~2e-15, so a strict ">= 1.0" would spuriously
# invalidate the baseline. 1e-9 is ~1e4x the observed FP-summation noise and ~1e6x below
# significant_change (1e-3) — it absorbs noise without admitting any real under-relaxation.
ENERGY_VALIDITY_TOL = 1e-9
INVALID_FITNESS = 1000.0


def _load_module_from_path(module_name: str, path: str | os.PathLike[str]):
    module_path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load program from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def serialize_program_minimize_func(program_path: str | os.PathLike[str]) -> bytes:
    try:
        import cloudpickle
    except ImportError as exc:
        raise RuntimeError("cloudpickle is required to serialize algo.py for workers") from exc

    module_path = Path(program_path).resolve()
    module_name = f"_optimizer_candidate_{abs(hash(str(module_path))):x}"
    module = _load_module_from_path(module_name, module_path)
    minimize_fn = getattr(module, "minimize_func", None)
    if minimize_fn is None or not callable(minimize_fn):
        raise RuntimeError(f"{program_path} must define callable minimize_func")

    if hasattr(cloudpickle, "register_pickle_by_value"):
        cloudpickle.register_pickle_by_value(module)
    return cloudpickle.dumps(minimize_fn)


# Split registry: split name -> (baseline manifest, XYZ directory), both
# relative to the molecules dir.
#
#   train / valid  the SPICE+Rowansci benchmark pool, split by
#                  molecules/05_train_valid_split.py. `valid` is the held-out
#                  split the generalization gate in program.md runs on.
#   test           the out-of-domain PubChem SPICE evaluation set. Held out
#                  much harder than `valid`: it is ranked to be dissimilar from
#                  the train/valid population (see evaluation/test/rank_mols.py)
#                  and is intended for final evaluation, not per-cycle gating.
#   dipeptides     the SPICE dipeptide evaluation set — a different chemotype
#                  entirely (peptides, not drug-like small molecules). Final
#                  evaluation only.
_SPLITS: dict[str, tuple[str, str]] = {
    "train": ("train_XTB.json", "xyz"),
    "valid": ("valid_XTB.json", "xyz"),
    "test": ("evaluation/test/ood_XTB.json", "evaluation/test/xyz"),
    "dipeptides": (
        "evaluation/dipeptides/dipeptides_XTB.json",
        "evaluation/dipeptides/xyz",
    ),
}

SPLIT_NAMES = tuple(_SPLITS)


def discover_xtb_molecules(molecules_dir: str | os.PathLike[str], split: str) -> tuple[list[str], dict]:
    molecules_path = Path(molecules_dir)
    try:
        manifest_rel, xyz_rel = _SPLITS[split]
    except KeyError:
        raise ValueError(
            f"Unknown split {split!r}; expected one of {', '.join(SPLIT_NAMES)}"
        ) from None

    baselines_path = molecules_path / manifest_rel
    xyz_dir = molecules_path / xyz_rel
    if not baselines_path.is_file():
        raise FileNotFoundError(
            f"No baseline manifest for split {split!r} at {baselines_path}. "
            "The Sella/GFN2-xTB baseline for this split has not been generated "
            "yet; produce it with molecules/03_sella.py over "
            f"{xyz_dir} before evaluating on it."
        )
    with open(baselines_path, "r", encoding="utf-8") as file_obj:
        baselines_raw = json.load(file_obj)

    mol_cost: dict[str, float] = {}
    mol_names: list[str] = []
    baselines: dict[str, dict] = {}
    for mol_name, metrics in baselines_raw.items():
        mol_names.append(mol_name)
        # The Sella baseline manifests record the force-call count as
        # `force_calls`; the harness has always called the same quantity
        # `n_steps` (see program.md), so map it on read
        # rather than renaming the metric everywhere.
        baselines[mol_name] = {
            "n_steps": metrics["force_calls"],
            "improvement": (metrics["initial_energy"] - metrics["final_energy"]) * HARTREE_TO_KJ,
            "n_atoms": metrics["n_atoms"],
            "xyz_path": str(xyz_dir / f"{mol_name}_mm.xyz"),
        }
        mol_cost[mol_name] = metrics["force_calls"] * metrics["n_atoms"]

    molecules = sorted(mol_names, key=lambda name: mol_cost[name], reverse=True)
    return molecules, baselines


def _invalid_score(reason: str) -> dict:
    return {
        "fitness": INVALID_FITNESS,
        "mean_rel_steps": INVALID_FITNESS,
        "mean_rel_energy": -1.0,
        "max_final_energy_delta_kcal_mol": -1.0,
        "converged": -1.0,
        "is_valid": 0,
        "lower_is_better": True,
        "invalid_reason": reason,
    }


def score_results(results: list[dict], num_errors: int) -> dict:
    if len(results) == 0 or num_errors > 0:
        return _invalid_score(f"results={len(results)} errors={num_errors}")

    if any(result["n_steps"] > result["max_steps"] for result in results):
        return _invalid_score("exceeded max force-call budget")

    if any(not result["converged"] for result in results):
        return _invalid_score("stopped before convergence")

    mean_rel_steps = float(np.mean([result["rel_steps"] for result in results]))
    mean_rel_energy = float(np.mean([result["rel_energy"] for result in results]))
    converged = float(sum(result["converged"] for result in results) / len(results))
    max_final_energy_delta = float(
        max(result["energy_delta_kcal_mol"] for result in results)
    )
    is_valid = int(mean_rel_energy >= ENERGY_VALIDITY_MIN_MEAN_REL_ENERGY - ENERGY_VALIDITY_TOL)
    invalid_reason = ""
    if not is_valid:
        invalid_reason = (
            "mean_rel_energy "
            f"{mean_rel_energy:.9f} < "
            f"{ENERGY_VALIDITY_MIN_MEAN_REL_ENERGY:.6f}"
        )

    return {
        # Honest fitness even when the energy gate fails. By the time we reach here the run had
        # no errors, stayed inside the force-call budget, and every molecule converged -- so
        # mean_rel_steps is a real measurement and is worth reporting. `is_valid` (NOT the fitness
        # value) is the promotion gate. INVALID_FITNESS is reserved for errored / non-converged /
        # over-budget runs, which return early via _invalid_score() above and have no meaningful
        # step count to report.
        "fitness": mean_rel_steps,
        "mean_rel_steps": mean_rel_steps,
        "mean_rel_energy": mean_rel_energy,
        "max_final_energy_delta_kcal_mol": max_final_energy_delta,
        "converged": converged,
        "is_valid": is_valid,
        "lower_is_better": True,
        "invalid_reason": invalid_reason,
    }


class Evaluator:
    def __init__(
        self,
        molecules_dir: str | os.PathLike[str] = REPO_ROOT / "molecules",
        split: str = "train",
        redis_host: str = "localhost",
        redis_port: int = 6379,
        poll_interval_seconds: float = 0.1,
        task_timeout_xtb: float = 3600.0,
    ):
        self.molecules_dir = str(molecules_dir)
        self.split = split
        self.molecules, self.baselines = discover_xtb_molecules(self.molecules_dir, split)
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.poll_interval_seconds = poll_interval_seconds
        self.task_timeout_xtb = task_timeout_xtb

    def evaluate(self, optimizer: Callable | str | dict[str, Any], verbose: bool = False) -> dict:
        optimizer_spec = normalize_optimizer_spec(optimizer)
        load_minimize_func(optimizer_spec)
        if verbose:
            print(f"Optimizer: {describe_optimizer_spec(optimizer_spec)}")
            print(f"Split: {self.split}, molecules: {len(self.molecules)}")

        cases = []
        for mol_name in self.molecules:
            baseline = self.baselines[mol_name]
            cases.append(
                {
                    "mol_name": mol_name,
                    "baseline": baseline,
                    "max_steps": MAX_FORCE_CALLS,
                }
            )

        # Nothing to dispatch: return before touching Redis. score_results()
        # turns the empty result set into an invalid run, which is correct.
        if not cases:
            return {"results": [], "num_errors": 0, "errors": []}

        client = RemoteOptimizationClient(
            redis_host=self.redis_host,
            redis_port=self.redis_port,
            poll_interval_seconds=self.poll_interval_seconds,
        )

        submitted: list[tuple[str, str]] = []
        for case in cases:
            task_id = client.submit(
                {
                    **case,
                    "mode": "xtb",
                    "optimizer_spec": optimizer_spec,
                }
            )
            submitted.append((task_id, case["mol_name"]))

        results: list[dict] = []
        errors: list[tuple[str, str]] = []
        num_errors = 0
        for task_id, mol_name in submitted:
            try:
                payload = client.wait_for_result(task_id, timeout_seconds=self.task_timeout_xtb)
            except (RuntimeError, TimeoutError) as exc:
                errors.append((mol_name, str(exc)))
                num_errors += 1
                continue

            if payload["result"] is not None:
                results.append(payload["result"])
            if payload["error"] is not None:
                errors.append((mol_name, str(payload["error"])))
                num_errors += 1

        if verbose:
            print(f"Done: {len(results)} results, {num_errors} errors")
        return {"results": results, "num_errors": num_errors, "errors": errors}


def _append_run_log(
    log_path: str | os.PathLike[str],
    *,
    optimizer_description: str,
    split: str,
    num_molecules: int,
    duration_s: float,
    results: list[dict],
    errors: list[tuple[str, str]],
    score: dict,
) -> None:
    timestamp = datetime.now().isoformat(timespec="seconds")
    sorted_results = sorted(results, key=lambda item: item["mol_name"])
    with open(log_path, "a", encoding="utf-8") as file_obj:
        file_obj.write(f"=== {timestamp} ===\n")
        file_obj.write(f"optimizer: {optimizer_description}\n")
        file_obj.write("mode: xtb\n")
        file_obj.write(f"split: {split}\n")
        file_obj.write(f"molecules: {num_molecules}\n")
        file_obj.write(f"duration: {duration_s:.1f}s\n")
        file_obj.write(f"results: {len(results)}\n")
        file_obj.write(f"errors: {len(errors)}\n")
        for mol_name, message in errors:
            file_obj.write(f"error: {mol_name}: {message}\n")

        if not results:
            file_obj.write("outcome: invalid (no results)\n")
            file_obj.write(json.dumps(score, sort_keys=True) + "\n")
        else:
            file_obj.write(
                "molecule\tn_steps\tmax_steps\trel_steps\trel_energy\t"
                "energy_delta_kcal_mol\tconv\n"
            )
            for result in sorted_results:
                file_obj.write(
                    f"{result['mol_name']}\t{result['n_steps']}\t{result['max_steps']}\t"
                    f"{result['rel_steps']:.6f}\t{result['rel_energy']:.6f}\t"
                    f"{result['energy_delta_kcal_mol']:.6f}\t"
                    f"{int(result['converged'])}\n"
                )
            file_obj.write(f"mean_rel_steps = {score['mean_rel_steps']:.6f}\n")
            file_obj.write(f"mean_rel_energy = {score['mean_rel_energy']:.6f}\n")
            file_obj.write(
                "max_final_energy_delta_kcal_mol = "
                f"{score['max_final_energy_delta_kcal_mol']:.6f}\n"
            )
            file_obj.write(f"converged = {score['converged']:.4f}\n")
            file_obj.write(f"is_valid = {score['is_valid']}\n")
            file_obj.write(json.dumps(score, sort_keys=True) + "\n")
        file_obj.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the editable optimizer.")
    parser.add_argument("--program", default="algo.py", help="Optimizer file to evaluate")
    parser.add_argument("--molecules-dir", default=str(REPO_ROOT / "molecules"))
    parser.add_argument("--split", choices=list(SPLIT_NAMES), default="train")
    parser.add_argument("--redis-host", default="localhost")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--run-log", default="run.log")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    optimizer_payload = serialize_program_minimize_func(args.program)
    optimizer_spec = normalize_optimizer_spec(optimizer_payload)
    evaluator = Evaluator(
        molecules_dir=args.molecules_dir,
        split=args.split,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
    )
    start_time = time.time()
    result = evaluator.evaluate(optimizer_spec, verbose=args.verbose)
    duration_s = time.time() - start_time
    score = score_results(result["results"], result["num_errors"])
    score["duration_s"] = duration_s
    score["num_results"] = len(result["results"])
    score["num_errors"] = result["num_errors"]

    _append_run_log(
        args.run_log,
        optimizer_description=describe_optimizer_spec(optimizer_spec),
        split=args.split,
        num_molecules=len(evaluator.molecules),
        duration_s=duration_s,
        results=result["results"],
        errors=result["errors"],
        score=score,
    )

    line = (
        f"{datetime.now().isoformat(timespec='seconds')} | {duration_s:>7.1f}s | "
        f"fitness={score['fitness']:.6f} | mean_rel_steps={score['mean_rel_steps']:.6f} | "
        f"mean_rel_energy={score['mean_rel_energy']:.6f} | "
        f"max_final_energy_delta_kcal_mol={score['max_final_energy_delta_kcal_mol']:.6f} | "
        f"valid={score['is_valid']}"
    )
    if score["invalid_reason"]:
        line += f" | invalid_reason={score['invalid_reason']}"
    with open(REPO_ROOT / "validate_debug.log", "a", encoding="utf-8") as file_obj:
        file_obj.write(line + "\n")


if __name__ == "__main__":
    main()
