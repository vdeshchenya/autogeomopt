"""Write reproducibility metadata for baseline calculation artifacts."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_inputs(paths: list[str | Path]) -> dict:
    digest = hashlib.sha256()
    files = []
    for supplied in paths:
        path = Path(supplied)
        selected = sorted(path.rglob("*")) if path.is_dir() else [path]
        for item in selected:
            if not item.is_file():
                continue
            resolved = item.resolve()
            label = str(item)
            file_hash = _sha256_file(resolved)
            files.append({"path": label, "sha256": file_hash})
            digest.update(label.encode("utf-8"))
            digest.update(b"\0")
            digest.update(file_hash.encode("ascii"))
            digest.update(b"\n")
    return {"aggregate_sha256": digest.hexdigest(), "file_count": len(files), "files": files}


def _package_versions(names: list[str]) -> dict[str, str | None]:
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _command_output(command: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            command, cwd=cwd, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, check=False, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = result.stdout.strip()
    return output or None


def _git_info(repo_root: Path) -> dict:
    commit = _command_output(["git", "rev-parse", "HEAD"], repo_root)
    status = _command_output(["git", "status", "--porcelain=v1"], repo_root) or ""
    return {
        "commit": commit,
        "dirty": bool(status),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


def _failure_summary(molecule_id: str, traceback_text: str) -> dict[str, str]:
    lines = [line.strip() for line in traceback_text.splitlines() if line.strip()]
    exception_lines = [
        line for line in lines
        if re.match(r"^[A-Za-z_][\w.]*?(?:Error|Exception):", line)
    ]
    message = exception_lines[-1] if exception_lines else (
        lines[-1] if lines else "unknown failure"
    )
    return {"molecule_id": molecule_id, "error": message}


def write_baseline_metadata(
    output_path: str | Path,
    *,
    input_paths: list[str | Path],
    code_paths: list[str | Path],
    failures: list[tuple[str, str]],
    configuration: dict,
) -> Path:
    output = Path(output_path)
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    xtb_binary_text = os.environ.get("XTB_BIN") or shutil.which("xtb")
    xtb_binary = Path(xtb_binary_text) if xtb_binary_text else None

    with output.open() as fh:
        parsed_output = json.load(fh)
    canonical = json.dumps(
        parsed_output, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")

    lock_paths = [repo_root / "conda-lock.yml"]
    metadata = {
        "schema_version": 1,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "artifact": {
            "path": str(output),
            "record_count": len(parsed_output),
            "sha256": _sha256_file(output),
            "canonical_json_sha256": hashlib.sha256(canonical).hexdigest(),
        },
        "inputs": _hash_inputs(input_paths),
        "code": {
            "git": _git_info(repo_root),
            "files": _hash_inputs(code_paths),
        },
        "environment": {
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "python": sys.version,
            "packages": _package_versions(
                [
                    "ase", "numpy", "openff-toolkit", "openmm", "rdkit",
                    "sella", "threadpoolctl", "xyz2mol",
                ]
            ),
            "locks": _hash_inputs([path for path in lock_paths if path.is_file()]),
            "xtb": {
                "path": str(xtb_binary) if xtb_binary else None,
                "sha256": _sha256_file(xtb_binary)
                if xtb_binary and xtb_binary.is_file() else None,
                "version_output": _command_output([str(xtb_binary), "--version"], script_dir)
                if xtb_binary and xtb_binary.is_file() else None,
            },
        },
        "runtime": {
            "command": [sys.executable, *sys.argv],
            "working_directory": str(Path.cwd()),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "configuration": configuration,
        "failures": [_failure_summary(molecule_id, error) for molecule_id, error in failures],
    }

    metadata_path = output.with_suffix(".meta.json")
    with metadata_path.open("w") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return metadata_path
