"""Download and verify the immutable SPICE inputs used by molecule pipelines."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import requests


SPICE_HDF5_URL = (
    "https://zenodo.org/records/10975225/files/SPICE-2.0.1.hdf5"
)
SPICE_HDF5_CHECKSUM = "md5:bfba2224b6540e1390a579569b475510"

SORTED_TXT_COMMIT = "ba0f39939376b8526559cd7088fe2acbd65f403a"
SORTED_TXT_URL = (
    "https://raw.githubusercontent.com/openmm/spice-dataset/"
    f"{SORTED_TXT_COMMIT}/pubchem/sorted.txt"
)
SORTED_TXT_CHECKSUM = (
    "sha256:0e74de633e6193170cc31fefbfd75587734d267f583de25ffde4d9e0b3fa6dbb"
)

SPICE_DATA_DIR = Path(__file__).resolve().parent / "data" / "spice"
SPICE_HDF5_PATH = SPICE_DATA_DIR / "SPICE-2.0.1.hdf5"
SORTED_TXT_PATH = SPICE_DATA_DIR / "sorted.txt"

_DOWNLOAD_CHUNK_SIZE = 1024 * 1024


def _new_digest(algorithm: str):
    # Zenodo publishes an MD5 for this artifact; it is used only for integrity.
    return hashlib.new(algorithm, usedforsecurity=False)


def file_checksum(path: str | Path, algorithm: str) -> str:
    """Return a streaming checksum without loading a large file into memory."""
    digest = _new_digest(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(_DOWNLOAD_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_expected_checksum(expected_checksum: str) -> tuple[str, str]:
    try:
        algorithm, expected = expected_checksum.split(":", 1)
    except ValueError as exc:
        raise ValueError(
            "expected_checksum must have the form 'algorithm:hex-digest'"
        ) from exc
    _new_digest(algorithm)
    return algorithm, expected.lower()


def verify_checksum(path: str | Path, expected_checksum: str) -> None:
    """Raise when a file does not match an ``algorithm:hex-digest`` value."""
    algorithm, expected = _parse_expected_checksum(expected_checksum)

    actual = file_checksum(path, algorithm)
    if actual.lower() != expected:
        raise RuntimeError(
            f"Checksum mismatch for {Path(path)}: expected "
            f"{expected_checksum}, got {algorithm}:{actual}"
        )


def download_verified_file(
    url: str,
    output_path: str | Path,
    expected_checksum: str,
) -> Path:
    """Download to a temporary file, verify it, then publish it atomically."""
    output = Path(output_path)
    if output.is_file():
        verify_checksum(output, expected_checksum)
        print(f"Verified existing input: {output}")
        return output
    if output.exists():
        raise RuntimeError(f"Input path exists but is not a file: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    partial.unlink(missing_ok=True)
    print(f"Downloading {url} -> {output}")
    algorithm, expected = _parse_expected_checksum(expected_checksum)
    digest = _new_digest(algorithm)

    try:
        with requests.get(url, stream=True, timeout=(30, 300)) as response:
            response.raise_for_status()
            with partial.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_SIZE):
                    if chunk:
                        stream.write(chunk)
                        digest.update(chunk)
        actual = digest.hexdigest()
        if actual.lower() != expected:
            raise RuntimeError(
                f"Checksum mismatch for downloaded {output}: expected "
                f"{expected_checksum}, got {algorithm}:{actual}"
            )
        os.replace(partial, output)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    print(f"Downloaded and verified: {output}")
    return output


def ensure_spice_inputs(
    *,
    include_sorted: bool = True,
    include_hdf5: bool = True,
) -> dict[str, Path]:
    """Ensure requested inputs exist in the shared SPICE data directory."""
    inputs: dict[str, Path] = {}
    if include_sorted:
        inputs["sorted_txt"] = download_verified_file(
            SORTED_TXT_URL,
            SORTED_TXT_PATH,
            SORTED_TXT_CHECKSUM,
        )
    if include_hdf5:
        inputs["spice_hdf5"] = download_verified_file(
            SPICE_HDF5_URL,
            SPICE_HDF5_PATH,
            SPICE_HDF5_CHECKSUM,
        )
    return inputs
