#!/usr/bin/env bash
set -euo pipefail

# Activate the repository environment before invoking this script.  If the
# local ORCA installation requires an environment file, pass its path through
# ORCA_ENV_FILE; dft_molecular_system.py will read its simple export lines.
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 DATASET [MINIMIZER]"
  echo "DATASET may be 'test', 'test_mm', 'dipeptides', or 'dipeptides_mm'."
  echo "Example: $0 dipeptides"
  echo "Example: $0 test_mm sella"
  echo "Example: $0 test autosella_o"
  echo "MINIMIZER may be 'autosella_h' (default), 'autosella_o', 'autosella_s', 'sella', or a Python file path."
  exit 2
fi

if [[ -n "${ORCA_ENV_FILE:-}" && ! -f "${ORCA_ENV_FILE}" ]]; then
  echo "ORCA_ENV_FILE does not exist: ${ORCA_ENV_FILE}" >&2
  exit 2
fi

if [[ -z "${OPI_ORCA:-}" && -z "${ORCA_BINARY:-}" && -z "${ORCA_BIN:-}" && -z "${ORCA_PATH:-}" ]] \
  && ! command -v orca >/dev/null 2>&1; then
  if [[ -z "${ORCA_ENV_FILE:-}" ]]; then
    echo "ORCA is not configured." >&2
    echo "Set OPI_ORCA, ORCA_BINARY, ORCA_BIN, ORCA_PATH, ORCA_ENV_FILE, or add orca to PATH." >&2
    exit 2
  fi
fi

dataset="$1"

case "${dataset}" in
  test|test_mm|dipeptides|dipeptides_mm)
    ;;
  *)
    echo "Unknown dataset: ${dataset}" >&2
    echo "Expected one of: test, test_mm, dipeptides, dipeptides_mm" >&2
    exit 2
    ;;
esac

input_dir="inputs/${dataset}"
minimizer="${2:-autosella_h}"

case "${minimizer}" in
  autosella_s|s)
    minimizer_name="autosella_s"
    minimizer_arg=(--minimizer-path minimizers/autosella_s.py)
    ;;
  autosella_o|o)
    minimizer_name="autosella_o"
    minimizer_arg=(--minimizer-path minimizers/autosella_o.py)
    ;;
  autosella_h|h)
    minimizer_name="autosella_h"
    minimizer_arg=(--minimizer-path minimizers/autosella_h.py)
    ;;
  sella)
    minimizer_name="sella"
    minimizer_arg=(--minimizer-path minimizers/sella_wrapper.py)
    ;;
  *)
    minimizer_name="$(basename "${minimizer}" .py)"
    minimizer_arg=(--minimizer-path "${minimizer}")
    ;;
esac

output_dir="results/${dataset}/${minimizer_name}"

if [[ ! -d "${input_dir}" ]]; then
  echo "Input folder does not exist: ${input_dir}" >&2
  exit 2
fi
python minimize_dft_folder.py "${input_dir}" \
  --output-dir "${output_dir}" \
  "${minimizer_arg[@]}"
