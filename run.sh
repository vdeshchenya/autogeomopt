#!/usr/bin/env bash
# Convenience wrapper around minimize_folder.py.
#
#   ./run.sh DATASET POTENTIAL [MINIMIZER] [-- extra args]
#
# Results land in results/<dataset>/<potential>/<minimizer>/ -- flat, no
# batches: xTB and force-field calls are cheap enough to run a whole dataset on
# one host with a process pool.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  cat >&2 <<'USAGE'
Usage: ./run.sh DATASET POTENTIAL [MINIMIZER] [-- extra minimize_folder.py args]

  DATASET    test | test_mm | dipeptides | dipeptides_mm
  POTENTIAL  xtb | ff
             ff uses the force field baked into the dataset's OpenMM systems:
               test, test_mm            OpenFF openff_unconstrained-2.3.0
               dipeptides, dipeptides_mm Amber amber14-all / ff14SB
  MINIMIZER  autosella_h (h, default) | autosella_s (s) | autosella_o (o) | sella | path/to.py

Examples:
  ./run.sh test xtb
  ./run.sh test_mm ff o
  ./run.sh dipeptides_mm ff h -- --procs 8
USAGE
  exit 2
fi

dataset="$1"
potential="$2"
shift 2

minimizer="autosella_h"
if [[ $# -gt 0 && "$1" != "--" ]]; then
  minimizer="$1"
  shift
fi
if [[ "${1:-}" == "--" ]]; then
  shift
fi

case "${dataset}" in
  test|test_mm|dipeptides|dipeptides_mm) ;;
  *)
    echo "Unknown dataset: ${dataset}" >&2
    echo "Expected one of: test, test_mm, dipeptides, dipeptides_mm" >&2
    exit 2
    ;;
esac

case "${potential}" in
  xtb|ff) ;;
  *)
    echo "Unknown potential: ${potential} (expected 'xtb' or 'ff')" >&2
    exit 2
    ;;
esac

case "${minimizer}" in
  sella)
    minimizer_name="sella"
    minimizer_arg=(--minimizer-path minimizers/sella_wrapper.py)
    ;;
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
  *)
    minimizer_name="$(basename "${minimizer}" .py)"
    minimizer_arg=(--minimizer-path "${minimizer}")
    ;;
esac

input_dir="inputs/${dataset}"
output_dir="results/${dataset}/${potential}/${minimizer_name}"

if [[ ! -d "${input_dir}" ]]; then
  echo "Input folder does not exist: ${input_dir}" >&2
  exit 2
fi
if [[ "${potential}" == "ff" && ! -d "${input_dir}/openmm" ]]; then
  echo "Missing OpenMM systems: ${input_dir}/openmm" >&2
  echo "This branch expects the serialized OpenMM assets to be checked in." >&2
  exit 2
fi

python minimize_folder.py "${input_dir}" \
  "$@" \
  --potential "${potential}" \
  --output-dir "${output_dir}" \
  "${minimizer_arg[@]}"
