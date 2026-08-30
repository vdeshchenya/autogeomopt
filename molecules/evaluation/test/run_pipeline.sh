#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# rank_mols.py downloads and verifies the pinned sorted.txt before ranking.
python rank_mols.py
python 01_prepare.py
python ../../02_openmm.py
