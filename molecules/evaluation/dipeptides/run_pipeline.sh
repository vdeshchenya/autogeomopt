#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# spice2xyz.py downloads and verifies SPICE-2.0.1.hdf5 before reading it.
python spice2xyz.py
python 01_prepare.py
python 02_openmm.py
