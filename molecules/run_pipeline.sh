#!/usr/bin/env bash
set -e

recalc_xyz=false
if [[ "${1:-}" == "--recalc-xyz" ]]; then
    recalc_xyz=true
    shift
fi

if [[ $# -ne 0 ]]; then
    echo "Usage: $0 [--recalc-xyz]" >&2
    exit 2
fi

if [[ "$recalc_xyz" == true ]]; then
    python 01_prepare.py
    python 02_openmm.py
fi
python 03_sella.py
if [[ "$recalc_xyz" == true ]]; then
    python 04_rowansci_sella.py --recalc-xyz
else
    python 04_rowansci_sella.py
fi
python 05_train_valid_split.py
