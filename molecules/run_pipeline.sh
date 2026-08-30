#!/usr/bin/env bash
set -e

python 01_prepare.py
python 02_openmm.py
python 03_sella.py
python 04_rowansci_sella.py
python 05_train_valid_split.py
