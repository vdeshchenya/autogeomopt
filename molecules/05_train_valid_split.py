import json
import sys
from pathlib import Path

MOLECULES_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MOLECULES_DIR.parent))
from molecules.download_spice import ensure_spice_inputs

IMPROVEMENT_MIN = 1e-2  # Hartree; skip molecules with baseline (initial - final) < this
N_TRAIN_SPICE = 225
N_VALID_SPICE = 250


def _filter_by_improvement(baselines: dict, threshold: float) -> dict:
    kept = {}
    for key, entry in baselines.items():
        improvement = entry["initial_energy"] - entry["final_energy"]
        if improvement >= threshold:
            kept[key] = entry
    return kept


def _keys_in_sorted_txt_order(keys: list[str], sorted_txt_path: str | Path) -> list[str]:
    key_by_seed = {key.split("_", 1)[0]: key for key in keys}
    ordered = []

    with open(sorted_txt_path) as f:
        for line in f:
            seed = line.strip().split("\t", 1)[0]
            if seed in key_by_seed:
                ordered.append(key_by_seed.pop(seed))
    ordered.extend(key for key in keys if key.split("_", 1)[0] in key_by_seed)
    return ordered


with open("baseline_XTB.json") as f:
    baseline_xtb = json.load(f)

with open("baseline_XTB_rowansci.json") as f:
    baseline_rowansci = json.load(f)

n_xtb_raw = len(baseline_xtb)
n_rowansci_raw = len(baseline_rowansci)
baseline_xtb = _filter_by_improvement(baseline_xtb, IMPROVEMENT_MIN)
baseline_rowansci = _filter_by_improvement(baseline_rowansci, IMPROVEMENT_MIN)
print(
    f"Filtered improvement < {IMPROVEMENT_MIN} Ha: "
    f"XTB {n_xtb_raw} -> {len(baseline_xtb)}, "
    f"Rowansci {n_rowansci_raw} -> {len(baseline_rowansci)}"
)

sorted_txt_path = ensure_spice_inputs(
    include_sorted=True,
    include_hdf5=False,
)["sorted_txt"]
keys = list(baseline_xtb.keys())
keys = _keys_in_sorted_txt_order(keys, sorted_txt_path)
required_spice = N_TRAIN_SPICE + N_VALID_SPICE
if len(keys) < required_spice:
    raise RuntimeError(
        f"Need at least {required_spice} eligible SPICE baselines, found {len(keys)}"
    )

train = {k: baseline_xtb[k] for k in keys[:N_TRAIN_SPICE]}
train.update(baseline_rowansci)

valid = {k: baseline_xtb[k] for k in keys[N_TRAIN_SPICE:required_spice]}

with open("train_XTB.json", "w") as f:
    json.dump(train, f, indent=2, sort_keys=True)
    f.write("\n")

with open("valid_XTB.json", "w") as f:
    json.dump(valid, f, indent=2, sort_keys=True)
    f.write("\n")

print(
    f"train_XTB.json: {len(train)} molecules ({len(train) - len(baseline_rowansci)} from XTB + {len(baseline_rowansci)} from Rowansci)"
)
print(f"valid_XTB.json: {len(valid)} molecules")
