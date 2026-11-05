
from pathlib import Path
import json
import random

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIR = PROJECT_ROOT / "data/raw/Task01_BrainTumour/imagesTr"
SPLIT_DIR = PROJECT_ROOT / "data/splits"

SEED = 42
VAL_RATIO = 0.2

patients = sorted(
    path.name.removesuffix(".nii.gz")
    for path in IMAGES_DIR.glob("BRATS_*.nii.gz")
)

random.Random(SEED).shuffle(patients)

val_count = round(len(patients) * VAL_RATIO)
val_patients = sorted(patients[:val_count])
train_patients = sorted(patients[val_count:])

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

split = {
    "seed": SEED,
    "train": train_patients,
    "validation": val_patients,
}

with open(SPLIT_DIR / "split.json", "w") as f:
    json.dump(split, f, indent=2)

print(f"Training patients: {len(train_patients)}")
print(f"Validation patients: {len(val_patients)}")
print(f"Saved: {SPLIT_DIR / 'split.json'}")
