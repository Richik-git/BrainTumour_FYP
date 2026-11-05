
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
from tqdm import tqdm

from src.preprocessing import (
    load_patient,
    get_crop_parameters,
    apply_crop_or_pad,
    normalize_mri,
    TARGET_SIZE,
)

DATA_DIR = PROJECT_ROOT / "data/raw/Task01_BrainTumour"
SPLIT_PATH = PROJECT_ROOT / "data/splits/split.json"
CACHE_DIR = PROJECT_ROOT / "data/processed/patients"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

with open(SPLIT_PATH, encoding="utf-8") as f:
    split = json.load(f)

patient_ids = split["train"] + split["validation"]
failures = []

for patient_id in tqdm(patient_ids, desc="Caching patients"):
    cache_path = CACHE_DIR / f"{patient_id}.npz"

    # Skip completed patients if the script is rerun.
    if cache_path.exists():
        continue

    try:
        image, label = load_patient(patient_id)

        start, end, pad_before, pad_after = get_crop_parameters(
            image, TARGET_SIZE
        )

        image = apply_crop_or_pad(
            image, start, end, pad_before, pad_after
        )
        label = apply_crop_or_pad(
            label, start, end, pad_before, pad_after
        )

        image = normalize_mri(image)

        assert image.shape == (*TARGET_SIZE, 4)
        assert label.shape == TARGET_SIZE
        assert np.isfinite(image).all()
        assert set(np.unique(label)).issubset({0, 1, 2, 3})

        # Smaller storage; Dataset converts image back to float32.
        np.savez_compressed(
            cache_path,
            image=image.astype(np.float16),
            label=label.astype(np.uint8),
        )

    except Exception as exc:
        failures.append((patient_id, str(exc)))

print(f"Patients requested: {len(patient_ids)}")
print(f"Cache files present: {len(list(CACHE_DIR.glob('BRATS_*.npz')))}")
print(f"Failures: {len(failures)}")

for patient_id, error in failures:
    print(f"FAILED {patient_id}: {error}")