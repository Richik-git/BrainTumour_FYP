from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "Task01_BrainTumour"
IMAGES_DIR = DATA_DIR / "imagesTr"
LABELS_DIR = DATA_DIR / "labelsTr"

TARGET_SIZE = (160, 192, 160)

IMAGES_DIR = DATA_DIR / "imagesTr"
LABELS_DIR = DATA_DIR / "labelsTr"

TARGET_SIZE = (160, 192, 160)

MODALITIES = ["FLAIR", "T1w", "T1-Gd", "T2w"]


def load_patient(patient_id):
    image_path = IMAGES_DIR / f"{patient_id}.nii.gz"
    label_path = LABELS_DIR / f"{patient_id}.nii.gz"

    image = nib.load(image_path).get_fdata(dtype=np.float32)
    label = nib.load(label_path).get_fdata().astype(np.uint8)

    return image, label




def get_crop_parameters(image, target_size):
    reference = image[..., 0]
    coords = np.argwhere(reference > 0)

    if len(coords) == 0:
        raise ValueError("No non-zero voxels found in reference MRI.")

    bbox_min = coords.min(axis=0)
    bbox_max = coords.max(axis=0)
    center = (bbox_min + bbox_max) // 2

    original_size = np.array(image.shape[:3])
    target_size = np.array(target_size)

    start = center - target_size // 2
    end = start + target_size

    pad_before = np.maximum(0, -start)
    pad_after = np.maximum(0, end - original_size)

    start = np.maximum(start, 0)
    end = np.minimum(end, original_size)

    return start, end, pad_before, pad_after



def apply_crop_or_pad(volume, start, end, pad_before, pad_after):
    slices = tuple(slice(int(start[i]), int(end[i])) for i in range(3))

    if volume.ndim == 4:
        cropped = volume[slices + (slice(None),)]
        padding = tuple(
            (int(pad_before[i]), int(pad_after[i])) for i in range(3)
        ) + ((0, 0),)
    else:
        cropped = volume[slices]
        padding = tuple(
            (int(pad_before[i]), int(pad_after[i])) for i in range(3)
        )

    return np.pad(cropped, padding, mode="constant", constant_values=0)



def normalize_mri(image):
    normalized = np.zeros_like(image, dtype=np.float32)

    for channel in range(image.shape[-1]):
        volume = image[..., channel]
        nonzero = volume != 0

        if not np.any(nonzero):
            continue

        mean = volume[nonzero].mean()
        std = volume[nonzero].std()

        if std > 0:
            normalized[..., channel][nonzero] = (
                volume[nonzero] - mean
            ) / std

    return normalized