import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class BrainTumorPatchDataset(Dataset):
    """
    Repeats each training patient samples_per_patient times per epoch.
    Every access samples a fresh tumour-aware patch.
    """
    def __init__(self, patient_ids, data_dir, training=True,
                 patch_size=(64, 64, 64), samples_per_patient=2):
        self.patient_ids = list(patient_ids)
        self.data_dir = Path(data_dir)
        self.training = training
        self.patch_size = np.asarray(patch_size, dtype=np.int64)
        self.samples_per_patient = samples_per_patient if training else 1

    def __len__(self):
        return len(self.patient_ids) * self.samples_per_patient

    def __getitem__(self, index):
        patient_id = self.patient_ids[index // self.samples_per_patient]
        with np.load(self.data_dir / f"{patient_id}.npz") as data:
            image = data["image"].astype(np.float32)
            label = data["label"].astype(np.uint8)

        if self.training:
            image, label = self._extract_patch(image, label)
            image, label = self._augment(image, label)

        image = np.moveaxis(image, -1, 0).copy()
        return (
            torch.from_numpy(image),
            torch.from_numpy(label.astype(np.int64, copy=True))
        )

    def _extract_patch(self, image, label):
        shape = np.asarray(label.shape, dtype=np.int64)
        patch = self.patch_size
        if np.any(shape < patch):
            raise ValueError(f"Volume {shape} is smaller than patch {patch}")

        # Equal probability among tumour classes present in this patient.
        present = [c for c in (1, 2, 3) if np.any(label == c)]
        if present and np.random.rand() < 0.85:
            chosen_class = int(np.random.choice(present))
            coords = np.argwhere(label == chosen_class)
            center = coords[np.random.randint(len(coords))]
        else:
            center = np.asarray([np.random.randint(s) for s in shape])

        start = np.maximum(center - patch // 2, 0)
        start = np.minimum(start, shape - patch)
        end = start + patch
        sl = tuple(slice(int(start[i]), int(end[i])) for i in range(3))
        return image[sl + (slice(None),)], label[sl]

    @staticmethod
    def _augment(image, label):
        # Spatial transforms are applied identically to image and label.
        for axis in range(3):
            if np.random.rand() < 0.5:
                image = np.flip(image, axis=axis)
                label = np.flip(label, axis=axis)

        k = np.random.randint(4)
        if k:
            image = np.rot90(image, k=k, axes=(0, 1))
            label = np.rot90(label, k=k, axes=(0, 1))

        image = image.copy()
        for channel in range(image.shape[-1]):
            if np.random.rand() < 0.8:
                image[..., channel] = (
                    image[..., channel] * np.random.uniform(0.90, 1.10)
                    + np.random.uniform(-0.10, 0.10)
                )
        if np.random.rand() < 0.25:
            image += np.random.normal(0, 0.03, image.shape).astype(np.float32)

        return image.astype(np.float32), label.copy()


def load_split(split_path):
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    if not {"train", "validation"}.issubset(split):
        raise ValueError("split.json must contain 'train' and 'validation'.")
    if set(split["train"]) & set(split["validation"]):
        raise ValueError("Training and validation patient IDs overlap.")
    return split
