
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def utc_now():
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def load_json(path):
    """Load a JSON file."""
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    """Save JSON using an atomic file replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, allow_nan=False)

    os.replace(temporary, path)


def sha256_file(path, chunk_size=1024 * 1024):
    """Calculate the SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)

    return digest.hexdigest()


def collect_environment():
    """Record the actual experiment execution environment."""
    return {
        "recorded_at_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "pytorch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "pytorch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "memory_bytes": int(
                    torch.cuda.get_device_properties(i).total_memory
                )
            }
            for i in range(torch.cuda.device_count())
        ]
    }


def verify_dataset(
    config,
    data_dir,
    split_path,
    manifest_path,
    verify_hashes=True
):
    """
    Verify dataset membership, split integrity, file sizes
    and optionally all SHA-256 file fingerprints.
    """
    data_dir = Path(data_dir)
    split_path = Path(split_path)
    manifest_path = Path(manifest_path)

    dataset_config = config["dataset"]

    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)

    # Verify split and manifest fingerprints.
    if sha256_file(split_path) != dataset_config["split_sha256"]:
        raise ValueError("Split fingerprint mismatch.")

    if sha256_file(manifest_path) != dataset_config["manifest_sha256"]:
        raise ValueError("Manifest fingerprint mismatch.")

    split = load_json(split_path)
    manifest = load_json(manifest_path)

    if manifest["dataset_version"] != dataset_config["dataset_version"]:
        raise ValueError("Dataset version mismatch.")

    if manifest["split_sha256"] != dataset_config["split_sha256"]:
        raise ValueError("Manifest and split fingerprint mismatch.")

    if manifest["checksum_algorithm"] != "SHA-256":
        raise ValueError("Unsupported checksum algorithm.")

    train_ids = split["train"]
    val_ids = split["validation"]

    train_set = set(train_ids)
    val_set = set(val_ids)

    if len(train_ids) != len(train_set):
        raise ValueError("Duplicate training IDs.")

    if len(val_ids) != len(val_set):
        raise ValueError("Duplicate validation IDs.")

    if train_set & val_set:
        raise ValueError("Training-validation overlap.")

    expected_ids = train_set | val_set

    if len(train_ids) != dataset_config["training_samples"]:
        raise ValueError("Training sample count mismatch.")

    if len(val_ids) != dataset_config["validation_samples"]:
        raise ValueError("Validation sample count mismatch.")

    if len(expected_ids) != dataset_config["total_samples"]:
        raise ValueError("Total sample count mismatch.")

    records = manifest["files"]

    manifest_ids = {
        record["patient_id"] for record in records
    }

    if len(records) != len(manifest_ids):
        raise ValueError("Duplicate manifest records.")

    if manifest_ids != expected_ids:
        raise ValueError("Manifest patient membership mismatch.")

    expected_files = {
        f"{patient_id}.npz"
        for patient_id in expected_ids
    }

    actual_files = {
        path.name
        for path in data_dir.iterdir()
    }

    missing_files = expected_files - actual_files
    unexpected_files = actual_files - expected_files

    if missing_files:
        raise ValueError(
            f"Missing dataset files: {sorted(missing_files)}"
        )

    if unexpected_files:
        raise ValueError(
            f"Unexpected dataset files: {sorted(unexpected_files)}"
        )

    verified_files = 0
    total_bytes = 0

    for record in records:
        patient_id = record["patient_id"]
        expected_filename = f"{patient_id}.npz"

        if record["filename"] != expected_filename:
            raise ValueError(
                f"Filename mismatch: {patient_id}"
            )

        expected_split = (
            "train"
            if patient_id in train_set
            else "validation"
        )

        if record["split"] != expected_split:
            raise ValueError(
                f"Split membership mismatch: {patient_id}"
            )

        path = data_dir / expected_filename

        if not path.is_file():
            raise FileNotFoundError(path)

        file_size = path.stat().st_size

        if file_size != record["size_bytes"]:
            raise ValueError(
                f"File size mismatch: {path.name}"
            )

        if verify_hashes:
            if sha256_file(path) != record["sha256"]:
                raise ValueError(
                    f"SHA-256 mismatch: {path.name}"
                )

        total_bytes += file_size
        verified_files += 1

        if verified_files % 50 == 0:
            print(
                f"Verified {verified_files}/{len(records)} files",
                flush=True
            )

    if total_bytes != manifest["total_size_bytes"]:
        raise ValueError("Total dataset size mismatch.")

    return {
        "dataset_version": manifest["dataset_version"],
        "training_samples": len(train_ids),
        "validation_samples": len(val_ids),
        "total_samples": len(expected_ids),
        "verified_files": verified_files,
        "total_size_bytes": total_bytes,
        "sha256_verification": verify_hashes,
        "split_sha256": dataset_config["split_sha256"],
        "manifest_sha256": dataset_config["manifest_sha256"],
        "status": "PASS"
    }


def save_checkpoint(checkpoint, path):
    """Save a PyTorch checkpoint using atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    torch.save(checkpoint, temporary)

    os.replace(temporary, path)


def prepare_output_directory(path):
    """Prevent accidental overwriting of previous experiments."""
    path = Path(path)

    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f"Experiment output directory is not empty: {path}"
        )

    path.mkdir(parents=True, exist_ok=True)

    return path
