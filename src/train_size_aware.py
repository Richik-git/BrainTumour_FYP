
import argparse
import json
import os
import time
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.amp import autocast, GradScaler

from src.dataset_v3 import BrainTumorPatchDataset
from src.model_v3 import AttentionResidualUNet3D
from src.losses_size_aware import DeepSupervisionSizeAwareTverskyCE

from src.train_ddp import seed_everything, validate

from src.experiment_utils import (
    utc_now,
    load_json,
    save_json,
    sha256_file,
    collect_environment,
    verify_dataset,
    save_checkpoint,
    prepare_output_directory
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    return parser.parse_args()


def validate_config(config):
    """
    Ensure settings that remain hardcoded in the original
    V3 implementation match the experiment configuration.
    """
    expected = {
        "model": {
            "architecture": "AttentionResidualUNet3D",
            "input_channels": 4,
            "output_classes": 4
        },
        "sampling": {
            "patch_size": [64, 64, 64],
            "tumor_aware_probability": 0.85,
            "class_selection": "uniform_among_present_classes",
            "augmentation_enabled": True
        },
        "loss": {
            "name": "DeepSupervisionSizeAwareTverskyCE"
        },
        "training": {
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "mixed_precision": "FP16",
            "initialization": "random"
        },
        "validation": {
            "patch_size": [64, 64, 64],
            "stride": 32,
            "blending": "uniform_logit_averaging",
            "checkpoint_metric": "mean_tumor_dice",
            "absent_class_policy": "exclude_from_dice_average"
        }
    }

    for section, settings in expected.items():
        for key, value in settings.items():
            if config[section][key] != value:
                raise ValueError(
                    f"Unsupported configuration: {section}.{key}"
                )


def setup_distributed():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(hours=2)
    )

    device = torch.device("cuda", local_rank)

    return local_rank, rank, world_size, device


def main():
    args = parse_args()

    config = load_json(args.config)
    validate_config(config)

    model_cfg = config["model"]
    sampling_cfg = config["sampling"]
    loss_cfg = config["loss"]
    train_cfg = config["training"]
    val_cfg = config["validation"]

    local_rank, rank, world_size, device = setup_distributed()
    is_main = rank == 0

    try:
        if world_size != train_cfg["world_size"]:
            raise ValueError("Distributed world size mismatch.")

        seed_everything(train_cfg["seed"], rank)

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        data_dir = Path(args.data_dir)
        output_dir = Path(args.output_dir)

        # Protect the original V3 experiment.
        if output_dir.name == "experiment_v3":
            raise ValueError("Original V3 output is protected.")

        if args.smoke_test:
            if output_dir.name != "smoke_test_v3_size_aware":
                raise ValueError(
                    "Use smoke_test_v3_size_aware for smoke testing."
                )

        # Rank 0 verifies inputs before any training begins.
        preflight_error = [None]

        if is_main:
            try:
                verification = verify_dataset(
                    config=config,
                    data_dir=data_dir,
                    split_path=args.split,
                    manifest_path=args.manifest,
                    verify_hashes=True
                )

                prepare_output_directory(output_dir)

                save_json(
                    verification,
                    output_dir / "dataset_verification.json"
                )

                save_json(
                    config,
                    output_dir / "experiment_config.json"
                )

                save_json(
                    collect_environment(),
                    output_dir / "environment.json"
                )

                shutil.copy2(
                    args.split,
                    output_dir / "split_used.json"
                )

                shutil.copy2(
                    args.manifest,
                    output_dir / "dataset_manifest.json"
                )

                source_dir = Path(__file__).resolve().parent

                source_hashes = {
                    path.name: sha256_file(path)
                    for path in sorted(source_dir.glob("*.py"))
                }

                run_manifest = {
                    "experiment": config["experiment"],
                    "started_at_utc": utc_now(),
                    "status": "RUNNING",
                    "smoke_test": args.smoke_test,
                    "world_size": world_size,
                    "runtime_arguments": vars(args),
                    "config_sha256": sha256_file(args.config),
                    "source_sha256": source_hashes
                }

                save_json(
                    run_manifest,
                    output_dir / "run_manifest.json"
                )

                print("Dataset verification: PASS", flush=True)

            except Exception as error:
                preflight_error[0] = repr(error)

        dist.broadcast_object_list(
            preflight_error,
            src=0
        )

        if preflight_error[0] is not None:
            raise RuntimeError(preflight_error[0])

        split = load_json(args.split)

        train_ids = split["train"]
        val_ids = split["validation"]

        epochs = train_cfg["epochs"]
        workers = train_cfg["workers_per_gpu"]

        # Smoke test settings are intentionally separate.
        if args.smoke_test:
            train_ids = train_ids[:4]
            val_ids = val_ids[:2]
            epochs = 1
            workers = 0

        train_ds = BrainTumorPatchDataset(
            patient_ids=train_ids,
            data_dir=data_dir,
            training=True,
            patch_size=tuple(sampling_cfg["patch_size"]),
            samples_per_patient=sampling_cfg[
                "samples_per_patient"
            ]
        )

        sampler = DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=train_cfg["seed"],
            drop_last=True
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg["per_gpu_batch_size"],
            sampler=sampler,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=(workers > 0),
            drop_last=True
        )

        if len(train_loader) == 0:
            raise ValueError("Empty training loader.")

        model = AttentionResidualUNet3D(
            in_channels=model_cfg["input_channels"],
            num_classes=model_cfg["output_classes"],
            base=model_cfg["base_channels"]
        ).to(device)

        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank
        )

        criterion = DeepSupervisionSizeAwareTverskyCE(
            ce_class_weights=loss_cfg["ce_class_weights"],
            tversky_class_weights=loss_cfg[
                "tversky_class_weights"
            ],
            alpha=loss_cfg["alpha"],
            beta=loss_cfg["beta"],
            smooth=loss_cfg["smooth"],
            aux_half_weight=loss_cfg["aux_half_weight"],
            aux_quarter_weight=loss_cfg["aux_quarter_weight"],
            size_loss_weight=loss_cfg["size_loss_weight"],
            reference_net_voxels=loss_cfg["reference_net_voxels"],
            max_size_weight=loss_cfg["max_size_weight"]
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"]
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=train_cfg["minimum_learning_rate"]
        )

        scaler = GradScaler("cuda", enabled=True)

        history = []
        best_dice = -1.0
        best_epoch = None
        checks_without_improvement = 0

        if is_main:
            save_json(
                {
                    "train": train_ids,
                    "validation": val_ids
                },
                output_dir / "effective_split.json"
            )

            run_manifest["effective_training"] = {
                "epochs": epochs,
                "workers_per_gpu": workers,
                "training_samples": len(train_ids),
                "validation_samples": len(val_ids),
                "steps_per_epoch": len(train_loader),
                "global_batch_size": (
                    train_cfg["per_gpu_batch_size"] * world_size
                )
            }

            save_json(
                run_manifest,
                output_dir / "run_manifest.json"
            )

            print("\nExperiment:", config["experiment"])
            print("Smoke test:", args.smoke_test)
            print("Training samples:", len(train_ids))
            print("Validation samples:", len(val_ids))
            print("World size:", world_size)
            print("Steps per epoch:", len(train_loader))
            print("Epochs:", epochs, flush=True)

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            sampler.set_epoch(epoch)
            model.train()

            running_loss = 0.0

            for step, (images, masks) in enumerate(
                train_loader, 1
            ):
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with autocast("cuda", dtype=torch.float16):
                    outputs = model(images)
                    loss = criterion(outputs, masks)

                # All ranks must agree before backward.
                finite_flag = torch.isfinite(
                    loss.detach()
                ).to(dtype=torch.int32)

                dist.all_reduce(
                    finite_flag,
                    op=dist.ReduceOp.MIN
                )

                if finite_flag.item() == 0:
                    raise FloatingPointError(
                        f"Non-finite loss at epoch {epoch}, "
                        f"step {step}"
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=train_cfg["gradient_clip_norm"]
                )

                scaler.step(optimizer)
                scaler.update()

                running_loss += float(loss.detach())

                if is_main and (
                    args.smoke_test or step % 50 == 0
                ):
                    print(
                        f"Epoch {epoch:03d} | "
                        f"Step {step}/{len(train_loader)} | "
                        f"Loss {loss.item():.4f}",
                        flush=True
                    )

            scheduler.step()

            loss_tensor = torch.tensor(
                running_loss / len(train_loader),
                device=device
            )

            dist.all_reduce(
                loss_tensor,
                op=dist.ReduceOp.SUM
            )

            avg_train_loss = (
                loss_tensor / world_size
            ).item()

            should_validate = (
                (
                    epoch == 1
                    and val_cfg["validate_first_epoch"]
                )
                or epoch % val_cfg["interval_epochs"] == 0
                or (
                    epoch == epochs
                    and val_cfg["validate_final_epoch"]
                )
            )

            dist.barrier()

            stop_flag = torch.zeros(
                1,
                dtype=torch.int32,
                device=device
            )

            if is_main:
                record = {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "validation": None
                }

                print(
                    f"\nEpoch {epoch}/{epochs} | "
                    f"Train loss: {avg_train_loss:.4f}",
                    flush=True
                )

                improved = False

                if should_validate:
                    val_summary = validate(
                        model.module,
                        data_dir,
                        val_ids,
                        device,
                        workers
                    )

                    # Represent unavailable class metrics as null.
                    val_summary = {
                        key: (
                            None
                            if isinstance(value, float)
                            and not np.isfinite(value)
                            else value
                        )
                        for key, value in val_summary.items()
                    }

                    record["validation"] = val_summary

                    val_dice = val_summary["mean_tumor_dice"]

                    if val_dice is None:
                        raise FloatingPointError(
                            "Invalid validation Dice."
                        )

                    print(
                        json.dumps(val_summary, indent=2),
                        flush=True
                    )

                    if val_dice > best_dice:
                        best_dice = val_dice
                        best_epoch = epoch
                        checks_without_improvement = 0
                        improved = True
                    else:
                        checks_without_improvement += 1

                    if (
                        checks_without_improvement
                        >= train_cfg["early_stopping_patience"]
                    ):
                        stop_flag.fill_(1)

                record["seconds"] = round(
                    time.time() - epoch_start, 1
                )

                history.append(record)

                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_dice": best_dice,
                    "best_epoch": best_epoch,
                    "checks_without_improvement": (
                        checks_without_improvement
                    ),
                    "config": config,
                    "architecture": model_cfg["architecture"],
                    "base_channels": model_cfg["base_channels"],
                    "smoke_test": args.smoke_test
                }

                if improved:
                    save_checkpoint(
                        checkpoint,
                        output_dir / config["output"][
                            "best_checkpoint"
                        ]
                    )

                    print(
                        f"Saved best model: {best_dice:.4f}",
                        flush=True
                    )

                save_checkpoint(
                    checkpoint,
                    output_dir / config["output"][
                        "latest_checkpoint"
                    ]
                )

                save_json(
                    history,
                    output_dir / config["output"]["history"]
                )

            dist.broadcast(stop_flag, src=0)

            if stop_flag.item() == 1:
                if is_main:
                    print("Early stopping triggered.")
                break

        if is_main:
            run_manifest.update({
                "status": "COMPLETED",
                "finished_at_utc": utc_now(),
                "completed_epochs": len(history),
                "best_epoch": best_epoch,
                "best_validation_mean_tumor_dice": best_dice,
                "gpu_0_peak_memory_gib": (
                    torch.cuda.max_memory_allocated(device)
                    / 1024**3
                )
            })

            save_json(
                run_manifest,
                output_dir / "run_manifest.json"
            )

            print("\nTraining completed.")
            print("Best epoch:", best_epoch)
            print("Best validation Dice:", best_dice)
            print("Outputs:", output_dir)

        dist.barrier()

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
