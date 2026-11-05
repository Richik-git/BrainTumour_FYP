import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.amp import autocast, GradScaler

from src.dataset_v3 import BrainTumorPatchDataset, load_split
from src.model_v3 import AttentionResidualUNet3D
from src.losses_v3 import DeepSupervisionTverskyCE


PATCH = 64
STRIDE = 32
NUM_CLASSES = 4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--output-dir", default="outputs/experiment_v3")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--base", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=1, help="Per GPU")
    p.add_argument("--samples-per-patient", type=int, default=2)
    p.add_argument("--workers", type=int, default=2, help="Per GPU")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--validate-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=4, help="Validation checks")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return local_rank, rank, world_size, torch.device("cuda", local_rank)


def seed_everything(seed, rank):
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_starts(length, patch, stride):
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


@torch.no_grad()
def predict_volume(model, image, device):
    """Baseline-compatible uniform sliding-window averaging of raw logits."""
    model.eval()
    _, _, depth, height, width = image.shape
    logits_sum = torch.zeros((1, NUM_CLASSES, depth, height, width), dtype=torch.float32)
    counts = torch.zeros((1, 1, depth, height, width), dtype=torch.float32)

    for d in get_starts(depth, PATCH, STRIDE):
        for h in get_starts(height, PATCH, STRIDE):
            for w in get_starts(width, PATCH, STRIDE):
                patch = image[:, :, d:d+PATCH, h:h+PATCH, w:w+PATCH].to(
                    device, non_blocking=True
                )
                with autocast("cuda", dtype=torch.float16):
                    logits, _, _ = model(patch)
                logits = logits.float().cpu()
                logits_sum[:, :, d:d+PATCH, h:h+PATCH, w:w+PATCH] += logits
                counts[:, :, d:d+PATCH, h:h+PATCH, w:w+PATCH] += 1
    return logits_sum / counts.clamp_min(1)


def patient_dice(pred, target):
    vals = []
    by_class = {}
    for c in (1, 2, 3):
        gt = target == c
        pr = pred == c
        gt_n = int(gt.sum())
        if gt_n == 0:
            by_class[str(c)] = None
            continue
        score = (2.0 * (gt & pr).sum().item()) / (
            gt_n + int(pr.sum())
        )
        by_class[str(c)] = float(score)
        vals.append(float(score))
    return by_class, float(np.mean(vals)) if vals else float("nan")


@torch.no_grad()
def validate(model, data_dir, val_ids, device, workers):
    val_ds = BrainTumorPatchDataset(
        val_ids, data_dir, training=False, samples_per_patient=1
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=(workers > 0)
    )
    class_scores = {1: [], 2: [], 3: []}
    patient_means = []
    for i, (images, masks) in enumerate(val_loader, 1):
        logits = predict_volume(model, images, device)
        pred = logits.argmax(dim=1)[0]
        scores, mean_score = patient_dice(pred, masks[0])
        for c in (1, 2, 3):
            if scores[str(c)] is not None:
                class_scores[c].append(scores[str(c)])
        if np.isfinite(mean_score):
            patient_means.append(mean_score)
        if i % 10 == 0:
            print(f"  Validation patients: {i}/{len(val_ds)}", flush=True)

    summary = {
        "mean_tumor_dice": float(np.mean(patient_means)),
        "edema_dice": float(np.mean(class_scores[1])),
        "non_enhancing_dice": float(np.mean(class_scores[2])),
        "enhancing_dice": float(np.mean(class_scores[3])),
        "class_patient_counts": {str(c): len(class_scores[c]) for c in (1, 2, 3)}
    }
    return summary


def main():
    args = parse_args()
    local_rank, rank, world_size, device = setup()
    is_main = rank == 0
    seed_everything(args.seed, rank)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    split = load_split(args.split)
    train_ids = split["train"]
    val_ids = split["validation"]

    if is_main:
        print(f"DDP world size: {world_size}")
        print(f"GPUs: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
        print(f"Train patients: {len(train_ids)} | Validation patients: {len(val_ids)}")
        print(f"Training patches per epoch: {len(train_ids) * args.samples_per_patient}")
        print(f"Per-GPU batch: {args.batch_size} | Global batch: {args.batch_size * world_size}")
        print(f"Data directory: {data_dir}")

    train_ds = BrainTumorPatchDataset(
        train_ids, data_dir, training=True,
        patch_size=(PATCH, PATCH, PATCH),
        samples_per_patient=args.samples_per_patient
    )
    train_sampler = DistributedSampler(
        train_ds, num_replicas=world_size, rank=rank,
        shuffle=True, seed=args.seed, drop_last=True
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=(args.workers > 0), drop_last=True
    )

    model = AttentionResidualUNet3D(
        in_channels=4, num_classes=NUM_CLASSES, base=args.base
    ).to(device)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    criterion = DeepSupervisionTverskyCE().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = GradScaler("cuda", enabled=True)

    output_dir = Path(args.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    best_dice = -1.0
    checks_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0

        for step, (images, masks) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())

        scheduler.step()
        train_loss_tensor = torch.tensor(
            running_loss / max(1, len(train_loader)), device=device
        )
        dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
        avg_train_loss = (train_loss_tensor / world_size).item()

        should_validate = (epoch == 1 or epoch % args.validate_every == 0
                           or epoch == args.epochs)

        if is_main:
            print(
                f"\nEpoch {epoch:03d}/{args.epochs} | "
                f"train_loss={avg_train_loss:.4f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True
            )

        if should_validate:
            # All ranks stop training. Rank 0 performs full-volume validation
            # using its local model replica; rank 1 waits at the barrier.
            dist.barrier()
            if is_main:
                val_summary = validate(
                    model.module, data_dir, val_ids, device, args.workers
                )
                val_dice = val_summary["mean_tumor_dice"]
                print("Validation:", json.dumps(val_summary, indent=2), flush=True)

                record = {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "validation": val_summary,
                    "seconds": round(time.time() - epoch_start, 1)
                }
                history.append(record)

                if val_dice > best_dice:
                    best_dice = val_dice
                    checks_without_improvement = 0
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": model.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "best_val_dice": best_dice,
                        "config": vars(args),
                        "architecture": "AttentionResidualUNet3D",
                        "base_channels": args.base,
                    }, output_dir / "best_model.pth")
                    print(f"  Saved new best checkpoint: Dice={best_dice:.4f}", flush=True)
                else:
                    checks_without_improvement += 1

                with open(output_dir / "training_history.json", "w") as f:
                    json.dump(history, f, indent=2)

                if checks_without_improvement >= args.patience:
                    stop_flag = 1
                else:
                    stop_flag = 0
            else:
                stop_flag = 0

            flag = torch.tensor(stop_flag, device=device, dtype=torch.int32)
            dist.broadcast(flag, src=0)
            dist.barrier()
            if flag.item() == 1:
                if is_main:
                    print("Early stopping triggered.", flush=True)
                break

        else:
            dist.barrier()

    if is_main:
        print(f"\nTraining finished. Best validation Dice: {best_dice:.4f}")
        print(f"Checkpoint: {output_dir / 'best_model.pth'}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(
                    f"GPU {i} peak allocated: "
                    f"{torch.cuda.max_memory_allocated(i) / 1024**3:.2f} GB"
                )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
