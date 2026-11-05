import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

from src.dataset_v3 import BrainTumorPatchDataset, load_split
from src.model_v3 import AttentionResidualUNet3D


PATCH, STRIDE, NUM_CLASSES = 64, 32, 4


def starts(length, patch=PATCH, stride=STRIDE):
    if length <= patch:
        return [0]
    out = list(range(0, length - patch + 1, stride))
    if out[-1] != length - patch:
        out.append(length - patch)
    return out


@torch.no_grad()
def infer(model, image, device):
    _, _, d, h, w = image.shape
    logits_sum = torch.zeros((1, NUM_CLASSES, d, h, w), dtype=torch.float32)
    counts = torch.zeros((1, 1, d, h, w), dtype=torch.float32)
    model.eval()
    for z in starts(d):
        for y in starts(h):
            for x in starts(w):
                patch = image[:, :, z:z+PATCH, y:y+PATCH, x:x+PATCH].to(device)
                with autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits, _, _ = model(patch)
                logits_sum[:, :, z:z+PATCH, y:y+PATCH, x:x+PATCH] += logits.float().cpu()
                counts[:, :, z:z+PATCH, y:y+PATCH, x:x+PATCH] += 1
    return (logits_sum / counts.clamp_min(1)).argmax(dim=1)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--checkpoint", default="outputs/experiment_v3/best_model.pth")
    p.add_argument("--output-dir", default="outputs/experiment_v3")
    p.add_argument("--base", type=int, default=8)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split(args.split)
    ds = BrainTumorPatchDataset(split["validation"], args.data_dir, training=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = AttentionResidualUNet3D(base=args.base).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print("Loaded epoch", ckpt.get("epoch"), "best Dice", ckpt.get("best_val_dice"))

    rows = []
    pooled = np.zeros((4, 4), dtype=np.int64)

    for i, (image, target) in enumerate(loader, 1):
        pred = infer(model, image, device).numpy()
        gt = target[0].numpy()
        row = {"patient_id": split["validation"][i-1]}

        patient_dices, patient_precisions, patient_recalls, patient_ious = [], [], [], []
        for c in (1, 2, 3):
            g, q = gt == c, pred == c
            tp = int(np.logical_and(g, q).sum())
            fp = int(np.logical_and(~g, q).sum())
            fn = int(np.logical_and(g, ~q).sum())
            gt_count = int(g.sum())

            if gt_count == 0:
                dice = precision = recall = iou = np.nan
            else:
                dice = 2 * tp / (2 * tp + fp + fn) if (2*tp+fp+fn) else 0.0
                precision = tp / (tp + fp) if (tp+fp) else 0.0
                recall = tp / (tp + fn) if (tp+fn) else 0.0
                iou = tp / (tp + fp + fn) if (tp+fp+fn) else 0.0

            row[f"class_{c}_dice"] = dice
            row[f"class_{c}_precision"] = precision
            row[f"class_{c}_recall"] = recall
            row[f"class_{c}_iou"] = iou
            if np.isfinite(dice):
                patient_dices.append(dice)
                patient_precisions.append(precision)
                patient_recalls.append(recall)
                patient_ious.append(iou)

        row["mean_dice"] = float(np.mean(patient_dices)) if patient_dices else np.nan
        row["mean_precision"] = float(np.mean(patient_precisions)) if patient_precisions else np.nan
        row["mean_recall"] = float(np.mean(patient_recalls)) if patient_recalls else np.nan
        row["mean_iou"] = float(np.mean(patient_ious)) if patient_ious else np.nan
        rows.append(row)

        encoded = gt.ravel() * 4 + pred.ravel()
        pooled += np.bincount(encoded, minlength=16).reshape(4, 4)
        if i % 10 == 0:
            print(f"Evaluated {i}/{len(ds)}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "validation_metrics_per_patient.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metric_names = ["dice", "precision", "recall", "iou"]
    summary = {}
    for name in metric_names:
        summary[name] = {}
        for c, label in zip((1,2,3), ("edema", "non_enhancing", "enhancing")):
            vals = [r[f"class_{c}_{name}"] for r in rows]
            vals = [v for v in vals if np.isfinite(v)]
            summary[name][label] = float(np.mean(vals))
    summary["patient_average_mean_dice"] = float(np.nanmean([r["mean_dice"] for r in rows]))
    summary["pooled_confusion_matrix_rows_gt_cols_pred"] = pooled.tolist()

    with open(out / "validation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("Saved metrics to", out)


if __name__ == "__main__":
    main()
