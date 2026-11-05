# Brain Tumour V3 — Kaggle 2×T4 training

This package contains a new experiment pipeline:
- 3D Residual Attention U-Net with two deep-supervision heads
- Tumour-aware patch sampling with 2 fresh patches per training patient per epoch
- Deep-supervision + weighted CE + Tversky loss
- PyTorch DistributedDataParallel (one process per GPU)
- Full 97-patient validation using the same 64³ / stride-32 uniform raw-logit sliding-window inference used by the baseline
- Separate output directory: `outputs/experiment_v3`

## Important experimental controls
- Do not overwrite `outputs/baseline_v1`.
- Training starts from random initialization; it does not load any previous checkpoint.
- Training/validation patient split is read from your existing `split.json`.
- Baseline-compatible inference blending is retained so evaluation is comparable.
- The new model uses `base=12` initially to fit 64³ 3D patches safely on 16 GB T4 cards. Increase only after measuring memory.

## Kaggle setup

Enable **GPU** in Notebook settings. Attach both:
1. Your cached patient dataset containing `BRATS_*.npz`
2. Your source/split dataset containing `split.json` (or attach a dataset with both)

The expected cached patient arrays are:
- `image`: `(D, H, W, 4)`, float-convertible
- `label`: `(D, H, W)`, integer labels 0,1,2,3

### Cell 1 — discover data paths

```python
from pathlib import Path
import os, json

print("GPU environment:")
!nvidia-smi

# Locate the directory containing the cached patient NPZ files.
candidates = []
for root, dirs, files in os.walk("/kaggle/input"):
    names = [x for x in files if x.startswith("BRATS_") and x.endswith(".npz")]
    if len(names) >= 100:
        candidates.append((len(names), Path(root)))

candidates.sort(reverse=True, key=lambda x: x[0])
assert candidates, "Could not find cached BRATS_*.npz files under /kaggle/input"
DATA_DIR = candidates[0][1]
print("DATA_DIR:", DATA_DIR, "| NPZ files:", candidates[0][0])

# Locate split.json and choose the one whose patient IDs match the cache.
split_candidates = list(Path("/kaggle/input").rglob("split.json"))
SPLIT_PATH = None
available = {p.stem for p in DATA_DIR.glob("BRATS_*.npz")}
for candidate in split_candidates:
    try:
        obj = json.loads(candidate.read_text())
        ids = set(obj.get("train", [])) | set(obj.get("validation", []))
        if len(ids) >= 100 and len(ids & available) / max(1, len(ids)) > 0.95:
            SPLIT_PATH = candidate
            break
    except Exception:
        pass
assert SPLIT_PATH is not None, "Could not find matching split.json"
print("SPLIT_PATH:", SPLIT_PATH)

import torch
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available(), "GPU count:", torch.cuda.device_count())
assert torch.cuda.device_count() == 2, "This run is configured for 2 GPUs; check Kaggle accelerator settings."
```

### Cell 2 — upload/extract this ZIP into Kaggle working

Upload `brain_tumor_v3_kaggle.zip` as a Kaggle notebook input dataset, or upload the source files into the notebook session. If attached as an input dataset, locate it:

```python
from pathlib import Path
import shutil, sys

PACKAGE_ROOT = None
for p in Path("/kaggle/input").rglob("train_ddp.py"):
    if p.parent.name == "src":
        PACKAGE_ROOT = p.parent.parent
        break
assert PACKAGE_ROOT is not None, "Attach the V3 package ZIP as a Kaggle dataset and extract it first."

PROJECT = Path("/kaggle/working/BrainTumor_V3")
if PROJECT.exists():
    shutil.rmtree(PROJECT)
shutil.copytree(PACKAGE_ROOT, PROJECT)
print(PROJECT)
```

If using a ZIP file attached as input instead:
```python
import zipfile
zip_path = next(Path("/kaggle/input").rglob("brain_tumor_v3_kaggle.zip"))
PROJECT = Path("/kaggle/working/BrainTumor_V3")
with zipfile.ZipFile(zip_path) as z:
    z.extractall(PROJECT)
```

### Cell 3 — smoke test the model on both GPUs

```python
import sys, torch
sys.path.insert(0, str(PROJECT))
from src.model_v3 import AttentionResidualUNet3D

for gpu in range(2):
    torch.cuda.reset_peak_memory_stats(gpu)
    model = AttentionResidualUNet3D(base=12).cuda(gpu).eval()
    x = torch.randn(1, 4, 64, 64, 64, device=f"cuda:{gpu}")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        y = model(x)
    print(gpu, [tuple(t.shape) for t in y],
          "peak GB", round(torch.cuda.max_memory_allocated(gpu)/1024**3, 2))
    del model, x, y
    torch.cuda.empty_cache()
```

### Cell 4 — launch two-GPU training

```python
%cd /kaggle/working/BrainTumor_V3
!torchrun --standalone --nproc_per_node=2 -m src.train_ddp \
    --data-dir "$DATA_DIR" \
    --split "$SPLIT_PATH" \
    --output-dir outputs/experiment_v3 \
    --epochs 50 \
    --base 12 \
    --batch-size 1 \
    --samples-per-patient 2 \
    --workers 2 \
    --lr 1e-4 \
    --validate-every 5 \
    --patience 4
```

Global batch size is 2 (one 64³ patch per GPU). Each epoch draws 2 patches per training patient, so the training set has 774 patch draws per epoch for 387 patients. With DistributedSampler, the two ranks split those draws evenly.

If CUDA OOM occurs during the smoke test or training, keep `base=12`, reduce `--workers` to 1 or 0 first, and report the exact traceback before changing patch size. Do not silently reduce patch size because it changes the experiment.

### Cell 5 — evaluate best checkpoint on all validation patients

```python
%cd /kaggle/working/BrainTumor_V3
!python -m src.evaluate \
    --data-dir "$DATA_DIR" \
    --split "$SPLIT_PATH" \
    --checkpoint outputs/experiment_v3/best_model.pth \
    --output-dir outputs/experiment_v3 \
    --base 12
```

Outputs:
- `outputs/experiment_v3/best_model.pth`
- `outputs/experiment_v3/training_history.json`
- `outputs/experiment_v3/validation_metrics_per_patient.csv`
- `outputs/experiment_v3/validation_summary.json`

Download or save the complete `outputs/experiment_v3` directory after training.
