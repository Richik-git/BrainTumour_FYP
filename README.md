# Brain Tumour MRI Segmentation — Clean V3 Codebase

This is the curated project codebase for the **V3 experiment actually run in the supplied Kaggle notebook**.

## What is retained

- Raw dataset exploration notebook.
- MRI preprocessing notebook and preprocessing/cache scripts.
- The V3 Kaggle notebook used for the completed two-GPU training and evaluation run.
- Only the V3 model, dataset, loss, distributed training, and evaluation source files.
- The exact V3 training outputs: best checkpoint, training history, validation metrics per patient, and validation summary.
- The existing train/validation split used by the experiment.

## What has been excluded

- Baseline, V2, weighted-loss, and other previous-training scripts.
- Previous model checkpoints and previous experiment outputs.
- Baseline-only visualization notebook and obsolete test files.
- Python bytecode and `__pycache__`.
- Raw MRI data and processed `.npz` patient cache (large data assets; not source code).

No old training checkpoints are carried into this package. The included `best_model.pth` is the V3 checkpoint from the supplied results archive.

## Pipeline order

1. `notebooks/01_dataset_exploration.ipynb`
2. `notebooks/02_preprocessing.ipynb`
3. `src/preprocessing.py` and `src/cache_dataset.py` — create normalized/cropped patient `.npz` cache.
4. `notebooks/03_v3_training_and_evaluation.ipynb` — exact Kaggle notebook for the V3 training and evaluation run.
5. `src/model_v3.py`, `src/dataset_v3.py`, `src/losses_v3.py`, `src/train_ddp.py`, `src/evaluate.py` — V3 implementation.

## Data required to rerun

The raw dataset and processed patient cache are intentionally not included. To rerun preprocessing, place the Medical Segmentation Decathlon `Task01_BrainTumour` dataset at:

`data/raw/Task01_BrainTumour/`

The preprocessing/cache script expects:
- `imagesTr/`
- `labelsTr/`

It writes cached `.npz` files to `data/processed/patients/` and uses `data/splits/split.json`.

For the supplied Kaggle training notebook, attach:
- the processed patient cache containing `BRATS_*.npz`;
- the matching `split.json`;
- the V3 source package (or use this codebase as the source).

The notebook expects two Kaggle GPUs (two Tesla T4s in the completed run).

## V3 experiment result

Best checkpoint: epoch 50  
Validation patient-average mean tumour Dice: **0.697322**

| Region | Dice | Precision | Recall | IoU |
|---|---:|---:|---:|---:|
| Edema | 0.737329 | 0.681468 | 0.833209 | 0.604558 |
| Non-enhancing tumour | 0.598103 | 0.636309 | 0.602505 | 0.453885 |
| Enhancing tumour | 0.762551 | 0.749688 | 0.804287 | 0.661362 |

These are validation results, not independent test-set results.

## Important note about 3D reconstruction

The supplied V3 training notebook and source package cover training and evaluation. They do **not** include a verified V3 prediction-to-3D-reconstruction/volumetric-analysis implementation. That stage should be added as a separate next module/notebook, using the V3 checkpoint and preserving the image geometry/voxel spacing. No previous reconstruction output from the old archive has been relabelled as a V3 result.

## Python packages

The V3 training/evaluation source uses PyTorch, NumPy, and the Python standard library. The raw NIfTI exploration/preprocessing notebooks and scripts additionally use NiBabel, Matplotlib, and tqdm.

For Kaggle, use the environment/version already used for the completed V3 run.
