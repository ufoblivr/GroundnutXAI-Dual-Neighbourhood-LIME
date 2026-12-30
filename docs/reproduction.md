# Reproducing the experiments

[Overview](../README.md) · [Numerical results](results.md) · [Data source](../CREDITS.md)

Run the commands below from the repository root with assertions enabled. Use a separate output directory for each new training run or photo. Back up earlier output first if you reuse a directory.

## What each command verifies

| Command | Inputs | Output |
|---|---|---|
| `python -B six_leaf/check_six.py` | NumPy and [saved records](../six_leaf/README.md) | Trees, switches, weighted regressions and replay discrepancy |
| `python -B verify.py` | NumPy, shipped tables and estimator | Synthetic fit, counts, threshold and mean checks |
| `python -B verify.py` with `results/outcomes.csv` present | Additional coded outcomes in local edition | Also reconstructs bootstrap intervals and statistical comparisons |
| `python -B replay.py --example` | One saved panel from the local edition | Five-repeat metrics for the example photograph |
| `python -B replay.py` | All 180 local panels | Refit standard, L0 and L4 and check 81 table values to absolute tolerance 1e−9 |
| `python explain.py examples/leaf.jpg` | Vision dependencies and model weights | Fresh classifier inference, one seed and two maps |
| `python explain.py examples/leaf.jpg --compare` | Same, with validation and all five seeds | New score panel plus single-photo comparison |
| `python train.py --audit-only` | Vision dependencies and working dataset | Dataset and five-fold checks |
| `python train.py` | Same plus CUDA | New training run and CatBoost stack |

The statistical check uses Python 3.12 and NumPy 2.3.5. The Linux classifier archive records Torch 2.11.0 and torchvision 0.26.0 with CUDA 13.0. CPU inference also works with the corresponding CPU wheels. Use the same scikit-image 0.25.2 and scikit-learn 1.6.1 when checking segmentation and fold assignment. No cloud account or API token is required.

The public tables support checking reported means and thresholds. Exact bootstraps require the original order of coded outcomes. Panel replay starts from recorded classification probabilities and has no dependency on PyTorch. These are separate checks from retraining a CNN. A fresh training run may vary across platforms, versions and hardware.

## Training

Download the [version 3 processed photographs](https://data.mendeley.com/datasets/22p2vcbxfk/3). Extract only the processed split into `dataset/`. The local bundle already contains it. The loader searches for a single paired train and test folder. Class names can have the suffix `_1`. The strict audit checks the project split, including conflicting filenames and fold sizes. It ignores dot-prefixed files.

```text
dataset/
  train/
    early_leaf_spot_1/   early_rust_1/   healthy_leaf_1/
    late_leaf_spot_1/    nutrition_deficiency_1/   rust_1/
  test/
    ... same six classes ...
```

```bash
python -m pip install -r requirements-vision.txt
python train.py --dataset dataset --output training_run --audit-only
python train.py --dataset dataset --output training_run
python explain.py examples/leaf.jpg --weights training_run --out outputs/new-model
```

The audit expects 7,909 readable training entries before exclusions, 7,893 afterwards, 7,892 distinct training images and 2,451 test entries. It checks eight conflicting image hashes, an identical training pair and no exact train/test pixel overlap. The classifier uses 1,580, 1,579, 1,578, 1,578 and 1,578 validation files per fold. Convolutions operate on 224 × 224 RGB inputs scaled to [0,1]. The model variants initialise without external pretrained weights.

Full training uses CUDA and stores intermediate checkpoints for all 15 training jobs. Allow space for many epochs beyond the final weights. Keep the same input paths and output directory to resume. The entry point was adapted from the classification cells in the project notebook. It removes remote dataset discovery, language generation and notebook UI dependencies. The run signature is derived from the data, training code and environment, so new runs carry their own signatures.

## Model directory

Use a trusted model folder containing `settings.json`, `run_signature.txt`, `stack.cbm` and the five epoch-15 checkpoints per family. The loader understands the training layout `models/<family>/fold_<n>/epoch_15.pt` and the flat local layout `<family>_fold_<n>_epoch_15.pt`. Family names are `mobilenetv3`, `googlenet` and `convnext_small`. Settings and checkpoint identities must match. A stock torchvision model cannot substitute for the custom heads.

## Score a new image

```bash
python explain.py examples/leaf.jpg --weights frozen_ensemble --predict-only
python explain.py examples/leaf.jpg --weights frozen_ensemble --device cpu --batch 8 --out outputs/leaf
python explain.py examples/leaf.jpg --weights frozen_ensemble --compare --out outputs/comparison
```

The first command requires one prediction. The second runs 256 inputs and shows the near rankings for seed 42. The third scores the union of all masks for five repeats, including held-out panels, and takes longer. Reduce `--batch` if memory is limited. Use a different `--out` directory for each photo. Very low-detail photos or unusual segment sizes can fail the strict study design. The program reports that condition instead of silently changing the study.

The output JSON uses probability fractions for class scores and percentage points for estimated patch effects. In the rankings, a positive sign means the model predicts a higher class score with the patch visible. The near and broad effects average over different backgrounds. Mask IDs start at zero. The map shows at most five ranked regions. These regions do not define disease boundaries.

## Panel format and API

`replay.py --panels panels` expects three folders named `Development`, `Holdout_A` and `Holdout_B`. Each contains 60 compressed NumPy files named by the original pixel digest. The exact frozen groups are necessary to match the reference tables. Each file supplies these arrays.

| Key | Contents |
|---|---|
| `labels` | Two-dimensional array of contiguous region IDs, beginning at zero |
| `z`, `p` | Binary visibility matrix and aligned target probability vector. Row zero is intact |
| `small`, `broad`, `standard` | Five index rows with 64, 193 and 256 columns respectively |
| `test_near`, `test_ordinary` | Independent indices for near and broad score checks |
| `pair_near`, `pair_ordinary` | Pairs of row indices with the selected region shown first and hidden second |

The `estimator.fit` API consumes **visibility** arrays. The `probability` and `importance` helpers consume **hidden** indicators. Use target probabilities strictly between 0 and 1 for the log-odds fits. This example reads a single file produced by `--compare`.

```python
from pathlib import Path
import numpy as np
from estimator import fit, importance

file = next(Path("outputs/comparison").glob("*.npz"))
with np.load(file, allow_pickle=False) as panel:
    z, p = panel["z"], panel["p"]
    near, broad = panel["small"][0], panel["broad"][0]
    (small, wide), diagnostics = fit(
        file.stem, 42, panel["labels"],
        z[near], p[near], z[broad], p[broad], method="L0"
    )
    effect_pp = 100 * importance(small, 1.0 - z[near[1:]], 1)
    print(np.argsort(-abs(effect_pp))[:5])
```

The default fit is L0. Substitute `method="L4"` for exposure-based blending. `controls.train` accepts the same seven positional inputs, followed by `z[standard]` and `p[standard]` for the requested seed, and returns fits, diagnostics, counts and shuffled weights. The first element maps all twelve Holdout B method names to their two fitted models.

## Statistical scope

All three main methods use the same test panels. Standard LIME here is the study's probability-scale weighted ridge baseline. It uses an ordinary binary masking design and a free intercept. It is a controlled implementation rather than an invocation of every library default. The two broad answers for L0 and L4 come from a single shared fit. Missing matched pairs are excluded only from the affected metrics. The extra nonadjacent comparison accounts for linked complementary masks between consecutive standard repeats.

The local bundle contains the manuscript as a separate author draft. It is independent of the software checks. Predecessor studies used different samples and criteria. Their outputs must not enter the two-holdout comparison.
