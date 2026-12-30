# Six photographs, from RGB pixels to LIME

[Back to the full study](../README.md) · [Open the original offline report](Groundnut_Classification_and_LIME_Report.html#overview) · [Jump to the first leaf](Groundnut_Classification_and_LIME_Report.html#leaf-0) · [Notebook](Groundnut_Six_Image_Walkthrough.ipynb)

This is the earlier black-mask experiment. The original interactive HTML is preserved in full, including the figures, mask selector, calculations and individual leaf records. Download or extract the file and open it in a modern browser. It works offline. To jump to a case, open `../START_HERE.html` and choose a photo.

![Original six photos](figures/six-photos.webp)

| ID | Open offline at | Source photograph | Prediction | Runner-up |
|---|---|---|---:|---|
| ELS | [Early leaf spot](Groundnut_Classification_and_LIME_Report.html#leaf-0) | [dr_0_4986.jpg](reference/dr_0_4986.jpg) | 99.60% | Late leaf spot (0.20%) |
| ER | [Early rust](Groundnut_Classification_and_LIME_Report.html#leaf-1) | [dr_0_4683.jpg](reference/dr_0_4683.jpg) | 80.11% | Rust (19.31%) |
| HL | [Healthy leaf](Groundnut_Classification_and_LIME_Report.html#leaf-2) | [dr_0_4012.jpg](reference/dr_0_4012.jpg) | 99.86% | Nutrition deficiency (0.08%) |
| LLS | [Late leaf spot](Groundnut_Classification_and_LIME_Report.html#leaf-3) | [dr_0_4152.jpg](reference/dr_0_4152.jpg) | 99.71% | Early leaf spot (0.24%) |
| ND | [Nutrition deficiency](Groundnut_Classification_and_LIME_Report.html#leaf-4) | [dr_0_1626.jpg](reference/dr_0_1626.jpg) | 99.83% | Early leaf spot (0.10%) |
| R | [Rust](Groundnut_Classification_and_LIME_Report.html#leaf-5) | [dr_0_9174.jpg](reference/dr_0_9174.jpg) | 91.26% | Late leaf spot (6.02%) |

These are selected correct classifications. Each code identifies the same example across the files. In a spreadsheet import `bits` in `masks.csv` as text to preserve the switch order.

## Follow the calculation

| Step | What to look for | Records |
|---|---|---|
| [1 · Input](Groundnut_Classification_and_LIME_Report.html#input) | Each photo becomes a 224 × 224 RGB tensor. | [Files and pixel checksums](reference/selected_leaves.csv) · [Pixel values](tables/pixels.csv) |
| [2 · CNNs](Groundnut_Classification_and_LIME_Report.html#cnn) | Hook outputs from the three networks, including intermediate feature statistics. | [Layer counts](tables/layer_counts.csv) · [Network details](tables/networks/) · [All fold predictions](tables/fold_predictions.csv) |
| [3 · Stacking](Groundnut_Classification_and_LIME_Report.html#stack) | Eighteen inputs, 400 tree paths for each photo and six final probabilities. | [Inputs](tables/catboost_inputs.csv) · [Tree 1](tables/tree_1_paths.csv) · [All paths](tables/tree_traces/) · [Softmax](tables/catboost_softmax.csv) · [Predictions](tables/classifications.csv) |
| [4 · SLIC](Groundnut_Classification_and_LIME_Report.html#slic) | Both settings use compactness 10. IDs are local to one photo and one segmentation. | [Region counts and sizes](tables/slic.csv) |
| [5 · Masking](Groundnut_Classification_and_LIME_Report.html#mask) | Choose the leaf, resolution and row 0–319. See what disappears and how the winner changes. | [First mask](tables/mask_examples.csv) · [Winner changes](tables/winner_changes.csv) · [18 inputs per row](tables/cnn_inputs_by_mask.csv) · [All 3,840 rows](tables/masks.csv) |
| [6 · Regression](Groundnut_Classification_and_LIME_Report.html#lime) | A weighted probability-scale ridge fit uses rows 0–255. | [Matrix entries](tables/regression_systems.csv) · [578 coefficients](tables/coefficients.csv) · [12 fitted models](tables/lime_fits.csv) |
| [7 · Checks](Groundnut_Classification_and_LIME_Report.html#test) | Test on rows 256–319, then hide selected regions individually. | [Single-region removals](tables/region_removals.csv) · [Replay comparison](tables/replay_comparison.csv) |

## All 12 results

The classifier and LIME columns below refer to the original uncovered photo. LIME outputs are raw estimates and can exceed 100%. Weighted R² and mean absolute error (MAE) use the same weights as the respective fit and test rows.

| Leaf | Request | Final regions | Classifier | LIME | Fit R² | Test R² | Test MAE (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ELS | 40 | 28 | 99.60% | 36.68% | 0.47780 | -0.57743 | 4.97997 |
| ELS | 80 | 62 | 99.60% | 40.08% | 0.41834 | -3.15040 | 4.27383 |
| ER | 40 | 32 | 80.11% | 25.36% | 0.39131 | 0.15863 | 2.48892 |
| ER | 80 | 69 | 80.11% | 43.16% | 0.60570 | -0.71000 | 3.76088 |
| HL | 40 | 30 | 99.86% | 43.04% | 0.38595 | 0.17169 | 8.89054 |
| HL | 80 | 75 | 99.86% | 44.09% | 0.43236 | -1.02686 | 4.67287 |
| LLS | 40 | 28 | 99.71% | 117.66% | 0.75894 | 0.71061 | 9.53919 |
| LLS | 80 | 60 | 99.71% | 115.59% | 0.67069 | 0.46362 | 9.94736 |
| ND | 40 | 34 | 99.83% | 120.27% | 0.52220 | 0.33161 | 9.34596 |
| ND | 80 | 68 | 99.83% | 116.08% | 0.46643 | 0.28847 | 10.40529 |
| R | 40 | 26 | 91.26% | 53.80% | 0.61018 | 0.36559 | 9.15240 |
| R | 80 | 66 | 91.26% | 56.20% | 0.64177 | 0.30180 | 8.11818 |

![Comparison of boundaries and signed maps](figures/comparison.webp)

<a id="replay"></a>

## Reproduce the recorded calculations

From the repository root, install the small dependency set and run the check.

```bash
python -m pip install -r requirements.txt
python -B six_leaf/check_six.py
```

[check_six.py](check_six.py) uses NumPy and the recorded rows. It verifies tree paths and summed increments, six softmax outputs per photo, mask identity, pixel areas and weights. It recomputes the 12 ridge fits and compares all 578 coefficients, 3,840 estimates and the fit and test metrics at the precision available in the CSVs. The original notebook also compared the linear solve with scikit-learn Ridge.

**One known difference.** For 3,839 of 3,840 inputs the six probabilities in the recorded CPU run and the earlier archive agreed within 0.000001. The exception was nutrition deficiency, request 80, row 156. The CPU run gave **81.7373%** and the archive **78.2528%**, a difference of **3.4845 pp**. Both predicted nutrition deficiency. A GoogLeNet rust input lay about 7.45 × 10⁻⁹ from a tree threshold. A probe moving it across the threshold changed two trees and reproduced the archive result. The original cause is unresolved. The tables here use the CPU report for all 12 fits.

[Specific row](tables/replay_difference.csv) · [Threshold check](tables/threshold_probe.csv) · [Earlier fit metrics](reference/fit_metrics.csv) · [Mask and model settings](reference/protocol.json)

### Run the complete forward pass

The portable notebook contains all 123 cells, with outputs cleared for GitHub. The complete local edition also has `six_leaf/Executed_Six_Image_Walkthrough.ipynb` with saved outputs and the unmodified notebook under `private/notebooks/`. The original report already contains the outputs for offline reading.

1. Use Python 3.13 with the vision packages, Jupyter and the original 15 checkpoints and CatBoost model under `frozen_ensemble/`. The notebook checks the run signature. A separately trained stack can produce different predictions.
2. From the project root, run the commands below and choose this environment’s kernel.
3. Run the notebook in order. The full CPU pass evaluates thousands of inputs and can take tens of minutes or longer. The numerical replay above skips this inference step.

```bash
python -m pip install -r requirements-vision.txt jupyterlab
python -m jupyter lab six_leaf/Groundnut_Six_Image_Walkthrough.ipynb
```

The [reference directory](reference/) includes only the six source photos and the earlier numeric records needed here. These include the resized arrays, SLIC labels, mask switches and class scores. The [image credits](../CREDITS.md) apply to the originals and the derived images.
