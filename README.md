# Groundnut leaf classification and Dual-Neighbourhood LIME

We trained **MobileNetV3, GoogLeNet and ConvNeXt** to recognise six groundnut leaf conditions. We then combined their predictions with CatBoost and tested whether LIME could explain **what changed the model’s mind** when parts of a photo were covered.

The combined classifier got **2,341 of 2,451 test photos right (95.51%)**. On a separate evaluation of 120 correctly classified photos, our L0 explanation reduced the average error in predicting small score changes from **4.23 to 1.34 percentage points**. L4 made the top five highlighted regions more repeatable. Both passed **9 of 12** requirements on each holdout.

**Follow one leaf through the project** · [First photo in the original report](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-0) · [Browse all six on GitHub](six_leaf/README.md) · [Run the checks](#quick-start)

> For the interactive version, extract the project and open `START_HERE.html` in a browser. Choose **Early leaf spot** to go straight to the original `#leaf-0` section. The HTML includes its figures and data. GitHub’s file viewer does not run the interactive controls.

[Three CNNs](#cnns) · [CatBoost](#stack) · [Test results](#classification) · [Original LIME](#first-lime) · [Earlier trials](#pilots) · [L0 and L4](#dual) · [Final results](#explanation-results) · [Files](#repository-guide)

<a id="cnns"></a>

## 1. Train three CNNs on the same task

Each convolutional neural network (CNN) sees the same photo and gives six scores that add up to 100%. The models use different filters to recognise patterns. We trained **five copies of each design** on different splits of the training set, giving 15 trained networks.

The dataset comes from Aishwarya Manvikar and Padmanabha Reddy, [*Dataset of groundnut plant leaf images for classification and detection*, Mendeley Data, version 3](https://doi.org/10.17632/22p2vcbxfk.3). The images were collected in the Koppal area of Karnataka, India. See [source, licence and modifications](CREDITS.md).

| Class | Training files used | Test files | Stack correct | Recall |
|---|---:|---:|---:|---:|
| Early leaf spot | 1,322 | 409 | 342 | 83.62% |
| Early rust | 1,064 | 409 | 401 | 98.04% |
| Healthy leaf | 1,454 | 409 | 409 | 100.00% |
| Late leaf spot | 1,491 | 405 | 403 | 99.51% |
| Nutrition deficiency | 1,247 | 410 | 410 | 100.00% |
| Rust | 1,315 | 409 | 376 | 91.93% |
| **Total** | **7,893** | **2,451** | **2,341** | **95.51% overall accuracy** |

The processed source has 7,910 training files. The working copy lacked one hidden early-rust file named `.jpg`. Removing 16 entries with conflicting labels left 7,893 training files representing 7,892 distinct decoded images. The duplicate training pair stayed in one fold. No exact pixel hash crossed the train/test split.

Each fold trained for 15 epochs using AdamW, a learning rate of 0.0003, weight decay of 0.0001 and seed 42. MobileNetV3 and GoogLeNet used batches of 32. ConvNeXt used batches of 16 and mixed precision. At test time we averaged each family’s five probability vectors. The designs are project-specific variants. [Model definitions](classifier.py) · [Training code](train.py) · [225 epoch records](results/all_folds.csv)

### The six examples used below

![The original six groundnut photographs in class order](six_leaf/figures/six-photos.webp)

We took the first correctly classified example of each class from the earlier study list. These six help explain the calculations. Accuracy is measured on **all 2,451 test photographs**. [Image source and credits](CREDITS.md)

Follow the first photo, [dr_0_4986.jpg](six_leaf/reference/dr_0_4986.jpg), labelled **early leaf spot**. Its centre pixel was RGB (144, 202, 152) at 256 × 256. After resizing to 224 × 224 the centre was (141, 199, 149). Dividing by 255 gave (0.5529, 0.7804, 0.5843). The CNNs received a 3 × 224 × 224 array.

<details>
<summary>See the red, green and blue channels for all six photos</summary>

![Each input split into its red, green and blue values](six_leaf/figures/rgb.webp)

[Pixel measurements for all six inputs](six_leaf/tables/pixels.csv)
</details>

### 1.1 MobileNetV3 Large

**2,238 correct · 91.31% accuracy · 6,202,678 parameters per fold**

MobileNetV3 first looks for small patterns, then combines them over larger parts of the image. We added 3 × 3 and 5 × 5 filters, pooling and dense layers with 512 and 256 units before the six outputs.

![The first convolution of the early leaf spot photo in MobileNetV3](six_leaf/figures/first-filter.webp)

For one position in the first filter, the red, green and blue contributions were **−0.1108117 + 0.0772308 + 0.2879785 = 0.2543976**. The bias was zero. This is one intermediate feature. After the remaining layers, the first fold gave early leaf spot a raw score of 7.051378. Converting the six scores to probabilities gave **99.53%** for that class. The five-fold mean was **77.16%**.

<details>
<summary>MobileNetV3 activations and calculations</summary>

![First nine displayed blocks of MobileNetV3 for all six leaves](six_leaf/figures/mobilenet.webp)

[First filter](six_leaf/tables/mobilenet_filter.csv) · [Final scores](six_leaf/tables/mobilenet_logits.csv) · [All module calls](six_leaf/tables/networks/MobileNetV3_module_stats.txt)
</details>

### 1.2 GoogLeNet

**2,323 correct · 94.78% accuracy · 43,838 parameters per fold**

Our compact GoogLeNet variant sends the same features down six paths. One examines individual locations, three use horizontal filters of widths 3, 5 and 7, one uses a square filter and one uses pooling followed by a filter. Joining 24 channels from each path produces 144 channels. The last layers reduce these to 80, 40 and finally six outputs.

This was the strongest individual classifier. Its mean early leaf spot score on the first photo was **99.10%**. On the rust example it narrowly preferred late leaf spot (40.63%) to rust (40.12%).

<details>
<summary>GoogLeNet activations and calculations</summary>

![First nine displayed blocks of the GoogLeNet variant](six_leaf/figures/googlenet.webp)

[First filter](six_leaf/tables/googlenet_filter.csv) · [Final scores](six_leaf/tables/googlenet_logits.csv) · [All module calls](six_leaf/tables/networks/GoogLeNet_module_stats.txt)
</details>

### 1.3 ConvNeXt Small

**2,066 correct · 84.29% accuracy · 51,788,118 parameters per fold**

ConvNeXt processes features through four stages containing 3, 3, 27 and 3 blocks. Filters act on individual channels, the network mixes those channels, and shortcut connections carry earlier information forward. Its five folds gave early leaf spot **65.51%** and healthy leaf **34.38%** on our first photo. Of the three families it had the most parameters and the lowest test accuracy.

<details>
<summary>ConvNeXt activations and calculations</summary>

![First nine displayed blocks of ConvNeXt Small](six_leaf/figures/convnext.webp)

[First filter](six_leaf/tables/convnext_filter.csv) · [Final scores](six_leaf/tables/convnext_logits.csv) · [All module calls](six_leaf/tables/networks/ConvNeXt_module_stats.txt)
</details>

<a id="stack"></a>

## 2. Combine the three predictions with CatBoost

1. During training, each photo received predictions from the fold that had left that photo out. This gave CatBoost examples of how the CNNs behave on unseen inputs.
2. For a test photo, each family supplies six probabilities averaged across five folds. Placing the three lists side by side gives **18 inputs**.
3. CatBoost applies 400 decision trees of depth up to five, trained with learning rate 0.05. Every tree contributes to six running scores.
4. Softmax converts the six totals to percentages. The highest percentage determines the class.

![The 18 input features for each of the six photos, grouped by CNN](six_leaf/figures/features.png)

**One decision path.** On the first photo, tree 1 produced four false answers, then a true answer because GoogLeNet’s early leaf spot probability (0.9909565) exceeded 0.2341798. This selected tree leaf 16 and added **+0.223804** to early leaf spot’s raw score. After 400 trees the score was **6.6976649**, giving **99.6001%** after softmax.

| Photo and true class | MobileNetV3 | GoogLeNet | ConvNeXt | CatBoost | CatBoost runner-up |
|---|---:|---:|---:|---:|---|
| [Early leaf spot](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-0) | 77.16% | 99.10% | 65.51% | **99.60%** | Late leaf spot (0.20%) |
| [Early rust](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-1) | 79.41% | 99.94% | 54.32% | **80.11%** | Rust (19.31%) |
| [Healthy leaf](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-2) | 99.88% | 99.36% | 71.11% | **99.86%** | Nutrition deficiency (0.08%) |
| [Late leaf spot](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-3) | 99.92% | 74.68% | 82.92% | **99.71%** | Early leaf spot (0.24%) |
| [Nutrition deficiency](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-4) | 99.99% | 99.85% | 99.95% | **99.83%** | Early leaf spot (0.10%) |
| [Rust](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-5) | 80.25% | 40.12% | 87.07% | **91.26%** | Late leaf spot (6.02%) |

Each percentage in the four model columns is the probability assigned to the **true class**. For the rust photo, CatBoost picked rust at 91.26% despite GoogLeNet’s narrow preference for late leaf spot. The stack learned how to combine the probabilities and can give a higher score than any individual CNN.

<details>
<summary>Watch the class scores accumulate through 400 trees</summary>

![Cumulative raw scores for all 400 CatBoost trees on each example](six_leaf/figures/trees.png)

[All network folds](six_leaf/tables/fold_predictions.csv) · [18 features](six_leaf/tables/catboost_inputs.csv) · [Tree 1 paths](six_leaf/tables/tree_1_paths.csv) · [All tree decisions](six_leaf/tables/tree_traces/) · [Softmax calculations](six_leaf/tables/catboost_softmax.csv)
</details>

<a id="classification"></a>

## 3. Evaluate the classifier on all 2,451 test photos

| Model | Correct / 2,451 | Accuracy ↑ | Macro F1 ↑ | Log loss ↓ |
|---|---:|---:|---:|---:|
| MobileNetV3-Large variant | 2,238 | 91.31% | 0.9121 | 0.2706 |
| GoogLeNet variant | 2,323 | 94.78% | 0.9473 | 0.1743 |
| ConvNeXt Small variant | 2,066 | 84.29% | 0.8420 | 0.3884 |
| **CatBoost stack** | **2,341** | **95.51%** | **0.9549** | **0.1687** |

The largest error was early leaf spot predicted as healthy, accounting for 67 of 110 mistakes. Another 32 rust photos were classified as late leaf spot.

![Confusion matrices for three CNN families and the stack, by true and predicted class.](figures/confusion_matrices.png)

Accuracy measures how often the top class was right. Macro F1 gives every class equal weight when combining precision and recall. Log loss also penalises confident errors. The gain over GoogLeNet was **18 additional correct predictions**, or **0.73 percentage points**.

<details>
<summary>Training and validation curves across all folds</summary>

![Training and validation histories by CNN family](figures/learning_curves.png)

[All epochs and folds](results/all_folds.csv) · [Test metrics](results/test_comparison.csv) · [Per-class recall](results/per_class_recall.csv) · [Stack confusion matrix](results/confusion.csv)
</details>

<a id="first-lime"></a>

## 4. Split the leaf into regions with SLIC

For [the first photo](six_leaf/Groundnut_Classification_and_LIME_Report.html#leaf-0), our question was simple. **Which parts of this image explain the 99.60% early leaf spot score?** We fixed early leaf spot as the target for every version of this photo, even if a masked version received a different winning label.

SLIC groups nearby pixels with similar colours. We converted the image to CIELAB, placed starting centres, updated the groups over ten passes with compactness 10, then cleaned up disconnected pieces. The requested counts of 40 and 80 produced **28 and 62 connected regions** on this image. Region IDs start at zero and change with the segmentation.

![Ten SLIC passes and final numbered regions for early leaf spot at request 40](six_leaf/figures/slic.webp)

<details>
<summary>Compare the colour channels, starting centres and finer segmentation</summary>

![CIELAB lightness and colour components](six_leaf/figures/lab.webp)

![The two starting grids contain 36 and 81 centres](six_leaf/figures/centres.webp)

![The finer SLIC request yielded 62 connected regions](six_leaf/figures/slic80.webp)

[All 12 segment counts and areas](six_leaf/tables/slic.csv)
</details>

## 5. Cover parts of the image and ask the classifier again

Each region gets a switch. A **1** keeps the original pixels and a **0** fills them with black in this experiment. We made 320 versions per photo and resolution using seed 42. Rows 0–255 trained the explanation, including the original image at row 0. Rows 256–319 tested it. Across six photos and two resolutions that gave **3,840 evaluated inputs**.

![The original image, numbered regions, visibility switches and actual black-masked input](six_leaf/figures/mask.webp)

| Early leaf spot, request 40 | Intact image · mask 0 | First random example · mask 1 |
|---|---:|---:|
| Visible regions | 28 / 28 | 15 / 28 |
| Visible pixel area | 100.00% | 54.16% |
| Actual early leaf spot score | 99.600% | 6.005% |
| Winning class | Early leaf spot | Healthy leaf (47.36%) |
| Weight in the regression | 1.000000 | 0.562754 |
| LIME estimate for early leaf spot | 36.675% | 9.164% |

The classifier changed its prediction after 13 regions were hidden together. This one observation cannot tell us how much any single region contributed. That is why we fitted a model across many combinations.

[Interactive mask explorer](six_leaf/Groundnut_Classification_and_LIME_Report.html#mask) · [Visibility switches](six_leaf/figures/switches.png) · [Inputs to CatBoost](six_leaf/tables/cnn_inputs_by_mask.csv) · [Every score, estimate and error](six_leaf/tables/masks.csv)

## 6. Fit the original LIME explanation with weighted ridge regression

LIME builds a simpler model for one prediction. It assigns one number to each region and adds the numbers for visible regions to a starting value, called the intercept.

1. **Give similar images more weight.** With 15 out of 28 switches on, the distance is `1 − √(15/28) = 0.268075`. The weight is `exp(−0.5 × (0.268075 / 0.25)²) = 0.562754`.
2. **Build the training table.** Each row starts with 1 for the intercept, followed by 28 switches. Its target is the actual early leaf spot probability from CatBoost.
3. **Solve all 29 unknowns together.** Ridge regression minimises the weighted squared errors plus the sum of squared region coefficients. The penalty is 1 and the intercept is unpenalised.
4. **Read the coefficients.** On this photo the intercept was −0.26426. Region 9 contributed +0.04246 when visible, and region 10 contributed +0.07052. These equal **+4.25 and +7.05 percentage points** in this linear approximation.
5. **Predict one mask.** The 15 visible coefficients in mask 1 sum to about +0.35590. Adding −0.26426 gives **0.09164**, or **9.164%**. The classifier actually returned 6.005%, so LIME overshot by 3.159 points.

![Signed effects and the intact-image equation for the first leaf](six_leaf/figures/effects.webp)

<details>
<summary>Inspect the equations and numerical solution</summary>

Write the training table as X, the class probabilities as y and the diagonal matrix of weights as W. With D equal to the identity except for a zero in the intercept position, solve `(XᵀWX + D)β = XᵀWy`. The first entries for this example are A₀₀ = 127.7398, A₀₁ = 60.5697 and A₁₁ = 61.5697. The extra 1 in A₁₁ comes from ridge regularisation. The right side starts with 8.3404 and 3.9910. Solving the whole system gives the intercept, then +0.011976948 for region 0 and the remaining 27 coefficients.

![Weighted regression matrices and solutions at request 40](six_leaf/figures/ridge40.png)

[Request 80 matrices](six_leaf/figures/ridge80.png) · [Numerical checks](six_leaf/tables/regression_systems.csv) · [All 578 coefficients](six_leaf/tables/coefficients.csv) · [Replay code](six_leaf/check_six.py)
</details>

## 7. Test the explanations on unseen masks and individual regions

![Six photos at both SLIC settings with boundaries and signed LIME maps](six_leaf/figures/comparison.webp)

Each row below uses **64 unseen masks per resolution**. K is the number of connected regions. MAE is the average absolute difference in percentage points (pp). R² compares the fit with predicting the weighted average score on those test masks. A negative R² means the average was a better predictor under squared error. Both statistics use the mask weights.

| Photo | K at 40 / 80 | Test R² at 40 ↑ | Test R² at 80 ↑ | MAE at 40 ↓ | MAE at 80 ↓ |
|---|---:|---:|---:|---:|---:|
| Early leaf spot | 28 / 62 | -0.5774 | -3.1504 | 4.98 | 4.27 |
| Early rust | 32 / 69 | 0.1586 | -0.7100 | 2.49 | 3.76 |
| Healthy leaf | 30 / 75 | 0.1717 | -1.0269 | 8.89 | 4.67 |
| Late leaf spot | 28 / 60 | 0.7106 | 0.4636 | 9.54 | 9.95 |
| Nutrition deficiency | 34 / 68 | 0.3316 | 0.2885 | 9.35 | 10.41 |
| Rust | 26 / 66 | 0.3656 | 0.3018 | 9.15 | 8.12 |

**Four of 12 fits had negative test R².** Request 40 gave higher R² on all six examples. MAE sometimes favoured 80 because the two segmentations produce different sets of test scores. On the early leaf spot photo, both explanations missed the intact score badly. They predicted **36.68% and 40.08%** against **99.60%**. For late leaf spot, the coarser fit had R² of 0.711 but predicted **117.66%** on the intact input. A linear model can exceed the probability range.

<details>
<summary>See the predicted and measured scores for every mask</summary>

![Actual and fitted probabilities at request 40, with held-out examples marked](six_leaf/figures/fidelity40.png)

![Actual and fitted probabilities at request 80](six_leaf/figures/fidelity80.png)

[All fit and test results](six_leaf/tables/lime_fits.csv)
</details>

### What happened when we covered just one region?

We separately hid the strongest positive and strongest negative region from each fit, making **24 extra checks**. The direction of the predicted change agreed with the measured direction **16 times out of 24**. This simple count includes very small changes.

| Photo | Request | Hidden region | Predicted change | Measured change |
|---|---:|---:|---:|---:|
| Early leaf spot | 40 | 10 | −7.05 pp | −5.46 pp |
| Early rust | 80 | 29 | −2.82 pp | **+2.59 pp** |
| Healthy leaf | 40 | 17 | −6.20 pp | −1.66 pp |
| Late leaf spot | 40 | 18 | −25.70 pp | −1.47 pp |
| Nutrition deficiency | 80 | 22 | −8.59 pp | −0.00066 pp |
| Rust | 40 | 11 | −11.31 pp | −21.79 pp |

![Measured changes after removing the most positive and negative regions](six_leaf/figures/removal.webp)

[All 24 removals](six_leaf/tables/region_removals.csv) · [Full six-photo notebook](six_leaf/Groundnut_Six_Image_Walkthrough.ipynb) · [One recorded CPU versus archive discrepancy](six_leaf/README.md#replay)

These checks suggested a practical problem. A model trained mostly on heavily covered leaves may struggle to describe what happens when the rest of the leaf stays visible.

<a id="pilots"></a>

## 8. Check whether the problem persists on more photos

The following studies used their own images, masking settings, fit budgets and metrics. Read each comparison within its own row or table. Earlier pixel overlap and later signed region overlap measure different things.

### 8.1 Repeat ordinary LIME and compare explanation maps

We expanded to **114 photographs** with 72 correct predictions and 42 mistakes. Two resolutions and three random seeds gave six initial fits per image. **310 of 684** had negative test R². All six fits were negative for 21 photographs. The top five regions covered 20.42% of the photo at request 40 and 8.44% at request 80. Comparing an equal 5,018 pixels changed overlap across seeds from 0.3602 to 0.3420.

With two independent repeats we evaluated 1,368 test blocks and 87,552 held-out masks. Intersection over union (IoU) divides the area shared by two highlighted maps by their combined area.

| Method | Repeat IoU ↑ | Held-out MAE ↓ | Intact error ↓ | Negative R² blocks ↓ |
|---|---:|---:|---:|---:|
| Original LIME | 0.3462 | 7.07 pp | 33.33 pp | 604 |
| Simple average | 0.4418 | 6.92 pp | **32.92 pp** | 622 |
| Weighted consensus | **0.4671** | **6.19 pp** | 43.78 pp | **346** |

Weighted consensus combined several fits and made repeated maps more similar. Its estimate on the intact photo was worse. The review checks flagged 68 of the 114 explanations. Fourteen explanations for incorrect classifications still passed.

[Class and outcome results](results/history/lime_framework/summary.csv) · [Review flags](results/history/lime_framework/warnings.csv) · [Area coverage](results/history/lime_expanded/coverage.csv) · [Fixed-area results](results/history/lime_expanded/equal_area_summary.csv) · [Equal-area plot](results/history/lime_expanded/equal_area_comparison.png)

### 8.2 Fit closer to the original and test the map directly

We compared 72 configurations and evaluated the selected approach on 60 additional photos with **5,760** separate near-original masks. These left 90–99% of the pixels visible. The candidate used extra near masks, log-odds and a correction for the visible area.

| Configuration | Fit rows | Near MAE ↓ | Ordinary MAE ↓ | Intact error ↓ | Repeat IoU ↑ |
|---|---:|---:|---:|---:|---:|
| Original LIME | 256 | 31.60 pp | 7.18 pp | 37.75 pp | 0.3347 |
| Clipped consensus | 256 | 36.78 pp | 5.84 pp | 43.80 pp | **0.5044** |
| Near-mask consensus | 288 | **7.03 pp** | **5.36 pp** | **3.64 pp** | 0.4637 |

This met **three of four** planned tests. It missed the repeat-overlap requirement. The intact photo was used in fitting. [All configurations](results/history/lime_visibility/comparison.csv) · [Decision thresholds](results/history/lime_visibility/primary_tests.csv) · [Visible-area plot](results/history/lime_visibility/figures/visibility.png)

Next we used all 174 photos to compare removing the most important regions with removing the same area at random. We also compared revealing those regions on a covered image. Relative to original LIME, weighted consensus improved deletion advantage by **3.60 pp** and insertion advantage by **2.20 pp**. Simple averaging improved them by **3.67 and 2.21 pp**. Weighting yielded no clear advantage over simple averaging.

[Deletion and insertion](results/history/lime_spatial/comparison.csv) · [Paired intervals](results/history/lime_spatial/paired_intervals.csv) · [Example of a changing prediction](results/history/lime_spatial/figures/case_switches.png)

### 8.3 Try alternative sampling, stability and budget choices

The 30-photo pilots adapted ideas from earlier explainers. They are project-specific tests. Here Jaccard overlap compares which regions appear in the top five. A signed comparison also requires agreement on the direction of the effect.

| Experiment | Main observation | Trade-off |
|---|---|---|
| [GLIME-inspired sampling](results/history/glime_sampling.md) | Fresh near-image MAE fell from 31.42 to **9.84 pp**. | Ordinary MAE rose from 7.10 to 13.45 pp. |
| [SLICE-inspired filtering and blur](results/history/slice_four_arm.md) | Sign filtering moved positive overlap from 0.482 to 0.477. Adaptive blur reached 0.706. | Blur changed how the classifier responded. The spatial checks remained weak. |
| [Fixed-budget sparse fits](results/history/s_lime_fixed.md) | Raising the budget from 256 to 2,048 moved signed overlap from 0.434 to **0.711**. | This needed eight times as many masks. Fresh near MAE rose from 38.41 to 39.98 pp. |
| [MeLIME-inspired sampling](results/history/melime_sampling.md) | Generated near-image MAE was 5.58 pp, but fresh black-mask MAE was 16.54 pp. | It missed all four planned criteria. |

The near sampler reduced fresh near-image MAE by **23.81 pp** on [30 additional correct predictions](results/history/holdout.md) and **10.50 pp** on [20 mistakes](results/history/misclassified.md). In both groups the larger ordinary budget improved signed overlap by 0.329. This motivated the next question. Could we retain information from broad masks and improve small-change predictions **within 256 fitting inputs**?

<a id="dual"></a>

## 9. Fit two explanations for the same prediction

The final experiment changed the masking colour, the sampling design and the training objective. It also used new evaluation groups. Only comparisons against the standard baseline **within this final experiment** establish the improvements reported below.

The explanation study excluded earlier study photographs and their registered duplicate groups. This removed all 110 classifier mistakes from eligibility. Each study group had ten photographs per class. The 60 development photographs supported exploratory work. Holdouts A and B each contained 60 other photographs, with no registered group shared between them. Similarity screening cannot guarantee that every photo shows a different plant.

![Classifier, SLIC regions, two neighbourhoods and independent validation for a different early leaf spot image](figures/fig1.png)

The worked example here is a **different** early leaf spot image, [dr_4_7409.jpg](examples/leaf.jpg), scored at **61.71%**. The region IDs refer to this image’s own segmentation. The earlier region 9 coefficient of +0.04246 was a probability-scale coefficient for `dr_0_4986.jpg`. The dual model fits changes in log-odds and reports effects back on the probability scale.

### 9.1 Define what to explain

The class with the highest score on the intact image stays fixed even when masking changes the winner. SLIC requests 40 regions with compactness 10. The study images yielded 22–36 connected regions each. Hidden pixels take the rounded mean RGB colour of the intact photo.

### 9.2 Compare two amounts of masking

| Fitting input | Standard LIME | L0 and L4 |
|---|---:|---:|
| Intact image | 1 | 1 shared |
| Small masks covering 1–10% of pixels | — | 63 |
| Complementary broad masks | — | 96 pairs = 192 |
| Ordinary random masks | 255 | — |
| **Distinct inputs per repeat** | **256** | **256** |

Every broad pair shows opposite sets of regions. Each region is hidden exactly 96 times across the broad masks. Small masks favour underrepresented regions and preserve area bands. The two approaches have the same fitting query count. Their CPU time and memory needs may differ.

![A single leaf with small masks and complementary broad masks, plus the actual distribution of hidden area.](figures/fig2.png)

### 9.3 Learn the two explanations

**L0** fits a broad weighted ridge regression to changes in log-odds. An anchored near regression matches the intact prediction exactly and learns how the score changes when small regions disappear. Its penalty pulls the individual coefficients toward scaled broad estimates. The observed near responses determine the scale and penalty strength. Both regressions allow selected adjacent regions to interact. The implementation combines 30 reweighted fits for each repeat.

**L4** adds one step after L0. If patch *j* was hidden *n* times among the 63 near masks, the weight assigned to its scaled broad estimate is **4 / (4 + n)**. At zero exposures it gets all the weight, at four it gets half, and at twelve it gets a quarter. The broad model, intercept and interactions remain unchanged.

![L0 guides the near fit during training. L4 also adjusts each patch after fitting according to exposure.](figures/fig3.png)

### 9.4 Check predictions on unseen masks

- **Score error** measures how far an explanation’s predicted class score is from the classifier’s score.
- **Change error** measures how closely it predicts a rise or fall from the intact score. Anchoring makes near score and change errors identical for L0 and L4.
- **Matched effect error** measures the change when only one preselected patch switches between hidden and visible. The combined measure gives near and broad conditions equal weight.
- **Stability** measures how often the five highest-ranked regions and their signs agree across five repeats. Signed Jaccard overlap ranges from 0 to 1. It ignores ordering within each top-five set.

Scores were checked on 64 held-out masks per condition. A separate paired test varied one region per image. Seeds 42–46 gave ten repeat comparisons. Statistical intervals used 20,000 paired resamples of photographs within class. Repeats of the same photo stayed together.

<a id="explanation-results"></a>

## 10. Compare L0 and L4 with standard LIME

### Combined holdouts

The classifier stayed fixed throughout. The 68.42% improvement measures how well the explanation predicts changes in a class score. Classification accuracy remains 95.51% on the full test set.

Values are means across 120 equally weighted photographs. Errors are mean absolute errors in probability percentage points (pp). Relative reductions use unrounded means. For overlap, higher is better.

| Measure | Standard LIME | L0 | L4 | L0 vs standard | L4 vs standard |
|---|---:|---:|---:|---:|---:|
| Small-change error ↓ | 4.2315 | **1.3365** | 1.5693 | 68.42% lower | 62.91% lower |
| Near score error ↓ | 8.9893 | **1.3365** | 1.5693 | 85.13% lower | 82.54% lower |
| Broad change error ↓ | 12.5357 | **7.1938** | **7.1938** | 42.61% lower | 42.61% lower |
| Combined matched effect error ↓ | 3.5259 | **2.5065** | 2.5423 | 28.91% lower | 27.90% lower |
| Near signed overlap ↑ | 0.5873 | 0.5860 | **0.6564** | 0.22% lower | 11.78% higher |

### Results by holdout

| Group | Method | Small-change error ↓ | Broad score error ↓ | Matched effect error ↓ | Near overlap ↑ | Broad overlap ↑ |
|---|---|---:|---:|---:|---:|---:|
| A | Standard | 4.0773 | 6.9006 | 3.4427 | 0.5861 | 0.5861 |
| A | **L0** | **1.1358** | 5.3459 | **2.2724** | 0.6195 | 0.6724 |
| A | L4 | 1.3862 | 5.3459 | 2.3043 | **0.6753** | 0.6724 |
| B | Standard | 4.3856 | 8.4094 | 3.6090 | 0.5885 | 0.5885 |
| B | **L0** | **1.5371** | 6.7147 | **2.7406** | 0.5525 | 0.6668 |
| B | L4 | 1.7523 | 6.7147 | 2.7802 | **0.6376** | 0.6668 |

L0 reduced small-change error by **2.94 pp** on A (paired 95% interval 2.55–3.36) and **2.85 pp** on B (2.40–3.30). L4 increased near overlap over L0 by 0.0558 and 0.0851. That extra consistency came with 22.0% and 14.0% higher near score error. L0’s stability relative to standard LIME changed direction across the two groups.

![Accuracy and repeatability measured on the same photographs with paired differences between L4 and L0.](figures/fig6.png)

[Full results and controls](docs/results.md) · [Unrounded means](results/table1.csv) · [Paired intervals](results/intervals.csv) · [Trade-off](results/tradeoff.csv) · [Every test decision](results/decisions.csv)

## 11. Read the highlighted patches

![Examples from all six classes with top-five rankings for standard LIME, L0 and L4.](figures/fig5.png)

| Original leaf | L0 · near | L4 · near |
|:---:|:---:|:---:|
| ![Early leaf spot test photo](examples/leaf.jpg) | ![Top five patches from L0](examples/L0.png) | ![Top five patches from L4](examples/L4.png) |

*Reproduced from the packaged classifier at seed 42. Blue supports the predicted class. Pink opposes it. [Photo credits and edits](CREDITS.md).*

For the example leaf, SLIC found 29 regions. Region 9 was hidden in only two near training images but in 96 broad images. Both L0 and L4 ranked it first in repeat 42. L4 assigned two-thirds of its extra blend to the scaled broad coefficient. The estimated average effect of showing the patch fell from **+40.36 pp** to **+35.59 pp**. Those averages span many backgrounds. They are neither lesion areas nor the confidence drop of one actual mask.

<details>
<summary>Worked check where both explanations got the direction wrong</summary>

![Paired masks with a single region toggled and measured and predicted changes.](figures/fig4.png)

Showing region 26 raised the measured score from 55.119% to 56.365%. L0 and L4 predicted average changes of −0.772 and −0.562 pp for this pair. Both missed the direction. A good overall score prediction cannot validate every highlighted patch.

</details>

## 12. Check what the study establishes

**What did guidance itself add?** On Holdout B, the same dual approach with guidance disabled had 1.6296 pp small-change error. L0 reduced this to 1.5371 pp, a gain of 0.0925 pp (95% interval 0.0543–0.1362). The larger comparison with standard LIME includes several design changes. The full 68.42% reduction cannot be credited to guidance alone.

**Where did it fall short?** Both methods missed the matched-effect margins against standard and pooled LIME on both holdouts. The third miss was the small-change margin against the unchanged-score baseline, except for L0 on B, where it was the stability margin against standard LIME. The study required all 12 lower confidence bounds to clear their thresholds. [Decision matrix](figures/figS4.png).

**What remains uncertain?** This study uses one dataset, one frozen classifier, correct predictions and one mean-colour fill. A highlighted patch describes classifier behaviour under masking. No expert lesion masks establish biological correctness. The strongest controls narrowed several gains. The choice of L0 as the main variant followed both evaluations. Holdout A originally prioritised L4, and Holdout B specified focused control comparisons.

Future tests could include mistakes, another classifier and dataset, expert disease masks, alternative fills and new comparisons with other explainers. These are open questions.

## Quick start

Run commands from the repository root. Python 3.12 and NumPy 2.3.5 are sufficient for the first check.

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python -B six_leaf/check_six.py
python -B verify.py
```

[Open the walkthrough notebook](walkthrough.ipynb) to explore the tables and run the same checks interactively.

The first check reconstructs the six-photo results. The second runs both estimators on synthetic inputs, checks the confusion matrix, cross-checks 81 aggregate results and checks all 144 benchmark decisions. It also prints the two-holdout summaries. No GPU, model download, sign-in or private file is needed for this check.

[Original report and notebook instructions](six_leaf/README.md#replay) · [How to reproduce the final study](docs/reproduction.md)

In the complete local edition, run `python -B replay.py` to refit standard LIME, L0 and L4 from the 180 saved classifier response panels. This verifies the main means without retraining the networks.

### Explain one photo

The GitHub edition includes the source, an [example photograph](examples/leaf.jpg), results and figures. Large model files, training photos and per-photo archives stay outside Git. To score photographs, use a trusted copy of the 15 final checkpoints with the CatBoost model, or [train from the processed dataset](docs/reproduction.md#training). The full local bundle places them in `frozen_ensemble/`.

```bash
python -m pip install -r requirements-vision.txt
python explain.py examples/leaf.jpg --weights frozen_ensemble --out outputs/leaf
```

The example’s recorded class is **early leaf spot**, with an ensemble score of **61.71%**. The command writes `scores.json`, `regions.npy`, `L0.png` and `L4.png`. Blue marks patches supporting the predicted class and pink marks patches working against it. Each view shows up to five regions, ranked by the magnitude of their estimated average effect. Add `--predict-only` for classification alone or `--compare` for the five-repeat standard/L0/L4 evaluation. The full comparison uses additional inputs and takes longer.

[Setup, panel replay, training and troubleshooting](docs/reproduction.md)

## Repository guide

| Path | Contents |
|---|---|
| [START_HERE.html](START_HERE.html) | Offline entry page with a direct link to each case in the original report |
| [six_leaf/](six_leaf/README.md) | Full HTML report, walkthrough notebook, six inputs, tree paths, regression tables and verification code |
| [results/history/](results/history/) | Equal area, consensus, masking, replication and earlier sampling experiments |
| [train.py](train.py) · [classifier.py](classifier.py) | Data audit, five-fold training, stacking and inference |
| [mask_design.py](mask_design.py) | Near masks, broad pairs and independent validation panels |
| [estimator/](estimator/) · [controls.py](controls.py) | Frozen estimator and comparison methods |
| [explain.py](explain.py) · [replay.py](replay.py) · [verify.py](verify.py) | Photo demo, panel replay and checks |
| [results/](results/) · [results guide](docs/results.md) | Classifier, explanation, control and historical experiment tables |
| [figures/](figures/) · [illustrated guide](docs/figures.md) | Eight main figures, four supplementary figures and two training plots |
| [Reproduction guide](docs/reproduction.md) | Training settings, file formats and verification scope |
| [Credits and references](CREDITS.md) | Image source, modifications, project rights and related research |

This is research software for studying model behaviour. Field diagnosis and treatment decisions are outside the evaluation.
