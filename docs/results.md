# Numerical results and experiment index

[Overview](../README.md) · [Reproduction guide](reproduction.md) · [Figure gallery](figures.md)

All errors are mean absolute errors in probability percentage points. Smaller values indicate closer agreement with the classifier. J denotes signed top-five Jaccard overlap, where higher values mean greater repeatability. The word *ordinary* in column names denotes the broad evaluation condition. The pair mean gives the two matched conditions equal weight. Missing or undefined entries appear as dashes.

## Earlier work

- [Six selected photographs](../six_leaf/README.md) and [all 12 LIME fits](../six_leaf/tables/lime_fits.csv)
- [114-image repeatability analysis](../results/history/lime_framework/summary.csv) and [equal-area test](../results/history/lime_expanded/equal_area_summary.csv)
- [Visibility study](../results/history/lime_visibility/comparison.csv) and [deletion and insertion study](../results/history/lime_spatial/comparison.csv)
- [Earlier sampler, blur, budget and error experiments](../README.md#pilots)

## Classifier confusion matrix

Rows are dataset labels. Columns are predictions. See [exact counts](../results/confusion.csv), [class counts](../results/class_counts.csv), [recall](../results/per_class_recall.csv) and [all training curves](../results/all_folds.csv).

| Class Name | Early Leaf Spot | Early Rust | Healthy Leaf | Late Leaf Spot | Nutrition Deficiency | Rust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| early leaf spot | 342 | 0 | 67 | 0 | 0 | 0 |
| early rust | 0 | 401 | 0 | 0 | 0 | 8 |
| healthy leaf | 0 | 0 | 409 | 0 | 0 | 0 |
| late leaf spot | 2 | 0 | 0 | 403 | 0 | 0 |
| nutrition deficiency | 0 | 0 | 0 | 0 | 410 | 0 |
| rust | 0 | 1 | 0 | 32 | 0 | 376 |

## Methods

Standard is the probability-scale image LIME baseline. Pooled fits one such model to the dual masks. No change holds the original score fixed. LogPool fits a single log-odds model. Enhanced and FreePool allow interactions in a single pooled fit, with a fixed and a free intercept respectively. G is the guided probability-scale model. Separate fits two models without the broad guide. L0 uses the guide. Uniform, Shuffled and L4 blend the coefficients with constant, permuted and exposure-dependent weights respectively. The standard and single-model controls have the same ranking in both conditions.

[Main table at full precision](../results/table1.csv) · [Paired intervals and sample sizes](../results/intervals.csv) · [Control contrasts](../results/controls.csv) · [L4 versus L0](../results/tradeoff.csv)

## Development

Exploratory. One image lacked near matched pairs, so near and combined pair errors use 59 photos.

| Method | Near score | Near change | Broad score | Broad change | Near pair | Broad pair | Pair mean | Near J | Broad J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 8.3257 | 4.1028 | 6.6490 | 11.6652 | 2.4625 | 3.3538 | 2.8563 | 0.5747 | 0.5747 |
| pooled | 3.2068 | 3.2987 | 6.9424 | 7.6137 | 2.1232 | 3.3133 | 2.6683 | 0.5277 | 0.5277 |
| no_change | 2.5415 | 2.5415 | 17.0227 | 17.0227 | 1.8647 | 3.6165 | 2.6681 | — | — |
| LogPool | 1.7622 | 2.0170 | 5.5509 | 6.0592 | 1.4409 | 3.0681 | 2.2005 | 0.6413 | 0.6413 |
| Enhanced | 1.6724 | 1.6724 | 5.3395 | 5.3395 | 1.4266 | 3.0229 | 2.1722 | 0.6630 | 0.6630 |
| FreePool | 1.6152 | 1.8561 | 5.2514 | 5.6365 | 1.3962 | 2.9959 | 2.1439 | 0.6676 | 0.6676 |
| G | 1.3044 | 1.3044 | 6.5301 | 9.7612 | 1.3060 | 3.2965 | 2.2524 | 0.5180 | 0.5690 |
| Separate | 1.1936 | 1.1936 | 5.0827 | 6.2475 | 1.3124 | 2.9775 | 2.0917 | 0.5340 | 0.6584 |
| L0 | 1.1415 | 1.1415 | 5.0827 | 6.2475 | 1.2502 | 2.9775 | 2.0606 | 0.5582 | 0.6584 |
| Uniform | 1.4508 | 1.4508 | 5.0827 | 6.2475 | 1.3221 | 2.9775 | 2.0966 | 0.6153 | 0.6584 |
| Shuffled | 1.4599 | 1.4599 | 5.0827 | 6.2475 | 1.3227 | 2.9775 | 2.0968 | 0.6044 | 0.6584 |
| L4 | 1.4242 | 1.4242 | 5.0827 | 6.2475 | 1.3500 | 2.9775 | 2.1105 | 0.6161 | 0.6584 |

[means](../results/development/means.csv) · [by_class](../results/development/by_class.csv) · [contrasts](../results/development/contrasts.csv) · [tests](../results/development/tests.csv) · [rates](../results/development/rates.csv)

<details>
<summary>Class breakdown for the three main methods</summary>

| Class | Method | Small change | Pair mean | Near J |
| --- | ---: | ---: | ---: | ---: |
| early leaf spot | L0 | 1.6362 | 3.3575 | 0.6368 |
| early leaf spot | L4 | 2.0232 | 3.3085 | 0.6186 |
| early leaf spot | standard | 5.9845 | 3.8408 | 0.5092 |
| early rust | L0 | 2.1414 | 4.0186 | 0.6894 |
| early rust | L4 | 2.6244 | 4.0281 | 0.7376 |
| early rust | standard | 6.5190 | 5.1980 | 0.7370 |
| healthy leaf | L0 | 0.7340 | 0.9454 | 0.5415 |
| healthy leaf | L4 | 0.8661 | 0.9983 | 0.5977 |
| healthy leaf | standard | 1.7630 | 1.3761 | 0.5044 |
| late leaf spot | L0 | 1.8770 | 1.6864 | 0.5075 |
| late leaf spot | L4 | 2.4474 | 1.8562 | 0.5457 |
| late leaf spot | standard | 4.1855 | 1.9653 | 0.5142 |
| nutrition deficiency | L0 | 0.0499 | 0.7106 | 0.4386 |
| nutrition deficiency | L4 | 0.0558 | 0.7109 | 0.5696 |
| nutrition deficiency | standard | 2.2603 | 1.4569 | 0.5879 |
| rust | L0 | 0.4106 | 1.5989 | 0.5352 |
| rust | L4 | 0.5283 | 1.7224 | 0.6275 |
| rust | standard | 3.9044 | 3.3499 | 0.5956 |

</details>

## Holdout A

Sixty correctly classified photos, ten per class. Five repeats per photo.

| Method | Near score | Near change | Broad score | Broad change | Near pair | Broad pair | Pair mean | Near J | Broad J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 8.7496 | 4.0773 | 6.9006 | 11.9234 | 3.0583 | 3.8272 | 3.4427 | 0.5861 | 0.5861 |
| pooled | 3.2473 | 3.1821 | 7.2094 | 7.6967 | 2.4286 | 3.7875 | 3.1081 | 0.5682 | 0.5682 |
| no_change | 2.5926 | 2.5926 | 17.1652 | 17.1652 | 1.9111 | 4.2254 | 3.0683 | — | — |
| G | 1.2702 | 1.2702 | 6.8121 | 9.7582 | 1.2600 | 3.7024 | 2.4812 | 0.5656 | 0.5898 |
| L0 | 1.1358 | 1.1358 | 5.3459 | 6.3607 | 1.1605 | 3.3843 | 2.2724 | 0.6195 | 0.6724 |
| L4 | 1.3862 | 1.3862 | 5.3459 | 6.3607 | 1.2244 | 3.3843 | 2.3043 | 0.6753 | 0.6724 |

[means](../results/holdout_a/means.csv) · [by_class](../results/holdout_a/by_class.csv) · [contrasts](../results/holdout_a/contrasts.csv) · [tests](../results/holdout_a/tests.csv) · [rates](../results/holdout_a/rates.csv)

<details>
<summary>Class breakdown for the three main methods</summary>

| Class | Method | Small change | Pair mean | Near J |
| --- | ---: | ---: | ---: | ---: |
| early leaf spot | L0 | 2.5170 | 4.0490 | 0.6614 |
| early leaf spot | L4 | 3.1904 | 4.0663 | 0.7162 |
| early leaf spot | standard | 8.4722 | 5.4207 | 0.5875 |
| early rust | L0 | 2.0299 | 3.9764 | 0.7865 |
| early rust | L4 | 2.3311 | 4.0026 | 0.8181 |
| early rust | standard | 5.9061 | 6.4456 | 0.7064 |
| healthy leaf | L0 | 0.3666 | 0.7313 | 0.5175 |
| healthy leaf | L4 | 0.4307 | 0.7368 | 0.5931 |
| healthy leaf | standard | 0.8785 | 1.0373 | 0.4807 |
| late leaf spot | L0 | 0.4899 | 0.9947 | 0.5303 |
| late leaf spot | L4 | 0.6085 | 1.0077 | 0.6408 |
| late leaf spot | standard | 1.5285 | 1.3639 | 0.5500 |
| nutrition deficiency | L0 | 0.1306 | 1.0943 | 0.5865 |
| nutrition deficiency | L4 | 0.1423 | 1.0989 | 0.6056 |
| nutrition deficiency | standard | 2.4815 | 1.7742 | 0.5954 |
| rust | L0 | 1.2811 | 2.7887 | 0.6349 |
| rust | L4 | 1.6145 | 2.9135 | 0.6780 |
| rust | standard | 5.1971 | 4.6148 | 0.5963 |

</details>

## Holdout B

Sixty correctly classified photos, ten per class. Five repeats per photo.

| Method | Near score | Near change | Broad score | Broad change | Near pair | Broad pair | Pair mean | Near J | Broad J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 9.2290 | 4.3856 | 8.4094 | 13.1481 | 2.9323 | 4.2858 | 3.6090 | 0.5885 | 0.5885 |
| pooled | 3.7094 | 3.5527 | 8.6785 | 9.2072 | 2.6309 | 4.3194 | 3.4752 | 0.5805 | 0.5805 |
| no_change | 3.1792 | 3.1792 | 20.4499 | 20.4499 | 2.3034 | 4.4416 | 3.3725 | — | — |
| LogPool | 2.2784 | 2.3585 | 7.2599 | 7.5405 | 1.9580 | 4.0350 | 2.9965 | 0.6581 | 0.6581 |
| Enhanced | 2.1825 | 2.1825 | 6.9808 | 6.9808 | 1.9134 | 3.8207 | 2.8670 | 0.6667 | 0.6667 |
| FreePool | 2.1536 | 2.3050 | 6.8680 | 7.1331 | 1.8912 | 3.7912 | 2.8412 | 0.6847 | 0.6847 |
| G | 1.7190 | 1.7190 | 8.2264 | 11.1582 | 1.7896 | 4.1547 | 2.9722 | 0.5060 | 0.6032 |
| Separate | 1.6296 | 1.6296 | 6.7147 | 8.0270 | 1.7161 | 3.8115 | 2.7638 | 0.5149 | 0.6668 |
| L0 | 1.5371 | 1.5371 | 6.7147 | 8.0270 | 1.6696 | 3.8115 | 2.7406 | 0.5525 | 0.6668 |
| Uniform | 1.7791 | 1.7791 | 6.7147 | 8.0270 | 1.7313 | 3.8115 | 2.7714 | 0.6314 | 0.6668 |
| Shuffled | 1.7824 | 1.7824 | 6.7147 | 8.0270 | 1.7367 | 3.8115 | 2.7741 | 0.6115 | 0.6668 |
| L4 | 1.7523 | 1.7523 | 6.7147 | 8.0270 | 1.7490 | 3.8115 | 2.7802 | 0.6376 | 0.6668 |

[means](../results/holdout_b/means.csv) · [by_class](../results/holdout_b/by_class.csv) · [contrasts](../results/holdout_b/contrasts.csv) · [tests](../results/holdout_b/tests.csv) · [rates](../results/holdout_b/rates.csv)

<details>
<summary>Class breakdown for the three main methods</summary>

| Class | Method | Small change | Pair mean | Near J |
| --- | ---: | ---: | ---: | ---: |
| early leaf spot | L0 | 2.6535 | 3.1385 | 0.5291 |
| early leaf spot | L4 | 3.0026 | 3.1025 | 0.5471 |
| early leaf spot | standard | 6.7428 | 3.9213 | 0.5180 |
| early rust | L0 | 2.0357 | 4.2647 | 0.6769 |
| early rust | L4 | 2.3124 | 4.2669 | 0.7619 |
| early rust | standard | 6.8731 | 5.6187 | 0.7020 |
| healthy leaf | L0 | 2.0390 | 3.5634 | 0.5090 |
| healthy leaf | L4 | 2.3564 | 3.6791 | 0.6267 |
| healthy leaf | standard | 4.0736 | 4.4728 | 0.5100 |
| late leaf spot | L0 | 0.9800 | 1.4350 | 0.5890 |
| late leaf spot | L4 | 1.0785 | 1.4598 | 0.6851 |
| late leaf spot | standard | 1.8605 | 1.7519 | 0.5753 |
| nutrition deficiency | L0 | 0.0293 | 0.8869 | 0.4032 |
| nutrition deficiency | L4 | 0.0318 | 0.8885 | 0.5523 |
| nutrition deficiency | standard | 2.0596 | 1.6694 | 0.6368 |
| rust | L0 | 1.4853 | 3.1549 | 0.6075 |
| rust | L4 | 1.7319 | 3.2845 | 0.6525 |
| rust | standard | 4.7042 | 4.2200 | 0.5889 |

</details>

## Benchmark and uncertainty

[All 144 decisions](../results/decisions.csv) use the lower endpoint of a paired 95% bootstrap interval. For errors, gain is reference minus candidate. For stability, it is candidate minus reference. A pass requires the lower endpoint to be strictly greater than the stated bound. The following rows failed for the two proposed methods. In contrast, the main table and interval file give candidate minus standard for all outcomes.

| Holdout | Method | Reference | Measure | Gain | 95% lower | Required above |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | L0 | no_change | Near change | 1.4567 | 0.9569 | 1.0000 |
| A | L0 | standard | Pair mean | 1.1703 | 0.8794 | 1.0000 |
| A | L0 | pooled | Pair mean | 0.8357 | 0.6130 | 1.0000 |
| A | L4 | no_change | Near change | 1.2064 | 0.7882 | 1.0000 |
| A | L4 | standard | Pair mean | 1.1384 | 0.8620 | 1.0000 |
| A | L4 | pooled | Pair mean | 0.8038 | 0.5977 | 1.0000 |
| B | L0 | standard | Pair mean | 0.8685 | 0.6545 | 1.0000 |
| B | L0 | pooled | Pair mean | 0.7346 | 0.5528 | 1.0000 |
| B | L0 | standard | Near J | -0.0360 | -0.0820 | -0.0500 |
| B | L4 | no_change | Near change | 1.4269 | 0.9894 | 1.0000 |
| B | L4 | standard | Pair mean | 0.8288 | 0.6300 | 1.0000 |
| B | L4 | pooled | Pair mean | 0.6949 | 0.5306 | 1.0000 |

![Bootstrap lower bounds with failed comparisons underlined](../figures/figS4.png)

## Diagnostic checks

- [Added value of interactions](../results/interactions.csv). The exploratory L0 improvement in small-change error on development was 0.0014 pp. Its adjusted interval included zero. This is weak evidence for a separate interaction benefit.
- [Reversal example](../results/plots/fig08_reversal.csv). One region in B had a measured mean effect of −3.15 pp near and +6.21 pp broad. L0 captured the signs. L4 missed the near sign. No region passed the reversal rule on A, and 55 of 60 were inconclusive on each holdout. This example was selected after evaluation.
- [Supplementary intervals](../results/plots/figS1_intervals.csv) and [alternative controls](../results/plots/figS2_controls.csv) include sensitivity comparisons. See also the [configuration table](../results/plots/figS3_configurations.csv) and [criterion details](../results/plots/figS4_decisions.csv).
- [Mask area](../results/plots/fig02_area.csv), [sharing weights](../results/plots/fig03_sharing.csv), [trade-off](../results/plots/fig06_tradeoff.csv) and [interaction plots](../results/plots/fig07_interactions.csv) supply numerical figure data.

## Earlier experiments

These experiments informed the project design. The original and fresh sets of 30 leaves and 20 errors used earlier explanations and different budgets. The 20 errors are not evidence about L0 or L4. The development and predecessor experiments below overlap in places. Do not sum their sample sizes or pool their results with the holdouts.

[Earlier fresh-leaf comparison](../results/experiments/earlier_holdout.csv) · [Earlier misclassification comparison](../results/experiments/earlier_misclassified.csv)

**dual ablation 60**  
[by_class](../results/experiments/dual_ablation_60/by_class.csv) · [means](../results/experiments/dual_ablation_60/means.csv)

**dual combo followup**  
[by_class](../results/experiments/dual_combo_followup/by_class.csv) · [contrasts](../results/experiments/dual_combo_followup/contrasts.csv) · [means](../results/experiments/dual_combo_followup/means.csv) · [tests](../results/experiments/dual_combo_followup/tests.csv)

**dual confirm 60**  
[by_class](../results/experiments/dual_confirm_60/by_class.csv) · [contrasts](../results/experiments/dual_confirm_60/contrasts.csv) · [means](../results/experiments/dual_confirm_60/means.csv) · [tests](../results/experiments/dual_confirm_60/tests.csv)

**dual interactions 60**  
[by_class](../results/experiments/dual_interactions_60/by_class.csv) · [contrasts](../results/experiments/dual_interactions_60/contrasts.csv) · [means](../results/experiments/dual_interactions_60/means.csv) · [tests](../results/experiments/dual_interactions_60/tests.csv)

**dual light factorial**  
[by_class](../results/experiments/dual_light_factorial/by_class.csv) · [contrasts](../results/experiments/dual_light_factorial/contrasts.csv) · [factorial](../results/experiments/dual_light_factorial/factorial.csv) · [means](../results/experiments/dual_light_factorial/means.csv) · [tests](../results/experiments/dual_light_factorial/tests.csv)

**dual targeted 60**  
[ablations](../results/experiments/dual_targeted_60/ablations.csv) · [by_class](../results/experiments/dual_targeted_60/by_class.csv) · [contrasts](../results/experiments/dual_targeted_60/contrasts.csv) · [means](../results/experiments/dual_targeted_60/means.csv) · [tests](../results/experiments/dual_targeted_60/tests.csv)
