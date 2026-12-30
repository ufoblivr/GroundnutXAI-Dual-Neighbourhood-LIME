# Frozen LIME explainer on held-out classifier errors

[Study sequence](../../README.md#pilots) · [All project results](../../docs/results.md)

## Mode averages

| Mode | Positive Jaccard | Signed Jaccard | Ordinary MAE | Saved near MAE | Fresh near MAE | Fresh change MAE |
| --- | --- | --- | --- | --- | --- | --- |
| Ordinary ridge 256 | 0.408 | 0.385 | 6.67 | 31.08 | 29.81 | 29.88 |
| GLIME near-intact 256 | 0.401 | 0.381 | 14.84 | 20.37 | 19.31 | 26.32 |
| Ordinary ridge 2,048 | 0.703 | 0.714 | 5.71 | 34.79 | 32.68 | 30.53 |

## Comparison with the correctly classified holdout

| Contrast | Errors | 95% interval | Positive / negative leaves | Correct, all classes | Correct, same class mix |
| --- | --- | --- | --- | --- | --- |
| GLIME fresh near error reduction (pp) | 10.496 | 7.174 to 14.542 | 20 / 0 | 23.807 | 29.071 |
| 2,048 signed stability gain | 0.329 | 0.299 to 0.359 | 20 / 0 | 0.329 | 0.397 |
| GLIME positive stability change | -0.007 | -0.039 to 0.027 | 11 / 9 | -0.124 | -0.051 |
| GLIME ordinary error cost (pp) | 8.168 | 7.588 to 8.737 | 20 / 0 | 6.414 | 9.990 |
| GLIME gain over intact on fresh near (pp) | 12.196 | 8.094 to 17.175 | 20 / 0 | 1.117 | 7.328 |
| GLIME fresh near change-error reduction (pp) | 3.562 | 2.981 to 4.136 | 19 / 1 | -0.191 | -0.989 |
| 2,048 ordinary error reduction (pp) | 0.960 | 0.822 to 1.104 | 20 / 0 | 0.907 | 1.522 |
| 2,048 fresh near error cost (pp) | 2.869 | 1.440 to 4.387 | 15 / 5 | 6.161 | 8.106 |
| 2,048 positive stability gain | 0.295 | 0.258 to 0.333 | 20 / 0 | 0.322 | 0.389 |

## By type of mistake

| Actual → predicted | Leaves | GLIME fresh error reduction (pp) | 2,048 signed stability gain |
| --- | --- | --- | --- |
| early_leaf_spot → healthy_leaf | 16 | 10.40 | 0.337 |
| rust → late_leaf_spot | 4 | 10.88 | 0.297 |

## Every misclassified leaf

| Leaf | Actual | Explained prediction | Intact probability | Signed Jaccard | Ordinary MAE | Fresh near MAE | Intact baseline on fresh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dr_3_6802.jpg | early_leaf_spot | healthy_leaf | 55.0% | 0.310 / 0.457 / 0.674 | 5.21 / 14.56 / 4.39 | 24.76 / 20.82 / 25.76 | 29.77 |
| dr_3_229.jpg | early_leaf_spot | healthy_leaf | 98.3% | 0.307 / 0.249 / 0.560 | 4.72 / 12.40 / 3.51 | 24.02 / 21.22 / 22.13 | 69.34 |
| dr_3_7392.jpg | early_leaf_spot | healthy_leaf | 44.0% | 0.412 / 0.390 / 0.601 | 6.15 / 15.44 / 5.55 | 26.00 / 21.77 / 25.74 | 30.07 |
| dr_3_2440.jpg | early_leaf_spot | healthy_leaf | 63.5% | 0.275 / 0.291 / 0.656 | 5.64 / 14.96 / 4.83 | 29.78 / 22.57 / 33.13 | 33.35 |
| dr_3_523.jpg | early_leaf_spot | healthy_leaf | 92.7% | 0.368 / 0.482 / 0.667 | 6.06 / 16.79 / 4.54 | 36.50 / 24.04 / 42.76 | 34.61 |
| dr_3_5501.jpg | early_leaf_spot | healthy_leaf | 97.1% | 0.461 / 0.454 / 0.933 | 6.23 / 16.83 / 5.44 | 36.44 / 26.25 / 40.20 | 45.58 |
| dr_3_3487.jpg | rust | late_leaf_spot | 75.0% | 0.588 / 0.290 / 0.874 | 9.94 / 13.68 / 9.21 | 20.94 / 11.59 / 22.76 | 13.37 |
| dr_3_7221.jpg | early_leaf_spot | healthy_leaf | 98.8% | 0.451 / 0.477 / 0.785 | 6.82 / 17.32 / 5.21 | 50.43 / 16.38 / 60.02 | 16.64 |
| dr_3_2101.jpg | early_leaf_spot | healthy_leaf | 98.8% | 0.369 / 0.479 / 0.687 | 6.62 / 16.34 / 5.83 | 30.89 / 22.21 / 33.99 | 47.89 |
| dr_3_9664.jpg | rust | late_leaf_spot | 53.7% | 0.656 / 0.408 / 0.933 | 10.94 / 12.77 / 10.39 | 23.30 / 9.36 / 23.85 | 16.06 |
| dr_3_5677.jpg | rust | late_leaf_spot | 71.0% | 0.455 / 0.281 / 0.800 | 10.05 / 12.64 / 9.36 | 16.72 / 10.19 / 16.59 | 11.49 |
| dr_3_1003.jpg | early_leaf_spot | healthy_leaf | 84.5% | 0.348 / 0.480 / 0.594 | 4.51 / 16.77 / 3.24 | 39.14 / 25.10 / 45.43 | 32.52 |
| dr_3_1234.jpg | early_leaf_spot | healthy_leaf | 54.2% | 0.294 / 0.418 / 0.711 | 5.09 / 14.18 / 4.47 | 27.43 / 21.98 / 28.04 | 34.18 |
| dr_3_1861.jpg | early_leaf_spot | healthy_leaf | 98.3% | 0.385 / 0.375 / 0.793 | 8.90 / 19.68 / 7.54 | 46.00 / 14.07 / 56.03 | 17.44 |
| dr_3_1830.jpg | early_leaf_spot | healthy_leaf | 44.8% | 0.266 / 0.350 / 0.648 | 5.32 / 12.33 / 4.71 | 25.49 / 22.44 / 25.39 | 33.41 |
| dr_3_7200.jpg | early_leaf_spot | healthy_leaf | 97.9% | 0.343 / 0.381 / 0.727 | 5.08 / 15.29 / 3.46 | 37.68 / 23.09 / 46.55 | 35.35 |
| dr_3_5104.jpg | rust | late_leaf_spot | 61.3% | 0.369 / 0.182 / 0.649 | 11.85 / 14.29 / 11.05 | 24.09 / 10.39 / 26.32 | 14.41 |
| dr_3_3908.jpg | early_leaf_spot | healthy_leaf | 70.6% | 0.270 / 0.294 / 0.689 | 3.91 / 11.40 / 3.28 | 23.23 / 20.36 / 21.52 | 51.81 |
| dr_3_8321.jpg | early_leaf_spot | healthy_leaf | 72.3% | 0.368 / 0.473 / 0.635 | 5.11 / 16.10 / 3.87 | 31.13 / 24.44 / 33.78 | 39.16 |
| dr_3_5665.jpg | early_leaf_spot | healthy_leaf | 46.4% | 0.403 / 0.401 / 0.670 | 5.27 / 13.00 / 4.32 | 22.24 / 18.01 / 23.61 | 23.77 |
