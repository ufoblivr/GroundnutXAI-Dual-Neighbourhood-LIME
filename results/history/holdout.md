# Replication on 30 additional held-out groundnut leaves

[Study sequence](../../README.md#pilots) · [All project results](../../docs/results.md)

## Original → fresh cohort means

| Mode | Positive Jaccard | Signed Jaccard | Ordinary MAE | Saved near MAE | Fresh near MAE |
| --- | --- | --- | --- | --- | --- |
| ordinary | 0.482 → 0.504 | 0.478 → 0.499 | 7.10 → 7.47 | 33.00 → 33.84 | 31.42 → 33.10 |
| glime-near | 0.395 → 0.380 | 0.385 → 0.375 | 13.45 → 13.88 | 10.69 → 9.75 | 9.84 → 9.29 |
| ordinary-2048 | 0.747 → 0.826 | 0.743 → 0.828 | 6.13 → 6.56 | 38.99 → 40.39 | 36.85 → 39.26 |

## Paired changes within each cohort

| Contrast | Original | Fresh | Fresh 95% interval | Fresh leaves positive / negative |
| --- | --- | --- | --- | --- |
| GLIME fresh near error reduction (pp) | 21.581 | 23.807 | 19.706 to 27.757 | 30 / 0 |
| 2,048 signed stability gain | 0.265 | 0.329 | 0.290 to 0.371 | 30 / 0 |
| GLIME positive stability change | -0.086 | -0.124 | -0.159 to -0.088 | 2 / 28 |
| GLIME ordinary error cost (pp) | 6.346 | 6.414 | 5.685 to 7.102 | 30 / 0 |
| GLIME gain over intact on fresh near (pp) | 4.231 | 1.117 | -1.296 to 3.794 | 12 / 18 |
| GLIME fresh near change-error reduction (pp) | 0.799 | -0.191 | -1.263 to 0.793 | 19 / 11 |
| 2,048 ordinary error reduction (pp) | 0.973 | 0.907 | 0.828 to 0.985 | 30 / 0 |
| 2,048 fresh near error cost (pp) | 5.432 | 6.161 | 5.497 to 6.806 | 27 / 3 |
| 2,048 positive stability gain | 0.265 | 0.322 | 0.286 to 0.359 | 30 / 0 |

## Per-leaf results

| Leaf | Dataset class | Explained class | Positive top-five Jaccard | Ordinary MAE | Fresh near MAE | Intact baseline on fresh |
| --- | --- | --- | --- | --- | --- | --- |
| dr_4_6159.jpg | early_leaf_spot | early_leaf_spot | 0.138 / 0.182 / 0.822 | 2.62 / 9.87 / 0.60 | 24.90 / 17.78 / 35.09 | 40.55 |
| dr_4_7155.jpg | early_leaf_spot | early_leaf_spot | 0.161 / 0.298 / 0.780 | 2.83 / 8.97 / 0.73 | 19.97 / 14.76 / 28.53 | 49.09 |
| dr_0_3549.jpg | early_leaf_spot | early_leaf_spot | 0.493 / 0.464 / 0.830 | 5.40 / 20.50 / 3.66 | 57.05 / 16.12 / 66.23 | 16.78 |
| dr_0_661.jpg | early_leaf_spot | early_leaf_spot | 0.393 / 0.296 / 0.731 | 5.36 / 20.28 / 3.85 | 65.24 / 10.57 / 74.95 | 6.29 |
| dr_2_2430.jpg | early_leaf_spot | early_leaf_spot | 0.495 / 0.297 / 0.780 | 4.96 / 19.05 / 3.66 | 62.90 / 10.65 / 72.73 | 4.96 |
| dr_2_833.jpg | early_rust | early_rust | 0.380 / 0.356 / 0.717 | 6.26 / 17.64 / 5.11 | 55.76 / 5.65 / 62.32 | 1.64 |
| dr_3_3548.jpg | early_rust | early_rust | 0.363 / 0.358 / 0.785 | 3.72 / 13.86 / 2.46 | 40.36 / 16.59 / 47.49 | 18.99 |
| dr_2_9096.jpg | early_rust | early_rust | 0.467 / 0.279 / 0.830 | 4.97 / 14.60 / 4.37 | 57.96 / 8.26 / 65.23 | 5.61 |
| dr_4_9300.jpg | early_rust | early_rust | 0.514 / 0.252 / 0.815 | 3.37 / 15.41 / 2.12 | 43.63 / 18.01 / 51.55 | 25.51 |
| dr_4_8692.jpg | early_rust | early_rust | 0.410 / 0.314 / 0.933 | 3.70 / 14.57 / 2.48 | 45.84 / 14.98 / 54.53 | 23.16 |
| dr_2_5743.jpg | healthy_leaf | healthy_leaf | 0.507 / 0.473 / 0.933 | 10.21 / 20.38 / 9.30 | 47.26 / 14.35 / 55.92 | 18.78 |
| dr_0_1748.jpg | healthy_leaf | healthy_leaf | 0.360 / 0.265 / 0.785 | 7.67 / 18.44 / 6.53 | 57.95 / 9.40 / 68.76 | 6.00 |
| dr_0_2214.jpg | healthy_leaf | healthy_leaf | 0.517 / 0.256 / 0.745 | 9.93 / 16.88 / 9.21 | 55.87 / 10.39 / 65.53 | 8.18 |
| dr_0_9378.jpg | healthy_leaf | healthy_leaf | 0.484 / 0.209 / 0.933 | 5.26 / 17.21 / 4.48 | 62.03 / 11.65 / 73.60 | 7.10 |
| dr_4_2772.jpg | healthy_leaf | healthy_leaf | 0.477 / 0.319 / 0.844 | 5.22 / 16.75 / 3.94 | 48.02 / 19.73 / 57.50 | 26.62 |
| dr_2_9731.jpg | late_leaf_spot | late_leaf_spot | 0.496 / 0.320 / 0.874 | 12.46 / 13.37 / 12.02 | 12.73 / 9.59 / 11.75 | 9.95 |
| dr_1_8093.jpg | late_leaf_spot | late_leaf_spot | 0.554 / 0.534 / 1.000 | 10.67 / 12.47 / 10.09 | 11.52 / 4.81 / 16.11 | 0.27 |
| dr_1_8849.jpg | late_leaf_spot | late_leaf_spot | 0.770 / 0.658 / 1.000 | 10.74 / 11.72 / 10.19 | 13.81 / 4.62 / 19.14 | 0.26 |
| dr_2_735.jpg | late_leaf_spot | late_leaf_spot | 0.620 / 0.292 / 0.785 | 12.21 / 14.11 / 11.53 | 13.88 / 9.65 / 19.20 | 7.91 |
| dr_4_1882.jpg | late_leaf_spot | late_leaf_spot | 0.524 / 0.372 / 1.000 | 14.11 / 14.92 / 13.39 | 14.13 / 4.33 / 20.54 | 1.18 |
| dr_3_7057.jpg | nutrition_deficiency | nutrition_deficiency | 0.756 / 0.592 / 0.933 | 7.93 / 8.94 / 7.55 | 14.96 / 2.55 / 19.37 | 0.09 |
| dr_4_3601.jpg | nutrition_deficiency | nutrition_deficiency | 0.330 / 0.201 / 0.663 | 7.66 / 8.13 / 7.30 | 13.39 / 1.69 / 17.86 | 0.70 |
| dr_0_858.jpg | nutrition_deficiency | nutrition_deficiency | 0.590 / 0.377 / 0.785 | 6.45 / 6.90 / 6.31 | 11.10 / 1.61 / 13.16 | 0.78 |
| dr_1_3121.jpg | nutrition_deficiency | nutrition_deficiency | 0.347 / 0.334 / 0.681 | 3.97 / 4.57 / 3.68 | 7.88 / 2.26 / 9.53 | 2.64 |
| dr_3_5606.jpg | nutrition_deficiency | nutrition_deficiency | 0.695 / 0.532 / 0.844 | 5.57 / 6.45 / 4.86 | 11.72 / 1.66 / 15.28 | 0.11 |
| dr_1_392.jpg | rust | rust | 0.568 / 0.552 / 0.705 | 12.38 / 14.14 / 11.88 | 8.44 / 5.35 / 7.01 | 2.38 |
| dr_4_8026.jpg | rust | rust | 0.706 / 0.416 / 0.725 | 10.25 / 12.46 / 9.86 | 18.74 / 5.17 / 18.45 | 1.01 |
| dr_4_4065.jpg | rust | rust | 0.630 / 0.349 / 0.844 | 6.82 / 14.06 / 5.97 | 39.78 / 13.89 / 45.70 | 14.18 |
| dr_0_2716.jpg | rust | rust | 0.687 / 0.633 / 0.874 | 8.48 / 14.35 / 7.46 | 36.91 / 6.71 / 43.44 | 8.18 |
| dr_1_6488.jpg | rust | rust | 0.681 / 0.622 / 0.800 | 12.85 / 15.47 / 12.19 | 19.30 / 6.03 / 21.35 | 3.43 |
