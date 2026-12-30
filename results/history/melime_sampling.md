# MeLIME-inspired neighborhood experiment

[Study sequence](../../README.md#pilots) · [All project results](../../docs/results.md)


| Decision | Result |
| --- | --- |
| Fresh black-panel fidelity | Miss |
| Generated-panel fidelity | Miss |
| Positive top-five stability | Miss |
| Ordinary fidelity guardrail | Miss |


| Measure | Ordinary LIME | GLIME-inspired | MeLIME-inspired |
| --- | --- | --- | --- |
| Fresh near black MAE | 31.42 | 9.84 | 16.54 |
| Generated near MAE | 42.20 | 17.43 | 5.58 |
| Ordinary black MAE | 7.10 | 13.45 | 14.86 |
| Saved near black MAE | 33.00 | 10.69 | 16.36 |
| Fresh change MAE | 14.71 | 13.91 | 14.50 |
| Generated change MAE | 5.94 | 9.50 | 12.26 |
| Intact MAE | 40.58 | 14.61 | 14.31 |
| Positive top-five Jaccard | 0.482 | 0.395 | 0.219 |
| Signed top-five Jaccard | 0.478 | 0.385 | 0.214 |
| Exact positive-set agreement | 0.048 | 0.016 | 0.001 |
| Runs showing five positives per ten | 10.00 | 10.00 | 10.00 |

## Paired differences

| Contrast | Mean | 95% interval | Positive / negative |
| --- | --- | --- | --- |
| ordinary minus MeLIME fresh | +14.881 | +8.350 to +20.809 | 25 / 5 |
| ordinary minus MeLIME fresh change | +0.211 | -1.434 to +1.953 | 18 / 12 |
| ordinary minus MeLIME generated | +36.617 | +32.551 to +39.868 | 30 / 0 |
| ordinary minus MeLIME generated change | -6.323 | -7.365 to -4.999 | 10 / 20 |
| ordinary minus MeLIME near | +16.641 | +10.729 to +22.079 | 25 / 5 |
| ordinary minus MeLIME near change | +0.044 | -1.243 to +1.433 | 17 / 13 |
| ordinary minus MeLIME ordinary | -7.758 | -8.589 to -6.779 | 1 / 29 |
| ordinary minus MeLIME ordinary change | +24.090 | +21.547 to +26.584 | 28 / 2 |
| MeLIME minus ordinary stability | -0.263 | -0.295 to -0.229 | 1 / 29 |
| glime minus MeLIME fresh | -6.699 | -9.223 to -4.483 | 1 / 29 |
| glime minus MeLIME fresh change | -0.588 | -1.647 to +0.563 | 6 / 24 |
| glime minus MeLIME generated | +11.847 | +8.598 to +15.440 | 20 / 10 |
| glime minus MeLIME generated change | -2.765 | -3.641 to -1.835 | 4 / 26 |
| glime minus MeLIME near | -5.675 | -7.578 to -3.932 | 1 / 29 |
| glime minus MeLIME near change | -0.452 | -1.208 to +0.363 | 9 / 21 |
| glime minus MeLIME ordinary | -1.412 | -2.143 to -0.625 | 5 / 25 |
| glime minus MeLIME ordinary change | +1.854 | -0.889 to +4.906 | 9 / 21 |
| MeLIME minus glime stability | -0.177 | -0.211 to -0.144 | 2 / 28 |
| intact minus MeLIME fresh | -2.468 | -3.324 to -1.423 | 4 / 26 |
| intact minus MeLIME generated | -4.489 | -5.258 to -3.536 | 1 / 29 |

## Each leaf

| Leaf | Dataset label | Explained class | Near black MAE | Generated MAE | Ordinary MAE | Positive top-five Jaccard |
| --- | --- | --- | --- | --- | --- | --- |
| dr_4_9295.jpg | early_leaf_spot | early_leaf_spot | 35.00 / 20.88 / 42.59 | 73.87 / 50.43 / 6.60 | 2.53 / 13.16 / 17.06 | 0.150 / 0.355 / 0.152 |
| dr_1_4492.jpg | early_leaf_spot | early_leaf_spot | 59.16 / 15.22 / 16.71 | 71.93 / 22.11 / 7.11 | 4.41 / 18.84 / 20.14 | 0.442 / 0.226 / 0.138 |
| dr_3_2213.jpg | early_leaf_spot | healthy_leaf | 19.63 / 17.72 / 31.75 | 27.54 / 20.81 / 8.78 | 4.52 / 14.46 / 9.25 | 0.443 / 0.317 / 0.189 |
| dr_0_5313.jpg | early_leaf_spot | early_leaf_spot | 57.27 / 16.76 / 22.00 | 74.16 / 27.49 / 6.74 | 4.01 / 17.77 / 19.82 | 0.552 / 0.456 / 0.177 |
| dr_0_6744.jpg | early_leaf_spot | early_leaf_spot | 53.69 / 14.28 / 22.10 | 71.56 / 28.23 / 6.76 | 4.02 / 15.37 / 18.62 | 0.382 / 0.339 / 0.144 |
| dr_0_4683.jpg | early_rust | early_rust | 43.93 / 17.15 / 17.12 | 56.90 / 25.91 / 6.49 | 2.91 / 13.04 / 13.86 | 0.277 / 0.192 / 0.132 |
| dr_1_7304.jpg | early_rust | early_rust | 18.36 / 14.49 / 41.37 | 55.45 / 43.59 / 5.73 | 2.69 / 9.00 / 15.90 | 0.565 / 0.234 / 0.131 |
| dr_2_266.jpg | early_rust | early_rust | 51.14 / 4.86 / 7.27 | 51.90 / 5.41 / 7.02 | 6.69 / 15.16 / 17.26 | 0.404 / 0.244 / 0.129 |
| IMG_8946.jpg | early_rust | early_rust | 49.78 / 6.38 / 8.69 | 52.14 / 8.21 / 7.37 | 6.35 / 13.24 / 14.98 | 0.474 / 0.383 / 0.221 |
| dr_2_2573.jpg | early_rust | early_rust | 50.06 / 4.97 / 7.47 | 52.07 / 6.31 / 6.48 | 7.69 / 15.11 / 17.55 | 0.451 / 0.538 / 0.147 |
| dr_1_9706.jpg | healthy_leaf | healthy_leaf | 26.66 / 16.55 / 46.38 | 66.14 / 46.32 / 6.25 | 3.54 / 13.49 / 18.54 | 0.541 / 0.287 / 0.154 |
| dr_3_7581.jpg | healthy_leaf | healthy_leaf | 47.03 / 12.87 / 20.07 | 64.50 / 23.75 / 7.21 | 8.44 / 19.68 / 17.90 | 0.377 / 0.545 / 0.132 |
| dr_3_1108.jpg | healthy_leaf | healthy_leaf | 41.56 / 16.86 / 29.63 | 66.97 / 33.22 / 5.92 | 6.06 / 16.59 / 19.94 | 0.399 / 0.372 / 0.184 |
| dr_2_8404.jpg | healthy_leaf | healthy_leaf | 46.65 / 12.67 / 19.91 | 64.77 / 22.33 / 6.61 | 11.04 / 17.98 / 22.03 | 0.501 / 0.596 / 0.159 |
| dr_1_701.jpg | healthy_leaf | healthy_leaf | 35.53 / 17.65 / 35.36 | 67.85 / 39.83 / 5.72 | 4.27 / 14.32 / 17.43 | 0.517 / 0.363 / 0.152 |
| dr_3_6640.jpg | late_leaf_spot | late_leaf_spot | 13.55 / 3.01 / 3.34 | 13.32 / 2.97 / 3.28 | 8.60 / 9.70 / 9.84 | 0.758 / 0.490 / 0.420 |
| dr_2_705.jpg | late_leaf_spot | late_leaf_spot | 9.62 / 6.20 / 7.85 | 10.31 / 4.96 / 6.17 | 14.02 / 15.05 / 16.50 | 0.800 / 0.595 / 0.333 |
| dr_4_6110.jpg | late_leaf_spot | late_leaf_spot | 22.43 / 4.92 / 5.56 | 21.61 / 4.69 / 5.18 | 13.51 / 16.52 / 16.77 | 0.399 / 0.229 / 0.237 |
| dr_2_1624.jpg | late_leaf_spot | late_leaf_spot | 11.97 / 5.78 / 6.15 | 8.60 / 6.22 / 5.73 | 12.66 / 13.49 / 14.28 | 0.528 / 0.428 / 0.295 |
| dr_4_2588.jpg | late_leaf_spot | late_leaf_spot | 14.75 / 5.10 / 5.55 | 14.52 / 5.11 / 5.54 | 11.81 / 14.59 / 15.42 | 0.617 / 0.414 / 0.329 |
| dr_3_4656.jpg | nutrition_deficiency | nutrition_deficiency | 12.11 / 2.94 / 3.14 | 12.00 / 2.94 / 3.13 | 8.85 / 10.01 / 10.17 | 0.683 / 0.505 / 0.443 |
| dr_4_2680.jpg | nutrition_deficiency | nutrition_deficiency | 15.94 / 2.10 / 2.29 | 15.75 / 2.04 / 2.19 | 6.79 / 7.79 / 7.90 | 0.326 / 0.161 / 0.163 |
| dr_1_5888.jpg | nutrition_deficiency | nutrition_deficiency | 7.76 / 1.78 / 2.45 | 6.01 / 2.10 / 1.24 | 5.54 / 5.82 / 5.52 | 0.306 / 0.411 / 0.181 |
| dr_2_8742.jpg | nutrition_deficiency | nutrition_deficiency | 12.01 / 1.93 / 2.08 | 11.85 / 1.92 / 2.03 | 8.34 / 8.84 / 8.84 | 0.434 / 0.427 / 0.360 |
| dr_3_8553.jpg | nutrition_deficiency | nutrition_deficiency | 12.94 / 2.71 / 2.83 | 12.87 / 2.67 / 2.78 | 8.69 / 9.09 / 9.13 | 0.595 / 0.555 / 0.447 |
| dr_3_2917.jpg | rust | rust | 26.32 / 16.41 / 36.24 | 55.89 / 35.65 / 5.79 | 3.64 / 9.86 / 14.93 | 0.551 / 0.352 / 0.174 |
| dr_0_4966.jpg | rust | rust | 37.86 / 10.58 / 18.61 | 52.82 / 18.21 / 6.31 | 8.75 / 16.13 / 15.99 | 0.527 / 0.534 / 0.259 |
| dr_3_7990.jpg | rust | late_leaf_spot | 19.17 / 10.05 / 12.71 | 10.86 / 7.23 / 3.37 | 9.05 / 11.30 / 9.39 | 0.458 / 0.452 / 0.314 |
| dr_0_9707.jpg | rust | rust | 43.74 / 5.63 / 9.03 | 48.82 / 10.05 / 7.08 | 6.68 / 13.02 / 15.39 | 0.477 / 0.477 / 0.121 |
| dr_0_7750.jpg | rust | rust | 46.92 / 6.68 / 9.88 | 53.04 / 12.24 / 6.93 | 7.00 / 15.04 / 15.54 | 0.514 / 0.377 / 0.138 |
