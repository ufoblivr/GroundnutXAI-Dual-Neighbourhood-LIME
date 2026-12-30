# GLIME-inspired sampling on the same 30 groundnut leaves

[Study sequence](../../README.md#pilots) · [All project results](../../docs/results.md)

## Paired results

| Held-out masks | Ordinary LIME | New sampler | Constant | Leaves beating ordinary LIME | Leaves beating the constant |
|---|---:|---:|---:|---:|---:|
| Fresh near-intact **(primary)** | 31.42 | 9.84 | 14.07 | 30/30 | 14/30 |
| Original near-intact | 33.00 | 10.69 | 11.40 | 30/30 | 9/30 |
| Original ordinary | 7.10 | 13.45 | 8.52 | 0/30 | 10/30 |


| Prespecified decision | Observed result | Decision |
|---|---|---|
| Fresh gain of at least 5 points, lower 95% bound above zero and gains on >15 leaves | Mean gain +21.58 (+17.16 to +25.73) points. Median +15.81. Gains on 30/30 leaves. | Pass |
| Lower fresh error than intact overall and on >15 leaves | Intact minus candidate +4.23 (+1.51 to +7.32) points. Median -0.60. Gains on 14/30 leaves. | Miss |
| Upper 95% bound on ordinary-mask cost below 2 points | Candidate minus ordinary LIME +6.35 (+5.82 to +6.84) points. | Miss |


## Every leaf on the fresh test

| Photograph | Class / prediction | Ordinary LIME | New sampler | Intact score baseline | Gain vs LIME | Gain vs intact | Ordinary-mask cost |
|---|---|---:|---:|---:|---:|---:|---:|
| dr_4_9295.jpg | early leaf spot | 35.00 | 20.88 | 41.03 | +14.11 | +20.14 | +10.64 |
| dr_1_4492.jpg | early leaf spot | 59.16 | 15.22 | 12.96 | +43.94 | -2.26 | +14.43 |
| dr_3_2213.jpg | early leaf spot → healthy leaf | 19.63 | 17.72 | 41.91 | +1.91 | +24.19 | +9.94 |
| dr_0_5313.jpg | early leaf spot | 57.27 | 16.76 | 17.95 | +40.51 | +1.19 | +13.76 |
| dr_0_6744.jpg | early leaf spot | 53.69 | 14.28 | 18.40 | +39.41 | +4.12 | +11.35 |
| dr_0_4683.jpg | early rust | 43.93 | 17.15 | 15.39 | +26.78 | -1.76 | +10.13 |
| dr_1_7304.jpg | early rust | 18.36 | 14.49 | 41.77 | +3.87 | +27.27 | +6.31 |
| dr_2_266.jpg | early rust | 51.14 | 4.86 | 0.77 | +46.29 | -4.08 | +8.47 |
| IMG_8946.jpg | early rust | 49.78 | 6.38 | 2.42 | +43.40 | -3.96 | +6.89 |
| dr_2_2573.jpg | early rust | 50.06 | 4.97 | 2.03 | +45.09 | -2.95 | +7.42 |
| dr_1_9706.jpg | healthy leaf | 26.66 | 16.55 | 47.26 | +10.11 | +30.71 | +9.95 |
| dr_3_7581.jpg | healthy leaf | 47.03 | 12.87 | 17.57 | +34.17 | +4.71 | +11.23 |
| dr_3_1108.jpg | healthy leaf | 41.56 | 16.86 | 27.26 | +24.70 | +10.39 | +10.53 |
| dr_2_8404.jpg | healthy leaf | 46.65 | 12.67 | 18.61 | +33.98 | +5.93 | +6.94 |
| dr_1_701.jpg | healthy leaf | 35.53 | 17.65 | 32.45 | +17.88 | +14.80 | +10.05 |
| dr_3_6640.jpg | late leaf spot | 13.55 | 3.01 | 0.28 | +10.54 | -2.73 | +1.10 |
| dr_2_705.jpg | late leaf spot | 9.62 | 6.20 | 2.65 | +3.42 | -3.55 | +1.03 |
| dr_4_6110.jpg | late leaf spot | 22.43 | 4.92 | 0.82 | +17.51 | -4.10 | +3.01 |
| dr_2_1624.jpg | late leaf spot | 11.97 | 5.78 | 3.83 | +6.19 | -1.96 | +0.83 |
| dr_4_2588.jpg | late leaf spot | 14.75 | 5.10 | 0.25 | +9.65 | -4.85 | +2.78 |
| dr_3_4656.jpg | nutrition deficiency | 12.11 | 2.94 | 0.12 | +9.17 | -2.82 | +1.16 |
| dr_4_2680.jpg | nutrition deficiency | 15.94 | 2.10 | 0.22 | +13.85 | -1.88 | +1.01 |
| dr_1_5888.jpg | nutrition deficiency | 7.76 | 1.78 | 1.80 | +5.98 | +0.02 | +0.28 |
| dr_2_8742.jpg | nutrition deficiency | 12.01 | 1.93 | 0.18 | +10.08 | -1.75 | +0.50 |
| dr_3_8553.jpg | nutrition deficiency | 12.94 | 2.71 | 0.08 | +10.23 | -2.63 | +0.40 |
| dr_3_2917.jpg | rust | 26.32 | 16.41 | 33.70 | +9.91 | +17.29 | +6.22 |
| dr_0_4966.jpg | rust | 37.86 | 10.58 | 16.16 | +27.28 | +5.59 | +7.38 |
| dr_3_7990.jpg | rust → late leaf spot | 19.17 | 10.05 | 13.09 | +9.12 | +3.03 | +2.25 |
| dr_0_9707.jpg | rust | 43.74 | 5.63 | 5.06 | +38.12 | -0.56 | +6.34 |
| dr_0_7750.jpg | rust | 46.92 | 6.68 | 6.05 | +40.24 | -0.63 | +8.04 |
