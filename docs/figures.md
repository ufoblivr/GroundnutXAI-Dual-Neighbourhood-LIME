# Groundnut image explanations

[Image credits and edits](../CREDITS.md) · [Study overview](../README.md)

## Figure 1. Explaining a fixed class at equal query cost

![Figure 1](../figures/fig1.png)

The frozen CatBoost stack combines predictions from three five-fold networks. Each method explains the class with the highest intact score, here early leaf spot on a Holdout B photograph. SLIC boundaries indicate the regions available for masking. Each learned method uses 256 distinct classifier inputs per repeat. L0 and L4 share the intact score across the two regressions. Additional validation inputs are held out and common to all methods. Five repeats, with seeds 42–46, contribute one observation per photograph. All photographs in the study were correctly classified.

**Alt text**  Workflow from a groundnut leaf photograph to a fixed class score. Standard LIME fits one surrogate with 255 masks. The two dual fits use 63 near masks and 192 broad masks, plus the same intact input.

## Figure 2. Near masks and complementary broad masks

![Figure 2](../figures/fig2.png)

Panel A shows the first two near masks and first broad pair for the early leaf spot example at seed 42. Hidden pixels take the whole-image mean RGB value, rounded to (123, 156, 67) for this photograph. The broad masks show complementary sets of regions. Scores are classifier probabilities for the intact winner. Panel B counts perturbed training inputs across 60 Holdout B photographs and five repeats, excluding intact inputs. Bar heights give percentages within each design. Near bins span one percentage point of image area. Broad and standard bins span five. Axis ranges differ.

**Alt text**  Near masks hide 9.56% and 2.88% of this image. The broad pair hides 33.70% and 66.30%. Histograms show how much of each training image the three sampling designs hide.

## Figure 3. How L0 and L4 share information across fits

![Figure 3](../figures/fig3.png)

Both estimators use kernel-weighted, regularized log-odds regressions with selected interactions between adjacent regions. Broad slopes guide the near regression, whose intercept fixes the intact probability. L0 retains the resulting aggregated slopes. L4 blends each near main slope with its scaled broad counterpart. The weight decreases as the region appears hidden more often in the near masks. The scale is the ratio of mean absolute near to broad main contributions on near masks, capped at one. Both methods retain the same interactions and broad regression. The curve shows the specified weighting rule.

**Alt text**  Broad coefficients guide the anchored near fit in both methods. L4 adds a second sharing step, assigning 50% weight to the scaled broad slope at four near exposures and 25% at twelve.

## Figure 4. Measuring one region’s effect on a fixed background

![Figure 4](../figures/fig4.png)

The gold outline marks region 26 for display. Each row shows the first held-out pair for this Holdout B photograph. All other regions retain their visibility. Subtracting the hidden score from the visible score gives the measured effect in probability percentage points (pp). On the near background, showing the region increases the classifier score by 1.246 pp. Both dual fits predict the opposite sign. The plotted predictions average five repeats for display. Evaluation takes absolute errors before averaging across backgrounds and repeats. The combined error weights both conditions equally.

**Alt text**  Two matched pairs on one early leaf spot photograph. Both dual methods miss the sign of the near effect. The shared broad model predicts a smaller positive effect than the classifier measures.

## Figure 5. Signed region rankings for six groundnut classes

![Figure 5](../figures/fig5.png)

Rows A–F show the first photograph from each class in the original Holdout B draw order. The left column reports intact classifier probabilities. At seed 42, each method ranks regions by the absolute mean fitted probability difference between showing and hiding the region on its own training backgrounds. Signs give direction. The number gives rank, with 1 the largest magnitude. Gray regions fall outside the top five. Effects can be very small even at rank 1. For the nutrition deficiency example, both dual methods’ largest absolute near effects are below 0.015 percentage points. These maps describe model responses.

**Alt text**  Six photographs beside their standard LIME, L0 near and L4 near maps. Blue plus signs show increases, berry minus signs show decreases, and numbers give rank. The maps have no lesion annotations.

## Figure 6. Near ranking stability comes at a cost in score accuracy

![Figure 6](../figures/fig6.png)

Each cohort contains 60 correctly classified photographs, ten per class. Panel A shows mean absolute error (MAE) in probability percentage points (pp) and signed top-five Jaccard overlap across ten repeat pairs. L0’s stability difference from standard LIME changes direction across cohorts. Panel B shows L4 minus L0 with individual 95% percentile intervals from 20,000 paired resamples of photographs within class. L4 increases overlap in all three cohorts. Its near score MAE rises by 24.8% on development, 22.0% on Holdout A and 14.0% on Holdout B. Development is exploratory. L0 became primary after both evaluations.

**Alt text**  Across development and both holdouts, L4 raises signed overlap by approximately 0.058, 0.056 and 0.085 over L0 while increasing near score error by 0.283, 0.250 and 0.215 percentage points.

## Figure 7. Incremental effects of adjacent-region interactions

![Figure 7](../figures/fig7.png)

This exploratory ablation compares each full fit with its additive counterpart on development photographs. Positive estimates favor interactions. Thick lines show individual 95% paired bootstrap intervals. Thin lines and printed limits show a post hoc Bonferroni sensitivity analysis across 12 distinct contrasts using 200,000 resamples. Near and combined pair outcomes use 59 photographs because one lacked near pairs. Other outcomes use 60. Combined matched-pair gains are very small, approximately 0.017 and 0.016 probability percentage points (pp) for L0 and L4. The adjusted L0 near-pair interval includes zero. The shared broad regression contributes one contrast per outcome.

**Alt text**  Interval plots show very small matched-effect improvements, a small increase in L4 small-mask error, and adjusted intervals that span zero for all three ranking stability contrasts.

## Figure 8. A region with opposite measured effects across backgrounds

![Figure 8](../figures/fig8.png)

This rust example was selected after validation. Each dot in A represents one held-out pair. In B, classifier means have Bonferroni-adjusted t intervals across 120 planned means. A reversal requires at least eight backgrounds per condition and opposite intervals beyond ±1 probability percentage point (pp). The classifier meets this rule on 17 near and 64 broad pairs. Surrogate points average held-out predictions over backgrounds and repeats. The separate training-based screen flagged this region for L0 only among the two candidates. One of 60 tested regions qualified on Holdout B and none on Holdout A. The result concerns mean RGB masking.

**Alt text**  Region 12 on a rust photograph lowers the classifier score by 3.152 percentage points on average on near backgrounds and raises it by 6.210 on broad backgrounds. L0 predicts the two signs. L4 predicts positive effects in both conditions.

## Figure S1. Paired comparisons with equal-budget standard LIME

![Figure S1](../figures/figS1.png)

Each holdout contains 60 photographs. Values are candidate minus standard LIME at 256 fitting inputs per repeat. Whiskers give individual 95% percentile intervals from 20,000 paired within-class resamples of photographs. Errors are mean absolute errors in probability percentage points (pp). Stability is signed top-five Jaccard overlap. Anchoring makes near score and near change errors equal within each dual method. Both share one broad comparison. Each method met nine of 12 required criteria in each holdout. Neither cleared the required one-point lower bound for combined matched-effect gains over both standard and pooled LIME.

**Alt text**  Both dual methods reduce near, broad and matched-pair errors compared with standard LIME. L0’s near stability intervals include zero. L4 and the shared broad fit show higher average overlap in both holdouts.

## Figure S2. Alternative regressions and sensitivity to linked repeats

![Figure S2](../figures/figS2.png)

Panel A shows selected Holdout B contrasts. MAE is mean absolute error in probability percentage points (pp). Matched MAE gives both conditions equal weight. The L4 near stability interval against uniform sharing spans zero. Panel B compares each candidate with standard LIME. Adjacent repeats of standard LIME link 96 complementary masks in a five-seed cycle, with no identical perturbed masks shared. Using only nonadjacent pairs preserves L4’s higher mean overlap and the change in direction for L0. All intervals are individual 95% paired bootstrap intervals over photographs, with 60 photographs per holdout.

**Alt text**  Seven control contrasts show trade-offs in change error, matched error and near stability. The five nonadjacent seed pairs give similar near stability differences to all ten pairs in both holdouts.

## Figure S3. All configurations evaluated on each holdout

![Figure S3](../figures/figS3.png)

Whiskers show individual 95% bootstrap intervals for the means of 60 photographs per holdout. MAE denotes mean absolute error in probability percentage points (pp). The no-change reference holds the intact score constant. G is the earlier dual fit on the probability scale. Enhanced pooled anchors the intact score and free pooled estimates the intercept. Single-fit methods use one ranking. Dual methods use their near ranking here. L0 has the lowest mean error on both plotted measures in both holdouts. Free pooled has the highest mean near stability in Holdout B. Figures S1 and S2 report paired differences.

**Alt text**  Six configurations on Holdout A and twelve on Holdout B. L0 leads the two error measures. L4 leads near stability in Holdout A and the free-intercept pooled model leads in Holdout B.

## Figure S4. Performance against the 12 prespecified criteria

![Figure S4](../figures/figS4.png)

Each entry is the lower endpoint of an individual paired 95% bootstrap interval for improvement over the indicated reference. The first ten columns use probability percentage points (pp). The last two use signed Jaccard overlap. Underlined entries miss their thresholds. All 12 criteria were required. Each candidate met nine in each holdout. Both missed the two matched-effect margins throughout. The third miss was small change versus no change, except for L0 in Holdout B, where it was near stability versus standard LIME. Identical broad results for L0 and L4 reflect one shared fit.

**Alt text**  Matrix of 36 decisions on Holdout A and 108 on Holdout B. None of the evaluated methods clears all 12 thresholds. L0 and L4 each clear nine on both holdouts.
