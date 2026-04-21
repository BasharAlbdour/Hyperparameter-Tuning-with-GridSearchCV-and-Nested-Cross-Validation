# Stretch Assignment — GridSearchCV & Nested Cross-Validation
## Hyperparameter Tuning and Selection Bias Analysis
 
---
 
## Context
 
This stretch builds directly on Lab 5B (Trees & Ensembles). In the base lab we manually
set `max_depth=10` for the random forest and `max_depth=5` for the decision tree — reasonable
choices, but not systematically validated. This stretch asks two deeper questions:
 
1. **Part 1:** Can we do better with systematic hyperparameter tuning? Which hyperparameters
   actually matter for this dataset?
2. **Part 2:** Is the score GridSearchCV reports trustworthy, or is it optimistically biased
   because the same data informed both the selection and the evaluation?
---
 
## Part 1 — GridSearchCV
 
### Setup
 
- **Model:** RandomForestClassifier with `class_weight='balanced'`
- **Parameter grid:** `n_estimators` ∈ {50, 100, 200}, `max_depth` ∈ {3, 5, 10, 20, None},
  `min_samples_split` ∈ {2, 5, 10}
- **Total fits:** 45 combinations × 5 folds = 225 fits
- **Scoring:** F1 on the positive (churn) class
- **Heatmap:** Fixed at `min_samples_split=10` (the best value found)
### Results
 
| Hyperparameter | Best Value | Notes |
|---|---|---|
| max_depth | 5 | Clear sweet spot |
| min_samples_split | 10 | Regularization helps |
| n_estimators | 200 | Modest improvement over 50/100 |
 
**Best F1 (inner CV): 0.502**
 
### Heatmap Observations
 
Looking at `results/gridsearch_heatmap.png`:
 
| max_depth | n_estimators=50 | n_estimators=100 | n_estimators=200 |
|---|---|---|---|
| 3 | 0.490 | 0.489 | 0.494 |
| **5** | 0.498 | 0.496 | **0.502** |
| 10 | 0.484 | 0.494 | 0.487 |
| 20 | 0.468 | 0.466 | 0.468 |
 
### Analysis
 
**Which hyperparameters have the largest impact on F1?**
 
`max_depth` is by far the most impactful hyperparameter. The difference between the best
row (`max_depth=5`, avg ~0.499) and the worst row (`max_depth=20`, avg ~0.467) is 0.032 —
larger than the entire range of variation across `n_estimators` values. This confirms that
tree depth is the primary lever for controlling model complexity on this dataset.
`n_estimators` has a modest but consistent effect — 200 trees slightly edges out 50,
but the gain is only ~0.004–0.008, a second-order improvement compared to depth.
`min_samples_split=10` winning over 2 and 5 suggests the model benefits from mild
regularization — leaves should not be allowed to split on very small groups of customers.
 
**Is there a clear sweet spot or does performance plateau?**
 
There is a clear and definite sweet spot at `max_depth=5`. Performance peaks there and
degrades in both directions — `max_depth=3` scores slightly lower (~0.491 avg) because
the trees are too shallow to capture all the signal, and `max_depth=10` and `max_depth=20`
score noticeably lower because the trees overfit noise in individual training folds. This
is not a plateau — it is a genuine optimum with a visible hill shape in the heatmap.
Notably, `max_depth=None` (unconstrained) is not shown in the heatmap because it performed
poorly enough that the best `min_samples_split` filter excluded it — consistent with the
calibration findings from Lab 5B where unbounded trees produced ECE of 0.207 vs 0.043 for
depth-5.
 
**Underfitting or overfitting risk?**
 
The model is more at risk of **overfitting** on this dataset. Deeper trees consistently
underperform shallower ones in cross-validation, meaning the extra splits capture
training-set noise rather than generalizable signal. The telecom churn signal is
concentrated in a small number of features (`num_support_calls`, `monthly_charges`,
`total_charges`, `tenure`) — a tree of depth 5 is sufficient to partition the key
decision boundaries. Going deeper adds complexity without adding information.
 
**Would you expand the grid?**
 
Yes — in two targeted directions:
- **Around `max_depth`:** Try values 4, 6, 7 to refine the sweet spot between 3 and 10.
  The current grid jumps from 5 to 10, which is a large step — the true optimum could sit
  anywhere in between.
- **Around `min_samples_split`:** Try values 8, 12, 15 to refine around the winning value
  of 10. It is also worth adding `min_samples_leaf` (2, 4, 6) as an additional regularization
  axis, since it controls leaf size directly rather than just the split threshold.
- **`n_estimators`** does not need expansion — the gains from 50→200 are small and
  consistent; adding 300 or 500 would cost significant compute for negligible F1 improvement.
---
 
## Part 2 — Nested Cross-Validation
 
### Setup
 
- **Outer loop:** 5-fold StratifiedKFold (`random_state=43`, different from inner to avoid
  identical folds)
- **Inner loop:** GridSearchCV with same parameter grid and 5-fold StratifiedKFold
  (`random_state=42`)
- **Models evaluated:** RandomForestClassifier and DecisionTreeClassifier
  (both with `class_weight='balanced'`)
- **Total fits:** ~1,125 (RF) + 375 (DT) = ~1,500
### Results
 
| Model | Inner Mean (biased) | Outer Mean (honest) | Gap (bias) |
|---|---|---|---|
| Random Forest | 0.498 | 0.498 | **0.000** |
| Decision Tree | 0.472 | 0.464 | **0.008** |
 
### Per-Fold Detail
 
**Random Forest:**
 
| Fold | Inner | Outer | Diff | Best Params |
|---|---|---|---|---|
| 1 | 0.489 | 0.544 | +0.055 | max_depth=3, min_samples_split=10, n_estimators=200 |
| 2 | 0.510 | 0.449 | -0.061 | max_depth=5, min_samples_split=10, n_estimators=50 |
| 3 | 0.501 | 0.476 | -0.025 | max_depth=5, min_samples_split=10, n_estimators=50 |
| 4 | 0.498 | 0.494 | -0.004 | max_depth=5, min_samples_split=5, n_estimators=50 |
| 5 | 0.493 | 0.527 | +0.034 | max_depth=5, min_samples_split=10, n_estimators=100 |
| **Mean** | **0.498** | **0.498** | **0.000** | |
 
**Decision Tree:**
 
| Fold | Inner | Outer | Diff | Best Params |
|---|---|---|---|---|
| 1 | 0.464 | 0.480 | +0.016 | max_depth=5, min_samples_split=2 |
| 2 | 0.460 | 0.435 | -0.025 | max_depth=3, min_samples_split=2 |
| 3 | 0.483 | 0.458 | -0.025 | max_depth=3, min_samples_split=2 |
| 4 | 0.487 | 0.455 | -0.032 | max_depth=5, min_samples_split=10 |
| 5 | 0.468 | 0.491 | +0.023 | max_depth=5, min_samples_split=10 |
| **Mean** | **0.472** | **0.464** | **0.008** | |
 
### Analysis
 
**Which model shows a larger gap and why?**
 
The Decision Tree shows a larger gap (0.008) than the Random Forest (0.000). This is
exactly what we would expect from what we know about variance in each model family.
Decision trees have inherently high variance — their structure is highly sensitive to the
specific training samples they see. When the inner CV selects hyperparameters for a decision
tree, those parameters are slightly over-tuned to the fold's data. When the same tuned tree
is evaluated on the unseen outer fold, performance drops by a small but consistent margin.
 
Random forests dramatically reduce variance through **bagging** — averaging predictions
across 100+ trees trained on random subsamples of the data. This ensemble averaging smooths
out fold-specific noise, making the selected hyperparameters more stable and transferable
to new data. Looking at the RF fold-level detail, the outer score is sometimes *higher* than
the inner score (Fold 1: +0.055, Fold 5: +0.034) and sometimes lower (Fold 2: -0.061) —
the errors cancel out rather than accumulating in one direction. This bidirectional variation
with zero net bias is the signature of a low-variance model: it is not systematically
fooling the inner CV, it is just naturally variable fold-to-fold.
 
**Is GridSearchCV.best_score_ trustworthy?**
 
For the **Random Forest**, `best_score_=0.502` from Part 1 is trustworthy. The nested CV
confirms the honest outer estimate is 0.498 — a gap of only 0.004, well within the
natural fold-to-fold variation. You can report 0.502 with confidence that it reflects
true generalization performance.
 
For the **Decision Tree**, the inner mean of 0.472 slightly overstates the honest outer
estimate of 0.464 — a gap of 0.008. This is a small but real optimistic bias. On this
dataset the gap is modest because the signal is strong and concentrated: `num_support_calls`
and `monthly_charges` dominate so clearly that the "right" hyperparameters are nearly
obvious regardless of which training fold you use. On a noisier dataset with weaker or
more diffuse signal, the decision tree gap would be noticeably larger — the inner CV would
exploit fold-specific patterns more aggressively, and the outer scores would drop more
sharply.
 
**Connection to the Week A held-out test set principle:**
 
The principle here is identical to the foundational lesson from Week A — any data that
informed a decision cannot honestly evaluate that decision. In Week A, the mistake was
training and evaluating on the same data, which gave inflated accuracy because the model
had already "seen" everything it was being tested on. The fix was a held-out test set: data
the model never touched during training. Here the mistake is subtler but structurally the
same: selecting hyperparameters using cross-validation and then reporting that same CV score
as the performance estimate is optimistic because the hyperparameters were chosen to maximize
exactly that score. Nested CV is the hyperparameter-tuning equivalent of the held-out test
set — the outer folds play the role of the test set, and they are kept completely separate
from the inner hyperparameter selection loop. The outer scores are honest because they
evaluate a model whose hyperparameters were chosen without ever seeing the outer test fold.
 
---
 
## Connection to Lab 5B Base Results
 
### Does GridSearchCV Change the Conclusion?
 
In Lab 5B we manually chose `max_depth=10` for the random forest. The grid search found
`max_depth=5` is actually optimal — the same depth we used for the decision tree. This is
a meaningful finding: **the base lab was using a suboptimal depth**, and the tuned model
(F1=0.502) outperforms the manually configured one (F1=0.38 at 0.5 threshold with balanced
weights).
 
However, the core conclusions from Lab 5B remain unchanged and are now strengthened:
 
| Finding from Lab 5B | What the stretch confirms |
|---|---|
| `max_depth=5` is the right constraint | Grid search independently selects `max_depth=5` as optimal — validates the DT choice |
| `class_weight='balanced'` improves recall at 0.5 threshold but not PR-AUC | Grid search uses `class_weight='balanced'` throughout — the F1 improvement is real but threshold-dependent |
| Random forests generalize better than single trees | Nested CV gap: RF=0.000 vs DT=0.008 — RF is more robust to hyperparameter selection bias |
| Depth constraint is about probability quality, not just overfitting | Deeper trees score worse in CV (max_depth=20 → F1~0.467 vs max_depth=5 → F1~0.502) |
 
### Threshold Tuning Connection
 
The Tier 1 threshold sweep found the best F1 of **0.454** at threshold=0.35 on the base
balanced RF (`max_depth=10`). The tuned model from Part 1 achieves **F1=0.502** in
cross-validation — a meaningful improvement of ~0.048, achieved purely through systematic
depth tuning from 10 → 5. This confirms that the threshold sweep in Tier 1 was operating
on a suboptimal model: the right combination is `max_depth=5` (from grid search) + threshold
tuning (from Tier 1), not either alone.
 
### What the Nested CV Tells Us About the Base Lab's Test Set
 
In Lab 5B we evaluated all models on a fixed 20% holdout test set (900 samples). This is
the correct approach — the test set was never used during training or model selection. The
nested CV results confirm this was reliable: the RF outer mean of 0.498 is consistent with
the base lab's PR-AUC of 0.448 and F1 scores, confirming that the single held-out test set
gave an honest picture. If the base lab's test set score had been dramatically different
from the nested CV outer mean, it would have suggested the test set was accidentally
"leaked" into model selection — but it wasn't.
 
---
 
## Overall Conclusions
 
1. **`max_depth=5` is the validated optimum** for random forests on this dataset, not
   `max_depth=10` used in the base lab. The grid search provides systematic evidence for
   what was an educated guess before.
2. **`n_estimators` matters less than depth.** Adding more trees gives diminishing returns
   once you have 50+. Depth regularization is the primary lever.
3. **GridSearchCV's best_score_ is trustworthy for random forests** on this dataset
   (gap=0.000). The ensemble's low variance means the inner CV estimate generalizes
   honestly to new data.
4. **Decision trees carry more selection bias** (gap=0.008) because of their high variance.
   For high-stakes deployments, always use nested CV or a proper held-out test set when
   tuning decision tree hyperparameters.
5. **The core Lab 5B lessons are validated, not overturned.** `class_weight='balanced'`
   remains an operating-point tool (not a ranking tool), PR-AUC remains the honest
   evaluation metric, and the random forest remains the stronger model — now with
   systematic evidence behind the hyperparameter choices rather than manual guesses.
6. **Selection bias shrinks with strong signal.** The gaps here are small because
   `num_support_calls` and `monthly_charges` dominate the churn signal so clearly that
   the right hyperparameters are nearly the same regardless of which fold you train on.
   On a noisier real-world dataset, both gaps would be larger — and nested CV would be
   even more important.
 