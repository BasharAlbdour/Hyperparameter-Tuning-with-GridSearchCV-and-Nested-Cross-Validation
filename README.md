# Lab 5B — Trees & Ensembles + Stretch Assignment
 
## Overview
 
This repository contains the full implementation for Module 5 Week B — Applied Lab
(Trees & Ensembles) and the associated stretch assignment (GridSearchCV & Nested CV),
built on the Petra Telecom customer churn dataset (~4,500 rows, ~16% churn rate).
 
---
 
## Repository Structure
 
```
├── lab_trees.py               # Main script — all tasks base + stretch
├── data/
│   └── telecom_churn.csv      # Petra Telecom churn dataset
├── results/
│   ├── decision_tree.png      # Decision tree visualization (max_depth=5, 3 levels)
│   ├── pr_curves.png          # PR curves: RF Default vs RF Balanced
│   ├── calibration_curves.png # Calibration curves: RF Default vs RF Balanced
│   ├── threshold_sweep.png    # Precision, Recall, F1 vs threshold (Tier 1)
│   ├── gridsearch_heatmap.png # F1 heatmap across max_depth x n_estimators (Stretch)
│   └── nested_cv_results.png  # Inner vs outer F1 per fold for RF and DT (Stretch)
├── stretch_analysis.md        # Full written analysis for stretch assignment
└── requirements.txt           # Python dependencies
```
 
---
 
## Setup
 
```bash
pip install -r requirements.txt
```
 
## Run
 
```bash
python lab_trees.py
```
 

 
---
 
## Lab 5B — Base Tasks
 
| Task | Description |
|---|---|
| Task 1 | Load and split data 80/20 with stratification |
| Task 2 | Decision tree, ECE computation, calibration comparison |
| Task 3 | Random forest, feature importances |
| Task 4 | class_weight='balanced', recall@threshold, PR-AUC |
| Task 5 | PR curves and calibration curves |
| Task 6 | Tree vs linear disagreement (sample idx=777) |
| Task 7 | Written PR summary |
 
### Key Results
 
| Model | Recall@0.5 | PR-AUC | F1 |
|---|---|---|---|
| Decision Tree (max_depth=5) | 0.19 | — | 0.29 |
| RF Default | 0.163 | 0.448 | 0.26 |
| RF Balanced | 0.408 | 0.419 | 0.38 |
 
**Top features by importance:**
1. num_support_calls — 0.267
2. monthly_charges — 0.244
3. total_charges — 0.185
4. tenure — 0.161
5. contract_months — 0.084
**ECE (calibration):**
- DT unbounded: 0.207
- DT max_depth=5: 0.043
**Tree vs Linear (sample 777):**
- RF P(churn=1) = 0.600 | LR P(churn=1) = 0.170 | diff = 0.430
---
 
## Challenge Tier 1 — Threshold Tuning
 
Swept thresholds from 0.10 to 0.90 on the balanced RF:
 
| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.10 | 0.22 | ~1.00 | 0.36 |
| **0.35** | 0.34 | ~0.68 | **0.454** |
| 0.50 | 0.36 | 0.41 | 0.38 |
 
- **Best F1 threshold:** 0.35
- **≥80% recall threshold:** 0.10
- **Recommended for 200-customer/month budget:** 0.35 — best balance of recall and
  precision under a constrained outreach capacity.
---
 
## Stretch — GridSearchCV & Nested CV
 
### Part 1 — GridSearchCV
 
- **Grid:** n_estimators ∈ {50,100,200}, max_depth ∈ {3,5,10,20,None},
  min_samples_split ∈ {2,5,10} → 45 combinations × 5 folds = 225 fits
- **Best params:** `max_depth=5, min_samples_split=10, n_estimators=200`
- **Best F1 (inner CV):** 0.502
- `max_depth` is the dominant hyperparameter. Clear sweet spot at depth 5.
### Part 2 — Nested Cross-Validation
 
| Model | Inner Mean | Outer Mean | Gap |
|---|---|---|---|
| Random Forest | 0.498 | 0.498 | 0.000 |
| Decision Tree | 0.472 | 0.464 | 0.008 |
 
- RF shows zero net selection bias due to bagging's variance reduction.
- DT shows small but consistent optimistic bias (gap=0.008) due to higher variance.
> See `stretch_analysis.md` for full written analysis.
 
---
 
## Core Lessons
 
1. **Depth constraint is about probability quality, not just overfitting** — ECE drops
   from 0.207 to 0.043 when max_depth is constrained to 5.
2. **`class_weight='balanced'` is an operating-point tool, not a ranking tool** — recall
   at the default 0.5 threshold doubles (0.163 → 0.408) but PR-AUC barely changes
   (0.448 → 0.419).
3. **Trees capture interactions linear models cannot** — RF and LR disagree by 0.430
   on sample 777 because the RF captures the month-to-month + support calls interaction.
4. **GridSearchCV's best_score_ is trustworthy for random forests** — nested CV confirms
   gap of 0.000 for RF vs 0.008 for DT.
5. **`max_depth=5` is the validated optimum** — grid search independently confirms the
   decision tree's manually chosen depth as optimal for random forests too.