"""
Module 5 Week B — Applied Lab: Trees & Ensembles

Build and evaluate decision tree and random forest models on the Petra
Telecom churn dataset. Handle class imbalance honestly (class_weight as an
operating-point tool at a fixed threshold), evaluate with PR-AUC and
calibration, and demonstrate what tree models capture that linear models
cannot.

Complete the 12 functions below. See the lab guide for task-by-task detail.
Run with:  python lab_trees.py
Tests:     pytest tests/ -v
"""

import os

# Use a non-interactive matplotlib backend so plots save cleanly in CI
# and on headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             classification_report, recall_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import precision_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import seaborn as sns




NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]


def load_and_split(filepath="data/telecom_churn.csv", random_state=42):
    """Load the Petra Telecom dataset and split 80/20 with stratification.

    Args:
        filepath: Path to telecom_churn.csv.
        random_state: Random seed for reproducible split.

    Returns:
        Tuple (X_train, X_test, y_train, y_test) where X contains only
        NUMERIC_FEATURES and y is the `churned` column.
    """
    df=pd.read_csv(filepath)
    X=df[NUMERIC_FEATURES]
    y=df["churned"]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=random_state,stratify=y)
    return X_train,X_test,y_train,y_test
    
    # TODO: Load the CSV, select NUMERIC_FEATURES into X, use `churned` as y,
    #       split with test_size=0.2 and stratify=y.
    #pass


def build_decision_tree(X_train, y_train, max_depth=5, random_state=42):
    """Train a DecisionTreeClassifier.

    Args:
        max_depth: Maximum tree depth (None means unconstrained).
        random_state: Random seed.

    Returns:
        Fitted DecisionTreeClassifier.
    """
    clf=DecisionTreeClassifier(max_depth=max_depth,random_state=random_state)
    clf.fit(X_train,y_train)
    return clf
    # TODO: Fit a DecisionTreeClassifier with the given max_depth and seed.
    #pass


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error using equal-count (quantile) binning.

    Sort samples by predicted probability, split into `n_bins` equal-size
    chunks, and sum the bin-weighted absolute difference between each bin's
    mean predicted probability and its fraction of true positives.

    A perfectly calibrated model has ECE = 0. Higher ECE means predicted
    probabilities don't correspond to empirical rates.

    Args:
        y_true: 1D array-like of true binary labels (0 or 1).
        y_prob: 1D array-like of predicted probabilities for class 1.
        n_bins: Number of equal-count bins.

    Returns:
        ECE as a float in [0, 1].
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    n = len(y_true)

    order = np.argsort(y_prob)
    y_true_sorted = y_true[order]
    y_prob_sorted = y_prob[order]

    bins = np.array_split(np.arange(n), n_bins)

    ece = 0.0
    for bin_indices in bins:
        if len(bin_indices) == 0:
            continue
        bin_prob = y_prob_sorted[bin_indices].mean()
        bin_true = y_true_sorted[bin_indices].mean()
        weight = len(bin_indices) / n
        ece += weight * abs(bin_prob - bin_true)

    return ece
    # TODO: Sort indices by y_prob ascending; use np.array_split to make
    #       n_bins equal-size bins; for each bin compute
    #       (bin_size / total) * abs(mean_prob - fraction_positive); sum.
    #pass


def compare_dt_calibration(X_train, X_test, y_train, y_test):
    """Compare calibration of an unbounded DT vs a depth-5 DT.

    Teaches that pure-leaf trees (unbounded depth) produce extreme
    probabilities → poor calibration; depth-constrained trees smooth
    probabilities → better calibration.

    Returns:
        Dict with keys 'ece_unbounded' and 'ece_depth_5' (floats in [0, 1]).
    """
    dt_unbounded = DecisionTreeClassifier(max_depth=None, random_state=42)
    dt_unbounded.fit(X_train, y_train)
    prob_unbounded = dt_unbounded.predict_proba(X_test)[:, 1]
    ece_unbounded = compute_ece(y_test, prob_unbounded)

    dt_depth5 = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_depth5.fit(X_train, y_train)
    prob_depth5 = dt_depth5.predict_proba(X_test)[:, 1]
    ece_depth5 = compute_ece(y_test, prob_depth5)

    return {"ece_unbounded": ece_unbounded, "ece_depth_5": ece_depth5}
    # TODO: Fit a DecisionTreeClassifier with max_depth=None; compute ECE on
    #       its test-set predict_proba. Fit another with max_depth=5; same.
    #       Return both as a dict.
    #pass


def build_random_forest(X_train, y_train, n_estimators=100, max_depth=10,
                        class_weight=None, random_state=42):
    """Train a RandomForestClassifier.

    Args:
        class_weight: None for default, 'balanced' to reweight the loss
            so minority-class samples count more during training.
        random_state: Random seed.

    Returns:
        Fitted RandomForestClassifier.
    """
    clf=RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,class_weight=class_weight,random_state=random_state)
    clf.fit(X_train,y_train)
    return clf
    # TODO: Fit a RandomForestClassifier with the given parameters.
    #pass


def get_feature_importances(model, feature_names):
    """Return a dict of feature_name -> importance, sorted descending."""
    importance=zip(feature_names, model.feature_importances_)
    sorted_importance=sorted(importance,key=lambda x:x[1],reverse=True)
    return dict(sorted_importance)
    # TODO: Zip feature_names with model.feature_importances_, sort by
    #       importance descending, return as a regular dict.
    #pass


def evaluate_recall_at_threshold(model, X_test, y_test, threshold=0.5):
    """Recall for class 1 at a specified decision threshold.

    Standard .predict() uses threshold 0.5. Passing a different threshold
    lets you observe how recall responds to operating-point choice — which
    is what `class_weight='balanced'` effectively shifts.

    Returns:
        Recall as a float in [0, 1].
    """
    y_prob=model.predict_proba(X_test)[:, 1]
    y_pred=(y_prob>=threshold).astype(int)
    return recall_score(y_test,y_pred,zero_division=0)
    # TODO: Get predict_proba(X_test)[:, 1], threshold it, compute
    #       recall_score(y_test, y_pred, zero_division=0).
    #pass


def compute_pr_auc(model, X_test, y_test):
    """PR-AUC (average precision) for the positive class.

    Threshold-independent: measures the model's ability to rank positives
    above negatives across all thresholds. Unlike recall at a specific
    threshold, PR-AUC does not change when you apply class_weight='balanced'
    in a way that merely shifts predicted probabilities uniformly — the
    ranking is what matters.

    Returns:
        Float in [0, 1].
    """
    y_prob=model.predict_proba(X_test)[:, 1]
    return average_precision_score(y_test,y_prob)
    # TODO: Get predict_proba(X_test)[:, 1] and call average_precision_score.
    #pass


def plot_pr_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot PR curves for both RF models on the same axes and save as PNG.

    Args:
        output_path: Destination path (e.g., 'results/pr_curves.png').
    """
    fig, ax = plt.subplots()
    PrecisionRecallDisplay.from_estimator(rf_default, X_test, y_test,
                                          ax=ax, name="RF Default")
    PrecisionRecallDisplay.from_estimator(rf_balanced, X_test, y_test,
                                          ax=ax, name="RF Balanced")
    ax.set_title("Precision-Recall Curves")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    # TODO: Create a matplotlib figure. Use PrecisionRecallDisplay.from_estimator
    #       for each model on the same axes. Title the plot. Save to
    #       output_path with plt.savefig. Close the figure.
    #pass


def plot_calibration_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot calibration curves for both RF models and save as PNG."""
    fig, ax = plt.subplots()
    CalibrationDisplay.from_estimator(rf_default, X_test, y_test,
                                      n_bins=10, ax=ax, name="RF Default")
    CalibrationDisplay.from_estimator(rf_balanced, X_test, y_test,
                                      n_bins=10, ax=ax, name="RF Balanced")
    ax.set_title("Calibration Curves")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    # TODO: Create a figure. Use CalibrationDisplay.from_estimator for each
    #       model on the same axes. Save to output_path. Close the figure.
    #pass


def build_logistic_regression(X_train_scaled, y_train, random_state=42):
    """Train a LogisticRegression baseline on scaled features.

    Linear models need their inputs on a common scale, otherwise features
    with larger numeric ranges (total_charges ~ 0-9000) swamp features with
    smaller ranges (binary indicators at 0/1). Apply StandardScaler to the
    training features BEFORE calling this function.

    Returns:
        Fitted LogisticRegression(max_iter=1000).
    """
    clf=LogisticRegression(max_iter=1000,random_state=random_state)
    clf.fit(X_train_scaled, y_train)
    return clf
    # TODO: Fit a LogisticRegression(max_iter=1000, random_state=random_state).
    #pass


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test_raw,
                                     X_test_scaled, y_test, feature_names,
                                     min_diff=0.15):
    """Find ONE test sample where RF and LR predicted probabilities differ most.

    The tree-vs-linear capability demonstration. The random forest can
    capture feature interactions, non-monotonic relationships, and threshold
    effects that a linear model cannot express with per-feature coefficients.
    Finding a sample where the two models disagree — and explaining WHY in
    structural terms — is the lab's evidence that trees have capabilities
    linear models don't, regardless of aggregate PR-AUC.

    Args:
        rf_model: Trained RF (takes raw features).
        lr_model: Trained LR (takes scaled features).
        X_test_raw: Unscaled test features (what RF consumes).
        X_test_scaled: Scaled test features (what LR consumes).
        y_test: True labels for the test set.
        feature_names: List of feature name strings.
        min_diff: Minimum probability difference to count as disagreement.

    Returns:
        Dict with keys:
          - sample_idx (int): test-set row index of the selected sample
          - feature_values (dict): {name: value} for the sample's features
          - rf_proba (float): RF's predicted P(churn=1)
          - lr_proba (float): LR's predicted P(churn=1)
          - prob_diff (float): |rf_proba - lr_proba|
          - true_label (int): 0 or 1
    """
    rf_proba = rf_model.predict_proba(X_test_raw)[:, 1]
    lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

    diffs = np.abs(rf_proba - lr_proba)
    idx = np.argmax(diffs)

    if diffs[idx] < min_diff:
        return None

    X_test_arr = X_test_raw.values if hasattr(X_test_raw, "values") else X_test_raw
    y_test_arr = np.array(y_test)

    return {
        "sample_idx": int(idx),
        "feature_values": dict(zip(feature_names, X_test_arr[idx])),
        "rf_proba": float(rf_proba[idx]),
        "lr_proba": float(lr_proba[idx]),
        "prob_diff": float(diffs[idx]),
        "true_label": int(y_test_arr[idx])
    }
    # TODO: Compute predict_proba(:, 1) for both models on their respective
    #       X_test inputs. Take absolute difference. Find the sample index
    #       with the MAXIMUM difference (must be >= min_diff). Return the
    #       dict with all six fields populated.
    #pass

def threshold_sweep(model, X_test, y_test, output_path, 
                    threshold_min=0.1, threshold_max=0.9, step=0.05):
    
    y_prob = model.predict_proba(X_test)[:, 1]
    thresholds = np.arange(threshold_min, threshold_max + step, step)

    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))

    # Find key thresholds
    best_f1_idx = np.argmax(f1s)
    best_f1_threshold = thresholds[best_f1_idx]

    recall_80_threshold = None
    for t, r in zip(thresholds, recalls):
        if r >= 0.80:
            recall_80_threshold = t
            break

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, precisions, label="Precision", marker="o")
    ax.plot(thresholds, recalls, label="Recall", marker="o")
    ax.plot(thresholds, f1s, label="F1", marker="o")
    ax.axvline(best_f1_threshold, color="green", linestyle="--",
               label=f"Best F1 threshold = {best_f1_threshold:.2f}")
    if recall_80_threshold:
        ax.axvline(recall_80_threshold, color="red", linestyle="--",
                   label=f"80% Recall threshold = {recall_80_threshold:.2f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision, Recall, F1 vs Threshold (RF Balanced)")
    ax.legend()
    ax.grid(True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "thresholds": thresholds,
        "precisions": precisions,
        "recalls": recalls,
        "f1s": f1s,
        "best_f1_threshold": best_f1_threshold,
        "best_f1_score": f1s[best_f1_idx],
        "recall_80_threshold": recall_80_threshold
    }

def run_grid_search(X_train, y_train, random_state=42):

    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10]
    }

    rf = RandomForestClassifier(class_weight="balanced", random_state=random_state)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)
    return grid_search


def plot_grid_search_heatmap(grid_search, output_path):

    results = pd.DataFrame(grid_search.cv_results_)

    # Get best min_samples_split and filter to it
    best_min_samples = grid_search.best_params_["min_samples_split"]
    filtered = results[results["param_min_samples_split"] == best_min_samples]

    # Pivot for heatmap
    pivot = filtered.pivot_table(
        index="param_max_depth",
        columns="param_n_estimators",
        values="mean_test_score"
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        ax=ax,
        linewidths=0.5
    )
    ax.set_title(f"GridSearchCV F1 Scores (min_samples_split={best_min_samples})\n"
                 f"Best params: {grid_search.best_params_}  |  "
                 f"Best F1: {grid_search.best_score_:.3f}")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("max_depth")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

def run_nested_cv(X_train, y_train, random_state=42):
    """Run nested CV for both RF and DT, return inner vs outer scores."""
    
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state + 1)

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    rf_param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10]
    }

    dt_param_grid = {
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10]
    }

    results = {}

    for model_name, estimator, param_grid in [
        ("Random Forest", 
         RandomForestClassifier(class_weight="balanced", random_state=random_state),
         rf_param_grid),
        ("Decision Tree", 
         DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
         dt_param_grid)
    ]:
        print(f"\n  Running nested CV for {model_name}...")
        outer_test_scores = []
        inner_best_scores = []

        for fold_idx, (train_idx, test_idx) in enumerate(
                outer_cv.split(X_train, y_train)):
            
            X_outer_train = X_train.iloc[train_idx]
            y_outer_train = y_train.iloc[train_idx]
            X_outer_test  = X_train.iloc[test_idx]
            y_outer_test  = y_train.iloc[test_idx]

            grid_search = GridSearchCV(
                estimator=estimator,
                param_grid=param_grid,
                scoring="f1",
                cv=inner_cv,
                n_jobs=-1
            )
            grid_search.fit(X_outer_train, y_outer_train)

            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_outer_test)
            outer_f1 = f1_score(y_outer_test, y_pred, zero_division=0)

            inner_best_scores.append(grid_search.best_score_)
            outer_test_scores.append(outer_f1)

            print(f"    Fold {fold_idx + 1}: "
                  f"inner={grid_search.best_score_:.3f}  "
                  f"outer={outer_f1:.3f}  "
                  f"best_params={grid_search.best_params_}")

        results[model_name] = {
            "inner_mean": np.mean(inner_best_scores),
            "outer_mean": np.mean(outer_test_scores),
            "gap": np.mean(inner_best_scores) - np.mean(outer_test_scores),
            "inner_scores": inner_best_scores,
            "outer_scores": outer_test_scores
        }

    return results

def plot_nested_cv_results(nested_results, output_path):
    """Plot inner vs outer scores for both models across all folds."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Nested CV: Inner vs Outer F1 Scores per Fold", fontsize=13)

    for ax, (model_name, res) in zip(axes, nested_results.items()):
        folds = np.arange(1, 6)
        ax.plot(folds, res["inner_scores"], marker="o", label="Inner (tuning)",
                color="steelblue", linewidth=2)
        ax.plot(folds, res["outer_scores"], marker="o", label="Outer (honest)",
                color="orange", linewidth=2)
        ax.axhline(res["inner_mean"], color="steelblue", linestyle="--", alpha=0.5,
                   label=f"Inner mean={res['inner_mean']:.3f}")
        ax.axhline(res["outer_mean"], color="orange", linestyle="--", alpha=0.5,
                   label=f"Outer mean={res['outer_mean']:.3f}")
        ax.fill_between(folds, res["inner_scores"], res["outer_scores"],
                        alpha=0.1, color="red", label=f"Gap={res['gap']:.3f}")
        ax.set_title(model_name)
        ax.set_xlabel("Outer Fold")
        ax.set_ylabel("F1 Score")
        ax.set_xticks(folds)
        ax.set_ylim(0.35, 0.65)
        ax.legend(fontsize=8)
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    """Orchestrate all 7 lab tasks. Run with: python lab_trees.py"""
    os.makedirs("results", exist_ok=True)

    # Task 1: Load + split
    result = load_and_split()
    if not result:
        print("load_and_split not implemented. Exiting.")
        return
    X_train, X_test, y_train, y_test = result
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  Churn rate: {y_train.mean():.2%}")

    # Task 2: Decision tree + calibration comparison
    dt = build_decision_tree(X_train, y_train)
    if dt is not None:
        print(f"\n--- Decision Tree (max_depth=5) ---")
        print(classification_report(y_test, dt.predict(X_test), zero_division=0))
        # Plot tree (first 3 levels)
        plt.figure(figsize=(14, 8))
        plot_tree(dt, feature_names=NUMERIC_FEATURES, max_depth=3,
                  filled=True, fontsize=8)
        plt.savefig("results/decision_tree.png", dpi=100, bbox_inches="tight")
        plt.close()

    cal = compare_dt_calibration(X_train, X_test, y_train, y_test)
    if cal:
        print(f"DT ECE (max_depth=None): {cal['ece_unbounded']:.3f}")
        print(f"DT ECE (max_depth=5):    {cal['ece_depth_5']:.3f}")

    # Task 3: Random forest + feature importances
    rf = build_random_forest(X_train, y_train)
    if rf is not None:
        print(f"\n--- Random Forest (max_depth=10) ---")
        imp = get_feature_importances(rf, NUMERIC_FEATURES)
        if imp:
            print("Feature importances:")
            for name, value in imp.items():
                print(f"  {name:<22s} {value:.3f}")

    # Task 4: Balanced RF + recall@0.5 comparison + PR-AUC
    rf_bal = build_random_forest(X_train, y_train, class_weight="balanced")
    if rf is not None and rf_bal is not None:
        print(f"\n--- Random Forest Default ---")
        print(classification_report(y_test, rf.predict(X_test), zero_division=0))
        print(f"\n--- Random Forest Balanced ---")
        print(classification_report(y_test, rf_bal.predict(X_test), zero_division=0))
        r_def = evaluate_recall_at_threshold(rf, X_test, y_test, threshold=0.5)
        r_bal = evaluate_recall_at_threshold(rf_bal, X_test, y_test, threshold=0.5)
        print(f"\n--- class_weight effect at default 0.5 threshold ---")
        print(f"  RF default recall@0.5:  {r_def:.3f}")
        print(f"  RF balanced recall@0.5: {r_bal:.3f}  (ratio: {r_bal / max(r_def, 1e-9):.2f}x)")
        sweep = threshold_sweep(rf_bal, X_test, y_test, 
                                "results/threshold_sweep.png")
        print(f"\n--- Tier 1: Threshold Sweep (RF Balanced) ---")
        print(f"  Best F1 threshold:      {sweep['best_f1_threshold']:.2f}  "
              f"(F1={sweep['best_f1_score']:.3f})")
        print(f"  80% recall threshold:   {sweep['recall_80_threshold']}")

        auc_def = compute_pr_auc(rf, X_test, y_test)
        auc_bal = compute_pr_auc(rf_bal, X_test, y_test)
        print(f"\n--- PR-AUC (threshold-independent ranking quality) ---")
        print(f"  RF default:  {auc_def:.3f}")
        print(f"  RF balanced: {auc_bal:.3f}")
        print("Note: class_weight='balanced' shifts the operating point at a fixed "
              "threshold; it does not improve the underlying ranking (PR-AUC).")

        # Task 5: PR curves + calibration curves
        plot_pr_curves(rf, rf_bal, X_test, y_test, "results/pr_curves.png")
        plot_calibration_curves(rf, rf_bal, X_test, y_test, "results/calibration_curves.png")

    # Task 6: Tree-vs-linear disagreement
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    lr = build_logistic_regression(X_train_scaled, y_train)
    if rf is not None and lr is not None:
        d = find_tree_vs_linear_disagreement(
            rf, lr, X_test, X_test_scaled, y_test, NUMERIC_FEATURES
        )
        if d:
            print(f"\n--- Tree-vs-linear disagreement (sample idx={d['sample_idx']}) ---")
            print(f"  RF P(churn=1)={d['rf_proba']:.3f}  LR P(churn=1)={d['lr_proba']:.3f}")
            print(f"  |diff| = {d['prob_diff']:.3f}   true label = {d['true_label']}")
            print(f"  Feature values: {d['feature_values']}")
            
    print("\n--- Stretch Part 1: GridSearchCV ---")
    grid_search = run_grid_search(X_train, y_train)
    print(f"  Best params: {grid_search.best_params_}")
    print(f"  Best F1 (inner CV): {grid_search.best_score_:.3f}")
    plot_grid_search_heatmap(grid_search, "results/gridsearch_heatmap.png")
    
    print("\n--- Stretch Part 2: Nested Cross-Validation ---")
    nested_results = run_nested_cv(X_train, y_train)

    print(f"\n{'Model':<20} {'Inner Mean':>12} {'Outer Mean':>12} {'Gap':>8}")
    print("-" * 55)
    for model_name, res in nested_results.items():
        print(f"{model_name:<20} {res['inner_mean']:>12.3f} "
              f"{res['outer_mean']:>12.3f} {res['gap']:>8.3f}")
    plot_nested_cv_results(nested_results, "results/nested_cv_results.png")
    print("  Saved nested CV plot to results/nested_cv_results.png")


if __name__ == "__main__":
    main()
