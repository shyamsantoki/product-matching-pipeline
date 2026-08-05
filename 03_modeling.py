"""
Step 3: Model training and evaluation for the product matching task.

Loads the engineered features from step 2 and trains a classifier to
predict whether a candidate pair is a true match.

Starts with the simplest possible baseline before anything else, for
the same reason the forecasting project used a naive baseline: any
model built afterward needs to clearly beat it to justify the added
complexity.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

train = pd.read_parquet("data/features_train.parquet")
valid = pd.read_parquet("data/features_valid.parquet")
test = pd.read_parquet("data/features_test.parquet")

feature_cols = ["modelno_sim", "title_jaccard", "brand_match", "category_match", "price_diff_ratio"]


def evaluate(y_true, y_pred, label=""):
    """
    Print precision, recall, F1, and the confusion matrix.

    Accuracy is deliberately not reported as the headline metric. With
    a 9.4% positive rate (confirmed in step 1), a model that predicts
    "no match" for every single pair would already score about 90.6%
    accuracy while being completely useless. Precision, recall, and F1
    on the positive (match) class are what actually reflect whether
    the model does anything useful here.
    """
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print(f"--- {label} ---")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print()
    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------
# Baseline: predict "match" whenever model number similarity is 1.0
# (exact match after normalization), "no match" otherwise.
#
# This is chosen as the baseline rather than a majority-class predictor
# (which would just predict "no match" for everything and score 0 on
# every match-related metric, which is not an informative baseline).
# Using a single strong feature as a rule-based baseline is a fairer
# comparison: it shows what is achievable with the single most
# reliable-looking signal alone, before any learned combination of
# features is introduced.
# ---------------------------------------------------------------------
baseline_pred = (valid["modelno_sim"] == 1.0).astype(int)
evaluate(valid["label"], baseline_pred, "Baseline: exact model number match only (validation set)")
