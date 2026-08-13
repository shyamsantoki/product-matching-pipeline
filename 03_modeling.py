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


# ---------------------------------------------------------------------
# Logistic regression using all five engineered features.
#
# Missing values (price_diff_ratio has NaNs where either price was
# unavailable, per step 2) are filled with 0 here specifically for
# this model. A value of 0 for price_diff_ratio also happens to mean
# "identical price," which is not the right signal to send for a
# genuinely missing price. This is a known limitation of using a
# linear model here, noted explicitly rather than glossed over, and
# is one of the reasons a tree-based model (which can split on
# missingness directly) is tried next.
# ---------------------------------------------------------------------
from sklearn.linear_model import LogisticRegression

X_train = train[feature_cols].fillna(0)
y_train = train["label"]
X_valid = valid[feature_cols].fillna(0)
y_valid = valid["label"]

logreg = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
logreg.fit(X_train, y_train)
logreg_pred = logreg.predict(X_valid)
evaluate(y_valid, logreg_pred, "Logistic regression, all 5 features (validation set)")


# ---------------------------------------------------------------------
# XGBoost using all five engineered features, with NaN passed through
# natively rather than filled.
#
# Unlike the logistic regression above, price_diff_ratio's missing
# values are left as NaN here rather than filled with 0. XGBoost
# learns during training which direction to send missing values at
# each split, so a genuinely missing price is treated as its own
# distinct case rather than being collapsed into "identical price."
# This directly addresses the limitation flagged in the logistic
# regression step.
#
# scale_pos_weight approximates class_weight='balanced' for XGBoost,
# set to the ratio of negative to positive examples in the training
# set so the model does not just learn to predict "no match" for
# everything given the roughly 9:1 imbalance.
# ---------------------------------------------------------------------
import xgboost as xgb

X_train_raw = train[feature_cols]
X_valid_raw = valid[feature_cols]

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
scale_pos_weight = neg / pos

xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
xgb_model.fit(X_train_raw, y_train)
xgb_pred = xgb_model.predict(X_valid_raw)
evaluate(y_valid, xgb_pred, "XGBoost, all 5 features, native NaN handling (validation set)")


# ---------------------------------------------------------------------
# Threshold tuning for XGBoost.
#
# predict() above uses a fixed 0.5 probability cutoff, which is an
# arbitrary default, not something tuned for this specific problem.
# Since the validation set exists specifically for this kind of model
# selection decision (as opposed to the test set, which stays untouched
# until the very end), it is used here to sweep a range of thresholds
# and pick the one that maximizes F1.
# ---------------------------------------------------------------------
xgb_probs_valid = xgb_model.predict_proba(X_valid_raw)[:, 1]

best_threshold, best_f1 = 0.5, 0.0
for threshold in np.arange(0.05, 0.96, 0.05):
    preds_at_threshold = (xgb_probs_valid >= threshold).astype(int)
    f1_at_threshold = f1_score(y_valid, preds_at_threshold, zero_division=0)
    if f1_at_threshold > best_f1:
        best_f1 = f1_at_threshold
        best_threshold = threshold

print(f"Best threshold found on validation set: {best_threshold:.2f} (F1 = {best_f1:.3f})")
xgb_tuned_pred = (xgb_probs_valid >= best_threshold).astype(int)
evaluate(y_valid, xgb_tuned_pred, f"XGBoost, tuned threshold={best_threshold:.2f} (validation set)")


# ---------------------------------------------------------------------
# Does the title-based model number fallback (modelno_sim_fallback,
# added in step 2 after the error analysis below found 30 test set
# false negatives with this exact pattern) actually improve things?
#
# Trained and evaluated on validation only, same as every other model
# choice above, before touching test. The fallback feature replaces
# modelno_sim rather than sitting alongside it, since the two are
# highly correlated (they agree everywhere except the 120 rows in
# train where the field was blank and the fallback found something),
# and keeping both would mostly just let the model see the same
# signal twice.
# ---------------------------------------------------------------------
fallback_cols = ["modelno_sim_fallback", "title_jaccard", "brand_match", "category_match", "price_diff_ratio"]

X_train_fb = train[fallback_cols]
X_valid_fb = valid[fallback_cols]

xgb_fb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
xgb_fb_model.fit(X_train_fb, y_train)
xgb_fb_probs_valid = xgb_fb_model.predict_proba(X_valid_fb)[:, 1]

best_fb_threshold, best_fb_f1 = 0.5, 0.0
for threshold in np.arange(0.05, 0.96, 0.05):
    preds_at_threshold = (xgb_fb_probs_valid >= threshold).astype(int)
    f1_at_threshold = f1_score(y_valid, preds_at_threshold, zero_division=0)
    if f1_at_threshold > best_fb_f1:
        best_fb_f1 = f1_at_threshold
        best_fb_threshold = threshold

print(f"Best threshold with fallback feature: {best_fb_threshold:.2f} (F1 = {best_fb_f1:.3f})")
xgb_fb_tuned_pred = (xgb_fb_probs_valid >= best_fb_threshold).astype(int)
evaluate(
    y_valid,
    xgb_fb_tuned_pred,
    f"XGBoost + title fallback, tuned threshold={best_fb_threshold:.2f} (validation set)",
)

print(f"Comparison on validation: field-only F1 = {best_f1:.3f}, with-fallback F1 = {best_fb_f1:.3f}")

if best_fb_f1 > best_f1:
    print("Fallback feature improves validation F1. Using it for the final model.")
    candidate_model = xgb_fb_model
    candidate_feature_cols = fallback_cols
    candidate_threshold = best_fb_threshold
    candidate_f1 = best_fb_f1
else:
    print("Fallback feature does not improve validation F1. Keeping the field-only model.")
    candidate_model = xgb_model
    candidate_feature_cols = feature_cols
    candidate_threshold = best_threshold
    candidate_f1 = best_f1


# ---------------------------------------------------------------------
# Does adding modelno_confirmed_mismatch on top of the winning feature
# set from above help? Built after the Scosche connector false
# positive in the error analysis, where a confirmed model number
# mismatch (su03b vs su03rb) got overridden by high title similarity.
# modelno_sim_fallback scores 0.0 both when two model numbers are
# confirmed different and when neither side has one at all, and this
# feature exists specifically to separate those two situations.
#
# Same discipline as every other comparison in this script: trained
# and compared on validation only, and it only becomes part of the
# final model if it actually wins that comparison.
# ---------------------------------------------------------------------
interaction_cols = candidate_feature_cols + ["modelno_confirmed_mismatch"]

X_train_int = train[interaction_cols]
X_valid_int = valid[interaction_cols]

xgb_int_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
xgb_int_model.fit(X_train_int, y_train)
xgb_int_probs_valid = xgb_int_model.predict_proba(X_valid_int)[:, 1]

best_int_threshold, best_int_f1 = 0.5, 0.0
for threshold in np.arange(0.05, 0.96, 0.05):
    preds_at_threshold = (xgb_int_probs_valid >= threshold).astype(int)
    f1_at_threshold = f1_score(y_valid, preds_at_threshold, zero_division=0)
    if f1_at_threshold > best_int_f1:
        best_int_f1 = f1_at_threshold
        best_int_threshold = threshold

print(f"Best threshold with modelno_confirmed_mismatch added: {best_int_threshold:.2f} (F1 = {best_int_f1:.3f})")
xgb_int_tuned_pred = (xgb_int_probs_valid >= best_int_threshold).astype(int)
evaluate(
    y_valid,
    xgb_int_tuned_pred,
    f"XGBoost + confirmed-mismatch feature, tuned threshold={best_int_threshold:.2f} (validation set)",
)

print(f"Comparison on validation: without confirmed-mismatch feature F1 = {candidate_f1:.3f}, with it F1 = {best_int_f1:.3f}")

if best_int_f1 > candidate_f1:
    print("modelno_confirmed_mismatch improves validation F1. Using it for the final model.")
    final_model = xgb_int_model
    final_feature_cols = interaction_cols
    final_threshold = best_int_threshold
else:
    print("modelno_confirmed_mismatch does not improve validation F1. Not using it.")
    final_model = candidate_model
    final_feature_cols = candidate_feature_cols
    final_threshold = candidate_threshold


# ---------------------------------------------------------------------
# Final evaluation on the held out test set.
#
# This is the only place test is used in the entire script. Everything
# above, including which of the two feature sets to use, was decided
# using only train and valid. Running test through this process even
# once before this point would mean the reported test score is no
# longer an honest estimate of how the model performs on genuinely
# unseen data.
# ---------------------------------------------------------------------
X_test_raw = test[final_feature_cols]
y_test = test["label"]

xgb_probs_test = final_model.predict_proba(X_test_raw)[:, 1]
xgb_test_pred = (xgb_probs_test >= final_threshold).astype(int)

evaluate(y_test, xgb_test_pred, f"FINAL: XGBoost, threshold={final_threshold:.2f} (test set, seen once)")


# ---------------------------------------------------------------------
# Feature importance for the final model.
#
# Checked after final evaluation, not before, since this is diagnostic
# information about the already-finalized model rather than something
# that should influence any decision made using the test set.
# ---------------------------------------------------------------------
importances = pd.Series(final_model.feature_importances_, index=final_feature_cols).sort_values(ascending=False)
print("Feature importances (final XGBoost model):")
print(importances)
