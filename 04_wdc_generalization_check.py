"""
Step 4: check whether the Walmart-Amazon model generalizes to the WDC
product matching benchmark, a different, messier dataset with a
different schema.

This is not a retraining exercise. The model trained in step 3 on
Walmart-Amazon is applied as-is, with no fine-tuning, to WDC's test
set. The question is whether a model built for one dataset's schema
and domain holds up when the ground shifts under it, which is exactly
the situation NIQ would face pointing this kind of pipeline at a new
retailer feed with a different data contract.

WDC records have only a title field, no brand, category, model
number, or price. See docs/05_wdc_generalization_check.md for why
this dataset was used instead of the newer WDC Products corner-case
benchmark, and for what this schema gap means for the result.
"""

from data_utils import parse_col_val_record
from feature_utils import build_features
import pandas as pd


def load_wdc_file(path):
    """
    Load a WDC train/valid/test file into the same left_/right_/label
    row shape that build_features expects, filling in None for the
    fields WDC doesn't have (brand, category, modelno, price) so the
    existing feature functions can run unmodified.
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            left_text, right_text, label = line.split("\t")
            left_fields = parse_col_val_record(left_text)
            right_fields = parse_col_val_record(right_text)
            row = {
                "left_title": left_fields.get("title", ""),
                "left_brand": None,
                "left_category": None,
                "left_modelno": None,
                "left_price": None,
                "right_title": right_fields.get("title", ""),
                "right_brand": None,
                "right_category": None,
                "right_modelno": None,
                "right_price": None,
                "label": int(label),
            }
            rows.append(row)
    return rows


# ---------------------------------------------------------------------
# Load WDC test and check class balance before doing anything else,
# same discipline as step 1 with the original data.
# ---------------------------------------------------------------------
wdc_test_rows = load_wdc_file("data/wdc_raw/test.txt")
wdc_positive_rate = sum(r["label"] for r in wdc_test_rows) / len(wdc_test_rows) * 100
print(f"WDC test set: {len(wdc_test_rows)} pairs, {wdc_positive_rate:.1f}% positive (match) rate")


# ---------------------------------------------------------------------
# Build features for WDC using the exact same build_features function
# used on Walmart-Amazon. Since brand/category/modelno/price are all
# None for every row, brand_match and category_match will be 0
# everywhere, price_diff_ratio will be NaN everywhere, and modelno_sim
# will be 0 everywhere (the raw field is always blank). Only
# title_jaccard and modelno_sim_fallback (via title extraction) carry
# any real signal here.
# ---------------------------------------------------------------------
wdc_test_df = pd.DataFrame(wdc_test_rows)
wdc_features = build_features(wdc_test_df)

for col in ["brand_match", "category_match", "price_diff_ratio", "modelno_sim"]:
    print(f"{col}: {wdc_features[col].nunique()} unique value(s), example: {wdc_features[col].iloc[0]}")


# ---------------------------------------------------------------------
# Train the final model exactly as in step 3 (same hyperparameters,
# same fallback feature set, same scale_pos_weight), then apply it to
# WDC test with no fine-tuning and no threshold retuning. The
# threshold (0.70) is the one chosen on Walmart-Amazon validation in
# step 3. Retuning it here would mean this isn't really testing
# generalization anymore, it would be testing "how well can this model
# be re-adapted to a new dataset," which is a different, easier
# question.
# ---------------------------------------------------------------------
import xgboost as xgb
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

train = pd.read_parquet("data/features_train.parquet")
fallback_cols = ["modelno_sim_fallback", "title_jaccard", "brand_match", "category_match", "price_diff_ratio"]

neg, pos = (train["label"] == 0).sum(), (train["label"] == 1).sum()
scale_pos_weight = neg / pos

final_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
)
final_model.fit(train[fallback_cols], train["label"])

wdc_probs = final_model.predict_proba(wdc_features[fallback_cols])[:, 1]
wdc_pred = (wdc_probs >= 0.70).astype(int)

precision = precision_score(wdc_features["label"], wdc_pred, zero_division=0)
recall = recall_score(wdc_features["label"], wdc_pred, zero_division=0)
f1 = f1_score(wdc_features["label"], wdc_pred, zero_division=0)
cm = confusion_matrix(wdc_features["label"], wdc_pred)

print()
print("--- Walmart-Amazon model applied zero-shot to WDC test (threshold 0.70, untouched) ---")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1:        {f1:.3f}")
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(cm)
