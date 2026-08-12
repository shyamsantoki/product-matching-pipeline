"""
Step 2: feature engineering for product matching.

Builds pairwise features from each left/right record pair, used as
input to the classifier in step 3. The actual feature functions live
in feature_utils.py so other scripts (step 4) can import them without
running this file's build-and-save driver as a side effect. This file
is just that driver.
"""

from data_utils import load_pair_file
from feature_utils import build_features


if __name__ == "__main__":
    for split_name in ["train", "valid", "test"]:
        raw_df = load_pair_file(f"data/raw/{split_name}.txt")
        feature_df = build_features(raw_df)
        feature_df.to_parquet(f"data/features_{split_name}.parquet", index=False)
        print(f"{split_name}: built {feature_df.shape[1] - 1} features for {len(feature_df)} pairs")

    print("Saved engineered features to data/features_{train,valid,test}.parquet")
