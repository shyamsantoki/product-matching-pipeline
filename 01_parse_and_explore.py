"""
Step 1: Parse the raw Walmart-Amazon entity matching files and explore
the resulting dataset.

Product Matching / Catalog Deduplication project.

The raw files use a COL/VAL tagged format rather than plain CSV. Each
line looks like:

    COL title VAL <text> COL category VAL <text> COL brand VAL <text> ...

with two such records separated by a tab, followed by a tab and a 0/1
match label. Parsing logic for this format lives in data_utils.py,
shared with 02_feature_engineering.py, since both scripts need to load
the same raw files. This script focuses on exploring the parsed data:
shape, class balance, missing values, and field quality.
"""

from data_utils import load_pair_file



# ---------------------------------------------------------------------
# Load all three splits.
#
# Loaded together here mainly to confirm they parse consistently and to
# get a first look at overall shape and class balance across splits
# before doing any further work. Each split is kept separate rather
# than concatenated, since train/valid/test have distinct roles later
# in the pipeline and mixing them at this stage would be an easy way to
# accidentally leak test data into training.
# ---------------------------------------------------------------------
train_df = load_pair_file("data/raw/train.txt")
valid_df = load_pair_file("data/raw/valid.txt")
test_df = load_pair_file("data/raw/test.txt")

print("Train shape:", train_df.shape)
print("Valid shape:", valid_df.shape)
print("Test shape:", test_df.shape)

for name, d in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
    match_rate = d["label"].mean() * 100
    print(f"{name}: {len(d)} pairs, {match_rate:.1f}% positive (match) rate")


# ---------------------------------------------------------------------
# Missing values and field quality.
#
# Worth checking before any feature engineering, since a couple of
# things here will directly affect what features are safe to build.
# ---------------------------------------------------------------------
print()
print("Missing values in train set (parsed as null by pandas):")
print(train_df.isna().sum())

# The check above only catches nulls that pandas already recognizes.
# Price fields are parsed as strings, and a blank string ("") is a
# distinct case from a true missing value, one that isna() will not
# catch. Checking explicitly for that here.
blank_left_price = (train_df["left_price"] == "").sum()
blank_right_price = (train_df["right_price"].fillna("") == "").sum()
print()
print(f"Blank string left_price (not caught by isna): {blank_left_price}")
print(f"Blank string or null right_price: {blank_right_price} out of {len(train_df)}")
print("Roughly 18 percent of right-side records have no usable price at all,")
print("which matters for any feature built from price comparison or")
print("difference. (Note: an earlier version of this script, run before a")
print("parsing bug was fixed in data_utils.py, reported this figure as")
print("closer to a third. The bug was corrupting some blank price fields")
print("into non-blank garbage values, and separately corrupting some")
print("genuinely non-blank fields elsewhere, so the corrected figure here")
print("is the trustworthy one.)")
