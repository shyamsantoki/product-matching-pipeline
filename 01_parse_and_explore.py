"""
Step 1: Parse the raw Walmart-Amazon entity matching files and explore
the resulting dataset.

Retail Sales... no, wait, Product Matching / Catalog Deduplication project.

The raw files use a COL/VAL tagged format rather than plain CSV. Each
line looks like:

    COL title VAL <text> COL category VAL <text> COL brand VAL <text> ...

with two such records separated by a tab, followed by a tab and a 0/1
match label. This script starts by parsing that format into a normal
pandas DataFrame, since nothing else in the pipeline can proceed until
the raw text is in a usable shape.
"""

import re
import pandas as pd


def parse_col_val_record(record_text):
    """
    Parse a single COL/VAL tagged record into a dict of field -> value.

    Example input:
        "COL title VAL lenovo backpack COL brand VAL lenovo COL price VAL 31.51"

    Returns:
        {"title": "lenovo backpack", "brand": "lenovo", "price": "31.51"}

    The regex splits on "COL <fieldname> VAL" markers and captures
    everything up to the next COL marker (or end of string) as the
    value for that field. Field values are stripped of surrounding
    whitespace since the raw format has trailing spaces before each
    COL marker.
    """
    pattern = r"COL\s+(\S+)\s+VAL\s+(.*?)(?=\s+COL\s+\S+\s+VAL|$)"
    matches = re.findall(pattern, record_text)
    return {field: value.strip() for field, value in matches}


def load_pair_file(path):
    """
    Load one of the raw train/valid/test files into a DataFrame of pairs.

    Each line in the file is: <left record><TAB><right record><TAB><label>
    This function splits each line on tabs, parses both records with
    parse_col_val_record, prefixes each field with left_ or right_ so the
    two records can live side by side in one row, and attaches the label.

    Returns a DataFrame with one row per candidate pair.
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

            row = {f"left_{k}": v for k, v in left_fields.items()}
            row.update({f"right_{k}": v for k, v in right_fields.items()})
            row["label"] = int(label)
            rows.append(row)

    return pd.DataFrame(rows)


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
print("This means roughly a third of right-side records have no usable")
print("price at all, which matters for any feature built from price")
print("comparison or price difference.")
