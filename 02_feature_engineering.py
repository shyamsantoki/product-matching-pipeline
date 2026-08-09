"""
Step 2: Feature engineering for the product matching task.

Builds a set of pairwise features from each left/right record pair,
used later as input to the classifier in step 3.

This starts with price parsing, since prices are read from the raw
files as strings, and step 1 already established that a meaningful
fraction of right_price values are missing or blank.
"""

import re
import numpy as np
import pandas as pd

from data_utils import load_pair_file


def parse_price(value):
    """
    Convert a raw price string to a float, returning NaN for missing
    or unparseable values.

    Handles three cases seen in the raw data:
        - a normal numeric string like "31.51"
        - a blank string "" (seen in right_price, not caught by isna())
        - an actual NaN (missing field entirely for that record)

    A plain float(value) call would throw on the blank string case,
    so this needs to be explicit about what counts as missing rather
    than relying on a bare try/except to catch everything silently.
    """
    if value is None:
        return np.nan
    if isinstance(value, float) and np.isnan(value):
        return np.nan
    value = str(value).strip()
    if value == "":
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def normalize_modelno(value):
    """
    Normalize a model number string for comparison.

    Directly motivated by the Xerox example found during manual
    inspection in docs/02_example_pairs_and_task_difficulty.md, where
    the same model number appeared as "108r00645" on one side and
    "108 r00645" on the other. Comparing these as exact strings would
    treat a true match as a mismatch on this field.

    Normalization here lowercases the value and strips everything that
    is not a letter or digit, so whitespace, hyphens, and other
    punctuation differences do not cause a false mismatch. This is a
    deliberately aggressive normalization. It is safe here because a
    model number's information content is really in its alphanumeric
    sequence, not its formatting.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def candidate_modelnos_from_title(title):
    """
    Pull tokens out of a title that look like they could be a model
    number, for use as a fallback when the dedicated modelno field is
    blank.

    This exists because of a specific finding in the error analysis
    (docs/04_error_analysis.md): 30 true matches in the test set have
    a model number that is missing from the modelno field entirely but
    sits right there in the product title, e.g. "3m 7274t - o-cel-o
    sponge..." where 7274t is the model number and modelno itself is
    blank. Roughly 60 percent of the false negatives from the earlier
    version of this model trace back to exactly this pattern.

    A token qualifies as a candidate if, after stripping punctuation,
    it is at least 5 characters and is either alphanumeric (has both a
    letter and a digit, like "7274t" or "ph3100u") or purely numeric
    (like "1739312" or "27673"). The length-5 floor is what keeps this
    from firing on ordinary dimensions and pack counts, which almost
    never reach 5 digits on their own (see the "toshiba ... external
    hard drive" check in the docstring below for a concrete case this
    correctly ignores). Pure numeric tokens are included, not just
    alphanumeric ones, because two of the three real cases that
    motivated this function (paper mate's 1739312, da-lite's 27673)
    are plain numbers with no letters at all.

    Returns a list, since a title can plausibly contain more than one
    qualifying token, and the calling code decides how to use them.
    """
    tokens = str(title).split()
    candidates = []
    for token in tokens:
        cleaned = re.sub(r"[^a-z0-9]", "", token.lower())
        if len(cleaned) < 5:
            continue
        has_letter = bool(re.search(r"[a-z]", cleaned))
        has_digit = bool(re.search(r"\d", cleaned))
        if (has_letter and has_digit) or (has_digit and not has_letter):
            candidates.append(cleaned)
    return candidates


def modelno_similarity(left_value, right_value):
    """
    Compare two model numbers after normalization.

    Returns:
        1.0 if both normalize to the same non-empty string (exact match
            after normalization)
        0.5 if one is a substring of the other (partial match, seen in
            practice when one source truncates or abbreviates a model
            number)
        0.0 otherwise, including when either side is missing

    A three-level score rather than a strict 0/1 was chosen because
    docs/02 noted that model numbers get reformatted inconsistently
    across sources. Substring containment is a reasonably safe partial
    signal, since a false substring match on a short numeric string is
    still fairly unlikely given how specific model numbers tend to be.
    """
    left_norm = normalize_modelno(left_value)
    right_norm = normalize_modelno(right_value)

    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0
    if left_norm in right_norm or right_norm in left_norm:
        return 0.5
    return 0.0


def effective_modelno(modelno_field, title):
    """
    Return the best available model number for a record: the
    dedicated modelno field if it has one, otherwise the first
    title-extracted candidate from candidate_modelnos_from_title, if
    any exist.

    "First" candidate rather than trying every candidate is a
    deliberate simplification. In all three real cases that motivated
    this fallback, the model number was the only qualifying token in
    the title, so there was no ambiguity to resolve. A title with
    multiple qualifying tokens (say, its own model number plus a
    compatible accessory's model number mentioned in passing) could in
    principle pick the wrong one, but that is a rarer case than the
    one this fallback is built for, and the plain field-based approach
    already returns 0.0 for that title today, so this can only help,
    not make an already-blank field worse.
    """
    field_norm = normalize_modelno(modelno_field)
    if field_norm:
        return field_norm
    candidates = candidate_modelnos_from_title(title)
    return candidates[0] if candidates else ""


def modelno_similarity_with_fallback(left_modelno, left_title, right_modelno, right_title):
    """
    Same scoring as modelno_similarity (1.0 exact, 0.5 partial, 0.0
    otherwise), but computed on effective_modelno for each side
    instead of the raw field directly.

    Kept as a separate function rather than changing modelno_similarity
    in place, so the original field-only behavior stays available and
    testable on its own, and so it is possible to compare the two
    directly in step 3 to confirm the fallback is actually helping
    before fully switching over to it.
    """
    left_effective = effective_modelno(left_modelno, left_title)
    right_effective = effective_modelno(right_modelno, right_title)
    return modelno_similarity(left_effective, right_effective)


def title_token_jaccard(left_title, right_title):
    """
    Token-level Jaccard similarity between two title strings.

    Titles are lowercased and split on whitespace into a set of tokens,
    then similarity is |intersection| / |union| of the two token sets.

    This is a simple, fast, fully explainable similarity metric, which
    matters for the same reason discussed in docs/01: the final match
    decision should stay inspectable rather than relying on an opaque
    score. It directly captures shared vocabulary between two titles,
    which docs/02 showed is a necessary but not sufficient signal
    (brand/category words alone can inflate this score for genuinely
    different products, which is why this needs to be combined with
    the more specific model number and price features later).
    """
    left_tokens = set(str(left_title).lower().split())
    right_tokens = set(str(right_title).lower().split())

    if not left_tokens or not right_tokens:
        return 0.0

    intersection = left_tokens & right_tokens
    union = left_tokens | right_tokens
    return len(intersection) / len(union)


def brand_match(left_brand, right_brand):
    """
    Whether two brand fields match after normalizing case and
    whitespace.

    Returns 1 if both are present and equal after normalization, 0
    otherwise (including when either side is missing). Brand is kept
    as a separate feature rather than folded into the general title
    similarity, since docs/02 showed that matching brand plus matching
    category is not sufficient on its own (the Da-Lite screens example
    has the same brand and category but is a genuine non-match), so
    the model needs to see brand match as a distinct, weighable signal
    rather than something buried inside an aggregate text score.
    """
    if left_brand is None or right_brand is None:
        return 0
    if isinstance(left_brand, float) or isinstance(right_brand, float):
        return 0
    left_norm = str(left_brand).strip().lower()
    right_norm = str(right_brand).strip().lower()
    if not left_norm or not right_norm:
        return 0
    return int(left_norm == right_norm)


def category_match(left_category, right_category):
    """
    Whether two category fields match after normalizing case and
    whitespace. Same normalization logic as brand_match, kept as a
    separate function since brand and category are conceptually
    distinct fields that may end up with different importance in the
    trained model.
    """
    if left_category is None or right_category is None:
        return 0
    if isinstance(left_category, float) or isinstance(right_category, float):
        return 0
    left_norm = str(left_category).strip().lower()
    right_norm = str(right_category).strip().lower()
    if not left_norm or not right_norm:
        return 0
    return int(left_norm == right_norm)


def price_diff_ratio(left_price, right_price):
    """
    Relative price difference between two records, as a fraction of
    the larger price: abs(left - right) / max(left, right).

    Returns NaN if either price is missing (using parse_price to
    handle the blank-string case found in step 1), rather than
    filling with a placeholder value. Step 1 found that roughly 38%
    of rows have no usable right_price, so NaN needs to flow through
    to the final feature matrix explicitly, where it will be handled
    at the model training stage (gradient boosted trees can split on
    missingness directly, whereas a placeholder value like -1 would
    risk being interpreted by the model as a real, very large price
    difference).

    A relative difference is used instead of an absolute one, since a
    $2 difference matters a lot for a $10 item and very little for a
    $500 item.
    """
    left_val = parse_price(left_price)
    right_val = parse_price(right_price)

    if np.isnan(left_val) or np.isnan(right_val):
        return np.nan

    denominator = max(left_val, right_val)
    if denominator == 0:
        return 0.0

    return abs(left_val - right_val) / denominator


def build_features(df):
    """
    Apply all pairwise feature functions to a DataFrame of left/right
    record pairs and return a new DataFrame of features plus the label.

    Kept as a thin function that just calls the already-tested feature
    functions above row by row, rather than reimplementing any of that
    logic inline. This is the function that will be run on train,
    valid, and test separately in the next step, since fitting anything
    stateful (like a scaler) on this data would need to happen only on
    train and then be applied to valid/test, not fit fresh on each
    split independently.
    """
    features = pd.DataFrame()
    features["modelno_sim"] = df.apply(
        lambda r: modelno_similarity(r["left_modelno"], r["right_modelno"]), axis=1
    )
    features["modelno_sim_fallback"] = df.apply(
        lambda r: modelno_similarity_with_fallback(
            r["left_modelno"], r["left_title"], r["right_modelno"], r["right_title"]
        ),
        axis=1,
    )
    features["title_jaccard"] = df.apply(
        lambda r: title_token_jaccard(r["left_title"], r["right_title"]), axis=1
    )
    features["brand_match"] = df.apply(
        lambda r: brand_match(r["left_brand"], r["right_brand"]), axis=1
    )
    features["category_match"] = df.apply(
        lambda r: category_match(r["left_category"], r["right_category"]), axis=1
    )
    features["price_diff_ratio"] = df.apply(
        lambda r: price_diff_ratio(r["left_price"], r["right_price"]), axis=1
    )
    features["label"] = df["label"].values
    return features


# ---------------------------------------------------------------------
# Build and save engineered features for all three splits.
#
# load_pair_file now comes from data_utils, imported normally at the
# top of this file, rather than through the file-path based importlib
# workaround used in an earlier version of this script. Each split is
# loaded fresh from its raw file, which mirrors how these two scripts
# would actually be run in sequence from the command line.
# ---------------------------------------------------------------------
for split_name in ["train", "valid", "test"]:
    raw_df = load_pair_file(f"data/raw/{split_name}.txt")
    feature_df = build_features(raw_df)
    feature_df.to_parquet(f"data/features_{split_name}.parquet", index=False)
    print(f"{split_name}: built {feature_df.shape[1] - 1} features for {len(feature_df)} pairs")

print("Saved engineered features to data/features_{train,valid,test}.parquet")
