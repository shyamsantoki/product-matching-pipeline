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
