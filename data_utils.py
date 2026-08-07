"""
Shared data loading utilities for the product matching project.

Pulled out into their own module so both 01_parse_and_explore.py and
02_feature_engineering.py can import them normally. The step scripts
are named with a leading digit (01_, 02_) to keep their run order
obvious when listing the directory, but that also makes them invalid
Python module names for a plain `import` statement. Rather than work
around that with file-path based imports in the downstream script,
the actual reusable logic lives here, and the numbered scripts import
from this module like any other dependency.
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

    Implementation note (this replaced an earlier, buggier version):
    the first version of this function used a single regex with a lazy
    match and a lookahead assertion to capture each field's value in
    one pass. That approach silently breaks when a field's value is
    blank (an empty string between VAL and the next COL marker): the
    lookahead's own leading \\s+ competes with the preceding \\s+ for
    the same whitespace characters, and depending on exactly how many
    spaces separate two fields, the regex engine can backtrack in a
    way that swallows the next field's "COL fieldname VAL" tag into
    the current field's value instead of stopping there.

    This was caught during error analysis in step 3, not by proactive
    testing: several products with a genuinely blank modelno or price
    field were showing a value of literally "COL price VAL" or similar
    tag text where a blank string should have been. Checking across
    the training set found this affected 2,206 of 6,144 rows (about
    36%), entirely concentrated in the two fields that are most often
    blank in this dataset (modelno and price).

    The fix here takes a different approach: find all field boundary
    positions first with one pass of finditer, then slice the text
    between consecutive boundaries to get each field's value. This
    sidesteps the backtracking issue entirely, since there is no lazy
    match or lookahead competing over the same whitespace.
    """
    boundaries = list(re.finditer(r"COL\s+(\S+)\s+VAL\s", record_text))
    result = {}
    for i, match in enumerate(boundaries):
        field = match.group(1)
        start = match.end()
        end = boundaries[i + 1].start() if i + 1 < len(boundaries) else len(record_text)
        result[field] = record_text[start:end].strip()
    return result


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
