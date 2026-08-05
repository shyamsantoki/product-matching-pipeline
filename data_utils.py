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
