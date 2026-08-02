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
