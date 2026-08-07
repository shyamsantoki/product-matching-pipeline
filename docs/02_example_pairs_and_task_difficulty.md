# What makes this task hard: notes from manual inspection

Before writing any matching logic, it is worth reading through a sample
of actual pairs by hand. A few patterns showed up immediately that
directly shape the feature engineering approach in step 2.

## True matches with different surface forms

Example 1:
- Left: "sumdex slr camera sling pack"
- Right: "slr camera sling pack"

The brand name "sumdex" is present on one side and missing on the
other. A pure string similarity metric (edit distance, token overlap)
will already score this reasonably well since most of the string
overlaps, but it is a useful reminder that brand presence or absence
cannot be treated as a strong negative signal on its own.

Example 2:
- Left: "xerox 108r00645 imaging unit for phaser 6300 and 6350 printer"
- Right: "xerox printers imaging unit phaser 6300 6350 108 r00645"

This is the important one. The model number is "108r00645" on the left
and "108 r00645" on the right, split by a space. A naive exact-match
comparison on the model number field would treat these as different
values and miss an otherwise very strong signal. This directly informs
a decision in step 2: model number comparison needs to strip whitespace
and punctuation before comparing, not just check for an exact string
match.

Example 3 (also a true match, label 1):
- Left: "toshiba ph3100u-1e3s 1tb usb 3.0 desktop hard drive"
- Right: "toshiba 1 tb usb 3.0 external hard drive ph3100u-1e3s black silver"

Same brand and model number, but the left title says "desktop" and the
right title says "external," and the right title adds color detail
("black silver") that the left one omits. These are labeled as the same
product in the gold standard, meaning the model number is the reliable
signal here and the differing adjectives are just inconsistent listing
style across the two sources, not a real product difference. This
reinforces that model number match should be weighted heavily when
present, since title wording alone can vary in ways that look like a
meaningful difference but are not.

## Non-matches that look deceptively similar

Example 1 (label 0):
- Left: "v7 25 cat5e snagless network patch cable yellow"
- Right: "v7 cat5e snagless molded network patch cable rj45 male to male grey 7-feet v7n3c5e-07f-grys"

Same brand and same general product type (network patch cable), but a
different length (25 feet implied on the left versus 7 feet on the
right) and a different color (yellow versus grey). The shared phrase
"cat5e snagless network patch cable" gives this pair high word overlap,
which makes it look like a strong candidate on text similarity alone,
but it is correctly labeled a non-match since it is a different variant
of the same product line. This is a direct example of why
variant-distinguishing details (length, color, size) need real weight
in the feature set rather than being averaged away by overall text
similarity.

Example 2 (label 0):
- Left: "da-lite da-plex self trimming rear projection screen - 40 1/4 x 53 3/4 video format"
- Right: "da-lite data pro thru-the-wall rear projection screen - 52 x 92 hdtv format"

Same brand (da-lite), same product category (rear projection screen),
completely different product line and dimensions. Text similarity
between these two titles is still fairly high purely because of the
shared brand name and category words, which means brand alone, or even
brand plus category, is not sufficient to flag a likely match. Size and
model-specific details need to carry real weight in the final feature
set, not just be a tiebreaker.

## What this means for feature engineering (step 2)Three concrete decisions follow directly from this manual inspection,
not from a generic checklist of "features people usually use":

1. Model number comparison needs to normalize whitespace and
   punctuation before comparing, since the same model number can appear
   formatted differently across sources (see the Xerox example).
2. Text similarity on the title field alone is necessary but not
   sufficient. Two products from the same brand and category can have
   high text overlap while being genuinely different items (see the V7
   cable and Da-Lite screen examples), so title similarity needs to be
   combined with more specific signals like model number and price, not
   used as the sole decision signal. Conversely, two records that use
   different adjectives for the same real product (see the Toshiba
   example) should not be penalized for that difference once brand and
   model number agree.
3. Given how often model numbers are formatted differently or include
   inconsistent punctuation, a token-level or character n-gram
   similarity, rather than a strict exact string match, is likely to
   work better as the model number feature. This will be tested
   directly against a stricter exact-match baseline rather than assumed
   correct.

## Post-fix verification note

A parsing bug was found and fixed later, during step 3 (see the fix
commit in data_utils.py and the note in
docs/03_feature_engineering_decisions.md). The bug corrupted some
blank modelno and price values, but did not affect title fields. All
five example pairs referenced above (indices 7, 8, 11, 466, and 1137
in train.txt) were re-checked against the corrected parser after the
fix, and every title and label quoted above is unchanged. The
conclusions in this document hold.
