# Impact of the parsing bug fix on reported results

## What happened

While doing error analysis on the test set in step 3 (looking at real
false positive and false negative examples), several records showed
`right_modelno` containing literal text like `COL price VAL` instead
of an actual model number or a blank string. That is not valid data,
it is parser output corruption.

The root cause, the fix, and the scope of the bug (2,206 of 6,144
training rows affected, about 36 percent) are documented in the
`parse_col_val_record` docstring in `data_utils.py` and in that
commit's message. This document is specifically about what changed in
the reported results once the bug was fixed, since every model result
committed before the fix was computed on partially corrupted data.

## Before and after, side by side

All numbers below are from the same script (`03_modeling.py`), run
once before the fix and once after, with no code changes in between,
only the corrected parser.

| Metric | Before fix | After fix |
|---|---|---|
| Missing right_price (train) | 2,339 (38%) | 1,120 (18%) |
| Baseline F1 (model number exact match) | 0.669 | 0.678 |
| Logistic regression F1 | 0.648 | 0.694 |
| XGBoost F1 (default threshold) | 0.664 | 0.696 |
| XGBoost F1 (tuned threshold 0.75) | 0.757 | 0.755 |
| Final test set F1 | 0.792 | 0.799 |
| Top feature importance | modelno_sim | modelno_sim |
| Weakest feature (before) | category_match (0.016) | price_diff_ratio (0.034) |

## What actually changed and why

The missing-price rate dropped by half (38% to 18%) because a large
share of the previously "missing" right_price values were not
genuinely missing, they were real prices that the old parser had
corrupted into garbage text, which then failed to parse as a float in
`parse_price` and silently became NaN. Fixing the parser recovered a
real price value for many of those rows.

Every model's F1 score improved slightly after the fix, with the
exception of the tuned-threshold XGBoost result, which is close to
identical before and after (0.757 vs 0.755, a difference well within
what could be attributed to which specific rows happen to be right at
the decision boundary). This direction of change makes sense: cleaner
input data should generally help a model, or at worst not hurt it,
and that is what happened here. If corrected data had made results
meaningfully worse, that would have been a signal to look for a
second bug, since it would suggest the model had been accidentally
benefiting from the corruption somehow.

The feature importance ranking changed at the bottom: category_match
moved from the least useful feature to a modestly more useful one than
price_diff_ratio, though both remain far behind modelno_sim and
title_jaccard. This ranking is different from what was
reported before the fix, but does not change the practical conclusion
already documented in `02_feature_engineering.py` and the earlier
model results: model number is overwhelmingly the strongest signal,
and category is not one of the more informative fields in this
dataset either way.

## Why this is worth its own document

It would have been easy to just quietly update the numbers reported
in the README and move on. This document exists instead because:

1. It is a real example of a data quality bug that only surfaced
   during error analysis, not during upfront testing, which is worth
   being honest about rather than implying every bug gets caught
   immediately.
2. The direction and size of the change (small, consistent
   improvement) is itself useful evidence that the fix was correct
   and did not introduce a new problem, and that evidence should be
   visible rather than asserted without support.
3. Anyone reviewing this project's commit history will see model
   results reported twice, once before and once after the fix. Without
   this document, that would look confusing or inconsistent rather
   than like what it actually is: a bug found and fixed mid-project,
   handled the way it should be.
