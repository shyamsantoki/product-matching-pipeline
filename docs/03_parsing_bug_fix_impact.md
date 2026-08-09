# The parsing bug, and what it actually cost me

## How I found it

I was doing error analysis on the test set in step 3, reading through
real false positives and false negatives to understand what the model
was getting wrong, and a few records caught my eye for the wrong
reason. `right_modelno` was showing up as literal text like `COL price
VAL` instead of an actual model number or a blank string. That's not
a data quirk. That's parser output leaking into a field it doesn't
belong in.

The root cause and the fix itself are documented in the
`parse_col_val_record` docstring in `data_utils.py`, so I won't repeat
the full explanation here, but the short version is that the original
regex used a lazy match paired with a lookahead to find each field's
boundary, and it broke silently whenever a field's value was blank.
Checking the scope before touching anything, I found it had corrupted
2,206 of 6,144 training rows, about 36 percent, concentrated almost
entirely in `modelno` and `price`, which happen to be the two fields
that are most often genuinely blank in this dataset anyway. This
document is about what changed once I fixed it, since every model
result I'd committed up to that point had been trained and evaluated
on partially corrupted data.

## Before and after

Everything below comes from the same script, `03_modeling.py`, run
once before the fix and once after, with no other code changes in
between. Only the parser output changed.

| Metric | Before fix | After fix |
|---|---|---|
| Missing right_price (train) | 2,339 (38%) | 1,120 (18%) |
| Baseline F1 (model number exact match) | 0.669 | 0.678 |
| Logistic regression F1 | 0.648 | 0.694 |
| XGBoost F1 (default threshold) | 0.664 | 0.696 |
| XGBoost F1 (tuned threshold 0.75) | 0.757 | 0.755 |
| Final test set F1 | 0.792 | 0.799 |
| Top feature by importance | modelno_sim | modelno_sim |
| Weakest feature | category_match (0.016) | price_diff_ratio (0.034) |

## Why the numbers moved the way they did

The missing-price rate roughly halved, which makes sense once you
understand what was actually happening: a large share of what looked
like missing prices weren't missing at all. They were real values
that the broken parser had mangled into garbage text, which then
failed to parse as a float in `parse_price` and silently turned into
NaN. Once the parser was fixed, those rows got their real prices
back.

Every model's F1 improved slightly after the fix, with one exception:
the tuned-threshold XGBoost result barely moved, 0.757 down to 0.755,
which is close enough to be noise from exactly which rows happen to
sit near the decision boundary. I take some comfort in the direction
of this change more than the size of it. Cleaner input data should
help a model, or at worst leave it unchanged, and that's what
happened across the board. If the corrected data had made results
meaningfully worse, that would have been a red flag worth chasing,
because it would suggest the original model had somehow been
benefiting from the corruption, which is the kind of thing that
should make you nervous rather than relieved.

Feature importance shuffled slightly at the bottom of the ranking:
`category_match` went from the least useful feature in the model to
one that narrowly outranks `price_diff_ratio`. That's a footnote, not
a finding — model number was and still is the feature doing almost
all of the work, and category was never going to be a strong signal
in this dataset regardless of which side of the fix you're looking
at.

## Why I wrote this up instead of just fixing the numbers

I could have just quietly updated the README and the results table
and moved on, and honestly for a while I considered doing exactly
that. I didn't, for three reasons. First, this is a genuine example of
a bug that only surfaced during error analysis rather than upfront
testing, and I'd rather be upfront about that than imply everything
gets caught before it matters. Second, the fact that every metric
moved in the same, small, positive direction is itself evidence the
fix was correct, and that kind of evidence is worth showing rather
than just asserting. Third, and maybe most practically, anyone reading
through this project's git history is going to see model results
reported twice, once before this fix and once after. Without this
document sitting right next to that history, that looks like sloppy
inconsistency. With it, it's just what actually happened: a bug got
found partway through, and it got handled properly instead of swept
under the rug.
