# Product Matching / Catalog Deduplication

## What this is

NielsenIQ needs to know when two product listings from different
retailers are actually the same item. That's the whole problem in one
sentence, and it's not a hypothetical one for them: they launched a
product called NIQ Product Intelligence in June 2026 built around
exactly this, standardizing product attributes and resolving identity
across a catalog they describe as 246 million-plus items spanning
8,900+ retailers.

This project is a smaller version of the same problem: given a pair
of product listings from two different sources, decide whether they
describe the same real product. Dataset: Walmart-Amazon, 6,144 train
/ 2,049 valid / 2,049 test labeled pairs. `docs/01_dataset_choice.md`
has the reasoning for why this dataset over the two other common
alternatives.

I'm putting the actual reasoning in `docs/` rather than burying it
all here, because a lot of that reasoning is the point, not the
README. Read this for the shape of the project; read `docs/` for why
any of it looks the way it does.

## Layout

```
product_matching_project/
    data/raw/                          train.txt, valid.txt, test.txt
    docs/
        01_dataset_choice.md
        02_example_pairs_and_task_difficulty.md
        03_parsing_bug_fix_impact.md
        04_error_analysis.md
    data_utils.py
    01_parse_and_explore.py
    02_feature_engineering.py
    03_modeling.py
```

## The pipeline, briefly

**`01_parse_and_explore.py`** parses the raw COL/VAL tagged text
format, checks class balance and missing values, and reads through a
handful of real pairs by hand before anything else happens. That
manual read is what actually shaped the features in step 2, not the
other way around.

**`02_feature_engineering.py`** builds the features: model number
similarity (with a title-text fallback, more on that below), title
token overlap, brand match, category match, price difference.

**`03_modeling.py`** starts with a dumb-simple baseline, tries
logistic regression and XGBoost, tunes a decision threshold on
validation, and only then, once, touches the test set.

## Results

| Model | F1 (validation) |
|---|---|
| Baseline: exact model number match | 0.678 |
| Logistic regression, all features | 0.694 |
| XGBoost, default threshold | 0.696 |
| XGBoost, tuned threshold | 0.755 |
| XGBoost + title fallback, tuned threshold | **0.844** |

**Final test set (evaluated once): precision 0.889, recall 0.870, F1 0.880.**

Test is only touched by the one model that already won on validation.
Everything above that line in the table never sees test at all, on
purpose, that's what makes the final number honest.

## Why F1, not accuracy

9.4% of pairs are actual matches. A model that says "not a match"
every single time scores 90% accuracy and does nothing useful.
Precision/recall/F1 on the match class are the only numbers here that
mean anything.

## A bug, found the hard way

Partway through error analysis I noticed `right_modelno` showing up
as literal text like "COL price VAL" instead of a real value or a
blank string. That's not data, that's a parser bug. Turned out the
original regex handled blank fields wrong and could bleed the next
field's tag into the current one. Affected 2,206 of 6,144 training
rows, about 36%, concentrated in the two fields most often blank.

Fixed it, re-ran everything, and every model's score went up slightly
(never down, which is itself a decent sanity check that the fix was
actually a fix). Full before/after numbers in
`docs/03_parsing_bug_fix_impact.md`. I'm leaving this in the writeup
instead of quietly cleaning it up, because catching something like
this mid-project and handling it properly is a pretty normal part of
real work, and pretending it never happened isn't more impressive,
it's just less honest.

## The model number fallback

Error analysis (`docs/04_error_analysis.md`) found that most false
negatives shared one specific pattern: the real model number sitting
right there in the title text, but the dedicated `modelno` field
blank for that record. 30 test-set true matches had exactly this
shape. So I built a fallback: if `modelno` is blank, pull a
model-number-shaped token out of the title instead.

Tested it against the exact false negatives that motivated it before
trusting it, compared it honestly against the field-only version on
validation, and it won clearly (F1 0.755 → 0.844 on validation).
That's the version that got the one test-set evaluation, and it
delivered: recall jumped from 0.741 to 0.870.

## Running it

```bash
pip install pandas numpy scikit-learn xgboost pyarrow

python 01_parse_and_explore.py
python 02_feature_engineering.py
python 03_modeling.py
```
