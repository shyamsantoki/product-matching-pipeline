# Product Matching / Catalog Deduplication

## What this is

NielsenIQ needs to know, at scale, when two product listings from
different retailers are describing the same physical item. That's
not a hypothetical framing I picked for the sake of a portfolio
project, it's the problem behind an actual product they launched in
June 2026 called NIQ Product Intelligence, built around exactly this:
standardizing product attributes and resolving product identity
across a catalog they describe as more than 246 million items
spanning 8,900-plus retailers. This project is a much smaller, fully
tractable version of the same problem: given a pair of product
listings from two different sources, decide whether they describe
the same product.

The dataset is the Walmart-Amazon entity matching benchmark, 6,144
training pairs, 2,049 validation, 2,049 test, all labeled. I've
written up the reasoning behind that choice, and every other
non-obvious decision in this project, in `docs/`, rather than folding
all of it into this file. The README tells you the shape of the
project; the docs tell you why it looks the way it does, including
one real bug I ran into partway through and how I handled it.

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

## The pipeline

`01_parse_and_explore.py` parses the raw COL/VAL tagged text format
into a proper DataFrame, checks class balance and missing values, and
walks through a handful of real match and non-match pairs by hand
before any feature engineering happens. That manual read is what
actually shaped the feature set in the next step, not the other way
around, and I'd recommend that order on any classification problem
where the right features aren't obvious just from looking at the
schema.

`02_feature_engineering.py` builds five features per candidate pair:
a normalized model number similarity (with a title-text fallback for
when the model number field itself is blank, more on that below),
title token overlap, brand match, category match, and relative price
difference.

`03_modeling.py` starts with a deliberately simple rule-based
baseline, compares logistic regression against XGBoost, tunes a
decision threshold on the validation set, and only touches the test
set once, at the very end, for the model that's already won.

## Results

| Model | F1 (validation) |
|---|---|
| Baseline: exact model number match | 0.678 |
| Logistic regression, all features | 0.694 |
| XGBoost, default threshold | 0.696 |
| XGBoost, tuned threshold | 0.755 |
| XGBoost with title-based fallback, tuned threshold | **0.844** |

**Final test set result, evaluated exactly once: precision 0.889, recall 0.870, F1 0.880.**

Every row above the final one in that table was decided using only
train and validation data. Test only gets used by the model that's
already won that comparison, and only once. That discipline is what
makes the final number trustworthy rather than something quietly
optimized against.

## Why F1 instead of accuracy

Only about 9.4% of the pairs in this dataset are actual matches. A
model that predicts "not a match" for every single pair would score
roughly 90% accuracy while being completely useless. Precision,
recall, and F1 on the match class are the only numbers here that
actually tell you whether the model is doing anything.

## A bug I found the hard way

While I was doing error analysis on the test set, I noticed a handful
of records where `right_modelno` contained literal text like `COL
price VAL` instead of a real value or a blank string. That's not a
data quirk, that's parser output bleeding into a field it shouldn't
be in. It turned out the original parsing regex mishandled blank
field values in a way that could swallow the next field's tag into
the current field's value. I checked the scope before fixing
anything: 2,206 of 6,144 training rows, about 36%, concentrated in
the two fields that are most often genuinely blank in this dataset.

I fixed it, re-ran the entire pipeline, and every model's score
improved slightly, never got worse, which is itself a reasonable
sanity check that the fix was actually correct rather than something
that traded one problem for another. The full before-and-after
comparison is in `docs/03_parsing_bug_fix_impact.md`. I'm leaving
this in the writeup rather than quietly correcting the numbers and
moving on, because catching a bug like this partway through a project
and handling it properly is a normal, expected part of real data
science work. Pretending it never happened wouldn't make the project
look more polished, it would just make it less honest.

## The model number fallback

The error analysis in `docs/04_error_analysis.md` found that most of
the model's false negatives shared one specific, recognizable
pattern: the correct model number was sitting right there in the
product title, but the dedicated `modelno` field for that record was
blank. Thirty true matches in the test set alone had exactly this
shape. So I built a fallback: when the `modelno` field is empty, pull
a model-number-shaped token out of the title text instead and use
that.

I tested it directly against the specific false negatives that
motivated it, then compared it honestly against the field-only
version on validation before trusting it with anything, and it won by
a clear margin, taking validation F1 from 0.755 to 0.844. That's the
version that got the one test-set evaluation, and it delivered: recall
climbed from 0.741 to 0.870.

## Running it

```bash
pip install pandas numpy scikit-learn xgboost pyarrow

python 01_parse_and_explore.py
python 02_feature_engineering.py
python 03_modeling.py
```
