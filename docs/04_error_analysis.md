# Error analysis: what the final model gets wrong

All examples below are real rows from the test set, using the final
model (XGBoost, threshold 0.75) from `03_modeling.py`, run after the
parsing bug fix. Test set has 22 false positives and 50 false
negatives out of 2,049 pairs.

## False positives (predicted match, actually not a match)

### Case 1: same brand, near-identical title, different model number
- Left: "scosche 1993-up select subaru power 4-speaker connector" (model: su03b)
- Right: "scosche su03rb 1993-up select subaru power 4-speaker connector" (model: su03rb)
- Model confidence: 0.988 (very confidently wrong)
- modelno_sim: 0.0 (correctly scored as different, su03b and su03rb do not
  match exactly or as a substring of each other)
- title_jaccard: 0.88 (very high, since almost every word overlaps)

This is the clearest failure mode in the false positives: two
genuinely different product variants (note the "r" difference between
su03b and su03rb, almost certainly a "reversed" or otherwise distinct
wiring variant) share the same descriptive title almost word for word.
modelno_sim correctly flags these as different, but title_jaccard's
signal is so strong that the model overrides it. This suggests the
model may be underweighting modelno_sim's negative signal relative to
its positive signal, an asymmetry worth investigating in a future
iteration (for example, whether a model number mismatch should count
as stronger evidence against a match than a model number match counts
as evidence for one).

### Case 2: missing model number on one side, high title overlap
- Left: "da-lite da-glas self trimming rear projection screen - 96 x 120 av format" (model: 27915)
- Right: "da-lite 27673 da-glas self trimming rear projection screen - 96 x 96 av format" (model: blank)
- Model confidence: 0.972
- modelno_sim: 0.0 (forced to 0 since the right side's modelno field is blank)
- title_jaccard: 0.86

This is a different failure mode from Case 1: the right side's actual
model number (27673) is visible in its title text, but the modelno
field itself is blank in the source data, so modelno_sim cannot use it
and defaults to 0. Combined with near-identical wording and only a
dimension difference (96x120 vs 96x96) that the title similarity
metric does not weight specially, the model matches on title alone.

## False negatives (predicted no match, actually a real match)

### Case 3 and 4: model number present in title text, but not in the modelno field
- Left: "3m o-cel-o sponge with 3m stayfresh technology 4pk" (model: 7274t)
- Right: "3m 7274t - o-cel-o sponge w 3m stayfresh technology 4-7 10 x 3 x 3 5 4 pack" (model: blank)
- Model confidence: 0.004 (very confidently wrong, missed an easy case)

- Left: "paper mate mechanical pencil starter set" (model: 1739312)
- Right: "paper mate 1739312 - megalead mechanical pencil starter set 0.7 mm 2 erasure refills blue barrel" (model: blank)
- Model confidence: 0.007

In both cases, the model number is right there in the right side's
title text ("7274t", "1739312"), but the modelno field itself is
blank, so modelno_sim scores 0.0 even though a human glancing at both
titles would immediately see the matching model number. This is not a
one-off. Checking across the full test set: **30 true matches have
this exact pattern**, where one side's known model number appears
literally inside the other side's title but the corresponding modelno
field is blank. That is a meaningful share of the 50 total false
negatives, roughly 60 percent of them, tied to this single, specific,
fixable gap.

This is the single most concrete, well-evidenced improvement to make
in the next iteration of this project: when a record's modelno field
is blank, fall back to searching for a model-number-shaped token
(alphanumeric, containing both letters and digits, above a minimum
length) inside the title text of both records, and compare those
extracted candidates the same way modelno_sim already does. This was
not implemented in this version to keep the current feature set
focused and fully test-verified, but it is a clear, quantified next
step rather than a vague "add more features" suggestion.

### Case 5: a genuinely ambiguous gold-standard label
- Left: "wintec filemate 4gb compactflash memory card" (model: 3fmcf4gb-r)
- Right: "wintec filemate 32 gb s-professional compactflash card" (model: 3fmcf32gbs-r)
- Model confidence: 0.007

Different capacity (4GB vs 32GB) and different model number
(3fmcf4gb-r vs 3fmcf32gbs-r, differing in more than just the
capacity digits, note the added "s" for "s-professional"). The model's
prediction of "not a match" is the more defensible call given the
actual product details, even though the gold standard labels this
pair as a true match. This is worth stating plainly rather than
assuming the gold standard is always correct: benchmark datasets like
this one are human-labeled and occasionally contain a genuinely
debatable or likely mislabeled case. This does not change how the
model is evaluated (the gold standard is still what the metrics are
computed against), but it is worth flagging when discussing individual
misclassifications rather than treating every error as equally the
model's fault.

## Follow-up: the fallback fix was implemented and it worked

The title-based model number fallback described above as "the single
most concrete, well-evidenced improvement to make in the next
iteration" was implemented (see `candidate_modelnos_from_title`,
`effective_modelno`, and `modelno_similarity_with_fallback` in
`02_feature_engineering.py`), compared honestly against the
field-only version on validation before touching test, and it won by
a wide margin: validation F1 went from 0.755 to 0.844, and the final
test set F1 went from 0.799 to 0.880 (precision 0.889, recall 0.870,
up from 0.741). Full details and the validation-set comparison are in
`03_modeling.py`.

Both exact cases quoted above (the 3M sponge pair and the paper mate
pencil pair) are now correctly classified as matches. This was
checked directly against the same rows referenced above, not just
inferred from the aggregate metric improving.

This is left in the document rather than rewritten as if the fallback
had been part of the plan from the start, since the point of this
document is to show the actual reasoning trail: a problem was found
through error analysis, quantified, proposed as a next step, and then
that next step was carried out and verified in a later iteration.

## Summary of what this error analysis actually supports

- The single clearest, most actionable finding is the missing modelno
  field problem (Cases 3 and 4), affecting roughly 60% of false
  negatives and quantified at 30 occurrences in the test set alone.
- A secondary, softer finding is that the model may be underweighting
  strong negative model-number signals relative to positive title
  signals (Case 1), which is a modeling question (feature weighting or
  interaction terms) rather than a data quality question.
- At least one misclassification (Case 5) is better explained by a
  debatable gold-standard label than by a genuine model failure, and
  it is worth being upfront about that distinction rather than
  reporting every error as equally significant.
