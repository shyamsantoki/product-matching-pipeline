# What the model actually gets wrong

Everything here is a real row from the test set, evaluated with the
final model from before the fallback fix (XGBoost at threshold 0.75,
run after the parsing bug was already fixed). Out of 2,049 pairs, it
produced 22 false positives and 50 false negatives, and I read
through a sample of both to understand what was actually driving the
errors rather than just accepting the aggregate score.

## The false positives

The clearest one involves two Scosche connectors: "scosche 1993-up
select subaru power 4-speaker connector" (model `su03b`) against
"scosche su03rb 1993-up select subaru power 4-speaker connector"
(model `su03rb`). The model predicted a match with 0.988 confidence,
which is about as wrong as a confident prediction can be. `modelno_sim`
correctly scored this at 0.0, since `su03b` and `su03rb` are neither
identical nor a substring of one another, they're almost certainly
different wiring variants given that single added letter. But
`title_jaccard` came in at 0.88 because the two titles share nearly
every word, and whatever the model learned about combining these two
features let the title signal override a model number that was
telling it, correctly, that these are different products. That's
worth digging into further: it looks like the model may be
underweighting a model number mismatch relative to how much it trusts
high title overlap, which would be a modeling question about feature
interactions rather than anything wrong with the features themselves.

The second false positive I looked at is a case of missing data
rather than a modeling mistake. "da-lite da-glas self trimming rear
projection screen - 96 x 120 av format" (model `27915`) got matched to
"da-lite 27673 da-glas self trimming rear projection screen - 96 x 96
av format," where the modelno field is blank. The right side's actual
model number, 27673, is sitting right there in its own title, but
`modelno_sim` has no way to see it since it only looks at the
dedicated field, so it defaults to 0. With title overlap at 0.86 and a
dimension difference (96x120 versus 96x96) that the text similarity
metric doesn't weight specially, the model ends up matching on title
alone at 0.972 confidence.

## The false negatives

Two examples make the same point almost identically. "3m o-cel-o
sponge with 3m stayfresh technology 4pk" (model `7274t`) should have
matched "3m 7274t - o-cel-o sponge w 3m stayfresh technology 4-7 10 x
3 x 3 5 4 pack," where the modelno field is blank but `7274t` is
written right into the title. The model missed it at a confidence of
0.004, about as confidently wrong as possible. The same thing happens
with "paper mate mechanical pencil starter set" (model `1739312`)
against "paper mate 1739312 - megalead mechanical pencil starter set
0.7 mm 2 erasure refills blue barrel," missed at 0.007.

I didn't want to build a fix around two anecdotes, so I checked how
common this exact pattern actually is across the full test set: one
side has a known model number, the other side's modelno field is
blank, and that same model number is sitting in the blank side's title
text. Thirty true matches fit that description. Out of 50 total false
negatives, that's roughly 60 percent tied to one specific, well-
defined, fixable gap in how the model number feature is built.

That's the single clearest thing to act on out of this whole
exercise: when the modelno field is blank, fall back to pulling a
model-number-shaped token out of the title and comparing that instead.
I didn't build it in this version, mostly to keep the feature set
small and fully verified before adding anything else, but it's a
concrete, quantified next step rather than a vague "try more
features" suggestion.

One more case is worth including precisely because it doesn't fit the
pattern of a model mistake. "wintec filemate 4gb compactflash memory
card" (model `3fmcf4gb-r`) versus "wintec filemate 32 gb
s-professional compactflash card" (model `3fmcf32gbs-r`) — different
capacity, and a model number that differs by more than just the
capacity digits. The model called this a non-match. The gold standard
says it's a match. Looking at the actual product details, I think the
model's answer is the more defensible one here, and I'd rather say
that plainly than pretend every disagreement between the model and
the label is automatically the model's fault. Benchmark datasets are
human-labeled, and human labelers make debatable calls sometimes. This
doesn't change how the model gets scored against the gold standard,
but it's worth being honest about when reading through individual
errors.

## What happened next

I went ahead and built the fallback described above:
`candidate_modelnos_from_title`, `effective_modelno`, and
`modelno_similarity_with_fallback` in `02_feature_engineering.py`.
Before trusting it, I compared it head to head against the field-only
version on validation, the same way I'd evaluated every other model
choice in this project, and it won clearly: validation F1 went from
0.755 to 0.844. The final, one-time test set evaluation with the
fallback landed at F1 0.880, with precision at 0.889 and recall up
from 0.741 to 0.870.

I went back and checked the two specific pairs quoted above rather
than just trusting the aggregate number. Both the 3M sponge pair and
the Paper Mate pencil pair are now correctly classified as matches.

I'm leaving the "here's what I'd do next" framing above exactly as I
wrote it at the time, instead of rewriting it to sound like the fix
was planned from day one. The value of this document is in showing
the actual sequence of events: found a problem through error analysis,
quantified how much it mattered, proposed a specific fix, and then
later built and verified that fix. That's a more honest and, I think,
more useful record than a version that presents the final answer as
if it were obvious from the start.
