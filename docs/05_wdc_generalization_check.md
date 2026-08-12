# Does this generalize past Walmart-Amazon?

The README's "what I'd do next" list flagged this as worth checking, so I built it. Short answer: partially, and the way it fails is informative.

## What I actually used, and why it isn't quite WDC Products

The plan in docs/01 was to validate against WDC Products, the newer, harder, corner-case benchmark from the Mannheim group. That benchmark lives on the group's own site and isn't reachable from this environment's network allowlist. What is reachable is the same megagonlabs/ditto GitHub mirror I already used for Walmart-Amazon, which also hosts the earlier WDC benchmark (Primpeli 2019, Peeters 2020): real product offers pulled from schema.org markup across thousands of e-commerce sites. Same benchmark family, same underlying messiness the corner-case version was built to stress-test further, just not the exact 2023 dataset. I'm calling that out plainly rather than letting the file name imply otherwise.

## The schema gap turned out to matter as much as the domain gap

WDC records have exactly one field: title. No brand, no category, no model number, no price. That's not a minor detail, it's a real structural mismatch with what this pipeline was built around. I confirmed it directly rather than assuming it from the schema description: on the WDC test set, `brand_match` and `category_match` are 0 for every single row, `price_diff_ratio` is NaN for every row, and the raw-field `modelno_sim` is 0 for every row too, since there's no modelno field to compare against. Three of the six features this model relies on carry zero information here. Only `title_jaccard` and `modelno_sim_fallback`, which pulls a candidate model number out of the title text itself, have anything to say.

Testing against this dataset ends up testing two different things at once: whether the model generalizes to new products and retailers, and how badly it degrades when most of its inputs disappear. Those are worth separating conceptually even though this one experiment can't fully isolate them.

## The result

Applying the model trained in step 3, exact same hyperparameters, exact same fallback feature set, exact same threshold (0.70) chosen on Walmart-Amazon validation, with no retraining and no retuning, to WDC's test set:

| | Walmart-Amazon test | WDC test (zero-shot) |
|---|---|---|
| Precision | 0.889 | 0.753 |
| Recall | 0.870 | 0.452 |
| F1 | 0.880 | 0.565 |

Precision holds up reasonably well. Recall is where it falls apart. That shape makes sense given what's actually happening: without brand and price to lean on, the model has fewer independent ways to catch a match where the titles alone don't overlap heavily, so it misses more of them. When it does call something a match, though, it's usually still right, meaning title overlap and the occasional recovered model number are still saying something real, just not enough of it.

## How much of that is just a bad threshold

WDC's positive rate is 27.2%, a long way from Walmart-Amazon's 9.4%, so before concluding the model itself degrades this much, it's worth checking whether the 0.70 threshold is simply wrong for a dataset with three times the match rate. I swept thresholds on WDC's validation set, never touching test again in the process, and the best threshold there turns out to be 0.30, which on its own tells you these two distributions don't look alike. Applying that retuned threshold to WDC test brings F1 up from 0.565 to 0.600. A real gain, but a modest one.

That answers the question directly: most of the gap between 0.880 and roughly 0.57-0.60 is genuine, not a calibration artifact. If it had mostly been threshold miscalibration, retuning would have closed most of the gap. It closed about a tenth of it.

## What I'd take from this

If this pipeline were actually going to point at a new data source, the model number field disappearing is the single most damaging thing that could happen to it, more damaging than the domain shift itself, since `modelno_sim` and its fallback account for the overwhelming majority of feature importance in the Walmart-Amazon model (see `03_modeling.py`'s feature importance output). A more robust version would need either a stronger fallback that doesn't depend entirely on the title containing a recognizable model-number-shaped token, or a genuinely different feature that survives when structured fields go missing, something like a fuzzy attribute extractor rather than relying on a dedicated field being populated.

The honest conclusion is that this approach does not generalize for free. It generalizes partially, and specifically the parts of it that depend on structured fields being present are the parts that break. That's a more useful thing to know than either "it works everywhere" or "it doesn't work at all," and it's the kind of finding this check was worth running for.
