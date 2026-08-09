# What makes this task hard

Before writing a single line of matching logic, I sat down and read
through a sample of real pairs from the training set by hand. This is
a habit I'd recommend on any classification problem where the
features aren't obvious from the schema alone: five minutes of
looking at actual examples will tell you more about what your model
needs to capture than an hour of staring at column names.

A few patterns showed up almost immediately.

## True matches that don't look alike on the surface

The first pair I pulled was "sumdex slr camera sling pack" against
"slr camera sling pack" (index 7 in train.txt, labeled a match). The
brand name shows up on one side and not the other. A basic string
similarity metric would already score this reasonably well since most
of the text overlaps, but it's a useful early signal that a missing
brand shouldn't be read as evidence against a match — it might just be
inconsistent listing style.

The pair that actually changed my approach was this one: "xerox
108r00645 imaging unit for phaser 6300 and 6350 printer" against
"xerox printers imaging unit phaser 6300 6350 108 r00645" (index 8,
labeled a match). Look closely at the model number. It's `108r00645`
on the left and `108 r00645` on the right — the exact same number,
just with a space dropped in on one side. If I'd built model number
comparison as a strict string equality check, this pair, which has
about as strong a positive signal as you could ask for, would have
scored zero on it. That's the whole reason `normalize_modelno` in
`02_feature_engineering.py` strips whitespace and punctuation before
comparing anything.

A third one worth flagging: "toshiba ph3100u-1e3s 1tb usb 3.0 desktop
hard drive" against "toshiba 1 tb usb 3.0 external hard drive
ph3100u-1e3s black silver" (index 11, labeled a match). Same brand,
same model number, but one title says "desktop" and the other says
"external," and the second one adds color detail the first doesn't
mention at all. These are the same product listed inconsistently
across two retailers, not two different products. The takeaway is
that once brand and model number line up, differences in the
adjectives used in the title shouldn't count against a pair.

## Non-matches that look like matches if you're not careful

Here's where it gets genuinely tricky. Take "v7 25 cat5e snagless
network patch cable yellow" against "v7 cat5e snagless molded network
patch cable rj45 male to male grey 7-feet v7n3c5e-07f-grys" (index
466, labeled not a match). Same brand, same product family, and the
shared phrase "cat5e snagless network patch cable" gives these two
titles enough word overlap that a naive similarity score would flag
them as a strong candidate. But one is a 25-foot yellow cable and the
other is a 7-foot grey cable — different SKUs entirely. If title
overlap were doing all the work here, this would be a false positive,
and it's exactly the kind of mistake that erodes trust in a matching
system fast, because it looks like an obviously wrong answer to
anyone who reads the two titles side by side.

Same story with "da-lite da-plex self trimming rear projection screen
- 40 1/4 x 53 3/4 video format" against "da-lite data pro
thru-the-wall rear projection screen - 52 x 92 hdtv format" (index
1137, not a match). Same brand, same general category, completely
different product line and dimensions. Brand agreement plus category
agreement is nowhere near enough on its own — this pair has both and
is still wrong.

## What I took from this into step 2

Three things, concretely:

First, model number comparison has to normalize away formatting
differences rather than require an exact string match, because the
Xerox example shows real matches getting split by nothing more than a
missing space.

Second, title similarity by itself isn't trustworthy enough to decide
anything. It's a useful signal, but the V7 cable and Da-Lite screen
pairs both show it can stay high even when the products are genuinely
different, so it needs to sit alongside model number and price rather
than carry the decision on its own.

Third, given how inconsistently model numbers get formatted across
sources, I expected a token-level or substring comparison to
outperform a strict exact match, and I tested that directly rather
than just assuming it.

## A note on the parsing bug

A parser bug turned up later during step 3 (the full story is in
`docs/03_parsing_bug_fix_impact.md`), and it corrupted some blank
`modelno` and `price` values. It never touched title fields. I went
back and re-checked all five pairs referenced above against the
corrected parser once the fix was in, and every title and label here
is exactly what it was before. Nothing in this document needed to
change.
