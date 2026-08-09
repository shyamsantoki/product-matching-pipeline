# Why Walmart-Amazon

## The problem this is standing in for

NielsenIQ launched a product in June 2026 called NIQ Product
Intelligence, and the way they describe it is worth quoting because
it's basically a restatement of this project's scope: turning
fragmented product data into a unified layer by standardizing
attributes and resolving product identity across systems. Their
platform sits on relationships with something like 8,900 retailers
and a catalog north of 246 million items. At that scale, the same
physical product shows up under a dozen slightly different names
across a dozen different retailers, and someone has to decide, at
scale, which of those listings are actually the same thing. That's
the problem this project is a small, tractable version of.

## Picking a benchmark

There are three datasets that keep coming up in the entity-matching
literature, and I looked at all three before settling on one.

**Amazon-Google** is the one most people cut their teeth on: 1,363
Amazon listings against 3,226 Google listings, with 1,300 confirmed
matches. It's small, well documented, and there's a lot of published
work using it as a first benchmark. The catch is that it's mostly
software products, which is a strange fit for a project I want to
look like it belongs on a retail analytics team's desk.

**Walmart-Amazon** covers general retail and electronics rather than
software, and its schema is noticeably richer than Amazon-Google's,
with title, category, brand, model number, and price as separate
fields instead of just a name and a free-text description. That
richer schema matters more than it might sound like it should,
because it means brand and model number can be compared as their own
signals instead of everything getting flattened into one text
similarity score.

**WDC Products** is the newer, harder one, built out of schema.org
markup scraped from a few thousand real e-commerce sites, and it's
deliberately stocked with the kind of corner-case pairs that make a
matching system actually earn its numbers. It's also what most recent
papers in this space benchmark against, which makes it the more
convincing choice if the goal were purely to demonstrate
state-of-the-art performance.

I went with Walmart-Amazon. Two things drove that: the category mix
is a closer match to what NIQ actually deals with day to day than
Amazon-Google's software-heavy set, and the richer schema gives the
feature engineering something real to work with rather than forcing
everything through text similarity alone. It's also small enough to
move quickly on, 6,144 training pairs, while still being a real,
previously published benchmark with an established gold standard
rather than something I put together myself.

WDC Products didn't make the cut for this round, not because it isn't
the more rigorous choice, but because it's a meaningfully bigger lift
and a better fit for a second iteration once the core approach is
proven out here. It's in the "what's left" section of the README as
the natural next check on whether any of this generalizes past one
dataset.

## Where it comes from

The data comes from the `megagonlabs/ditto` repository on GitHub,
which hosts a cleaned, pre-split version of the original Magellan
project's Walmart-Amazon benchmark, at
`data/er_magellan/Structured/Walmart-Amazon/`. It ships as tab-
separated text in a COL/VAL tagged format rather than plain CSV, one
candidate pair per line: a left record, a right record, and a binary
label. Parsing that format correctly is the first real task in this
pipeline, and it turned out to be less trivial than it looked (see
`docs/03_parsing_bug_fix_impact.md` for how that went).
