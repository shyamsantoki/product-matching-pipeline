# Decision: which dataset to build against

## Context

This project is meant to mirror a real problem NielsenIQ works on. In
June 2026, NIQ launched NIQ Product Intelligence, described as turning
fragmented product data into a unified layer by standardizing attributes
and resolving product identity across systems, and their platform
maintains relationships with thousands of retailers and a catalog in the
hundreds of millions of items. Product matching, in other words
deciding whether two differently worded product listings refer to the
same real world item, is a core part of that problem.

## Options considered

Three public academic benchmarks are commonly used for this exact task:

1. **Amazon-Google**: 1,363 Amazon products against 3,226 Google
   products, 1,300 gold standard matches. Mostly software products.
   Small, well documented, a common first benchmark in this field.
2. **Walmart-Amazon**: Walmart products against Amazon products, richer
   schema (title, category, brand, model number, price), general
   retail categories rather than software.
3. **WDC Products**: a newer, harder, multi-category benchmark
   extracted from schema.org markup across thousands of real e-shops,
   explicitly designed with corner case pairs. This is the benchmark
   most recent entity matching papers evaluate against.

## Decision

Walmart-Amazon was chosen as the primary dataset for this project.

Reasoning:

- The category mix (electronics, general retail goods) is closer to
  NIQ's actual domain than Amazon-Google's software focus. NIQ works
  with consumer packaged goods and retail products, not software
  licenses.
- It has a richer schema than Amazon-Google (title, category, brand,
  model number, price versus just name, description, manufacturer,
  price), which supports more realistic feature engineering, such as
  comparing brand fields and model numbers directly rather than relying
  on text similarity alone.
- It is small enough to iterate quickly (6,144 training pairs) while
  still being a genuine, previously published benchmark with an
  established gold standard, not a synthetic or toy dataset.

WDC Products was not used directly for this version of the project,
since it is a meaningfully larger and harder benchmark better suited to
a follow up iteration once the core pipeline is proven out on
Walmart-Amazon. It is referenced in the generalization discussion in
the final writeup as the natural next step for testing whether the
approach holds up on a harder, more realistic benchmark.

## Source

Downloaded from the megagonlabs/ditto GitHub repository, which hosts a
cleaned, pre-split version of the original Magellan project's
Walmart-Amazon benchmark:
`data/er_magellan/Structured/Walmart-Amazon/` in that repository.

The data ships in a COL/VAL tagged text format rather than plain CSV.
Each line represents one candidate pair, tab separated into a left
record, a right record, and a binary label. Parsing this format
correctly is the first task in the pipeline (see
`01_parse_and_explore.py`).
