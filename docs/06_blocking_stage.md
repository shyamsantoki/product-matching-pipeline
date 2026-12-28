# The blocking stage: what this benchmark hides, and what I built to check it

The README flagged this as necessary for any real deployment, so I built a version of it to see what the numbers actually look like, rather than leaving it as an unverified claim.

## What the benchmark doesn't give you

Walmart-Amazon hands you about 10,000 pre-selected candidate pairs to classify. It does not hand you the two full catalogs those pairs came from. Someone else already did the hard part, cutting a huge Cartesian product down to a labelable set, before this benchmark ever reached me. That's true of essentially every academic entity-matching benchmark, and it quietly hides the part of the problem that actually determines whether a system like this works at production scale.

I reconstructed an approximation of the two underlying catalogs by deduplicating every unique left and right record across all three splits: 1,677 unique Walmart-side products, 5,189 unique Amazon-side products. Comparing every one of those pairwise would take 8,701,953 comparisons. The benchmark labels 10,242 of them, about 0.118% of the exhaustive space. That gap is what blocking exists to close.

## What I used instead of real embeddings, and why

The plan was embedding-based nearest-neighbor retrieval, and that's still the right answer for a real system. This environment can't reach huggingface.co, so downloading a sentence-embedding model wasn't an option here. I used TF-IDF vectors and cosine similarity instead, computed entirely locally with scikit-learn. It's a meaningfully weaker retrieval signal than a trained sentence embedding model would give you, since it only captures lexical overlap and has no notion of semantic similarity between differently worded descriptions of the same product. I'm flagging that plainly rather than letting the results below imply this is as good as it gets.

## The result

For every true match in the dataset, I checked where the correct right-side product actually lands when the left-side product's candidates are ranked by TF-IDF cosine similarity, then computed recall at several candidate-list sizes.

| k | Recall | Comparisons | Reduction vs exhaustive |
|---|---|---|---|
| 5 | 0.966 | 8,385 | 99.9% |
| 10 | 0.986 | 16,770 | 99.8% |
| 20 | 0.992 | 33,540 | 99.6% |
| 50 | 0.997 | 83,850 | 99.0% |
| 100 | 0.999 | 167,700 | 98.1% |

Even a simple, lexical-only retrieval method recovers the overwhelming majority of true matches while cutting the candidate space by roughly three orders of magnitude. At k=10 you keep 98.6% of the matches the classifier would ever have a chance to catch, while running it against 0.2% of the comparisons an exhaustive approach would need. That's the actual argument for a blocking stage: the classifier from step 3 can only ever be as good as the candidates it's shown, and comparing everything to everything simply doesn't scale once the catalog gets large.

## Where I'd draw the operating line

k=10 or k=20 both look like reasonable choices depending on how much recall loss is tolerable versus how much classifier compute you're willing to spend per product. Going from k=10 to k=100 buys you 1.3 points of recall at ten times the comparison cost, a bad trade past a certain point. In a real deployment I'd expect the right k to come from a cost model (classifier inference cost per candidate versus the business cost of a missed match), not from picking whatever number felt reasonable in a notebook.

## What this demo does not prove

Materializing the full similarity matrix, as this script does, is itself only possible because the catalogs here are small. A production catalog at a large retailer's scale, hundreds of millions of items, cannot have a full pairwise similarity matrix computed against it at all; that's the entire reason approximate nearest-neighbor structures like FAISS or HNSW exist, to avoid ever materializing that matrix in the first place. This demonstration answers "does blocking work and how much does it help," which it does, convincingly. It does not answer "how do you serve this at a large retailer's scale," which needs a real ANN index and, ideally, real embeddings rather than TF-IDF. Both of those are the natural next step past what's built here.
