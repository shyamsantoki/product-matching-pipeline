"""
Step 5: demonstrate a blocking / candidate-retrieval stage.

The Walmart-Amazon benchmark hands you roughly 10,000 pre-selected
candidate pairs to classify. It does not hand you the two full
catalogs those pairs were drawn from, because building the benchmark
already involved someone else doing blocking to cut a huge Cartesian
product down to a labelable set. That's true of essentially every
academic entity-matching benchmark, and it hides the actual hardest
part of running this in production: a real catalog doesn't arrive
pre-blocked.

This script reconstructs an approximation of the underlying catalogs
from every unique left and right record across all three splits, then
builds a blocking stage over that reconstructed universe: given a
left-side product, retrieve a shortlist of likely right-side matches
instead of comparing it against every right-side product. The
question this answers is the one that actually matters for deploying
this pipeline: how big a shortlist do you need before the classifier
even gets a chance to see the correct match, and how much does that
shrink the comparison space versus doing this exhaustively.

One honest caveat up front: this environment can't reach
huggingface.co, so a real sentence-embedding model isn't available
here. TF-IDF plus cosine similarity is used instead, computed
entirely locally with scikit-learn. See docs/06_blocking_stage.md for
what that substitution costs and what a production version should use
instead.
"""

import pandas as pd
from data_utils import load_pair_file

train = load_pair_file("data/raw/train.txt")
valid = load_pair_file("data/raw/valid.txt")
test = load_pair_file("data/raw/test.txt")
all_pairs = pd.concat([train, valid, test], ignore_index=True)

# Reconstruct the two catalogs from every unique record on each side.
# Deduplicated on title, keeping the first occurrence's full row.
catalog_left = all_pairs.drop_duplicates(subset="left_title").reset_index(drop=True)
catalog_right = all_pairs.drop_duplicates(subset="right_title").reset_index(drop=True)

print(f"Reconstructed left catalog (Walmart-side): {len(catalog_left)} unique products")
print(f"Reconstructed right catalog (Amazon-side): {len(catalog_right)} unique products")

exhaustive_comparisons = len(catalog_left) * len(catalog_right)
labeled_pairs = len(all_pairs)
print(f"Exhaustive pairwise comparison would require {exhaustive_comparisons:,} comparisons")
print(f"The benchmark itself only labels {labeled_pairs:,} pairs, "
      f"{labeled_pairs / exhaustive_comparisons * 100:.3f}% of the exhaustive space")
print("That gap is blocking someone else already did to build this benchmark in the first place.")


# ---------------------------------------------------------------------
# Build a TF-IDF retrieval index over the right-side catalog, and for
# every left-side product, rank right-side products by cosine
# similarity on title text. This stands in for what a production
# system would do with sentence embeddings and an approximate nearest
# neighbor index: cut the candidate set down before the classifier
# ever runs, instead of comparing everything to everything.
# ---------------------------------------------------------------------
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

vectorizer = TfidfVectorizer(min_df=1)
combined_titles = pd.concat([catalog_left["left_title"], catalog_right["right_title"]])
vectorizer.fit(combined_titles)

left_vectors = vectorizer.transform(catalog_left["left_title"])
right_vectors = vectorizer.transform(catalog_right["right_title"])

similarity_matrix = cosine_similarity(left_vectors, right_vectors)
print(f"Built a {similarity_matrix.shape[0]} x {similarity_matrix.shape[1]} similarity matrix")


# ---------------------------------------------------------------------
# Measure blocking recall@k: for the true matches in this dataset, how
# often is the correct right-side product actually inside the top-k
# most similar candidates? This is the metric that matters for a
# blocking stage, since a candidate that never makes the shortlist can
# never be recovered by the classifier downstream, no matter how good
# the classifier is.
# ---------------------------------------------------------------------
left_title_to_idx = {title: i for i, title in enumerate(catalog_left["left_title"])}
right_title_to_idx = {title: i for i, title in enumerate(catalog_right["right_title"])}

true_matches = all_pairs[all_pairs["label"] == 1]
print(f"Evaluating blocking recall against {len(true_matches)} true match pairs")

k_values = [5, 10, 20, 50, 100]
recall_at_k = {k: 0 for k in k_values}
evaluated = 0

for _, row in true_matches.iterrows():
    left_idx = left_title_to_idx.get(row["left_title"])
    right_idx = right_title_to_idx.get(row["right_title"])
    if left_idx is None or right_idx is None:
        continue
    evaluated += 1
    sims = similarity_matrix[left_idx]
    ranked_right_indices = np.argsort(-sims)
    rank_of_true_match = np.where(ranked_right_indices == right_idx)[0][0]
    for k in k_values:
        if rank_of_true_match < k:
            recall_at_k[k] += 1

print(f"Evaluated {evaluated} true matches (some may be excluded if dedup collapsed a duplicate title)")
print()
print("Blocking recall@k (TF-IDF cosine similarity retrieval):")
for k in k_values:
    r = recall_at_k[k] / evaluated
    comparisons_at_k = len(catalog_left) * k
    reduction = 1 - (comparisons_at_k / exhaustive_comparisons)
    print(f"  k={k:4d}: recall={r:.3f}, comparisons={comparisons_at_k:,} "
          f"({reduction*100:.1f}% fewer than exhaustive)")
