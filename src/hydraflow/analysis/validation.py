"""Sequence diversity: nearest-neighbour edit distance within a pool, or to a
reference pool."""

from typing import List, Tuple

from joblib import Parallel, delayed
from rapidfuzz.distance import Levenshtein
from tqdm import tqdm


def _min_dist_self(idx: int, seq: str, all_seqs: List[str]) -> int:
    """Min edit distance to other sequences (excluding self)."""
    return min(Levenshtein.distance(seq, s) for i, s in enumerate(all_seqs) if i != idx)


def _min_dist_ref(seq: str, ref_seqs: List[str]) -> int:
    """Min edit distance to reference sequences."""
    return min(Levenshtein.distance(seq, r) for r in ref_seqs)


def compute_diversity(
    seqs: List[str],
    ref_seqs: List[str] = None,
    n_jobs: int = -1,
    use_tqdm: bool = False,
) -> Tuple[List[int], List[int]]:
    """
    Compute sequence diversity.

    Returns:
        self_dists: min edit distance to other sequences in seqs (excluding self)
        ref_dists: min edit distance to ref_seqs (if provided, else empty list)
    """
    iterator = list(enumerate(seqs))
    if use_tqdm:
        iterator = tqdm(iterator, desc="Self diversity")
    self_dists = Parallel(n_jobs=n_jobs)(
        delayed(_min_dist_self)(i, seq, seqs) for i, seq in iterator
    )

    ref_dists = []
    if ref_seqs is not None and len(ref_seqs) > 0:
        iterator = seqs
        if use_tqdm:
            iterator = tqdm(iterator, desc="Ref diversity")
        ref_dists = Parallel(n_jobs=n_jobs)(
            delayed(_min_dist_ref)(seq, ref_seqs) for seq in iterator
        )

    return self_dists, ref_dists
