"""Metric definitions, pure. Precision divides by the cutoff c, recall by |R|; relevant IDs are taken as a set."""

import math
from collections.abc import Collection, Iterable, Sequence

from rag_eval.llm import Timings

CUTOFFS: tuple[int, ...] = (1, 3, 5, 10)


def cutoffs(k: int) -> list[int]:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return sorted({c for c in CUTOFFS if c <= k} | {k})


def _top(ranked: Sequence[int], relevant: Collection[int], c: int) -> tuple[Sequence[int], set[int]]:
    if c < 1:
        raise ValueError(f"c must be >= 1, got {c}")
    if len(ranked) < c:
        raise ValueError(f"len(ranked) = {len(ranked)} is below c = {c}")
    if not relevant:
        raise ValueError("relevant is empty")
    return ranked[:c], set(relevant)


def hit(ranked: Sequence[int], relevant: Collection[int], c: int) -> float:
    top, r = _top(ranked, relevant, c)
    return 1.0 if any(p in r for p in top) else 0.0


def mrr(ranked: Sequence[int], relevant: Collection[int], c: int) -> float:
    top, r = _top(ranked, relevant, c)
    return next((1 / rank for rank, p in enumerate(top, 1) if p in r), 0.0)


def precision(ranked: Sequence[int], relevant: Collection[int], c: int) -> float:
    top, r = _top(ranked, relevant, c)
    return len(set(top) & r) / c


def recall(ranked: Sequence[int], relevant: Collection[int], c: int) -> float:
    top, r = _top(ranked, relevant, c)
    return len(set(top) & r) / len(r)


def _check_max(n_relevant: int, c: int) -> None:
    if c < 1 or n_relevant < 1:
        raise ValueError(f"c and n_relevant must be >= 1, got c = {c}, n_relevant = {n_relevant}")


def precision_max(n_relevant: int, c: int) -> float:
    _check_max(n_relevant, c)
    return min(c, n_relevant) / c


def recall_max(n_relevant: int, c: int) -> float:
    _check_max(n_relevant, c)
    return min(c, n_relevant) / n_relevant


RETRIEVAL = {"hit": hit, "mrr": mrr, "precision": precision, "recall": recall}  # keys are stored names: never rename
CEILINGS = {"precision": precision_max, "recall": recall_max}


def retrieval_names(k: int) -> dict[str, tuple[str, int]]:
    """`{"hit@1": ("hit", 1), ...}`: every metric at every cutoff of k, in order. The one place names are made."""
    return {f"{m}@{c}": (m, c) for m in RETRIEVAL for c in cutoffs(k)}


def retrieval_scores(ranked: Sequence[int], relevant: Collection[int], k: int) -> dict[str, float]:
    return {name: RETRIEVAL[m](ranked, relevant, c) for name, (m, c) in retrieval_names(k).items()}


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear interpolation (as Postgres percentile_cont); None for no values."""
    if not 0 <= p <= 1:
        raise ValueError(f"p must be in [0, 1], got {p}")
    if not values:
        return None
    v = sorted(values)
    h = (len(v) - 1) * p
    lo = math.floor(h)
    return v[lo] if h == lo else v[lo] + (h - lo) * (v[lo + 1] - v[lo])


def tokens_per_s(timings: Iterable[Timings]) -> float | None:
    """Σ eval tokens / Σ eval time, over timings that have both (eval_ms > 0)."""
    used = [(t.eval_count, t.eval_ms) for t in timings if t.eval_ms and t.eval_count is not None]
    if not used:
        return None
    return 1000 * sum(n for n, _ in used) / sum(ms for _, ms in used)
