import pytest
from pytest import approx

from rag_eval import metrics
from rag_eval.llm import Timings
from rag_eval.metrics import (
    cutoffs,
    hit,
    mrr,
    percentile,
    precision,
    precision_max,
    recall,
    recall_max,
    retrieval_scores,
    tokens_per_s,
)

R = [10, 20, 30, 40, 50]
METRICS = (hit, mrr, precision, recall)


def test_basic_case():
    rel = [30, 99]
    assert hit(R, rel, 1) == 0 and hit(R, rel, 3) == 1
    assert mrr(R, rel, 1) == 0
    assert mrr(R, rel, 3) == approx(1 / 3) and mrr(R, rel, 5) == approx(1 / 3)
    assert precision(R, rel, 3) == approx(1 / 3) and precision(R, rel, 5) == approx(1 / 5)
    assert recall(R, rel, 1) == 0
    assert recall(R, rel, 3) == approx(1 / 2) and recall(R, rel, 5) == approx(1 / 2)


def test_first_passage_relevant():
    for f in METRICS:
        assert f(R, [10], 1) == 1
    assert precision(R, [10], 5) == approx(0.2)


def test_nothing_relevant_retrieved():
    for f in METRICS:
        for c in (1, 3, 5):
            assert f(R, [98, 99], c) == 0


def test_more_relevant_than_k():
    rel = [20, 40, 50, 91, 92, 93, 94, 95]
    assert recall(R, rel, 5) == approx(3 / 8)
    assert precision(R, rel, 5) == approx(3 / 5)
    assert mrr(R, rel, 5) == approx(1 / 2)
    assert hit(R, rel, 1) == 0
    assert recall_max(8, 5) == approx(5 / 8)
    assert precision_max(8, 5) == 1


def test_fewer_relevant_than_c():
    assert precision_max(1, 5) == approx(0.2)
    assert recall_max(1, 5) == 1
    assert recall_max(1, 1) == 1


def test_duplicate_relevant_ids():
    for f in METRICS:
        for c in (1, 3, 5):
            assert f(R, [30, 30], c) == f(R, [30], c)


@pytest.mark.parametrize(
    "call",
    [
        *(lambda f=f: f(R, [30], 0) for f in METRICS),
        *(lambda f=f: f(R, [30], 6) for f in METRICS),
        *(lambda f=f: f(R, [], 3) for f in METRICS),
        lambda: precision_max(0, 5),
        lambda: recall_max(0, 5),
        lambda: precision_max(3, 0),
        lambda: recall_max(3, 0),
    ],
)
def test_guards(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, [1]),
        (2, [1, 2]),
        (3, [1, 3]),
        (5, [1, 3, 5]),
        (7, [1, 3, 5, 7]),
        (10, [1, 3, 5, 10]),
        (20, [1, 3, 5, 10, 20]),
    ],
)
def test_cutoffs(k, expected):
    assert cutoffs(k) == expected


def test_cutoffs_rejects_zero():
    with pytest.raises(ValueError):
        cutoffs(0)


def test_retrieval_scores():
    s = retrieval_scores(R, [30, 99], 5)
    assert list(s) == [f"{m}@{c}" for m in ("hit", "mrr", "precision", "recall") for c in (1, 3, 5)]
    for name, value in s.items():
        m, _, c = name.partition("@")
        assert value == getattr(metrics, m)(R, [30, 99], int(c))


def test_percentile():
    assert percentile([7], 0.5) == 7 and percentile([7], 0.95) == 7
    assert percentile([10, 20], 0.5) == approx(15) and percentile([10, 20], 0.95) == approx(19.5)
    v = list(range(1, 21))
    assert percentile(v, 0.5) == approx(10.5) and percentile(v, 0.95) == approx(19.05)
    assert percentile(v[::-1], 0.5) == approx(10.5) and percentile(v[::-1], 0.95) == approx(19.05)
    assert percentile(v[::-1], 0) == 1 and percentile(v[::-1], 1) == 20
    assert percentile([], 0.5) is None
    for p in (-0.1, 1.1):
        with pytest.raises(ValueError):
            percentile(v, p)


def t(count: int | None, ms: float | None) -> Timings:
    return Timings(1.0, None, None, None, None, ms, count)


def test_tokens_per_s():
    assert tokens_per_s([t(10, 100.0), t(30, 200.0)]) == approx(1000 * 40 / 300)
    assert tokens_per_s([t(10, 100.0), t(30, 200.0), t(5, None), t(5, 0.0)]) == approx(1000 * 40 / 300)
    assert tokens_per_s([t(5, None)]) is None
    assert tokens_per_s([]) is None
    assert tokens_per_s([t(10, 100.0)]) == approx(100.0)
