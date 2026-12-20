import dataclasses
from dataclasses import replace
from statistics import fmean
from threading import Event

import pytest
from fake_ollama import FakeOllama
from pytest import approx
from sqlalchemy import func, select

from rag_eval import metrics
from rag_eval.embeddings import embed_corpus
from rag_eval.jobs import enqueue_run, run_once
from rag_eval.models import Question, Run, RunResult, Score, ScoringPass
from rag_eval.pipeline import RunConfig
from rag_eval.scoring import IncompleteRun, Percentiles, pass_summary, report, run_summary, score_run

CONFIG = RunConfig("bge-m3", 3, "llama3.2", "v1", 4096)


def finished(session, **changes) -> Run:
    fake = FakeOllama()
    embed_corpus(session, fake, "bge-m3")
    job = enqueue_run(session, fake, "fixture", replace(CONFIG, **changes))
    assert run_once(session, fake, Event()) is True and job.status == "done"
    return job.run


def rows(session, pass_id: int) -> list[Score]:
    return list(session.scalars(select(Score).where(Score.scoring_pass_id == pass_id)))


def passes(session) -> int:
    return session.scalar(select(func.count()).select_from(ScoringPass))


def test_score_run_writes_pass(session):
    run = finished(session)
    p = score_run(session, run)
    assert p.run_id == run.id
    scores = rows(session, p.id)
    assert len(scores) == 10 * 8  # questions × (4 metrics × cutoffs 1, 3)
    assert {s.metric for s in scores} == {f"{m}@{c}" for m in ("hit", "mrr", "precision", "recall") for c in (1, 3)}
    assert all(s.details is None for s in scores)
    results = {r.question_id: r for r in session.scalars(select(RunResult).where(RunResult.run_id == run.id))}
    for s in scores:
        name, _, c = s.metric.partition("@")
        q = session.get_one(Question, s.question_id)
        assert s.value == getattr(metrics, name)(results[s.question_id].passage_ids, q.relevant_passage_ids, int(c))


def test_score_run_changes_nothing_it_reads(session):
    run = finished(session)

    def snapshot():
        return (
            list(session.execute(select(RunResult.__table__).where(RunResult.run_id == run.id))),
            list(session.execute(select(Run.__table__).where(Run.id == run.id))),
        )

    before = snapshot()
    score_run(session, run)
    session.flush()
    session.expire_all()
    assert snapshot() == before


def test_rescoring_adds_a_pass(session):
    run = finished(session)
    a, b = score_run(session, run), score_run(session, run)
    assert a.id != b.id
    assert {(s.question_id, s.metric): s.value for s in rows(session, a.id)} == {
        (s.question_id, s.metric): s.value for s in rows(session, b.id)
    }


def test_refuses_unanswered_run(session):
    run = finished(session)
    rr = session.scalars(select(RunResult).where(RunResult.run_id == run.id)).first()
    assert rr is not None
    rr.answer = rr.messages = rr.gen_timings = None
    session.flush()
    before = passes(session)
    with pytest.raises(IncompleteRun, match="1 questions not answered"):
        score_run(session, run)
    assert passes(session) == before


def test_refuses_unretrieved_run(session):
    fake = FakeOllama()
    embed_corpus(session, fake, "bge-m3")
    run = enqueue_run(session, fake, "fixture", CONFIG).run
    before = passes(session)
    with pytest.raises(IncompleteRun, match="10 questions not retrieved"):
        score_run(session, run)
    assert passes(session) == before


def by_metric(session, pass_id: int) -> dict[str, list[Score]]:
    out: dict[str, list[Score]] = {}
    for s in rows(session, pass_id):
        out.setdefault(s.metric, []).append(s)
    return out


def test_pass_summary(session):
    p = score_run(session, finished(session))
    ps = pass_summary(session, p.id)
    assert ps.scored == 10
    s = ps.metrics
    assert [m.metric for m in s] == [f"{m}@{c}" for m in ("hit", "mrr", "precision", "recall") for c in (1, 3)]
    grouped = by_metric(session, p.id)
    for m in s:
        assert (m.scored, m.unscored) == (10, 0)
        assert m.mean == approx(fmean(r.value for r in grouped[m.metric] if r.value is not None))
    maxes = {m.metric: m.ceiling for m in s}
    assert maxes["precision@1"] == 1.0
    assert maxes["precision@3"] == approx(0.63333333)
    assert maxes["recall@1"] == approx(0.65333333)
    assert maxes["recall@3"] == approx(0.91)
    assert all(maxes[f"{m}@{c}"] is None for m in ("hit", "mrr") for c in (1, 3))


def test_pass_summary_reads_one_pass(session):
    run = finished(session)
    for p in (score_run(session, run), score_run(session, run)):
        assert all(m.scored == 10 for m in pass_summary(session, p.id).metrics)


def test_pass_summary_k_outside_cutoffs(session):
    p = score_run(session, finished(session, k=2))
    s = {m.metric: m for m in pass_summary(session, p.id).metrics}
    assert list(s) == [f"{m}@{c}" for m in ("hit", "mrr", "precision", "recall") for c in (1, 2)]
    assert s["precision@2"].ceiling == approx(0.75)
    assert s["recall@2"].ceiling == approx(0.8066667)


def test_unscored_rows(session):
    p = score_run(session, finished(session))
    qids = sorted({r.question_id for r in rows(session, p.id)})
    values = [0.1 * i for i in range(9)]
    session.add_all(
        Score(scoring_pass_id=p.id, question_id=q, metric="x", value=v) for q, v in zip(qids[:9], values, strict=True)
    )
    session.add(Score(scoring_pass_id=p.id, question_id=qids[9], metric="x", value=None))
    nulled = by_metric(session, p.id)["recall@3"][0]
    nulled.value = None
    session.flush()

    s = {m.metric: m for m in pass_summary(session, p.id).metrics}
    assert list(s)[-1] == "x"
    assert (s["x"].scored, s["x"].unscored, s["x"].ceiling) == (9, 1, None)
    assert s["x"].mean == approx(fmean(values))
    assert (s["recall@3"].scored, s["recall@3"].unscored) == (9, 1)
    others = [session.get_one(Question, q) for q in qids if q != nulled.question_id]
    assert s["recall@3"].ceiling == approx(fmean(metrics.recall_max(len(q.relevant_passage_ids), 3) for q in others))
    assert pass_summary(session, p.id).scored == 10  # each question still has a valued row


def test_pass_summary_scored_skips_question_with_no_value(session):
    p = score_run(session, finished(session))
    first = rows(session, p.id)[0].question_id
    for s in rows(session, p.id):
        if s.question_id == first:
            s.value = None
    session.flush()
    assert pass_summary(session, p.id).scored == 9


def test_score_run_names_question_with_broken_data(session):
    run = finished(session)
    rr = results(session, run)[0]
    session.get_one(Question, rr.question_id).relevant_passage_ids = []
    session.flush()
    with pytest.raises(ValueError, match="relevant is empty") as e:
        score_run(session, run)
    assert e.value.__notes__ == [f"run {run.id}, question {rr.question_id}"]


def results(session, run: Run) -> list[RunResult]:
    return list(session.scalars(select(RunResult).where(RunResult.run_id == run.id)))


def test_run_summary(session):
    run = finished(session)
    s = run_summary(session, run)
    assert (s.questions, s.answered, s.overflow) == (10, 10, 0)
    assert list(s.latency) == ["embed", "search", "generate", "prompt_eval", "eval", "total"]
    for p in s.latency.values():
        assert p.n == 10 and p.p50 is not None and p.p95 is not None and 0 <= p.p50 <= p.p95
    assert s.latency["eval"] == Percentiles(4.0, 4.0, 10)
    prompt_eval = [
        t.prompt_eval_ms for r in results(session, run) if (t := r.gen_timings) and t.prompt_eval_ms is not None
    ]
    assert s.latency["prompt_eval"].p50 == metrics.percentile(prompt_eval, 0.5)
    assert s.latency["prompt_eval"].p95 == metrics.percentile(prompt_eval, 0.95)
    assert s.tokens_per_s == 500.0


def test_run_summary_overflow(session):
    assert run_summary(session, finished(session, num_ctx=64)).overflow == 10


def test_run_summary_of_unstarted_run(session):
    fake = FakeOllama()
    embed_corpus(session, fake, "bge-m3")
    s = run_summary(session, enqueue_run(session, fake, "fixture", CONFIG).run)
    assert (s.questions, s.answered, s.overflow) == (10, 0, 0)
    assert all(p == Percentiles(None, None, 0) for p in s.latency.values())
    assert s.tokens_per_s is None


def test_run_summary_drops_missing_timings(session):
    run = finished(session)
    rr = results(session, run)[0]
    assert rr.gen_timings is not None
    rr.gen_timings = dataclasses.replace(rr.gen_timings, eval_ms=None, prompt_eval_ms=None)
    session.flush()
    s = run_summary(session, run)
    assert s.latency["eval"].n == s.latency["prompt_eval"].n == 9
    assert s.latency["generate"].n == s.latency["total"].n == 10
    assert s.tokens_per_s == 500.0


def lines(text: str) -> list[list[str]]:
    return [line.split() for line in text.splitlines()]


def test_report(session):
    run = finished(session)
    p = score_run(session, run)
    text = report(session, p)
    ls = lines(text)
    run_line = next(t for t in ls if t[:2] == ["run", str(run.id)])
    for token in ("fixture", "bge-m3:latest", "k=3", "llama3.2:latest", "v1", "4096", "temp", "0"):
        assert token in run_line
    pass_line = " ".join(next(t for t in ls if t[:2] == ["pass", str(p.id)]))
    for part in ("scored 10/10", "answered 10", "overflow 0"):
        assert part in pass_line
    assert any(t[-2:] == ["@1", "@3"] for t in ls)
    for first in ("hit", "mrr", "precision", "recall", "embed", "search", "generate", "eval", "total"):
        assert any(t[:1] == [first] for t in ls), first
    assert any(t[:2] == ["prompt", "eval"] for t in ls)
    maxes = [t for t in ls if t[:1] == ["max"]]
    assert [m[1:] for m in maxes] == [["1.00", "0.63"], ["0.65", "0.91"]]
    assert "500.0" in next(t for t in ls if t[:1] == ["tokens/s"])


def test_report_prints_metric_without_cutoff(session):
    p = score_run(session, finished(session))
    qids = {r.question_id for r in rows(session, p.id)}
    session.add_all(Score(scoring_pass_id=p.id, question_id=q, metric="x", value=1.0) for q in qids)
    session.flush()
    ls = lines(report(session, p))
    last_max = max(i for i, t in enumerate(ls) if t[:1] == ["max"])
    assert ["x", "1.00"] in ls[last_max + 1 :]
