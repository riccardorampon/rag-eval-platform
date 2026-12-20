from dataclasses import replace
from threading import Event

import pytest
from fake_ollama import FakeOllama
from sqlalchemy import func, select

from rag_eval import metrics
from rag_eval.embeddings import embed_corpus
from rag_eval.jobs import enqueue_run, run_once
from rag_eval.models import Question, Run, RunResult, Score, ScoringPass
from rag_eval.pipeline import RunConfig
from rag_eval.scoring import score_run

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
    assert len(scores) == 80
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
    with pytest.raises(ValueError, match="1 questions not answered"):
        score_run(session, run)
    assert passes(session) == before


def test_refuses_unretrieved_run(session):
    fake = FakeOllama()
    embed_corpus(session, fake, "bge-m3")
    run = enqueue_run(session, fake, "fixture", CONFIG).run
    before = passes(session)
    with pytest.raises(ValueError, match="10 questions not retrieved"):
        score_run(session, run)
    assert passes(session) == before
