from dataclasses import replace
from datetime import UTC, datetime
from threading import Event

import pytest
from fake_ollama import FakeOllama
from sqlalchemy import func, select

from rag_eval.embeddings import embed_corpus
from rag_eval.jobs import claim, config_of, enqueue_run, requeue, run_once
from rag_eval.models import Embedding, Job, Run, RunResult, Subset
from rag_eval.pipeline import RunConfig

CONFIG = RunConfig("bge-m3", 3, "llama3.2", "v1", 4096)


def counts(session) -> tuple[int, int]:
    return (
        session.scalar(select(func.count()).select_from(Run)),
        session.scalar(select(func.count()).select_from(Job)),
    )


def test_enqueue_creates_run_and_queued_job(session):
    job = enqueue_run(session, FakeOllama(), "fixture", CONFIG)
    assert job.kind == "run" and job.status == "queued"
    assert (job.done, job.total) == (0, 0) and job.stage is None
    assert config_of(job.run) == CONFIG
    assert job.run.embedding_model == "bge-m3:latest"
    assert job.run.subset_id == session.scalar(select(Subset.id).where(Subset.name == "fixture"))


@pytest.mark.parametrize(
    ("subset", "config", "match"),
    [
        ("nope", CONFIG, "nope"),
        ("fixture", replace(CONFIG, prompt_version="v999"), "v999"),
        ("fixture", replace(CONFIG, k=0), "k"),
        ("fixture", replace(CONFIG, num_ctx=0), "num_ctx"),
        ("fixture", replace(CONFIG, embedding_model="absent"), "absent:latest is not pulled"),
        ("fixture", replace(CONFIG, generator="absent"), "absent:latest is not pulled"),
        ("fixture", replace(CONFIG, embedding_model="llama3.2"), "not an embedding model"),
        ("fixture", replace(CONFIG, generator="bge-m3"), "not a generator"),
    ],
)
def test_enqueue_rejects(session, subset, config, match):
    before = counts(session)
    with pytest.raises(ValueError, match=match):
        enqueue_run(session, FakeOllama(), subset, config)
    assert counts(session) == before


def test_enqueue_with_ollama_down_writes_nothing(session, monkeypatch):
    fake = FakeOllama()

    def down(model: str):
        raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setattr(fake, "show", down)
    before = counts(session)
    with pytest.raises(ConnectionError):
        enqueue_run(session, fake, "fixture", CONFIG)
    assert counts(session) == before


def test_claim_order(session):
    t = datetime(2026, 1, 1, tzinfo=UTC)
    done, failed, queued, running = (enqueue_run(session, FakeOllama(), "fixture", CONFIG) for _ in range(4))
    done.status, failed.status, queued.status, running.status = "done", "failed", "queued", "running"
    running.started_at = t
    session.flush()

    job = claim(session)
    assert job is not None and job is running and job.started_at == t
    job.status = "done"
    session.flush()

    job = claim(session)
    assert job is not None and job is queued and job.status == "running" and job.started_at is not None
    job.status = "done"
    session.flush()

    assert claim(session) is None


@pytest.mark.parametrize("status", ["queued", "running", "done"])
def test_requeue_refuses(session, status):
    job = enqueue_run(session, FakeOllama(), "fixture", CONFIG)
    job.status = status
    session.flush()
    with pytest.raises(ValueError, match=status):
        requeue(session, job.id)


def test_requeue_refuses_missing_job(session):
    with pytest.raises(ValueError, match="not found"):
        requeue(session, -1)


def test_requeue_clears_failure(session):
    job = enqueue_run(session, FakeOllama(), "fixture", CONFIG)
    job.status, job.error, job.finished_at = "failed", "x", func.now()
    session.flush()
    requeue(session, job.id)
    session.refresh(job)
    assert job.status == "queued" and job.error is None and job.finished_at is None


# --- run_job / run_once ---


def label(call) -> str:
    name, kw = call
    if name == "embed" and not kw["input"]:
        return "warm_embed"
    if name == "chat" and not kw["messages"]:
        return "warm_chat"
    return name


def fail_on(fake, monkeypatch, name, n, exc=None, on=lambda: None):
    """On the n-th `name` call with non-empty input/messages (warm-ups don't count): run `on()`, then raise `exc`."""
    original, count = getattr(fake, name), 0

    def wrapper(**kw):
        nonlocal count
        if kw.get("input") or kw.get("messages"):
            count += 1
            if count == n:
                on()
                if exc is not None:
                    raise exc
        return original(**kw)

    monkeypatch.setattr(fake, name, wrapper)


def start(session, fake, *, embedded=True, **changes) -> Job:
    if embedded:
        embed_corpus(session, fake, "bge-m3")
    job = enqueue_run(session, fake, "fixture", replace(CONFIG, **changes))
    fake.calls.clear()
    return job


def results(session, job) -> list[RunResult]:
    return list(session.scalars(select(RunResult).where(RunResult.run_id == job.run_id)))


def answered(session, job) -> list[RunResult]:
    return [r for r in results(session, job) if r.answer is not None]


def embedded(session) -> int:
    return session.scalar(select(func.count()).select_from(Embedding).where(Embedding.model == "bge-m3:latest"))


def test_full_run(session):
    fake = FakeOllama()
    job = start(session, fake, embedded=False)
    assert run_once(session, fake, Event()) is True
    assert job.status == "done" and job.finished_at is not None
    assert (job.stage, job.done, job.total) == ("generate", 10, 10)
    assert embedded(session) == 223
    rows = results(session, job)
    assert len(rows) == 10 and all(r.answer is not None for r in rows)
    warm = ["warm_embed", "warm_chat"]
    assert [label(c) for c in fake.calls] == ["embed"] * 4 + warm + ["embed"] * 10 + warm + ["chat"] * 10
    chats = [kw for name, kw in fake.calls if name == "chat"]
    assert all(kw["options"]["num_ctx"] == 4096 for kw in chats)
    assert all(kw["options"]["temperature"] == 0.0 for kw in chats if kw["messages"])
    assert run_once(session, fake, Event()) is False


def test_resume_after_failure_mid_generate(session, monkeypatch):
    fake = FakeOllama()
    job = start(session, fake)
    fail_on(fake, monkeypatch, "chat", 4, RuntimeError("ollama died"))
    assert run_once(session, fake, Event()) is True
    assert job.status == "failed" and "RuntimeError" in (job.error or "") and job.finished_at is not None
    assert len(results(session, job)) == 10
    snapshot = [(r.question_id, r.answer, r.messages, r.gen_timings) for r in answered(session, job)]
    assert len(snapshot) == 3

    monkeypatch.undo()
    requeue(session, job.id)
    fake.calls.clear()
    assert run_once(session, fake, Event()) is True
    assert job.status == "done"
    after = {r.question_id: (r.question_id, r.answer, r.messages, r.gen_timings) for r in answered(session, job)}
    assert [after[qid] for qid, *_ in snapshot] == snapshot
    assert [label(c) for c in fake.calls] == ["warm_embed", "warm_chat"] + ["chat"] * 7


def test_resume_after_kill_mid_retrieve(session, monkeypatch):
    fake = FakeOllama()
    job = start(session, fake)
    fail_on(fake, monkeypatch, "embed", 4, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run_once(session, fake, Event())
    session.rollback()  # a new process
    assert job.status == "running" and len(results(session, job)) == 3

    monkeypatch.undo()
    fake.calls.clear()
    assert run_once(session, fake, Event()) is True
    assert job.status == "done"
    warm = ["warm_embed", "warm_chat"]
    assert [label(c) for c in fake.calls] == warm + ["embed"] * 7 + warm + ["chat"] * 10


def test_stop_mid_generate(session, monkeypatch):
    fake, stop = FakeOllama(), Event()
    job = start(session, fake)
    fail_on(fake, monkeypatch, "chat", 2, on=stop.set)
    assert run_once(session, fake, stop) is True
    assert job.status == "queued" and (job.stage, job.done) == ("generate", 2) and job.started_at is not None
    assert len(answered(session, job)) == 2

    stop.clear()
    assert run_once(session, fake, stop) is True
    assert job.status == "done" and len(answered(session, job)) == 10


def test_stop_mid_embed(session, monkeypatch):
    fake, stop = FakeOllama(), Event()
    job = start(session, fake, embedded=False)
    fail_on(fake, monkeypatch, "embed", 1, on=stop.set)
    assert run_once(session, fake, stop) is True
    assert job.status == "queued" and (job.stage, job.done, job.total) == ("embed", 64, 223)
    assert embedded(session) == 64

    stop.clear()
    assert run_once(session, fake, stop) is True
    assert job.status == "done" and embedded(session) == 223


def test_failure_mid_embed_keeps_batches(session, monkeypatch):
    fake = FakeOllama()
    job = start(session, fake, embedded=False)
    fail_on(fake, monkeypatch, "embed", 2, RuntimeError("ollama died"))
    assert run_once(session, fake, Event()) is True
    assert job.status == "failed" and (job.stage, job.done) == ("embed", 64)
    assert embedded(session) == 64

    monkeypatch.undo()
    requeue(session, job.id)
    fake.calls.clear()
    assert run_once(session, fake, Event()) is True
    assert job.status == "done" and embedded(session) == 223
    batches = [kw["input"] for name, kw in fake.calls if name == "embed" and len(kw["input"]) > 1]
    assert [len(b) for b in batches] == [64, 64, 31]  # resumed from 64, not 0


def test_k_larger_than_corpus_fails_job(session):
    fake = FakeOllama()
    job = start(session, fake, k=500)
    assert run_once(session, fake, Event()) is True
    assert job.status == "failed" and job.stage == "retrieve" and "k=500" in (job.error or "")
    assert results(session, job) == []


def test_complete_run_requeued_makes_no_calls(session):
    fake = FakeOllama()
    job = start(session, fake)
    assert run_once(session, fake, Event()) is True
    job.status = "failed"
    session.commit()
    requeue(session, job.id)
    fake.calls.clear()
    assert run_once(session, fake, Event()) is True
    assert job.status == "done" and fake.calls == []
