from dataclasses import replace
from datetime import UTC, datetime

import pytest
from fake_ollama import FakeOllama
from sqlalchemy import func, select

from rag_eval.jobs import claim, config_of, enqueue_run, requeue
from rag_eval.models import Job, Run, Subset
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
