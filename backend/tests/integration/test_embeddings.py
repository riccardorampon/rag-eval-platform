import pytest
from fake_ollama import FakeOllama
from sqlalchemy import func, select

from rag_eval.embeddings import embed_corpus, embed_query, missing_count, search
from rag_eval.llm import canonical
from rag_eval.models import Embedding, Passage, Question


def embed_calls(fake: FakeOllama) -> list[dict]:
    return [kw for name, kw in fake.calls if name == "embed"]


def stored(session, model: str) -> int:
    return session.scalar(select(func.count()).select_from(Embedding).where(Embedding.model == canonical(model)))


def test_embed_corpus_embeds_fixture_in_batches_then_nothing(session):
    fake = FakeOllama()
    assert embed_corpus(session, fake, "fake") == 223
    assert [len(kw["input"]) for kw in embed_calls(fake)] == [64, 64, 64, 31]
    assert stored(session, "fake") == 223
    assert embed_corpus(session, fake, "fake") == 0
    assert len(embed_calls(fake)) == 4


def test_missing_count_drops_to_zero_once_embedded(session):
    assert missing_count(session, "fake") == 223
    embed_corpus(session, FakeOllama(), "fake")
    assert missing_count(session, "fake") == 0
    assert missing_count(session, "other") == 223


def test_embed_corpus_resumes_after_interrupt(session, monkeypatch):
    fake = FakeOllama()
    real, n = fake.embed, 0

    def flaky(**kw):
        nonlocal n
        n += 1
        if n == 2:
            raise KeyboardInterrupt
        return real(**kw)

    monkeypatch.setattr(fake, "embed", flaky)
    with pytest.raises(KeyboardInterrupt):
        embed_corpus(session, fake, "fake")
    assert stored(session, "fake") == 64
    monkeypatch.undo()
    assert embed_corpus(session, fake, "fake") == 159
    assert stored(session, "fake") == 223


def test_short_embed_response_stores_nothing(session, monkeypatch):
    fake = FakeOllama()
    real = fake.embed

    def short(**kw):
        r = real(**kw)
        r.embeddings = r.embeddings[:-1]
        return r

    monkeypatch.setattr(fake, "embed", short)
    with pytest.raises(ValueError):
        embed_corpus(session, fake, "fake")
    assert stored(session, "fake") == 0


def test_tagged_and_untagged_names_share_rows(session):
    fake = FakeOllama()
    assert embed_corpus(session, fake, "fake") == 223
    assert embed_corpus(session, fake, "fake:latest") == 0


def test_search_ranks_relevant_passage_first(session):
    fake = FakeOllama()
    embed_corpus(session, fake, "fake")
    q = session.get(Question, 2565).question
    vec, _ = embed_query(fake, "fake", q)
    hits = search(session, "fake", vec, 5)
    assert len(hits) == 5
    assert hits[0].passage_id == 26902850
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_ties_ordered_by_passage_id(session):
    top3 = session.scalars(select(Passage.id).order_by(Passage.id.desc()).limit(3)).all()
    session.add_all([Embedding(model="tie:latest", passage_id=p, embedding=[1.0, 0.0]) for p in top3])
    session.flush()
    hits = search(session, "tie", [1.0, 0.0], 10)
    assert [h.passage_id for h in hits] == sorted(top3)
    assert all(h.score == pytest.approx(1.0) for h in hits)


def test_models_of_different_sizes_coexist(session):
    embed_corpus(session, FakeOllama(dim=256), "fake-a")
    embed_corpus(session, FakeOllama(dim=64), "fake-b")
    fixture_ids = set(session.scalars(select(Passage.id)))
    for model, dim in (("fake-a", 256), ("fake-b", 64)):
        vec, _ = embed_query(FakeOllama(dim=dim), model, "glioma fatigue armodafinil")
        hits = search(session, model, vec, 5)
        assert len(hits) == 5
        assert {h.passage_id for h in hits} <= fixture_ids


def test_search_unknown_model_is_empty(session):
    assert search(session, "absent", [1.0, 0.0], 5) == []


def test_nomic_document_prefix_reaches_client(session):
    fake = FakeOllama()
    embed_corpus(session, fake, "nomic-embed-text")
    calls = embed_calls(fake)
    assert calls
    assert all(kw["model"] == "nomic-embed-text:latest" for kw in calls)
    assert all(t.startswith("search_document: ") for kw in calls for t in kw["input"])


def test_on_batch_called_after_each_commit(session):
    seen = []
    embed_corpus(session, FakeOllama(), "fake", on_batch=lambda d: seen.append((d, stored(session, "fake"))))
    assert seen == [(64, 64), (128, 128), (192, 192), (223, 223)]
