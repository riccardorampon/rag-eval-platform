from dataclasses import replace

import pytest
from fake_ollama import FakeOllama
from sqlalchemy import select

from rag_eval.embeddings import embed_corpus, embed_query, search
from rag_eval.models import Passage, Question
from rag_eval.pipeline import RunConfig, answer, passage_texts, retrieve

CONFIG = RunConfig("bge-m3", 5, "qwen3.5:4b", "v1", 4096)


@pytest.fixture
def fake(session):
    # Function scope: a wider one would leak embeddings past the savepoint rollback.
    it = FakeOllama()
    embed_corpus(session, it, "bge-m3")
    return FakeOllama()


def q2565(session) -> str:
    q = session.get(Question, 2565)
    assert q is not None
    return q.question


def test_retrieve_matches_search_order(session, fake):
    q = q2565(session)
    r = retrieve(session, fake, CONFIG, q)
    vec, t = embed_query(fake, "bge-m3", q)
    assert r.hits == search(session, "bge-m3", vec, 5)
    assert r.hits[0].passage_id == 26902850
    assert r.texts == [session.get(Passage, h.passage_id).text for h in r.hits]  # type: ignore[union-attr]
    assert replace(r.embed_timings, wall_ms=0) == replace(t, wall_ms=0)
    assert r.search_ms >= 0


def test_retrieve_without_embeddings_raises(session, fake):
    with pytest.raises(ValueError):
        retrieve(session, fake, replace(CONFIG, embedding_model="absent"), q2565(session))


def test_passage_texts_keeps_given_order(session):
    ids = list(session.scalars(select(Passage.id).order_by(Passage.id.desc()).limit(2)))
    assert passage_texts(session, ids) == [session.get(Passage, i).text for i in ids]  # type: ignore[union-attr]
    with pytest.raises(KeyError):
        passage_texts(session, [26902850, -1])


def test_answer_end_to_end(session, fake):
    r, g = answer(session, fake, CONFIG, q2565(session))
    u = g.messages[1]["content"]
    assert u.index(f"[1] {r.texts[0]}") < u.index("[2] ")
    assert g.answer == "fake answer"
