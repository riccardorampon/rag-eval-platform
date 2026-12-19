from dataclasses import asdict, replace

import pytest
from fake_ollama import FakeOllama
from sqlalchemy import exists, select
from sqlalchemy.exc import IntegrityError, StatementError

from rag_eval.data import create_subset
from rag_eval.embeddings import embed_corpus, embed_query, search
from rag_eval.llm import Timings
from rag_eval.models import Passage, Question, Run, RunResult, Subset, SubsetQuestion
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


def subset_id(session, name: str) -> int:
    sid = session.scalar(select(Subset.id).where(Subset.name == name))
    assert sid is not None
    return sid


def add_run(session, name: str = "fixture") -> Run:
    run = Run(subset_id=subset_id(session, name), **asdict(CONFIG))
    session.add(run)
    session.flush()
    return run


def test_result_row_filled_in_two_stages(session, fake):
    r, g = answer(session, fake, CONFIG, q2565(session))
    run = add_run(session)
    row = RunResult(
        run_id=run.id,
        question_id=2565,
        passage_ids=[h.passage_id for h in r.hits],
        scores=[h.score for h in r.hits],
        embed_timings=r.embed_timings,
        search_ms=r.search_ms,
    )
    session.add(row)
    session.flush()  # passes the all-or-none check only if None became SQL NULL
    row.messages, row.answer, row.gen_timings = g.messages, g.answer, g.timings
    session.flush()
    session.expire_all()
    row = session.get(RunResult, (run.id, 2565))
    assert row is not None
    assert row.gen_timings == g.timings
    assert row.embed_timings == r.embed_timings
    assert r.embed_timings.eval_ms is None  # None fields survive the round trip
    assert row.messages == g.messages
    assert row.passage_ids == [h.passage_id for h in r.hits]
    assert row.scores == [h.score for h in r.hits]


TIMINGS = Timings(1.0, None, None, None, None, None, None)


def result(run: Run, question_id: int, **kw) -> RunResult:
    base = {"passage_ids": [1], "scores": [0.5], "embed_timings": TIMINGS, "search_ms": 1.0}
    return RunResult(run_id=run.id, question_id=question_id, **(base | kw))


def generated(run: Run, question_id: int, answer: str = "a") -> RunResult:
    return result(run, question_id, messages=[{"role": "user", "content": "q"}], answer=answer, gen_timings=TIMINGS)


def test_arrays_of_different_length_rejected(session):
    session.add(result(add_run(session), 2565, passage_ids=[1, 2], scores=[0.5]))
    with pytest.raises(IntegrityError):
        session.flush()


def test_partial_generation_rejected(session):
    session.add(result(add_run(session), 2565, answer="x", messages=[{"role": "user", "content": "q"}]))
    with pytest.raises(IntegrityError):
        session.flush()


def test_timings_column_rejects_a_plain_dict(session):
    session.add(result(add_run(session), 2565, embed_timings={}))
    with pytest.raises(StatementError, match="dataclass"):
        session.flush()


def test_resume_queries(session):
    ids = [4388, 3830, 3581, 2744]  # positions differ from ID order
    create_subset(session, "resume", ids)
    run, other = add_run(session, "resume"), add_run(session, "resume")
    # Run A: 4388 generated (empty answer), 3830 and 2744 retrieved only, 3581 untouched.
    session.add_all([generated(run, 4388, answer=""), result(run, 3830), result(run, 2744)])
    # The other run: 4388 retrieved only (A generated it), the rest generated. None of it may leak into A's queries.
    session.add_all([result(other, 4388)] + [generated(other, i) for i in ids[1:]])
    session.flush()

    # Copies of B4's resume queries, written before B4 exists. When B4 lands, test its functions instead.
    to_retrieve = (
        select(SubsetQuestion.question_id)
        .where(
            SubsetQuestion.subset_id == run.subset_id,
            ~exists().where(RunResult.run_id == run.id, RunResult.question_id == SubsetQuestion.question_id),
        )
        .order_by(SubsetQuestion.position)
    )
    to_generate = (
        select(RunResult.question_id)
        .join(
            SubsetQuestion,
            (SubsetQuestion.subset_id == run.subset_id) & (SubsetQuestion.question_id == RunResult.question_id),
        )
        .where(RunResult.run_id == run.id, RunResult.answer.is_(None))
        .order_by(SubsetQuestion.position)
    )
    assert list(session.scalars(to_retrieve)) == [3581]
    assert list(session.scalars(to_generate)) == [3830, 2744]  # position order, not ID order
