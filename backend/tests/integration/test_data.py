import pytest
from conftest import load_fixture
from sqlalchemy import func, select

from rag_eval.data import create_subset, load
from rag_eval.models import Passage, Question, Subset, SubsetQuestion


def q(id: int, rel: list[int]) -> dict:
    return {"id": id, "question": f"q{id}", "answer": "a", "relevant_passage_ids": rel}


def test_load_inserts_and_is_idempotent(session):
    rows = [q(9_000_000_001, [9_000_000_101])], [{"id": 9_000_000_101, "passage": "x"}]
    load(session, *rows)
    load(session, *rows)
    assert session.get(Question, 9_000_000_001).relevant_passage_ids == [9_000_000_101]
    assert session.get(Passage, 9_000_000_101).text == "x"


def test_load_rejects_unknown_relevant_passage_and_writes_nothing(session):
    with pytest.raises(ValueError, match=r"^1 relevant passage"), session.begin_nested():
        load(session, [q(9_000_000_002, [9_999_999_999])], [{"id": 9_000_000_102, "passage": "y"}])
    assert session.get(Question, 9_000_000_002) is None
    assert session.get(Passage, 9_000_000_102) is None


def test_create_subset_same_ids_noop_different_ids_raise(session):
    load(session, [q(9_000_000_003, []), q(9_000_000_004, [])], [])
    create_subset(session, "t", [9_000_000_004, 9_000_000_003])
    create_subset(session, "t", [9_000_000_004, 9_000_000_003])
    rows = session.scalars(
        select(SubsetQuestion).join(Subset).where(Subset.name == "t").order_by(SubsetQuestion.position)
    ).all()
    assert [r.question_id for r in rows] == [9_000_000_004, 9_000_000_003]
    with pytest.raises(ValueError):
        create_subset(session, "t", [9_000_000_003, 9_000_000_004])


def test_fixture_loaded(session):
    assert session.scalar(select(func.count()).select_from(Question)) == 10
    assert 200 < session.scalar(select(func.count()).select_from(Passage)) <= 250
    ids = session.scalars(
        select(SubsetQuestion.question_id)
        .join(Subset)
        .where(Subset.name == "fixture")
        .order_by(SubsetQuestion.position)
    ).all()
    assert len(ids) == 10 and ids == sorted(ids)


def test_reloading_fixture_is_noop(session):
    before = session.scalar(select(func.count()).select_from(Passage))
    load_fixture(session)
    assert session.scalar(select(func.count()).select_from(Passage)) == before
