"""BioASQ data: standard subsets, fixture sampling, loading and import."""

import argparse
import json
import random
from pathlib import Path

from sqlalchemy import func, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from rag_eval.models import Passage, Question, Subset, SubsetQuestion

DATASET = "enelpol/rag-mini-bioasq"
REVISION = "8a845907dc1cff31d42fa6f7bb9c6eef5f3ae6f6"  # HF commit, 2024-06-27: keeps subsets reproducible
FIXTURE_DIR = Path(__file__).parents[2] / "tests/fixtures/bioasq"


def standard_subsets(question_ids: list[int]) -> dict[str, list[int]]:
    dev_100 = random.Random(42).sample(question_ids, 100)
    return {"dev-20": dev_100[:20], "dev-100": dev_100, "test-all": list(question_ids)}


def make_fixture(questions: list[dict], passages: list[dict]) -> tuple[list[dict], list[dict]]:
    """10 questions with <= 5 relevant passages, their relevant passages + 200 distractors; rows sorted by id."""
    rng = random.Random(0)
    fq = rng.sample([q for q in questions if len(q["relevant_passage_ids"]) <= 5], 10)
    relevant = {pid for q in fq for pid in q["relevant_passage_ids"]}
    distractors = set(rng.sample(sorted(p["id"] for p in passages if p["id"] not in relevant), 200))
    fp = [p for p in passages if p["id"] in relevant or p["id"] in distractors]
    return sorted(fq, key=lambda q: q["id"]), sorted(fp, key=lambda p: p["id"])


def load(session: Session, questions: list[dict], passages: list[dict]) -> None:
    """Insert dataset-shaped rows (existing IDs are skipped); abort if any relevant passage ID is missing."""
    try:
        if passages:
            session.execute(
                postgresql.insert(Passage).on_conflict_do_nothing(index_elements=["id"]),
                [{"id": p["id"], "text": p["passage"]} for p in passages],
            )
        if questions:
            session.execute(
                postgresql.insert(Question).on_conflict_do_nothing(index_elements=["id"]),
                [{k: q[k] for k in ("id", "question", "answer", "relevant_passage_ids")} for q in questions],
            )
        count, examples = session.execute(
            text(
                "SELECT count(DISTINCT r.id), (array_agg(DISTINCT r.id))[1:5] "
                "FROM questions q CROSS JOIN LATERAL unnest(q.relevant_passage_ids) AS r(id) "
                "WHERE NOT EXISTS (SELECT 1 FROM passages p WHERE p.id = r.id)"
            )
        ).one()
        if count:
            raise ValueError(f"{count} relevant passage ID(s) not in passages, e.g. {examples}")
        session.commit()
    except Exception:
        session.rollback()
        raise


def create_subset(session: Session, name: str, question_ids: list[int]) -> None:
    """Create a named, ordered subset. Same name and IDs: no-op. Same name, other IDs: ValueError."""
    try:
        subset_id = session.scalar(select(Subset.id).where(Subset.name == name))
        if subset_id is not None:
            existing = session.scalars(
                select(SubsetQuestion.question_id)
                .where(SubsetQuestion.subset_id == subset_id)
                .order_by(SubsetQuestion.position)
            ).all()
            if list(existing) != list(question_ids):
                raise ValueError(f"subset {name!r} exists with different questions; subsets are immutable")
            return
        subset = Subset(name=name)
        session.add(subset)
        session.flush()
        session.add_all(
            SubsetQuestion(subset_id=subset.id, position=i, question_id=qid) for i, qid in enumerate(question_ids)
        )
        session.commit()
    except Exception:
        session.rollback()
        raise


def fetch_bioasq() -> tuple[list[dict], list[dict]]:
    """(questions, passages) of the test split, in dataset order, with dataset field names."""
    from datasets import Dataset, load_dataset  # slow import; unit tests import this module

    def rows(config: str) -> list[dict]:
        ds = load_dataset(DATASET, config, split="test", revision=REVISION)
        assert isinstance(ds, Dataset)
        return ds.to_list()

    return rows("question-answer-passages"), rows("text-corpus")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_fixture(session: Session) -> None:
    questions = _read_jsonl(FIXTURE_DIR / "questions.jsonl")
    load(session, questions, _read_jsonl(FIXTURE_DIR / "passages.jsonl"))
    create_subset(session, "fixture", sorted(q["id"] for q in questions))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_eval.data")
    parser.add_argument("command", choices=["import", "fixture"], help="import into DATABASE_URL, or write the fixture")
    args = parser.parse_args()
    questions, passages = fetch_bioasq()

    if args.command == "fixture":
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        for name, rows in zip(("questions", "passages"), make_fixture(questions, passages), strict=True):
            lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            (FIXTURE_DIR / f"{name}.jsonl").write_text(lines, encoding="utf-8")
        return

    from rag_eval.db import engine

    with Session(engine) as session:
        load(session, questions, passages)
        for name, ids in standard_subsets([q["id"] for q in questions]).items():
            create_subset(session, name, ids)
        print(f"questions: {session.scalar(select(func.count()).select_from(Question))}")
        print(f"passages: {session.scalar(select(func.count()).select_from(Passage))}")
        sizes = session.execute(
            select(Subset.name, func.count()).join(SubsetQuestion).group_by(Subset.name).order_by(Subset.name)
        )
        for name, size in sizes:
            print(f"subset {name}: {size}")


if __name__ == "__main__":
    main()
