"""BioASQ data: standard subsets, fixture sampling, loading and import."""

import random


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
