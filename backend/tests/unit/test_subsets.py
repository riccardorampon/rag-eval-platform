from rag_eval.data import make_fixture, standard_subsets

IDS = list(range(1000, 1707))  # 707 ids, dataset order


def test_standard_subsets_sizes_and_nesting():
    s = standard_subsets(IDS)
    assert s["test-all"] == IDS
    assert len(s["dev-100"]) == 100 == len(set(s["dev-100"]))
    assert s["dev-20"] == s["dev-100"][:20]
    assert set(s["dev-100"]) <= set(IDS)


def test_standard_subsets_pinned():
    # Golden values: catches a change in random.sample across Python versions, which would
    # silently rebuild dev-100 with other questions after a db:reset.
    assert standard_subsets(IDS)["dev-20"][:5] == [1654, 1114, 1025, 1281, 1250]


def test_make_fixture():
    passages = [{"id": i, "passage": f"p{i}"} for i in range(500)]
    questions = [  # 30 questions; every 3rd has 6 relevant, the rest 1-5
        {
            "id": 100 + q,
            "question": f"q{q}",
            "answer": "a",
            "relevant_passage_ids": list(range(q * 6, q * 6 + (6 if q % 3 == 0 else q % 5 + 1))),
        }
        for q in range(30)
    ]
    fq, fp = make_fixture(questions, passages)
    assert len(fq) == 10 and all(len(q["relevant_passage_ids"]) <= 5 for q in fq)
    relevant = {pid for q in fq for pid in q["relevant_passage_ids"]}
    ids = [p["id"] for p in fp]
    assert relevant <= set(ids) and len(ids) == len(relevant) + 200 == len(set(ids))
    assert ids == sorted(ids) and [q["id"] for q in fq] == sorted(q["id"] for q in fq)
    assert make_fixture(questions, passages) == (fq, fp)
