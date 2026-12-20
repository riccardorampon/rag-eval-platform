"""Per-model corpus embedding (resumable) and exact cosine search over the `embeddings` table."""

import argparse
import logging
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import NamedTuple

from sqlalchemy import ColumnElement, exists, func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from rag_eval import llm
from rag_eval.models import Embedding, Passage

log = logging.getLogger(__name__)

BATCH_SIZE = 64
# Text an embedding model expects before each input: (query, document). Check the model card when adding a model.
# Changing an entry, or re-pulling a model under the same tag, makes that model's stored embeddings stale: delete
# them and embed again. Stored rows are keyed by the tagged name only.
PREFIXES = {"nomic-embed-text": ("search_query: ", "search_document: ")}


class Hit(NamedTuple):
    passage_id: int
    score: float  # cosine similarity, 1 - (embedding <=> query)


def prefixes(model: str) -> tuple[str, str]:
    """(query, document) prefixes, looked up by the model name without its tag."""
    return PREFIXES.get(model.rsplit(":", 1)[0], ("", ""))


def _not_embedded(model: str) -> ColumnElement[bool]:
    """Passages with no embedding row for `model` (canonical name)."""
    return ~exists().where(Embedding.model == model, Embedding.passage_id == Passage.id)


def missing_count(session: Session, model: str) -> int:
    """Passages not embedded yet for `model`: 0 means the corpus is fully embedded."""
    model = llm.canonical(model)
    return session.scalar(select(func.count()).select_from(Passage).where(_not_embedded(model))) or 0


def embed_corpus(
    session: Session, client: llm.Client, model: str, on_batch: Callable[[int], None] | None = None
) -> int:
    """Embed every passage that has no row for `model`; return how many this call embedded.

    Commits after each batch (unlike `data.load`, where the caller owns the transaction): the DB is the
    checkpoint, so an interrupted run resumes and a finished model costs one query. Never warms up: not timed.
    `on_batch(done)` runs after each batch is committed, with the count embedded so far by this call.
    """
    model = llm.canonical(model)
    doc_prefix = prefixes(model)[1]
    missing = _not_embedded(model)
    total = missing_count(session, model)
    log.info("%s: %d passages to embed", model, total)
    done, start = 0, time.monotonic()
    while rows := session.execute(
        select(Passage.id, Passage.text).where(missing).order_by(Passage.id).limit(BATCH_SIZE)
    ).all():
        vectors, _ = llm.embed(client, model, [doc_prefix + text for _, text in rows])
        # strict: a short response must fail, never shift passage <-> vector pairs.
        values = [
            {"model": model, "passage_id": pid, "embedding": vec} for (pid, _), vec in zip(rows, vectors, strict=True)
        ]
        session.execute(postgresql.insert(Embedding).values(values).on_conflict_do_nothing())
        session.commit()
        done += len(rows)
        eta = timedelta(seconds=round((time.monotonic() - start) / done * (total - done)))
        log.info("%s: %d/%d embedded, ~%s left", model, done, total, eta)
        if on_batch:
            on_batch(done)
    return done


def embed_query(client: llm.Client, model: str, text: str) -> tuple[list[float], llm.Timings]:
    model = llm.canonical(model)
    vectors, timings = llm.embed(client, model, [prefixes(model)[0] + text])
    return vectors[0], timings


def search(session: Session, model: str, vector: Sequence[float], k: int) -> list[Hit]:
    """Exact cosine search, ties by passage_id. Does not check that `model` is fully embedded."""
    dist = Embedding.embedding.cosine_distance(vector)
    rows = session.execute(
        select(Embedding.passage_id, 1 - dist)
        .where(Embedding.model == llm.canonical(model))
        .order_by(dist, Embedding.passage_id)
        .limit(k)
    )
    return [Hit(*row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_eval.embeddings")
    parser.add_argument("model", help="Ollama embedding model, e.g. bge-m3")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from rag_eval.db import engine

    with Session(engine) as session:
        embed_corpus(session, llm.connect(), args.model)  # Ctrl-C loses at most the current batch
        model = llm.canonical(args.model)
        count = session.scalar(select(func.count()).select_from(Embedding).where(Embedding.model == model))
        print(f"{model}: {count} embeddings stored")


if __name__ == "__main__":
    main()
