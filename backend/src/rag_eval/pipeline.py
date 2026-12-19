"""The system under test: run config, versioned RAG prompts, retrieve and generate stages."""

import argparse
import logging
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_eval import embeddings, llm
from rag_eval.embeddings import Hit
from rag_eval.models import Passage, Question

log = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts" / "rag"  # read at call time: tests monkeypatch it


@dataclass(frozen=True)
class RunConfig:
    """Everything that shapes an answer. Field names and order match the `runs` columns."""

    embedding_model: str
    k: int
    generator: str
    prompt_version: str
    num_ctx: int
    temperature: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "embedding_model", llm.canonical(self.embedding_model))
        object.__setattr__(self, "generator", llm.canonical(self.generator))


def prompt_versions() -> list[str]:
    """Stems of the `v<N>.toml` files, by N (`v2` before `v10`). Other files, such as drafts, are not versions."""
    stems = (p.stem for p in PROMPTS_DIR.glob("v*.toml"))
    return sorted((v for v in stems if v[1:].isdecimal()), key=lambda v: int(v[1:]))


def render(version: str, question: str, passages: list[str]) -> list[dict[str, str]]:
    """System message fixed per version (Ollama's prefix cache), passages labelled [1]..[k] in rank order."""
    if version not in prompt_versions():  # also keeps a version string from becoming a path
        raise ValueError(f"unknown prompt version {version!r}; known: {prompt_versions()}")
    p = tomllib.loads((PROMPTS_DIR / f"{version}.toml").read_text(encoding="utf-8"))
    joined = "\n\n".join(p["passage"].format(rank=i, text=t) for i, t in enumerate(passages, 1))
    return [
        {"role": "system", "content": p["system"]},
        {"role": "user", "content": p["user"].format(question=question, passages=joined)},
    ]


@dataclass(frozen=True)
class Generation:
    messages: list[dict[str, str]]  # exactly what llm.chat was given
    answer: str
    timings: llm.Timings


def context_overflow(t: llm.Timings, num_ctx: int) -> bool:
    """The model saw an incomplete context. The one definition: never copy it.

    Either the prompt was cut from the front (Ollama then reports num_ctx - 1 prompt tokens), or prompt + answer ran
    past the window (Ollama drops the start mid-answer and still reports done_reason "stop").
    """
    return (t.prompt_eval_count or 0) + (t.eval_count or 0) >= num_ctx - 1


def generate(client: llm.Client, config: RunConfig, question: str, passages: list[str]) -> Generation:
    """No DB, no warm-up: callers warm up with `warm_up`."""
    messages = render(config.prompt_version, question, passages)
    text, timings = llm.chat(client, config.generator, messages, num_ctx=config.num_ctx, temperature=config.temperature)
    if context_overflow(timings, config.num_ctx):
        log.warning(
            "context overflow: %s prompt + %s answer tokens at num_ctx %d, the model lost the start of its context",
            timings.prompt_eval_count,
            timings.eval_count,
            config.num_ctx,
        )
    return Generation(messages, text, timings)


def warm_up(client: llm.Client, config: RunConfig) -> None:
    """Load both models; the chat warm-up uses the same num_ctx as `generate` (a different one reloads the model)."""
    llm.warm_up_embedding(client, config.embedding_model)
    llm.warm_up_chat(client, config.generator, config.num_ctx)


@dataclass(frozen=True)
class Retrieval:
    hits: list[Hit]  # rank order, from embeddings.search
    texts: list[str]  # texts[i] is the text of hits[i]
    embed_timings: llm.Timings
    search_ms: float


def passage_texts(session: Session, ids: list[int]) -> list[str]:
    """Texts in the order of `ids`; KeyError on an ID with no passage."""
    found = {pid: text for pid, text in session.execute(select(Passage.id, Passage.text).where(Passage.id.in_(ids)))}
    return [found[i] for i in ids]


def retrieve(session: Session, client: llm.Client, config: RunConfig, question: str) -> Retrieval:
    """No warm-up. Raises ValueError when the model has fewer than k embeddings."""
    vector, embed_timings = embeddings.embed_query(client, config.embedding_model, question)
    start = time.perf_counter()
    hits = embeddings.search(session, config.embedding_model, vector, config.k)
    search_ms = (time.perf_counter() - start) * 1000
    if len(hits) < config.k:
        raise ValueError(f"{config.embedding_model}: {len(hits)} hits for k={config.k}; is the corpus embedded?")
    return Retrieval(hits, passage_texts(session, [h.passage_id for h in hits]), embed_timings, search_ms)


def answer(session: Session, client: llm.Client, config: RunConfig, question: str) -> tuple[Retrieval, Generation]:
    """Both stages for one question. No warm-up: call `warm_up` first when timings matter."""
    r = retrieve(session, client, config, question)
    return r, generate(client, config, question, r.texts)


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def _num(x: float | None) -> str:
    return "-" if x is None else f"{x:.0f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m rag_eval.pipeline", description="Answer one question; no DB writes"
    )
    parser.add_argument("question_id", type=int)
    parser.add_argument("--embed", required=True, help="embedding model, e.g. bge-m3")
    parser.add_argument("--k", required=True, type=_positive)
    parser.add_argument("--gen", required=True, help="generator model, e.g. qwen3.5:4b")
    parser.add_argument("--prompt", required=True, choices=prompt_versions(), help="RAG prompt version")
    parser.add_argument("--num-ctx", type=_positive, default=4096)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = RunConfig(args.embed, args.k, args.gen, args.prompt, args.num_ctx)

    from rag_eval.db import engine

    with Session(engine) as session:
        client = llm.connect()
        q = session.get(Question, args.question_id)
        if q is None:
            sys.exit(f"question {args.question_id} not found")
        model = config.embedding_model
        if missing := embeddings.missing_count(session, model):
            sys.exit(f"{model}: {missing} passages not embedded; run task data:embed MODEL={model}")

        warm_up(client, config)
        r, g = answer(session, client, config, q.question)

    relevant = set(q.relevant_passage_ids)
    print(f"Q {q.id}: {q.question}\nReference: {q.answer}\n")
    for rank, h in enumerate(r.hits, 1):
        print(f"{rank:>3}  {h.passage_id:>10}  {h.score:.4f}  {'✓' if h.passage_id in relevant else ''}")
    missed = sorted(relevant - {h.passage_id for h in r.hits})
    print(f"relevant not retrieved: {missed or 'none'}\n\n{g.answer}\n")
    e, t = r.embed_timings, g.timings
    print(
        f"embed {e.wall_ms:.0f} ms | search {r.search_ms:.1f} ms | generate {t.wall_ms:.0f} ms"
        f" (prompt {_num(t.prompt_eval_count)} tok {_num(t.prompt_eval_ms)} ms,"
        f" eval {_num(t.eval_count)} tok {_num(t.eval_ms)} ms)"
        f" | load embed {_num(e.load_ms)} ms, gen {_num(t.load_ms)} ms"
    )
    if context_overflow(t, config.num_ctx):
        print(f"⚠ context overflow ({t.prompt_eval_count} + {t.eval_count} tokens, num_ctx {config.num_ctx})")


if __name__ == "__main__":
    main()
