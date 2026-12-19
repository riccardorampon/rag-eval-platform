"""The system under test: run config, versioned RAG prompts, retrieve and generate stages."""

import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path

from rag_eval import llm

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
    return sorted((p.stem for p in PROMPTS_DIR.glob("*.toml")), key=lambda v: int(v[1:]))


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


def context_overflow(prompt_eval_count: int | None, num_ctx: int) -> bool:
    """Ollama cuts an over-long prompt from the front and reports num_ctx - 1. The one definition: never copy it."""
    return prompt_eval_count is not None and prompt_eval_count >= num_ctx - 1


def generate(client: llm.Client, config: RunConfig, question: str, passages: list[str]) -> Generation:
    """No DB, no warm-up: callers warm up with `warm_up`."""
    messages = render(config.prompt_version, question, passages)
    text, timings = llm.chat(client, config.generator, messages, num_ctx=config.num_ctx, temperature=config.temperature)
    if context_overflow(timings.prompt_eval_count, config.num_ctx):
        log.warning(
            "context overflow: prompt_eval_count %s at num_ctx %d, prompt cut from the front",
            timings.prompt_eval_count,
            config.num_ctx,
        )
    return Generation(messages, text, timings)


def warm_up(client: llm.Client, config: RunConfig) -> None:
    """Load both models; the chat warm-up uses the same num_ctx as `generate` (a different one reloads the model)."""
    llm.warm_up_embedding(client, config.embedding_model)
    llm.warm_up_chat(client, config.generator, config.num_ctx)
