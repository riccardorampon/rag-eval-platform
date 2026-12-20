"""Thin wrapper over the official `ollama` client. The client is always a parameter; only entry points `connect()`."""

import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import ollama

KEEP_ALIVE = "30m"  # sent on every call; every call resets the timer


class Client(Protocol):
    """What we use of `ollama.Client`; satisfied by it and by the tests' FakeOllama."""

    def embed(self, *, model: str, input: Sequence[str], keep_alive: str) -> ollama.EmbedResponse: ...

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        think: bool | None = None,
        stream: Literal[False] = False,
        options: Mapping[str, Any] | None = None,
        keep_alive: str,
    ) -> ollama.ChatResponse: ...

    def show(self, model: str) -> ollama.ShowResponse: ...

    def list(self) -> ollama.ListResponse: ...


@dataclass(frozen=True)
class Timings:
    wall_ms: float  # time.perf_counter() around the client call
    total_ms: float | None
    load_ms: float | None
    prompt_eval_ms: float | None  # chat only
    prompt_eval_count: int | None  # B3: detects a prompt silently cut at num_ctx
    eval_ms: float | None  # chat only
    eval_count: int | None


def _ms(ns: int | None) -> float | None:
    return None if ns is None else ns / 1e6


def _timings(r: ollama.EmbedResponse | ollama.ChatResponse, wall_ms: float) -> Timings:
    return Timings(
        wall_ms=wall_ms,
        total_ms=_ms(r.total_duration),
        load_ms=_ms(r.load_duration),
        prompt_eval_ms=_ms(r.prompt_eval_duration),
        prompt_eval_count=r.prompt_eval_count,
        eval_ms=_ms(r.eval_duration),
        eval_count=r.eval_count,
    )


def canonical(model: str) -> str:
    """`bge-m3` -> `bge-m3:latest`, the name Ollama stores and lists. Store and compare model names in this form."""
    return model if ":" in model else f"{model}:latest"


def connect() -> ollama.Client:
    # No timeout by default: a hung Ollama would freeze the worker. 300 s covers a cold load plus a slow CPU batch.
    return ollama.Client(host=os.environ["OLLAMA_URL"], timeout=300)


def embed(client: Client, model: str, texts: list[str]) -> tuple[list[list[float]], Timings]:
    """Never sends num_ctx or truncate: Ollama's defaults for the model apply (long inputs are truncated)."""
    start = time.perf_counter()
    r = client.embed(model=model, input=texts, keep_alive=KEEP_ALIVE)
    wall_ms = (time.perf_counter() - start) * 1000
    return [list(v) for v in r.embeddings], _timings(r, wall_ms)


def chat(
    client: Client, model: str, messages: list[dict[str, str]], *, num_ctx: int, temperature: float
) -> tuple[str, Timings]:
    start = time.perf_counter()
    r = client.chat(
        model=model,
        messages=messages,
        think=False,
        stream=False,
        options={"num_ctx": num_ctx, "temperature": temperature},
        keep_alive=KEEP_ALIVE,
    )
    wall_ms = (time.perf_counter() - start) * 1000
    return r.message.content or "", _timings(r, wall_ms)


def warm_up_embedding(client: Client, model: str) -> None:
    client.embed(model=model, input=[], keep_alive=KEEP_ALIVE)


def warm_up_chat(client: Client, model: str, num_ctx: int) -> None:
    """Load only. Pass the num_ctx of the timed calls that follow: a different one reloads the model."""
    client.chat(model=model, messages=[], options={"num_ctx": num_ctx}, keep_alive=KEEP_ALIVE)


def list_models(client: Client) -> list[str]:
    return [m.model for m in client.list().models if m.model]


def capabilities(client: Client, model: str) -> list[str] | None:
    """What Ollama says `model` can do (`embedding`, `completion`, ...); None when it isn't pulled."""
    try:
        return client.show(model).capabilities or []
    except ollama.ResponseError as e:
        if e.status_code == 404:
            return None
        raise
