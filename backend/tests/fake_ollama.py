"""Deterministic stand-in for `ollama.Client`: lexical vectors, fixed durations, every call recorded."""

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from ollama import ChatResponse, EmbedResponse, ListResponse, Message

MS = 1_000_000  # ns


def _words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def fake_vector(text: str, dim: int) -> list[float]:
    """Hashed bag of words (>= 5 letters), +-1 per word. blake2b, never hash(): that one is salted per process."""
    v = [0.0] * dim
    for w in (w for w in re.findall(r"\w+", text.lower()) if len(w) >= 5):
        h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "big")
        v[h % dim] += 1.0 if (h >> 32) & 1 else -1.0
    if not any(v):
        v[0] = 1.0  # never a zero vector (no words, or words cancelling out): cosine stays defined
    return v


class FakeOllama:
    def __init__(self, dim: int = 256, reply: str = "fake answer", models: list[str] | None = None):
        self.dim = dim
        self.reply = reply
        self.models = models if models is not None else ["bge-m3:latest", "nomic-embed-text:latest", "llama3.2:latest"]
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def embed(
        self,
        model: str = "",
        input: str | Sequence[str] = "",
        truncate: bool | None = None,
        options: Mapping[str, Any] | None = None,
        keep_alive: float | str | None = None,
        dimensions: int | None = None,
    ) -> EmbedResponse:
        self.calls.append(("embed", _args(locals())))
        texts = [input] if isinstance(input, str) else list(input)
        words = sum(_words(t) for t in texts)
        return EmbedResponse(
            model=model,
            embeddings=[fake_vector(t, self.dim) for t in texts],
            load_duration=MS,
            total_duration=MS + MS * words,
            prompt_eval_count=words,
        )

    def chat(
        self,
        model: str = "",
        messages: Sequence[Mapping[str, Any] | Message] | None = None,
        *,
        tools: Sequence[Mapping[str, Any] | Callable] | None = None,
        stream: Literal[False] = False,
        think: bool | str | None = None,
        logprobs: bool | None = None,
        top_logprobs: int | None = None,
        format: Any = None,
        options: Mapping[str, Any] | None = None,
        keep_alive: float | str | None = None,
    ) -> ChatResponse:
        self.calls.append(("chat", _args(locals())))
        if not messages:
            return ChatResponse(
                model=model,
                message=Message(role="assistant", content=""),
                done=True,
                done_reason="load",
                load_duration=MS,
                total_duration=MS,
            )
        prompt = sum(_words(m["content"] or "") for m in messages)
        out = _words(self.reply)
        return ChatResponse(
            model=model,
            message=Message(role="assistant", content=self.reply),
            done=True,
            done_reason="stop",
            load_duration=MS,
            prompt_eval_count=prompt,
            prompt_eval_duration=MS * prompt,
            eval_count=out,
            eval_duration=2 * MS * out,
            total_duration=MS + MS * prompt + 2 * MS * out,
        )

    # Last: a method named `list` shadows the builtin in later class-scope annotations.
    def list(self) -> ListResponse:
        self.calls.append(("list", {}))
        return ListResponse(models=[ListResponse.Model(model=m) for m in self.models])


def _args(frame_locals: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in frame_locals.items() if k != "self"}
