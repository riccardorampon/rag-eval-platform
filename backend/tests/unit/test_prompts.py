"""Released RAG prompt versions are frozen: a new wording is a new file, never an edit."""

import hashlib
import tomllib

from rag_eval.pipeline import PROMPTS_DIR, render

RELEASED = {"v1": "9fbae6c9bed135fff2e6c7df3f762c2688c994dcdb833535c6ae8c49bbe9098a"}


def test_released_prompts_are_frozen():
    assert {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in PROMPTS_DIR.glob("*.toml")} == RELEASED


def test_released_prompts_render():
    for v in RELEASED:
        assert tomllib.loads((PROMPTS_DIR / f"{v}.toml").read_text()).keys() == {"system", "passage", "user"}
        messages = render(v, "Q?", ["alpha", "beta"])
        assert [m["role"] for m in messages] == ["system", "user"]
        assert all(s in messages[1]["content"] for s in ("Q?", "alpha", "beta"))
