"""Released RAG prompt versions are frozen: a new wording is a new file, never an edit.

The pin is on what `render` sends, not on the file: it also catches a change in the code that assembles the messages
(passage separator, rank numbering, roles). When it fails, `test_render_v1` in test_generate.py says what changed.
"""

import hashlib
import json
import tomllib

from rag_eval.pipeline import PROMPTS_DIR, prompt_versions, render

SAMPLE = ("Q {x}?", ["alpha }", "beta"])  # 2 passages: covers the separator; braces: covers str.format safety
RELEASED = {"v1": "472e3c072d29149fd9d53dc0bbb4910c6ba34c61bf19d5434f80e6ae369fd2ea"}


def rendered_sha(version: str) -> str:
    return hashlib.sha256(json.dumps(render(version, *SAMPLE), sort_keys=True).encode()).hexdigest()


def test_released_prompts_are_frozen():
    assert {v: rendered_sha(v) for v in prompt_versions()} == RELEASED


def test_released_prompts_render():
    for v in RELEASED:
        assert tomllib.loads((PROMPTS_DIR / f"{v}.toml").read_text()).keys() == {"system", "passage", "user"}
        messages = render(v, "Q?", ["alpha", "beta"])
        assert [m["role"] for m in messages] == ["system", "user"]
        assert all(s in messages[1]["content"] for s in ("Q?", "alpha", "beta"))
