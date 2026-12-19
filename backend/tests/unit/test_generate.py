import logging
import re
import sys
import tomllib
from dataclasses import replace

import pytest
from fake_ollama import FakeOllama

from rag_eval import pipeline
from rag_eval.llm import Timings
from rag_eval.pipeline import (
    PROMPTS_DIR,
    RunConfig,
    context_overflow,
    generate,
    main,
    prompt_versions,
    render,
    warm_up,
)

CONFIG = RunConfig("bge-m3", 5, "qwen3.5:4b", "v1", 4096)


def words(s: str) -> int:
    return len(re.findall(r"\w+", s))


def test_run_config_canonicalizes_models():
    c = RunConfig("bge-m3", 5, "qwen3.5:4b", "v1", 4096)
    assert (c.embedding_model, c.generator, c.temperature) == ("bge-m3:latest", "qwen3.5:4b", 0.0)


def test_render_v1():
    m1 = render("v1", "Is A B?", ["first p", "second p"])
    m2 = render("v1", "Other?", ["x"])
    assert [m["role"] for m in m1] == ["system", "user"]
    assert m1[0]["content"] == tomllib.loads((PROMPTS_DIR / "v1.toml").read_text())["system"] == m2[0]["content"]
    u = m1[1]["content"]
    assert u.index("[1] first p") < u.index("[2] second p") < u.index("Is A B?")


def test_render_keeps_braces():
    u = render("v1", "Is {x} } here?", ["a {rank} } b"])[1]["content"]
    assert "Is {x} } here?" in u
    assert "a {rank} } b" in u


@pytest.mark.parametrize("version", ["v999", "../x"])
def test_render_rejects_unknown_version(version):
    with pytest.raises(ValueError):
        render(version, "Q?", ["p"])


def test_prompt_versions_sort_numerically_and_skip_non_versions(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "PROMPTS_DIR", tmp_path)
    for v in ("v1", "v10", "v2", "v2-draft", "draft", "v"):
        (tmp_path / f"{v}.toml").touch()
    assert prompt_versions() == ["v1", "v2", "v10"]


def test_generate_sends_rendered_prompt_with_config_options():
    fake = FakeOllama()
    g = generate(fake, CONFIG, "Q?", ["p one", "p two"])
    [(name, kw)] = fake.calls
    assert name == "chat"
    assert kw["model"] == "qwen3.5:4b"
    assert kw["messages"] == render("v1", "Q?", ["p one", "p two"]) == g.messages
    assert kw["options"] == {"num_ctx": 4096, "temperature": 0.0}
    assert g.answer == "fake answer"
    assert g.timings.prompt_eval_count == sum(words(m["content"]) for m in g.messages)
    assert g.timings.eval_count == 2


@pytest.mark.parametrize(
    ("prompt", "answer", "expected"),
    [
        (None, None, False),  # Ollama reported no counts
        (4094, 0, False),
        (4095, 0, True),  # prompt cut from the front: Ollama reports num_ctx - 1
        (4095, None, True),
        (4000, 50, False),
        (4000, 200, True),  # prompt fits, answer runs past the window
    ],
)
def test_context_overflow_threshold(prompt, answer, expected):
    t = Timings(1.0, None, None, None, prompt, None, answer)
    assert context_overflow(t, 4096) is expected


def test_generate_warns_on_overflow(caplog):
    fake = FakeOllama()
    with caplog.at_level(logging.WARNING, logger="rag_eval.pipeline"):
        g = generate(fake, replace(CONFIG, num_ctx=10), "Q?", ["p"])
    [rec] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "10" in rec.getMessage() and str(g.timings.prompt_eval_count) in rec.getMessage()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="rag_eval.pipeline"):
        generate(fake, CONFIG, "Q?", ["p"])
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_warm_up_matches_timed_call():
    fake = FakeOllama()
    warm_up(fake, CONFIG)
    generate(fake, CONFIG, "Q?", ["p"])
    calls = [kw for _, kw in fake.calls]
    assert [name for name, _ in fake.calls] == ["embed", "chat", "chat"]
    assert (calls[0]["model"], calls[0]["input"]) == ("bge-m3:latest", [])
    assert (calls[1]["model"], calls[1]["messages"]) == ("qwen3.5:4b", [])
    assert calls[1]["options"]["num_ctx"] == calls[2]["options"]["num_ctx"] == 4096


@pytest.mark.parametrize("bad", [["--k", "0"], ["--k", "-1"], ["--num-ctx", "0"], ["--prompt", "v999"]])
def test_cli_rejects_bad_args(monkeypatch, bad):
    args = ["2565", "--embed", "bge-m3", "--k", "5", "--gen", "qwen3.5:4b", "--prompt", "v1", *bad]
    monkeypatch.setattr(sys, "argv", ["pipeline", *args])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
