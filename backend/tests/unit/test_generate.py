import tomllib

import pytest

from rag_eval import pipeline
from rag_eval.pipeline import PROMPTS_DIR, RunConfig, prompt_versions, render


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


def test_prompt_versions_sort_numerically(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "PROMPTS_DIR", tmp_path)
    for v in ("v1", "v10", "v2"):
        (tmp_path / f"{v}.toml").touch()
    assert prompt_versions() == ["v1", "v2", "v10"]
