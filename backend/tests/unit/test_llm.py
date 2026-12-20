import ollama
import pytest
from fake_ollama import FakeOllama, fake_vector

from rag_eval import llm


def test_chat_sends_fixed_options_and_returns_reply():
    fake = FakeOllama(reply="fake answer")
    reply, t = llm.chat(fake, "m", [{"role": "user", "content": "one two three"}], num_ctx=4096, temperature=0.0)
    assert reply == "fake answer"
    name, kw = fake.calls[-1]
    assert name == "chat"
    assert kw["think"] is False and kw["stream"] is False and kw["keep_alive"] == "30m"
    assert kw["options"] == {"num_ctx": 4096, "temperature": 0.0}
    assert (t.load_ms, t.prompt_eval_ms, t.prompt_eval_count, t.eval_ms, t.eval_count, t.total_ms) == (
        1.0,
        3.0,
        3,
        4.0,
        2,
        8.0,
    )
    assert t.wall_ms >= 0


def test_embed_returns_one_vector_per_text_in_order_and_ms_timings():
    fake = FakeOllama(dim=32)
    vectors, t = llm.embed(fake, "m", ["alpha beta", "gamma"])
    assert vectors == [fake_vector("alpha beta", 32), fake_vector("gamma", 32)]
    assert fake.calls[-1][1]["keep_alive"] == "30m"
    assert (t.total_ms, t.load_ms, t.prompt_eval_count) == (4.0, 1.0, 3)
    assert (t.prompt_eval_ms, t.eval_ms, t.eval_count) == (None, None, None)


def test_warm_up_chat_loads_with_given_num_ctx():
    fake = FakeOllama()
    llm.warm_up_chat(fake, "m", 2048)
    name, kw = fake.calls[-1]
    assert name == "chat"
    assert kw["messages"] == [] and kw["options"] == {"num_ctx": 2048} and kw["keep_alive"] == "30m"


def test_warm_up_embedding_loads_with_empty_input():
    fake = FakeOllama()
    llm.warm_up_embedding(fake, "m")
    name, kw = fake.calls[-1]
    assert name == "embed"
    assert kw["input"] == [] and kw["keep_alive"] == "30m"


def test_list_models_returns_names():
    assert llm.list_models(FakeOllama(models=["a:latest", "b:1"])) == ["a:latest", "b:1"]


def test_canonical():
    assert llm.canonical("bge-m3") == "bge-m3:latest"
    assert llm.canonical("qwen3.5:4b") == "qwen3.5:4b"


def test_capabilities_by_role():
    fake = FakeOllama()
    assert llm.capabilities(fake, "bge-m3:latest") == ["embedding"]
    assert llm.capabilities(fake, "llama3.2:latest") == ["completion"]
    assert llm.capabilities(fake, "absent:latest") is None


def test_capabilities_propagates_other_errors(monkeypatch):
    fake = FakeOllama()

    def boom(model: str):
        raise ollama.ResponseError("boom", status_code=500)

    monkeypatch.setattr(fake, "show", boom)
    with pytest.raises(ollama.ResponseError):
        llm.capabilities(fake, "bge-m3:latest")
