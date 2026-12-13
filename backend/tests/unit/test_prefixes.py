from fake_ollama import FakeOllama, fake_vector

from rag_eval.embeddings import canonical, embed_query, prefixes


def test_fake_vector_is_deterministic():
    assert fake_vector("glioma fatigue armodafinil", 64) == fake_vector("glioma fatigue armodafinil", 64)
    assert len(fake_vector("glioma", 64)) == 64


def test_fake_vector_ignores_short_words():
    assert fake_vector("the cat sat", 64) == fake_vector("", 64)
    assert fake_vector("glioma the", 64) == fake_vector("glioma", 64)


def test_fake_vector_never_all_zeros():
    assert fake_vector("", 8) == [1.0] + [0.0] * 7
    assert any(fake_vector("a b c", 8))
    assert any(fake_vector("glioma deficiency", 8))  # two words cancel out in one slot


def test_canonical():
    assert canonical("bge-m3") == "bge-m3:latest"
    assert canonical("qwen3.5:4b") == "qwen3.5:4b"


def test_prefixes():
    nomic = ("search_query: ", "search_document: ")
    assert prefixes("nomic-embed-text") == prefixes("nomic-embed-text:v1.5") == nomic
    assert prefixes("bge-m3") == prefixes("unknown:7b") == ("", "")


def test_embed_query_sends_prefixed_text():
    fake = FakeOllama()
    vec, _ = embed_query(fake, "nomic-embed-text", "q")
    kw = fake.calls[-1][1]
    assert kw["model"] == "nomic-embed-text:latest" and kw["input"] == ["search_query: q"]
    assert vec == fake_vector("search_query: q", 256)

    embed_query(fake, "bge-m3", "q")
    kw = fake.calls[-1][1]
    assert kw["model"] == "bge-m3:latest" and kw["input"] == ["q"]
