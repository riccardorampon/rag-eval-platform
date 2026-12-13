from fake_ollama import fake_vector


def test_fake_vector_is_deterministic():
    assert fake_vector("glioma fatigue armodafinil", 64) == fake_vector("glioma fatigue armodafinil", 64)
    assert len(fake_vector("glioma", 64)) == 64


def test_fake_vector_ignores_short_words():
    assert fake_vector("the cat sat", 64) == fake_vector("", 64)
    assert fake_vector("glioma the", 64) == fake_vector("glioma", 64)


def test_fake_vector_never_all_zeros():
    assert fake_vector("", 8) == [1.0] + [0.0] * 7
    assert any(fake_vector("a b c", 8))
