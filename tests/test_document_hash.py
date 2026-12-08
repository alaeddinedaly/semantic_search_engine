from src.indexer import hash_document


def test_same_content_produces_same_hash():
    assert hash_document("Hello world") == hash_document("Hello world")


def test_different_content_produces_different_hash():
    assert hash_document("Hello world") != hash_document("Hello Python")


def test_hash_supports_unicode():
    assert hash_document("Bonjour été 🌍") == hash_document("Bonjour été 🌍")