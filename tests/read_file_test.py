
import pytest
from src.document_loader import load_document


def test_load_existing_document(tmp_path):
    file_path = tmp_path / "coffee_guide.txt"
    file_path.write_text("Hello, semantic search!", encoding="utf-8")

    result = load_document(str(file_path))

    assert result == "Hello, semantic search!"


def test_load_empty_document(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    result = load_document(str(file_path))

    assert result == ""


def test_load_missing_document(tmp_path):
    file_path = tmp_path / "missing.txt"

    result = load_document(str(file_path))

    assert result is None


def test_load_document_with_unicode(tmp_path):
    file_path = tmp_path / "unicode.txt"
    file_path.write_text("Bonjour, été! こんにちは", encoding="utf-8")

    result = load_document(str(file_path))

    assert result == "Bonjour, été! こんにちは"
