from unittest.mock import Mock
from src import embedder


def test_embed_text_returns_embedding(monkeypatch):
    expected_embedding = [0.1, 0.2, 0.3]

    mock_response = Mock()
    mock_response.data = [
        Mock(embedding=expected_embedding)
    ]

    mock_create = Mock(return_value=mock_response)

    monkeypatch.setattr(
        embedder.client.embeddings,
        "create",
        mock_create
    )

    result = embedder.embed_text("Python is fun")

    assert result == expected_embedding

    mock_create.assert_called_once_with(
        input=["Python is fun"],
        model="text-embedding-nomic-embed-text-v1.5"
    )