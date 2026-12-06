from unittest.mock import Mock
from src import embedder


def test_embed_texts_returns_all_embeddings_in_input_order(monkeypatch):
    first_embedding = [0.1, 0.2, 0.3]
    second_embedding = [0.4, 0.5, 0.6]

    mock_response = Mock()
    mock_response.data = [
        Mock(index=1, embedding=second_embedding),
        Mock(index=0, embedding=first_embedding)
    ]

    mock_create = Mock(return_value=mock_response)

    monkeypatch.setattr(
        embedder.client.embeddings,
        "create",
        mock_create
    )

    texts = ["Python is fun", "AI is fascinating"]

    result = embedder.embed_texts(texts)

    assert result == [first_embedding, second_embedding]

    mock_create.assert_called_once_with(
        input=texts,
        model="text-embedding-nomic-embed-text-v1.5"
    )

def test_embed_texts_returns_empty_list_for_empty_input(monkeypatch):
    mock_create = Mock()

    monkeypatch.setattr(
        embedder.client.embeddings,
        "create",
        mock_create
    )

    result = embedder.embed_texts([])

    assert result == []
    mock_create.assert_not_called()