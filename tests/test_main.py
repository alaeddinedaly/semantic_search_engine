
from src.main import display_results


def test_display_results_when_empty(capsys):
    display_results([])

    captured = capsys.readouterr()
    assert captured.out == "No results found.\n"


def test_display_results_prints_all_fields(capsys):
    results = [
        {
            "source": "python.txt",
            "chunk_id": 2,
            "score": 0.95678,
            "text": "Python is a programming language."
        }
    ]

    display_results(results)

    captured = capsys.readouterr()

    assert "Source: python.txt" in captured.out
    assert "Chunk ID: 2" in captured.out
    assert "Score: 0.9568" in captured.out
    assert "Text: Python is a programming language." in captured.out
