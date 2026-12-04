from pathlib import Path


def load_document(file_path: str) -> str | None: 
    path = Path(file_path)
    
    try :
        return path.read_text(encoding = "utf-8")
    except FileNotFoundError :
        return None