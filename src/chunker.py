def chunk_document(
    text: str,
    chunk_size: int,
    overlap: int
) -> list[str]:
    words = text.split()

    if chunk_size <= 0 :
        raise ValueError("chunk size must be bigger than 0")

    if overlap < 0 :
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size :
        raise ValueError("overlap must be smaller than chunk_size")
    
    step = chunk_size - overlap
    chunk_list = []
    for start in range(0,len(words), step):
        end = start + chunk_size
        chunk = words[start:end]
        chunk_list.append(" ".join(chunk))

    return chunk_list
