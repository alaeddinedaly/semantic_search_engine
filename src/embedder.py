from openai import OpenAI

client = OpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio"
    )

def embed_texts(texts: list[str]) -> list[list[float]]:
        
        if not texts:
            return []
        
        response = client.embeddings.create(
            input=texts, 
            model="text-embedding-nomic-embed-text-v1.5"
        )
        
        
        return [
            item.embedding
            for item in sorted(response.data, key=lambda item: item.index)
        ]
