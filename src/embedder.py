from openai import OpenAI

client = OpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio"
    )

def embed_text(text: str) -> list[float]:
    
        response = client.embeddings.create(
            input=[text], 
            model="text-embedding-nomic-embed-text-v1.5"
        )
        return response.data[0].embedding


embedding = embed_text("Python is fun")
print(len(embedding))
print(type(embedding[0]))