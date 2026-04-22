from openai import OpenAI

LLM_PROVIDERS = {
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models"  : [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "gemma2-9b-it",
            "mixtral-8x7b-32768"
        ]
    },
    "Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models"  : [
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-1.5-pro"
        ]
    }
}

def generate_answer(query: str, retrieved_chunks: list, api_key: str, provider: str, model: str):
    base_url = LLM_PROVIDERS[provider]["base_url"]
    client   = OpenAI(api_key=api_key, base_url=base_url)
    context  = "\n\n".join([
        f"[Page {r['page_number']}]: {r['content']}"
        for r in retrieved_chunks
    ])
    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {query}

Answer:"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content
