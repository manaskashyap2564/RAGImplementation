from sentence_transformers import SentenceTransformer

EMBEDDING_MODELS = {
    "all-MiniLM-L6-v2"        : "Fast & Light (Recommended)",
    "all-mpnet-base-v2"        : "High Accuracy (Slow)",
    "paraphrase-MiniLM-L6-v2"  : "Paraphrase Optimized"
}

def get_embedding_model(model_name: str):
    print(f"⏳ Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)

def create_embeddings(chunks: list, model):
    texts      = [chunk["content"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i]
    print(f"✅ Embeddings created: {len(chunks)} chunks")
    return chunks
