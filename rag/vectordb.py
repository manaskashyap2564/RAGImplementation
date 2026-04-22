import chromadb

def store_in_vectordb(chunks_with_embeddings: list, collection_name: str = "rag_collection"):
    client = chromadb.PersistentClient(path="./chroma_db")
    try:
        client.delete_collection(collection_name)
    except:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    ids        = [c["chunk_id"]                        for c in chunks_with_embeddings]
    documents  = [c["content"]                         for c in chunks_with_embeddings]
    embeddings = [c["embedding"].tolist()               for c in chunks_with_embeddings]
    metadatas  = [{"page_number": c["page_number"]}    for c in chunks_with_embeddings]
    collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    print(f"✅ Stored {collection.count()} chunks in VectorDB")
    return collection

def retrieve(query: str, collection, model, top_k: int = 3):
    query_embedding = model.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    retrieved = []
    for i in range(len(results["documents"][0])):
        retrieved.append({
            "content"    : results["documents"][0][i],
            "page_number": results["metadatas"][0][i]["page_number"],
            "distance"   : results["distances"][0][i]
        })
    return retrieved
