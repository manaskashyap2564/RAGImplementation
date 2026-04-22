from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(cleaned_pages: list, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    all_chunks = []
    for page in cleaned_pages:
        chunks = splitter.split_text(page["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id"   : f"page{page['page_number']}_chunk{i+1}",
                "page_number": page["page_number"],
                "content"    : chunk
            })
    print(f"✅ Total chunks: {len(all_chunks)}")
    return all_chunks
