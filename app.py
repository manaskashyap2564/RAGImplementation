import streamlit as st
import tempfile, os
from rag.loader    import load_pdf, preprocess
from rag.chunker   import chunk_documents
from rag.embedder  import EMBEDDING_MODELS, get_embedding_model, create_embeddings
from rag.vectordb  import store_in_vectordb, retrieve
from rag.generator import LLM_PROVIDERS, generate_answer
from rag.evaluator import evaluate_rag, score_label

st.set_page_config(page_title="RAG App", page_icon="🤖", layout="wide")
st.title("🤖 RAG — Retrieval Augmented Generation")

with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("📂 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    st.subheader("🧠 Embedding Model")
    emb_model_name = st.selectbox(
        "Select Embedding Model",
        options=list(EMBEDDING_MODELS.keys()),
        format_func=lambda x: f"{x} — {EMBEDDING_MODELS[x]}"
    )

    st.subheader("🤖 LLM Provider & Model")
    provider   = st.selectbox("Select Provider", options=list(LLM_PROVIDERS.keys()))
    model_name = st.selectbox("Select Model",    options=LLM_PROVIDERS[provider]["models"])
    api_key    = st.text_input(f"🔑 {provider} API Key", type="password", placeholder=f"Enter your {provider} API key...")

    process_btn = st.button("🚀 Process PDF", use_container_width=True)

if "collection" not in st.session_state: st.session_state.collection = None
if "emb_model"  not in st.session_state: st.session_state.emb_model  = None
if "ready"      not in st.session_state: st.session_state.ready      = False

if process_btn and uploaded_file and api_key:
    with st.spinner("⏳ Processing PDF — please wait..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        pages      = load_pdf(tmp_path)
        cleaned    = preprocess(pages)
        chunks     = chunk_documents(cleaned)
        emb_model  = get_embedding_model(emb_model_name)
        chunks     = create_embeddings(chunks, emb_model)
        collection = store_in_vectordb(chunks)
        st.session_state.collection = collection
        st.session_state.emb_model  = emb_model
        st.session_state.ready      = True
        os.unlink(tmp_path)
    st.sidebar.success(f"✅ {len(chunks)} chunks ready!")

elif process_btn and not api_key:      st.sidebar.error("❌ API Key daalo pehle!")
elif process_btn and not uploaded_file: st.sidebar.error("❌ PDF upload karo pehle!")

if st.session_state.ready:
    st.success("✅ PDF processed! Ab question poocho 👇")
    query = st.text_input("💬 Apna question yahan likho...", placeholder="e.g. What is histogram equalization?")

    if st.button("🔍 Get Answer") and query:
        with st.spinner("🤖 Answer generate ho raha hai..."):
            results = retrieve(query, st.session_state.collection, st.session_state.emb_model)
            answer  = generate_answer(query, results, api_key, provider, model_name)
            scores  = evaluate_rag(query, results, answer, st.session_state.emb_model)

        st.subheader("🤖 Answer")
        st.write(answer)

        st.subheader("📊 Evaluation Scores")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Faithfulness",     f"{scores['faithfulness']:.4f}",      score_label(scores["faithfulness"]))
        with col2:
            st.metric("Answer Relevancy", f"{scores['answer_relevancy']:.4f}",  score_label(scores["answer_relevancy"]))

        with st.expander("📄 Retrieved Chunks dekho"):
            for i, r in enumerate(results):
                st.markdown(f"**Chunk {i+1} | Page {r['page_number']} | Distance: {r['distance']:.4f}**")
                st.write(r["content"])
                st.divider()
else:
    st.info("👈 Sidebar mein PDF upload karo aur API key daalo, phir 'Process PDF' click karo!")
