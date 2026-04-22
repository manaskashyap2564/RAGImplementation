from sentence_transformers import SentenceTransformer, util

def evaluate_rag(query: str, retrieved_chunks: list, answer: str, model):
    context_text = " ".join([r["content"] for r in retrieved_chunks])
    context_vec  = model.encode(context_text, convert_to_tensor=True)
    answer_vec   = model.encode(answer,        convert_to_tensor=True)
    query_vec    = model.encode(query,         convert_to_tensor=True)
    faithfulness = util.cos_sim(context_vec, answer_vec).item()
    relevancy    = util.cos_sim(query_vec,   answer_vec).item()
    return {
        "faithfulness"    : round(faithfulness, 4),
        "answer_relevancy": round(relevancy, 4)
    }

def score_label(score: float) -> str:
    if score > 0.7:   return "🟢 Excellent"
    elif score > 0.5: return "🟡 Good"
    else:             return "🔴 Poor"
