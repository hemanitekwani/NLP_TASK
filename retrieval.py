
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.neighbors import NearestNeighbors
from faq_db import FAQS


embed_model = SentenceTransformer('all-mpnet-base-v2')


questions = [f['question'] for f in FAQS]
faq_embeddings = embed_model.encode(questions, convert_to_numpy=True, show_progress_bar=False)


nbrs = NearestNeighbors(n_neighbors=3, metric='cosine').fit(faq_embeddings)

def retrieve_similar_faqs(query, top_k=3, similarity_threshold=0.68):
    """
    Return list of matching FAQs (id, question, answer, score) if similarity > threshold.
    Note: sklearn's cosine returns 'distance' = 1 - cosine_similarity
    """
    q_embed = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = nbrs.kneighbors(q_embed, n_neighbors=top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        sim = 1 - dist  
        faq = FAQS[idx]
        results.append({
            "id": faq['id'],
            "question": faq['question'],
            "answer": faq['answer'],
            "score": float(sim)
        })

    filtered = [r for r in results if r['score'] >= similarity_threshold]
    return filtered
