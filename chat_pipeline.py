# chat_pipeline.py
import shelve
from functools import lru_cache
from retrieval import retrieve_similar_faqs
from generator import generate_from_llm

DISCLAIMER = "This is for educational purposes only and not a substitute for professional medical advice."

def build_prompt(user_question, retrieved_faqs):
    # Build faq_block text from retrieved_faqs
    if retrieved_faqs:
        faq_block = "\n\n".join([f"FAQ: {r['question']}\nA: {r['answer']}" for r in retrieved_faqs])
    else:
        faq_block = "None"
    prompt = f"""
You are a helpful healthcare information assistant for educational purposes ONLY.
- Always include: "{DISCLAIMER}"
- If the user asks for diagnoses or urgent care, explicitly say you cannot diagnose and advise seeking professional care or emergency services.
- Use retrieved FAQ context below to ground answers; if contradicting, prefer FAQ.
- Keep answers concise (3-6 sentences) and provide bullet-point tips when applicable.
- If the user asks something unclear, ask one clarifying question.

--- Retrieved FAQ Context ---
{faq_block}
--- End Context ---

User question:
{user_question}

Answer:"""
    return prompt

# simple LRU cache to speed repeated identical queries
@lru_cache(maxsize=256)
def answer_query_cached(user_question):
    # 1) retrieve similar faqs
    retrieved = retrieve_similar_faqs(user_question, top_k=3, similarity_threshold=0.68)
    # 2) if top retrieved is very high (e.g., >0.85), return that canned answer immediately
    if retrieved and retrieved[0]['score'] >= 0.85:
        return f"{retrieved[0]['answer']}\n\n{DISCLAIMER}"
    # 3) otherwise call LLM with context
    prompt = build_prompt(user_question, retrieved)
    response = generate_from_llm(prompt, max_new_tokens=200)
    # ensure disclaimer present
    if DISCLAIMER not in response:
        response = response.strip() + "\n\n" + DISCLAIMER
    return response


def get_cached_response(user_question):
    """
    Checks if response is already stored in 'response_cache.db'.
    If yes → return cached response.
    If no → compute response using pipeline, save it, and return.
    """
    with shelve.open('response_cache.db') as db:
        if user_question in db:
            return db[user_question]
        else:
            ans = answer_query_cached(user_question)
            db[user_question] = ans
            return ans
