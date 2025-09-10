# generator.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch

MODEL_NAME = "google/flan-t5-base"   # change to flan-t5-small if low resources

# device: 0 for GPU, -1 for CPU
device = 0 if torch.cuda.is_available() else -1

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
text2text = pipeline('text2text-generation', model=model, tokenizer=tokenizer, device=device)

def generate_from_llm(prompt, max_new_tokens=200, temperature=0.2):
    """
    Generate a response from the LLM.
    We use low temperature for factual, stable answers.
    """
    out = text2text(prompt, max_new_tokens=max_new_tokens, do_sample=False)  # deterministic
    # pipeline returns list of dicts [{'generated_text': '...'}]
    return out[0]['generated_text']
