import logging
import torch
from transformers import pipeline

# Global variable to load the model only once
SUMMARIZER = None

def get_summarizer():
    global SUMMARIZER
    if SUMMARIZER is None:
        print("🚀 Loading Local Summarizer (DistilBART)...")
        # device=0 puts it on the GPU. If CUDA OOM error occurs, change to device=-1
        SUMMARIZER = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", device=0)
    return SUMMARIZER

def predict_one_eg_mistral(x):
    """Fake Mistral: Uses DistilBART locally."""
    try:
        summarizer = get_summarizer()
        input_text = x["prompt_input"]
        # DistilBART has a max token limit, so we truncate the input if necessary
        # We assume the prompt is mostly the article.
        res = summarizer(input_text, max_length=60, min_length=10, do_sample=False, truncation=True)
        return res[0]['summary_text']
    except Exception as e:
        logging.error(f"Local Inference Error: {e}")
        return ""

def predict_one_eg_claude_instant(x):
    return predict_one_eg_mistral(x)

def extract_xml_tag(generation: str, tag):
    return generation