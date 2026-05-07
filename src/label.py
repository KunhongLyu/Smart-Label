"""
src/label.py
Core labeling module: load SST-5 data and label it with Gemini using a given prompt.
"""

import os
import json
import time
import re
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai
from datasets import load_dataset
from tqdm import tqdm

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Valid labels for SST-5
VALID_LABELS = ["very_negative", "negative", "neutral", "positive", "very_positive"]


def load_sst5_sample(n_samples=100, seed=42):
    """
    Load a balanced sample from SST-5 (Stanford Sentiment Treebank, 5-class).
    Labels: 0=very_negative, 1=negative, 2=neutral, 3=positive, 4=very_positive
    Returns a list of dicts: [{"id", "review", "true_label"}, ...]
    """
    print("Loading SST-5 dataset...")
    ds = load_dataset("SetFit/sst5", split="test")
    ds = ds.shuffle(seed=seed)

    # Balanced sampling: equal samples per class
    per_class = n_samples // 5
    samples = []
    counts = {i: 0 for i in range(5)}

    for item in ds:
        label = item["label"]
        if counts[label] < per_class:
            samples.append({
                "id": len(samples),
                "review": item["text"],
                "true_label": VALID_LABELS[label],
            })
            counts[label] += 1
        if all(c >= per_class for c in counts.values()):
            break

    print(f"Loaded {len(samples)} samples (balanced across 5 classes).")
    return samples


def parse_response(text):
    """
    Parse the LLM response and return (label, confidence).
    Confidence is None if not present in the response.
    Handles direct answers, CoT, and CoT with confidence.
    """
    text_lower = text.strip().lower()

    # --- Extract confidence if present ---
    confidence = None
    conf_match = re.search(r"confidence\s*[:\-]?\s*(\d+(?:\.\d+)?)", text_lower)
    if conf_match:
        try:
            val = float(conf_match.group(1))
            if 0 <= val <= 10:
                confidence = val
        except ValueError:
            pass

    # --- Extract label ---
    # If chain-of-thought response, look after "final answer"
    if "final answer" in text_lower:
        after = text_lower.split("final answer", 1)[1]
        after = after[:200]  # narrow window
        for label in sorted(VALID_LABELS, key=len, reverse=True):
            if label in after.replace(" ", "_"):
                return label, confidence

    # Strict full-text match
    if text_lower in VALID_LABELS:
        return text_lower, confidence

    # Substring match (longest first)
    for label in sorted(VALID_LABELS, key=len, reverse=True):
        if label in text_lower:
            return label, confidence

    # Try with space/underscore normalization
    text_normalized = text_lower.replace(" ", "_")
    for label in sorted(VALID_LABELS, key=len, reverse=True):
        if label in text_normalized:
            return label, confidence

    return "unknown", confidence

def parse_label(text):
    """Backward-compatible wrapper that returns only the label."""
    label, _ = parse_response(text)
    return label

def label_one(model, prompt_template, review):
    """Label a single review using the given prompt template.
    Returns (predicted_label, confidence, raw_response)."""
    prompt = prompt_template.format(review=review)
    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        predicted, confidence = parse_response(text)
        return predicted, confidence, text
    except Exception as e:
        return "error", None, str(e)


def run_labeling(samples, prompt_path, output_path, model_name="gemini-2.5-flash-lite"):
    """
    Run labeling on all samples with the given prompt template.
    Saves results to output_path as JSON.
    """
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    model = genai.GenerativeModel(model_name)
    results = []

    print(f"Labeling {len(samples)} samples with prompt: {prompt_path}")
    for sample in tqdm(samples):
        predicted, confidence, raw = label_one(model, prompt_template, sample["review"])
        results.append({
            "id": sample["id"],
            "review": sample["review"][:200] + ("..." if len(sample["review"]) > 200 else ""),
            "true_label": sample["true_label"],
            "predicted_label": predicted,
            "confidence": confidence,
            "raw_response": raw,
        })
        time.sleep(0.5)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(results)} results to {output_path}")
    return results


if __name__ == "__main__":
    samples = load_sst5_sample(n_samples=100)
    run_labeling(
        samples,
        prompt_path="prompts/v4_with_confidence.txt",
        output_path="results/v4_results.json",
    )