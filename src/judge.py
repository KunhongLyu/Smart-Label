"""
src/judge.py
LLM-as-Judge: evaluate the quality of labels produced by the labeler.
"""

import os
import json
import time
import re
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai
from tqdm import tqdm

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

VALID_LABELS = ["very_negative", "negative", "neutral", "positive", "very_positive"]
VALID_VERDICTS = ["approve", "reject", "uncertain"]


def extract_reasoning(raw_response):
    """Extract the 'Reasoning:' part from a V3/V4 raw response."""
    text = raw_response.lower()
    if "reasoning" in text:
        # take text after first "reasoning"
        start = text.find("reasoning")
        # find end of reasoning (typically before "final answer")
        if "final answer" in text[start:]:
            end = text.find("final answer", start)
            reasoning = raw_response[start + len("reasoning"):end]
        else:
            reasoning = raw_response[start + len("reasoning"):]
        return reasoning.strip(": \n")[:300]  # cap length
    return raw_response[:300]


def parse_judge_response(text):
    """
    Parse the judge's response.
    Returns (verdict, suggested_label, reason).
    """
    text_lower = text.strip().lower()

    # Extract verdict
    verdict = "uncertain"  # default
    verdict_match = re.search(r"verdict\s*[:\-]?\s*(approve|reject|uncertain)", text_lower)
    if verdict_match:
        verdict = verdict_match.group(1)

    # Extract suggested label
    suggested = "unknown"
    sug_match = re.search(r"suggested\s+label\s*[:\-]?\s*(\w+(?:_\w+)?)", text_lower)
    if sug_match:
        candidate = sug_match.group(1)
        if candidate in VALID_LABELS:
            suggested = candidate
    # Fallback: scan for any valid label after "suggested label"
    if suggested == "unknown" and "suggested label" in text_lower:
        after = text_lower.split("suggested label", 1)[1][:100]
        for label in sorted(VALID_LABELS, key=len, reverse=True):
            if label in after.replace(" ", "_"):
                suggested = label
                break

    # Extract reason
    reason = ""
    reason_match = re.search(r"reason\s*[:\-]?\s*(.+?)(?:\n|$)", text, re.IGNORECASE | re.DOTALL)
    if reason_match:
        reason = reason_match.group(1).strip()[:200]

    return verdict, suggested, reason


def judge_one(model, prompt_template, review, reasoning, predicted_label, confidence):
    """Run the judge on a single labeled sample."""
    prompt = prompt_template.format(
        review=review,
        reasoning=reasoning,
        predicted_label=predicted_label,
        confidence=confidence if confidence is not None else "N/A",
    )
    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        verdict, suggested, reason = parse_judge_response(text)
        return verdict, suggested, reason, text
    except Exception as e:
        return "error", "unknown", str(e), str(e)


def run_judging(
    labeler_results_path,
    prompt_path,
    output_path,
    model_name="gemini-2.5-flash-lite",
):
    """
    Read labeler's results, judge each one, save augmented results.
    """
    with open(labeler_results_path, "r", encoding="utf-8") as f:
        labeler_results = json.load(f)

    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    model = genai.GenerativeModel(model_name)
    judged_results = []

    print(f"Judging {len(labeler_results)} samples from {labeler_results_path}")
    for sample in tqdm(labeler_results):
        # Skip samples that errored at the labeling step
        if sample["predicted_label"] in ("error", "unknown"):
            judged_results.append({**sample, "verdict": "skipped",
                                   "suggested_label": sample["predicted_label"],
                                   "judge_reason": "labeler errored"})
            continue

        reasoning = extract_reasoning(sample.get("raw_response", ""))
        verdict, suggested, reason, raw = judge_one(
            model,
            prompt_template,
            sample["review"],
            reasoning,
            sample["predicted_label"],
            sample.get("confidence"),
        )
        judged_results.append({
            **sample,
            "verdict": verdict,
            "suggested_label": suggested,
            "judge_reason": reason,
            "judge_raw": raw[:500],
        })
        time.sleep(0.5)  # Tier 1 rate limit safety

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(judged_results, f, indent=2, ensure_ascii=False)

    print(f"Saved judged results to {output_path}")
    return judged_results


if __name__ == "__main__":
    run_judging(
        labeler_results_path="results/v4_results.json",
        prompt_path="prompts/judge.txt",
        output_path="results/v4_judged_stronger.json",
        model_name="gemini-2.5-flash",
    )