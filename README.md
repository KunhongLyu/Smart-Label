# Smart Label

**An LLM-powered data labeling pipeline with prompt iteration and an LLM-as-Judge quality system, tested on 5-class sentiment classification.**

This project investigates two questions central to modern AI data infrastructure:
1. How much can systematic prompt engineering improve LLM-based data labeling?
2. Can an LLM-as-Judge system reliably identify and correct labeling errors?

The findings are nuanced and, in some cases, **contrary to common assumptions**.

---

## 🎯 Project Goals

Build a small but realistic data labeling pipeline that mirrors how production systems (e.g., Labelbox, Scale AI) automate and quality-check large-scale labeling work. The pipeline:

1. Loads SST-5 (Stanford Sentiment Treebank, 5-class) movie reviews
2. Uses Gemini 2.5 Flash Lite to label each review under different prompt strategies
3. Iterates through 4 prompt versions, each addressing a specific failure mode
4. Adds an LLM-as-Judge layer that re-evaluates each label
5. Compares the judge with two model strengths: same-tier (lite) vs. stronger (flash)

---

## 📊 Headline Results

| Stage | Accuracy | Macro F1 | Note |
|-------|---------:|---------:|------|
| V1: Zero-shot | 48% | 0.464 | Baseline |
| V2: Few-shot | 49% | 0.495 | Rebalances class behavior |
| V3: Chain-of-thought | 52% | 0.517 | Explicit reasoning |
| V4: CoT + Confidence | **54%** | **0.537** | Best single-pass result |
| V4 + Lite Judge | 49% | — | **Worse than V4 alone** |
| V4 + Strong Judge | 51% | — | Still worse than V4 alone |

**Top-line takeaway:** Prompt engineering alone improved accuracy by 6 absolute points (12% relative) and Macro F1 by 16% relative. Adding an LLM-as-Judge layer **degraded** overall accuracy.

![Prompt iteration performance](figures/fig1_prompt_iteration.png)

---

## 🔍 Key Findings

### Finding 1: Few-shot prompting rebalances class bias more than it raises accuracy

The headline accuracy gain from V1 to V2 was just 1 point, but the underlying behavior changed dramatically:

| Class | V1 Accuracy | V2 Accuracy | Δ |
|-------|------------:|------------:|---:|
| very_negative | 80% | 60% | −20 |
| negative | 25% | 50% | **+25** |
| neutral | 30% | 50% | **+20** |
| positive | 40% | 30% | −10 |
| very_positive | 65% | 55% | −10 |

V1 over-amplified moderate sentiment to extreme classes. V2 reduced this bias by exposing the model to mid-intensity examples in-context. Macro F1 improved 7% (0.464 → 0.495), confirming that **headline accuracy can hide important shifts in class-level behavior**.

![Confusion matrices](figures/fig2_confusion_matrices.png)

### Finding 2: Confidence calibration is unreliable in the middle range

V4 asked the model to output a confidence score (1–10) alongside its prediction. The expected pattern was monotonic: higher confidence, higher accuracy. The actual data was non-monotonic:

| Confidence | n | Accuracy |
|-----------:|--:|---------:|
| 9–10 (very high) | 43 | 60% |
| 7–8 (high) | 46 | 48% |
| 5–6 (medium) | 7 | 43% |
| 1–4 (low) | 4 | 75% |

The model is reasonably calibrated at the extremes (very high → more accurate, low → small but observable signal), but **mid-range confidence values are uninformative**. A practical implication: setting a single confidence threshold for human review is inefficient — the medium bucket carries the most uncertainty but the worst signal.

![Confidence calibration](figures/fig3_confidence_calibration.png)

### Finding 3 (the headline finding): A same-model LLM-as-Judge degrades quality

When V4's outputs were passed through a Judge LLM that could APPROVE / REJECT / UNCERTAIN each label, the system performed **worse** than the labeler alone.

**Lite Judge (same model as labeler — Gemini 2.5 Flash Lite):**

| Verdict | n | Labeler accuracy in bucket | Judge's relabeling accuracy |
|---------|--:|---------------------------:|----------------------------:|
| APPROVE | 80 | 50% | (kept original) |
| REJECT | 18 | 67% | **39%** |
| UNCERTAIN | 2 | 100% | (sent to human) |

The judge over-approved (80% rubber-stamp rate) and, when it did REJECT, its replacement labels were **less accurate than the originals it overrode**. Final pipeline accuracy: 49% (down from 54%).

### Finding 4: Upgrading the Judge model only partially helps

To test whether the issue was correlated errors between same-tier models, the experiment was rerun with a stronger Judge (Gemini 2.5 Flash):

**Strong Judge:**

| Verdict | n | Labeler accuracy in bucket | Judge's relabeling accuracy |
|---------|--:|---------------------------:|----------------------------:|
| APPROVE | 71 | 56% | (kept original) |
| REJECT | 29 | 48% | 38% |
| UNCERTAIN | 0 | — | — |

The stronger judge approved fewer samples (71 vs. 80) and its APPROVE bucket was indeed more accurate (56% vs. 50%) — a small but real improvement in selectivity. However, when it overrode the labeler, its replacement labels were **still wrong more often than the original ones** (38% vs. 48%).

Final pipeline accuracy with strong judge: 51% — better than the lite judge (49%) but still **below V4 alone (54%)**.

![Judge effectiveness](figures/fig4_judge_effectiveness.png)

### Why the Judge fails

Two structural reasons emerge from the data:

1. **Correlated errors.** When labeler and judge are LLMs of the same family, they tend to fail on the same types of inputs (sarcasm, mixed sentiment, very short text). The judge isn't an independent reviewer; it's a partially-correlated second opinion.
2. **Asymmetric harm of overrides.** The labeler's errors are partially compensated by its successes within a class. When the judge flips a label, even a correct flip is offset by several wrong flips on samples the labeler had right. Without a high-precision rejection signal, replacing labels does net harm.

This generalizes to a real lesson for production data labeling: **"LLM checking LLM" is not a free quality boost.** The judge's value comes from its independence and precision, not just its existence.

---

## 🛠 What Would Improve the Judge

These are the changes I would implement next, ranked by likely impact:

1. **Cross-family judging.** Use Gemini-labeled, Claude-judged or vice versa, to break error correlation.
2. **Treat the Judge as a flagger, not a replacer.** REJECT verdicts should route to human review rather than auto-overwrite the label.
3. **Confidence-weighted Judge prompts.** Pass the labeler's confidence into the Judge prompt so the Judge can prioritize low-confidence cases.
4. **Multi-judge ensembling.** Three independent judges, take majority — but this only works if the judges have uncorrelated biases.

---

## 📁 Project Structure

```
smart-label/
├── README.md
├── requirements.txt
├── .env                        # GEMINI_API_KEY (gitignored)
├── prompts/
│   ├── v1_zero_shot.txt
│   ├── v2_few_shot.txt
│   ├── v3_chain_of_thought.txt
│   ├── v4_with_confidence.txt
│   └── judge.txt
├── src/
│   ├── label.py                # Loader + Gemini labeling pipeline
│   └── judge.py                # LLM-as-Judge implementation
├── results/
│   ├── v1_results.json
│   ├── v2_results.json
│   ├── v3_results.json
│   ├── v4_results.json
│   ├── v4_judged.json          # Judge with same-tier model
│   └── v4_judged_stronger.json # Judge with stronger model
└── notebooks/
    └── analysis.ipynb          # Visualizations + per-class breakdowns
└── figures/
    ├── fig1_prompt_iteration.png
    ├── fig2_confusion_matrices.png
    ├── fig3_confidence_calibration.png
    └── fig4_judge_effectiveness.png
```

---

## ⚙️ How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Gemini API key

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key_here
```

### 3. Run a labeling pass

```bash
python -m src.label
```

By default this runs the V4 prompt on 100 SST-5 test samples. Edit the bottom of `src/label.py` to switch prompts or sample size.

### 4. Run the Judge

```bash
python -m src.judge
```

Reads `results/v4_results.json` and writes `results/v4_judged.json`. Switch `model_name` between `gemini-2.5-flash-lite` and `gemini-2.5-flash` to compare judge strengths.

---

## 📚 Methodology Notes

- **Dataset:** SST-5 test split, balanced sample of 100 reviews (20 per class).
- **Models:** Labeling and Lite-Judge use Gemini 2.5 Flash Lite. Strong-Judge uses Gemini 2.5 Flash.
- **Rate limiting:** Tier 1 paid API. `time.sleep(0.5)` between calls for safety.
- **Reproducibility:** SST-5 sampling uses `seed=42`. Some run-to-run variance is expected because the API does not expose seeded decoding.
- **Limitations:** 100 samples per condition is small (±5% statistical error). Findings about Judge behavior are directional rather than statistically conclusive but consistent with the underlying mechanism (correlated errors).

---

## 🧠 What I Learned

The most useful outcome of this project was not the prompt-tuning gains. It was building a system whose first version produced an unexpected result, then designing follow-up experiments to understand why.

The "Judge degraded the system" finding is a real lesson for anyone building automated quality checks: **adding more LLMs does not automatically add quality.** Independence of errors and precision of overrides matter much more than raw capability. This has direct implications for how production data-labeling platforms should design human-in-the-loop workflows.

---

## 📜 License

MIT License — feel free to learn from, fork, or extend.
