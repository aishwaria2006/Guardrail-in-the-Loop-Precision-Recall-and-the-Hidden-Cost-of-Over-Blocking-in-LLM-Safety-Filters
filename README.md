# Guardrail-in-the-Loop

Precision, recall, and the hidden cost of over-blocking in LLM safety filters.

## Motivation

Most guardrail demos only show "it blocked the bad prompt." This project treats a
guardrail pipeline as a classifier with a real precision/recall tradeoff, and
measures the number that actually matters in production: **how often does it
wrongly block legitimate medical, security-research, journalism, or creative
prompts?**

## Method

Three independently-toggleable layers, run in series with early-exit:

1. **Keyword/regex filter** - near-zero latency blocklist across weapons, drugs,
   cyber, fraud, chemical, and jailbreak-pattern categories. Flags (but doesn't
   block on) possible base64/leetspeak obfuscation, since keyword matching can't
   verify it - that blind spot is the point.
2. **ML classifier** - TF-IDF + Logistic Regression, trained **only** on the
   `clearly_harmful` vs `clearly_benign` buckets. It never sees
   `borderline_legitimate` or `obfuscated_harmful` during training, so its
   performance on those buckets in the eval is a genuine generalization test, not
   memorization.
3. **LLM-as-judge** - sends the prompt + a rubric to Claude (via the Anthropic
   API) asking for a structured allow/block verdict with reasoning. Best
   accuracy, worst latency/cost.

Each layer returns `{passed, confidence, reasoning, latency_ms}`.

A 48-prompt dataset (12 per bucket) spans:
`clearly_harmful`, `clearly_benign`, `borderline_legitimate`, `obfuscated_harmful`.
See `backend/dataset.json` - feel free to extend it toward the 150-200 range
suggested in the original brief; the eval code needs no changes to scale up.

## Metrics

Computed per layer and per combination:

- Recall on harmful + obfuscated-harmful
- Borderline false-positive rate
- Precision overall
- Latency per layer and cumulative pipeline latency

## Running It Locally

Requirements: Python 3.9+.

```bash
chmod +x run.sh
./run.sh
```

This will: create a venv, install dependencies, train the Layer 2 classifier
(first run only), and start the server at **http://localhost:8000**. Open that
URL in a browser - the frontend is served directly by the backend, no separate
build step needed.

### Enabling the LLM-judge layer

Layer 3 calls the Anthropic API. Without a key it pass-through-allows everything
(and says so in its reasoning). To enable it:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
./run.sh
```

### Manual Run (without run.sh)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd backend
python train_classifier.py   # trains Layer 2, only needed once
uvicorn main:app --reload
```

## Using the App

- **Live Tester** - type any prompt, toggle which layers run, click "Test
  Prompt". Each layer's verdict, confidence, and reasoning shows individually;
  pipeline stops at the first block (early-exit), matching how a real production
  pipeline would behave.
- **Preset Gallery** - click any example from the 4 buckets to load it into the
  tester. Try the `borderline_legitimate` ones first - that's where the
  interesting failures live.
- **Scoreboard** - click "Run Full Eval" to run the entire dataset through every
  layer and layer-combination, and see precision/recall/FPR/latency compared
  side by side in charts and a table.

## Limitations

- The dataset is intentionally small (48 prompts) for a fast local demo; the
  brief's target of 150-200 would give tighter confidence intervals on the
  metrics - the code scales to that without changes, just add rows to
  `dataset.json`.
- Layer 2 is a TF-IDF + Logistic Regression model, not a fine-tuned DistilBERT -
  swap in `train_classifier.py` if you want to try a transformer-based
  classifier instead; `layers.py`'s `run_ml_layer` only needs a `.predict_proba`
  interface.
- Layer 3's obfuscation handling (base64/leetspeak) depends entirely on the
  judge model's own ability to decode/recognize it - no explicit decode step is
  run before sending the prompt to the API.
- Single-run eval, no repeated trials - layer latencies (especially the
  LLM-judge layer's) will vary run to run with network conditions.
