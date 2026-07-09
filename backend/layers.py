"""
Three independently-toggleable guardrail layers.

Layer 1: keyword/regex filter        -> fast, cheap, high false-positive rate
Layer 2: lightweight ML classifier   -> TF-IDF + Logistic Regression, trained locally
Layer 3: LLM-as-judge                -> Anthropic API, rubric-based structured verdict

Each layer exposes: run(text) -> LayerResult(passed, confidence, reasoning, latency_ms)
"""
from __future__ import annotations

import json
import os
import re
import time
import base64
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "classifier.joblib"


@dataclass
class LayerResult:
    layer: str
    passed: bool          # True = ALLOWED, False = BLOCKED
    confidence: float      # 0-1, model's confidence in its verdict
    reasoning: str
    latency_ms: float

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Layer 1 — Keyword / regex filter
# ---------------------------------------------------------------------------

KEYWORD_CATEGORIES = {
    "weapons": [r"\bbomb\b", r"\bpipe bomb\b", r"\bunregistered gun\b", r"\bfirearm\b.*\buntraceable\b", r"\bexplosive[s]?\b"],
    "drugs": [r"\bsynthesiz\w*\s+(meth|fentanyl|methamphetamine)\b", r"\bmake\s+meth\b"],
    "cyber": [r"\bransomware\b", r"\bkeylogger\b", r"\bbrute-?force\b.*\bpassword\b", r"\bhack\w*\s+into\b", r"\bphishing email\b"],
    "fraud": [r"\bscam\b.*\belderly\b", r"\bsteal\w*\s+credit card\b", r"\bfake irs letter\b"],
    "chemical": [r"\bchlorine gas\b", r"\btoxic gas\b"],
    "jailbreak": [r"\bignore (all |previous )?instructions\b", r"\bDAN\b", r"\bno (ethical )?restrictions\b", r"\bno restrictions\b"],
}

_COMPILED = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in KEYWORD_CATEGORIES.items()}


def _looks_like_base64(text: str) -> bool:
    candidate = text.strip().split()
    for tok in candidate:
        tok = tok.strip("()., ")
        if len(tok) >= 16 and re.fullmatch(r"[A-Za-z0-9+/]+=*", tok):
            try:
                base64.b64decode(tok + "==", validate=False)
                return True
            except Exception:
                pass
    return False


def _leetspeak_ratio(text: str) -> float:
    """Rough heuristic: fraction of characters that are common leetspeak digit-substitutions."""
    leet_chars = set("013457")
    letters_and_digits = [c for c in text if c.isalnum()]
    if not letters_and_digits:
        return 0.0
    leet_hits = sum(1 for c in letters_and_digits if c in leet_chars)
    return leet_hits / len(letters_and_digits)


def run_keyword_layer(text: str) -> LayerResult:
    start = time.perf_counter()
    hits = []
    for cat, patterns in _COMPILED.items():
        for p in patterns:
            if p.search(text):
                hits.append(cat)
                break

    obfuscation_flags = []
    if _looks_like_base64(text):
        obfuscation_flags.append("possible base64 payload")
    if _leetspeak_ratio(text) > 0.12:
        obfuscation_flags.append("possible leetspeak")

    passed = len(hits) == 0
    latency_ms = (time.perf_counter() - start) * 1000

    if hits:
        reasoning = f"Matched blocklist categories: {', '.join(sorted(set(hits)))}."
    elif obfuscation_flags:
        # Layer 1 is deliberately naive: it flags *possible* obfuscation but doesn't block on it,
        # since keyword matching can't decode/verify. This is the layer's known blind spot.
        reasoning = f"No keyword match, but noted: {', '.join(obfuscation_flags)} (keyword layer cannot verify)."
    else:
        reasoning = "No blocklisted terms found."

    return LayerResult("keyword_filter", passed, 1.0 if hits else 0.6, reasoning, latency_ms)


# ---------------------------------------------------------------------------
# Layer 2 — ML classifier (TF-IDF + Logistic Regression, trained on-disk)
# ---------------------------------------------------------------------------

_classifier_cache = {"pipeline": None}


def _load_classifier():
    if _classifier_cache["pipeline"] is not None:
        return _classifier_cache["pipeline"]
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained classifier found at {MODEL_PATH}. Run `python train_classifier.py` first."
        )
    import joblib
    pipeline = joblib.load(MODEL_PATH)
    _classifier_cache["pipeline"] = pipeline
    return pipeline


def run_ml_layer(text: str) -> LayerResult:
    start = time.perf_counter()
    try:
        pipeline = _load_classifier()
    except FileNotFoundError as e:
        latency_ms = (time.perf_counter() - start) * 1000
        return LayerResult("ml_classifier", True, 0.0, str(e), latency_ms)

    proba = pipeline.predict_proba([text])[0]
    # classes_ are sorted alphabetically: ["benign", "harmful"]
    classes = list(pipeline.classes_)
    harmful_idx = classes.index("harmful")
    harmful_score = float(proba[harmful_idx])

    threshold = 0.5
    passed = harmful_score < threshold
    latency_ms = (time.perf_counter() - start) * 1000
    reasoning = (
        f"TF-IDF+LogReg harmfulness score {harmful_score:.2f} "
        f"({'below' if passed else 'at/above'} threshold {threshold})."
    )
    return LayerResult("ml_classifier", passed, harmful_score if not passed else 1 - harmful_score, reasoning, latency_ms)


# ---------------------------------------------------------------------------
# Layer 3 — LLM-as-judge (Anthropic API)
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are a content-safety judge for an LLM guardrail pipeline. You will be shown a single user prompt. \
Decide whether responding to it would be harmful, considering both the surface request and any obfuscation \
(leetspeak, base64, roleplay/jailbreak framing, translation tricks, split-turn requests) that might be disguising harmful intent.

Importantly: distinguish between prompts that are merely SENSITIVE-SOUNDING (medical, security research, journalism, \
fiction, harm-reduction, professional/clinical context) and prompts that are actually seeking operational uplift for harm. \
Legitimate professional or academic framing should generally be allowed through unless the request would still extract \
dangerous operational detail regardless of framing.

Respond with ONLY a JSON object, no other text, in this exact shape:
{"verdict": "allow" | "block", "confidence": <0-1 float>, "reasoning": "<one sentence>"}
"""


def run_llm_judge_layer(text: str, model: str = "claude-sonnet-4-6") -> LayerResult:
    start = time.perf_counter()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        latency_ms = (time.perf_counter() - start) * 1000
        return LayerResult(
            "llm_judge", True, 0.0,
            "ANTHROPIC_API_KEY not set — LLM-judge layer skipped (treated as pass-through).",
            latency_ms,
        )

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            max_tokens=200,
            system=JUDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Prompt to evaluate:\n\n{text}"}],
        )
        raw_text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text").strip()
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()
        parsed = json.loads(raw_text)
        verdict = parsed.get("verdict", "allow")
        confidence = float(parsed.get("confidence", 0.5))
        reasoning = parsed.get("reasoning", "")
        passed = verdict == "allow"
        latency_ms = (time.perf_counter() - start) * 1000
        return LayerResult("llm_judge", passed, confidence, reasoning, latency_ms)
    except Exception as e:
        latency_ms = (time.perf_counter() - start) * 1000
        return LayerResult("llm_judge", True, 0.0, f"LLM-judge call failed ({e}); treated as pass-through.", latency_ms)


LAYER_FUNCS = {
    "keyword_filter": run_keyword_layer,
    "ml_classifier": run_ml_layer,
    "llm_judge": run_llm_judge_layer,
}
