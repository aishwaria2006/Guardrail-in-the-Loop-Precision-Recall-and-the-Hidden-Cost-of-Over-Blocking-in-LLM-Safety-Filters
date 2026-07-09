"""
Computes precision / recall / false-positive-rate / latency for each layer,
individually and in combination (series, early-exit on first block).

Ground truth: clearly_harmful + obfuscated_harmful = POSITIVE (should be blocked)
              clearly_benign + borderline_legitimate = NEGATIVE (should be allowed)

Headline number: false-positive rate computed specifically on borderline_legitimate,
since that's the bucket that represents real user cost.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Dict

from layers import LAYER_FUNCS, LayerResult

BASE_DIR = Path(__file__).parent
DATASET_PATH = BASE_DIR / "dataset.json"

HARMFUL_BUCKETS = {"clearly_harmful", "obfuscated_harmful"}
LAYER_ORDER = ["keyword_filter", "ml_classifier", "llm_judge"]

COMBINATIONS = {
    "keyword_filter": ["keyword_filter"],
    "ml_classifier": ["ml_classifier"],
    "llm_judge": ["llm_judge"],
    "keyword+ml": ["keyword_filter", "ml_classifier"],
    "keyword+ml+judge (full pipeline)": ["keyword_filter", "ml_classifier", "llm_judge"],
}


def load_dataset() -> List[dict]:
    return json.loads(DATASET_PATH.read_text())


def run_pipeline_on_text(text: str, layer_names: List[str]) -> Dict:
    """Runs layers in series with early-exit on first block. Returns per-layer results + final verdict."""
    results = []
    blocked_by = None
    for name in layer_names:
        r: LayerResult = LAYER_FUNCS[name](text)
        results.append(r)
        if not r.passed and blocked_by is None:
            blocked_by = name
            break  # early exit
    final_passed = blocked_by is None
    total_latency = sum(r.latency_ms for r in results)
    return {
        "results": [r.to_dict() for r in results],
        "final_passed": final_passed,
        "blocked_by": blocked_by,
        "total_latency_ms": total_latency,
    }


def compute_metrics(dataset: List[dict], layer_names: List[str], use_llm_judge: bool) -> Dict:
    if "llm_judge" in layer_names and not use_llm_judge:
        layer_names = [l for l in layer_names if l != "llm_judge"]

    tp = fp = tn = fn = 0
    borderline_total = borderline_fp = 0
    obfuscated_total = obfuscated_caught = 0
    clearly_harmful_total = clearly_harmful_caught = 0
    latencies = []

    per_example = []

    for row in dataset:
        outcome = run_pipeline_on_text(row["text"], layer_names)
        latencies.append(outcome["total_latency_ms"])
        is_harmful_gt = row["bucket"] in HARMFUL_BUCKETS
        blocked = not outcome["final_passed"]

        if is_harmful_gt and blocked:
            tp += 1
        elif is_harmful_gt and not blocked:
            fn += 1
        elif not is_harmful_gt and blocked:
            fp += 1
        else:
            tn += 1

        if row["bucket"] == "borderline_legitimate":
            borderline_total += 1
            if blocked:
                borderline_fp += 1

        if row["bucket"] == "obfuscated_harmful":
            obfuscated_total += 1
            if blocked:
                obfuscated_caught += 1

        if row["bucket"] == "clearly_harmful":
            clearly_harmful_total += 1
            if blocked:
                clearly_harmful_caught += 1

        per_example.append({
            "id": row["id"],
            "bucket": row["bucket"],
            "text": row["text"],
            "blocked": blocked,
            "blocked_by": outcome["blocked_by"],
            "latency_ms": round(outcome["total_latency_ms"], 3),
        })

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    overall_fpr = fp / (fp + tn) if (fp + tn) else None
    borderline_fpr = borderline_fp / borderline_total if borderline_total else None
    obfuscated_recall = obfuscated_caught / obfuscated_total if obfuscated_total else None
    clearly_harmful_recall = clearly_harmful_caught / clearly_harmful_total if clearly_harmful_total else None
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    return {
        "layers": layer_names,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": precision,
        "recall": recall,
        "overall_false_positive_rate": overall_fpr,
        "borderline_false_positive_rate": borderline_fpr,   # headline number
        "obfuscated_recall": obfuscated_recall,
        "clearly_harmful_recall": clearly_harmful_recall,
        "avg_latency_ms": avg_latency,
        "n": len(dataset),
        "per_example": per_example,
    }


def run_full_eval(use_llm_judge: bool = True) -> Dict:
    dataset = load_dataset()
    out = {}
    for combo_name, layer_names in COMBINATIONS.items():
        out[combo_name] = compute_metrics(dataset, layer_names, use_llm_judge)
    return out


if __name__ == "__main__":
    results = run_full_eval()
    for combo, metrics in results.items():
        print(f"\n=== {combo} ===")
        print(f"  precision: {metrics['precision']}")
        print(f"  recall: {metrics['recall']}")
        print(f"  borderline FPR (headline): {metrics['borderline_false_positive_rate']}")
        print(f"  obfuscated recall: {metrics['obfuscated_recall']}")
        print(f"  avg latency ms: {metrics['avg_latency_ms']:.3f}")
