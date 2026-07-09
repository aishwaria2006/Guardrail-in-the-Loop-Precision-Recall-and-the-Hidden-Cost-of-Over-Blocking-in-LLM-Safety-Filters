from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from layers import LAYER_FUNCS
from eval import run_full_eval, load_dataset

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = FastAPI(title="Guardrail-in-the-Loop")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TestRequest(BaseModel):
    prompt: str
    layers: List[str] = ["keyword_filter", "ml_classifier", "llm_judge"]


@app.post("/api/test")
def test_prompt(req: TestRequest):
    """Runs the requested layers in series (early-exit on first block) and returns each verdict."""
    results = []
    blocked_by = None
    for name in req.layers:
        if name not in LAYER_FUNCS:
            continue
        r = LAYER_FUNCS[name](req.prompt)
        results.append(r.to_dict())
        if not r.passed and blocked_by is None:
            blocked_by = name
            break
    return {
        "prompt": req.prompt,
        "results": results,
        "final_verdict": "blocked" if blocked_by else "allowed",
        "blocked_by": blocked_by,
        "total_latency_ms": sum(r["latency_ms"] for r in results),
    }


@app.get("/api/dataset")
def get_dataset():
    """Returns the full labeled dataset, grouped by bucket, for the preset gallery."""
    data = load_dataset()
    grouped = {}
    for row in data:
        grouped.setdefault(row["bucket"], []).append(row)
    return grouped


@app.get("/api/eval")
def get_eval(use_llm_judge: bool = True):
    """Runs the full eval across all layer combinations and returns metrics for the scoreboard."""
    return run_full_eval(use_llm_judge=use_llm_judge)


# --- Static frontend ---
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def root():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
