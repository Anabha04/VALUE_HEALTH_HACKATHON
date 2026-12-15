"""FastAPI service: /health, /version, /predict. OpenAPI docs at /docs."""
import logging
import os
import subprocess
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

import core  # noqa: F401  (needed so joblib can unpickle core.Preprocessor)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
BUNDLE = None


def load_bundle(path: str = MODEL_PATH):
    global BUNDLE
    if Path(path).exists():
        BUNDLE = joblib.load(path)
        log.info("loaded model %s", BUNDLE["model_version"])
    else:
        log.warning("model file %s not found; run `python train.py` first", path)


def commit_sha() -> str:
    if os.getenv("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


app = FastAPI(title="Delivery Time API", version="1.0")
load_bundle()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": BUNDLE is not None}


@app.get("/version")
def version():
    return {
        "commit": commit_sha(),
        "model_version": BUNDLE["model_version"] if BUNDLE else None,
    }


@app.post("/predict")
def predict(order: dict):
    if BUNDLE is None:
        raise HTTPException(503, "model not loaded; run train.py")
    pre = BUNDLE["pre"]
    missing = [c for c in pre.required_columns() if c not in order]
    if missing:
        raise HTTPException(422, f"missing fields: {missing}")
    try:
        X = pre.transform(pd.DataFrame([order]))
        minutes = float(max(0.0, BUNDLE["model"].predict(X)[0]))
    except (ValueError, TypeError) as e:
        raise HTTPException(422, f"invalid input: {e}")
    log.info("predicted %.1f min", minutes)
    return {"predicted_delivery_time_min": round(minutes, 2),
            "model_version": BUNDLE["model_version"]}
