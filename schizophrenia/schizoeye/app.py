"""SchizoEye / NAINA model server: 59 eye-tracking features -> Healthy vs Schizophrenia.

Model code is unchanged from SchizoEye_Colab_Inference_Server.ipynb (archive/colab-notebooks/).

MODEL_DIR must contain:
    model.pkl (or the file named by MODEL_FILE),  label_encoder.pkl,  feature_names.pkl

Run:  MODEL_DIR=/path/to/schizoeye PORT=8002 python app.py
Env:  MODEL_DIR (default /models)  MODEL_FILE (default model.pkl; model_calibrated.pkl is the calibrated variant)  PORT (8000)  API_KEYS (comma-separated; empty = open)  CORS_ORIGINS (default *)
"""
from __future__ import annotations

import math
import os
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader, APIKeyQuery
from pydantic import BaseModel, Field

# =============================================================================
# Service plumbing (same block in every model server)
# =============================================================================
SERVICE = "schizoeye"
CONDITION = "schizophrenia"
NAME = "SchizoEye - eye-tracking schizophrenia classifier (59 ocular features)"
VERSION = "2.0.0"

API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]

STATE = {"status": "loading", "error": None, "load_seconds": None}


def require_key(header: Optional[str] = Security(APIKeyHeader(name="X-API-Key", auto_error=False)),
                query: Optional[str] = Security(APIKeyQuery(name="api_key", auto_error=False))):
    if not API_KEYS:
        return
    key = header or query
    if not key:
        raise HTTPException(401, "Missing API key. Send it in the X-API-Key header.")
    if key not in API_KEYS:
        raise HTTPException(403, "Invalid API key.")


def require_ready():
    if STATE["status"] != "ready":
        detail = f"Model is {STATE['status']}" + (f": {STATE['error']}" if STATE["error"] else "; try again shortly.")
        raise HTTPException(503, detail)


def _load_in_background():
    t0 = time.time()
    try:
        load_model()
        STATE.update(status="ready", error=None, load_seconds=round(time.time() - t0, 1))
        print(f"[{SERVICE}] model ready in {STATE['load_seconds']} s", flush=True)
    except Exception as exc:
        traceback.print_exc()
        STATE.update(status="error", error=f"{type(exc).__name__}: {exc}")


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load_in_background, daemon=True).start()
    yield


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


app = FastAPI(title=NAME, version=VERSION, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def root():
    return {"service": SERVICE, "status": STATE["status"], "docs": "/docs", "hub": "/hub/info"}


@app.get("/livez")
def livez():
    return {"ok": True}


@app.get("/health")
def health():
    body = {"status": STATE["status"], "error": STATE["error"]}
    if minds_model.ENGINE:
        body.update(model_source=minds_model.ENGINE.model_source, feature_count=len(minds_model.ENGINE.feature_names))
    return JSONResponse(body, status_code=200 if STATE["status"] == "ready" else 503)


# =============================================================================
# Model code: minds_model.py
# =============================================================================
import minds_model  # noqa: E402  (minds_model.ENGINE is replaced when the model loads, so read it from the module)
from minds_model import FEATURE_ORDER_FALLBACK, SAMPLE_FEATURES, load_model, predict_features  # noqa: E402


# =============================================================================
# Routes
# =============================================================================
@app.get("/hub/info")
def hub_info():
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "model_source": minds_model.ENGINE.model_source if minds_model.ENGINE else None,
        "classes": [str(c) for c in minds_model.ENGINE.label_encoder.classes_] if minds_model.ENGINE else None,
        "feature_count": len(minds_model.ENGINE.feature_names) if minds_model.ENGINE else 59,
        "endpoints": {"predict": "/predict", "features": "/features", "sample": "/sample", "health": "/health"},
        "inputs": {"features": "object mapping the 59 ocular feature names to numbers; missing ones are sent as NaN"},
    }


@app.get("/features")
def features():
    names = minds_model.ENGINE.feature_names if minds_model.ENGINE else FEATURE_ORDER_FALLBACK
    return {"count": len(names), "features": names}


@app.get("/sample")
def sample():
    return {"features": SAMPLE_FEATURES}


class PredictionRequest(BaseModel):
    features: Dict[str, Any] = Field(..., description="Mapping of the 59 ocular feature names to values")


def _predict(features):
    try:
        return jsonable(predict_features(features))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {exc}")


@app.post("/predict", dependencies=[Depends(require_key), Depends(require_ready)])
@app.post("/api/v1/predict", dependencies=[Depends(require_key), Depends(require_ready)], include_in_schema=False)
def predict(payload: PredictionRequest):
    return _predict(payload.features)


@app.post("/classify", dependencies=[Depends(require_key), Depends(require_ready)])
async def classify(request: Request):
    """Flask-compatible route: accepts {"features": {...}} or the bare feature object."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON body")
    feats = body.get("features", body) if isinstance(body, dict) else None
    if not isinstance(feats, dict) or not feats:
        raise HTTPException(400, "Missing or invalid 'features' object")
    return _predict(feats)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
