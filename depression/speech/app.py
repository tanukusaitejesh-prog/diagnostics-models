"""Depression (speech) model server: SchNet audio + Bio_ClinicalBERT text, fused by an MLP.

Model code (minds_model.py) is unchanged from Colab_Depression_Fusion_Inference_FIXED.ipynb (archive/colab-notebooks/).

MODEL_DIR must contain (any sub-folder is fine, files are searched recursively):
    fold_1_schnet.pth  depression_model_v11.pkl  fusion_model_v1.pkl
    clinical_bert_local/    optional; without it Bio_ClinicalBERT is downloaded from Hugging Face

Run:  MODEL_DIR=/path/to/artifacts PORT=8001 python app.py
Env:  MODEL_DIR (default /models)  PORT (8000)  API_KEYS (comma-separated; empty = open)
      CORS_ORIGINS (default *)  MAX_UPLOAD_MB (100)  DEVICE (auto | cpu | cuda)
"""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import shutil
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader, APIKeyQuery
from pydantic import BaseModel

# =============================================================================
# Service plumbing (same block in every model server)
# =============================================================================
SERVICE = "depression_speech"
CONDITION = "depression"
NAME = "Depression - speech (SchNet audio + Bio_ClinicalBERT text fusion)"
VERSION = "2.0.0"

API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024)

STATE = {"status": "loading", "error": None, "load_seconds": None}
INFER_LOCK = threading.Lock()  # one inference at a time per process; scale with replicas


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
    except Exception as exc:  # keep serving /hub/info so the frontend can show the reason
        traceback.print_exc()
        STATE.update(status="error", error=f"{type(exc).__name__}: {exc}")


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load_in_background, daemon=True).start()
    yield


def save_upload(upload: UploadFile, folder: str, name: str, allowed: set[str], default_suffix: str) -> str:
    suffix = Path(upload.filename or "").suffix.lower() or default_suffix
    if allowed and suffix not in allowed:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Expected one of: {', '.join(sorted(allowed))}.")
    path = os.path.join(folder, name + suffix)
    size = 0
    with open(path, "wb") as out:
        while chunk := upload.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
            out.write(chunk)
    return path


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist()) if obj.size <= 20000 else f"<array {obj.shape}>"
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
    return JSONResponse(body, status_code=200 if STATE["status"] == "ready" else 503)


# =============================================================================
# Model code: minds_model.py
# =============================================================================
from minds_model import AUDIO_SUFFIXES, DEVICE, M, MODEL_DIR, analyze, load_model, parse_turns  # noqa: E402,F401


# =============================================================================
# Routes
# =============================================================================
@app.get("/hub/info")
def hub_info():
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "device": str(DEVICE), "bert_source": M.get("bert_source"),
        # validation numbers stored inside the fusion pickle at training time (leave-one-out)
        "metrics": jsonable({k: M["fusion"].get(k) for k in ("auc_loo", "sens_youden", "spec_youden", "N_train")}) if "fusion" in M else None,
        "endpoints": {"predict": "/predict", "predict_json": "/predict/json", "health": "/health"},
        "inputs": {"turns": "JSON list of {speaker: interviewer|participant, text}", "audio": "0..n speech clips (16 kHz WAV preferred)"},
    }


def run(turns, paths):
    with INFER_LOCK:
        return jsonable(analyze(turns, paths))


@app.post("/predict", dependencies=[Depends(require_key), Depends(require_ready)])
def predict(turns: str = Form(..., description='JSON list of {"speaker", "text"}'),
            audio: Optional[List[UploadFile]] = File(None)):
    try:
        parsed = parse_turns(turns)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"Invalid 'turns' JSON: {exc}")
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(400, f"Invalid 'turns': {exc}")
    folder = tempfile.mkdtemp(prefix="dep_")
    try:
        paths = [save_upload(f, folder, f"clip_{i}", AUDIO_SUFFIXES, ".wav") for i, f in enumerate(audio or []) if f and f.filename]
        return run(parsed, paths)
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {exc}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class TextRequest(BaseModel):
    turns: Optional[list] = None
    prompt_responses: Optional[list] = None


@app.post("/predict/json", dependencies=[Depends(require_key), Depends(require_ready)])
def predict_json(req: TextRequest):
    """Text-only prediction (no audio; the audio model then contributes its neutral 0.5)."""
    try:
        parsed = parse_turns({"turns": req.turns or req.prompt_responses or []})
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(400, f"Invalid 'turns': {exc}")
    try:
        return run(parsed, [])
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {exc}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
