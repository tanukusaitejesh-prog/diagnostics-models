"""GazeTrack model server: one eye-tracker session CSV -> ASD screening outcome.

The model code in this folder is used unchanged:
    inference.py            analyze_participant(), model_info()
    feature_engineering.py  feature extraction
    report.py               render_report(): the clinician HTML report
    frozen_model.joblib     the trained artifact (saved with scikit-learn 1.6.1)

Outcomes: REFER, BORDERLINE, NO REFER, or NOT ASSESSABLE (session outside the development range).
Screening aid only, not a diagnosis.

Run:  PORT=8005 python app.py
Env:  MODEL_DIR (a folder with frozen_model.joblib that replaces the one here; default /models)
      FROZEN_MODEL_PATH (explicit artifact path; wins over MODEL_DIR)
      PORT (8000)  API_KEYS (comma-separated; empty = open)  CORS_ORIGINS (default *)  MAX_UPLOAD_MB (100)
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader, APIKeyQuery

# =============================================================================
# Service plumbing (same block in every model server)
# =============================================================================
SERVICE = "asd_eye"
CONDITION = "asd"
NAME = "GazeTrack - eye-tracking ASD screening (session CSV)"
VERSION = "2.0.0"

API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024)

STATE = {"status": "loading", "error": None, "load_seconds": None}
INFER_LOCK = threading.Lock()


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
    if M.get("info"):
        body.update(classifier=M["info"]["classifier"], n_features=M["info"]["n_features"], artifact=M["artifact"])
    return JSONResponse(body, status_code=200 if STATE["status"] == "ready" else 503)


# =============================================================================
# Model code: minds_model.py
# =============================================================================
from minds_model import CODE_DIR, M, MODEL_DIR, load_model, run_eye  # noqa: E402,F401


# =============================================================================
# Routes
# =============================================================================
@app.get("/hub/info")
def hub_info():
    info = M.get("info") or {}
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "endpoints": {"predict": "/api/v1/analyze", "health": "/health"},
        "inputs": {"field": "file", "accept": [".csv", ".txt"], "participant_field": "participant",
                   "shape": "Eye-tracker session CSV: Point of Regard, pupil diameter, head pose, "
                            "Category Right, Index Right, Trial, RecordingTime [ms]"},
        "model": {k: info.get(k) for k in ("classifier", "n_features", "bands", "quality_flag_below",
                                            "ood_max_abs_z", "development", "held_out_metrics", "disclaimer")} if info else None,
    }


@app.post("/api/v1/analyze", dependencies=[Depends(require_key), Depends(require_ready)])
def analyze(file: UploadFile = File(..., description="Eye-tracker session CSV"),
            participant: str = Form("", description="Label printed on the clinician report; defaults to the file name"),
            report: bool = Form(True, description="Include the clinician HTML report as report_html")):
    if not file.filename:
        raise HTTPException(400, "Upload a session CSV in the 'file' field.")
    label = (participant.strip() or Path(file.filename).stem)[:120]
    folder = tempfile.mkdtemp(prefix="eye_")
    try:
        path = save_upload(file, folder, "session", {".csv", ".txt"}, ".csv")
        t0 = time.time()
        with INFER_LOCK:
            result = run_eye(path, label, report)
        result["seconds"] = round(time.time() - t0, 2)
        result["file"] = file.filename
        return jsonable(result)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {exc}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
