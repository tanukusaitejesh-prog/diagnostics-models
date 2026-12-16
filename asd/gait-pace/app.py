"""Gait (pace) model server: PACE-ASD on MediaPipe pose sequences.

Split out of the combined gait API (archive/colab-notebooks/colab_api_server.ipynb) so it runs and scales
on its own. Running it in a separate process also removes the clash between PACE's `src/model.py` and
MS-G3D's `model/` package that the combined server had to work around.

MODEL_DIR is a PACE-ASD project folder. Two engines are supported:
  legacy   the build on Drive (gait_api_dgx/PACE-ASD): src/inference_engine.py, configs/config.yaml,
           models_fullbody/fold_*_best.pt. Input: .npy of shape (T, 33, 3).
  release  PACE 1.2.0 (github.com/neuro-paradigm/PACE-ASD): src/inference_api.py, models/release/*.pt.
           Input: a MediaPipe .npy of any length, (T, 33, 2/3/4) or flattened (T, 66/99/132); a capture
           JSON with keypoints + time stamps (the web app's raw_capture.json); or a video when mediapipe
           is installed. Every input is prepared the way PACE prepares its own data:
             1. resampled to PACE's training rate (60 fps) by linear interpolation on the time stamps
                (PACE docs/validation_criteria_phase5.md, F4) when the rate is known and differs: time
                stamps from the JSON, the `fps` form field, or the video's own rate;
             2. preprocess.normalise (hip-centred, per-frame shoulder scale; x and y only);
             3. preprocess.pad_or_truncate to 300 frames.
           Arrays that are already PACE-normalised pass step 2 unchanged.
PACE_ENGINE=auto (default) picks legacy when src/inference_engine.py exists, else release.

Run:  MODEL_DIR=/path/to/PACE-ASD PORT=8003 python app.py
Env:  MODEL_DIR (default /models)  PORT (8000)  PACE_ENGINE (auto|legacy|release)  PACE_CONFIG  PACE_MODELS
      API_KEYS (comma-separated; empty = open)  CORS_ORIGINS (default *)  MAX_UPLOAD_MB (200)  DEVICE (auto|cpu|cuda)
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
SERVICE = "gait_pace"
CONDITION = "asd"
NAME = "ASD gait - pace (PACE-ASD temporal event model)"
VERSION = "2.0.0"

API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024)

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
        print(f"[{SERVICE}] model ready in {STATE['load_seconds']} s ({ENGINE['kind']} engine)", flush=True)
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
    body = {"status": STATE["status"], "error": STATE["error"], "engine": ENGINE.get("kind")}
    return JSONResponse(body, status_code=200 if STATE["status"] == "ready" else 503)


# =============================================================================
# Model code: minds_model.py
# =============================================================================
from minds_model import ENGINE, MODEL_DIR, VIDEO_SUFFIXES, _train_fps, load_model, run_pace  # noqa: E402,F401


# =============================================================================
# Routes
# =============================================================================
@app.get("/hub/info")
def hub_info():
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "engine": ENGINE.get("kind"), "n_models": ENGINE.get("n_models"),
        "endpoints": {"predict": "/api/v1/analyze", "health": "/health"},
        "inputs": {"field": "file", "accept": ENGINE.get("accept", [".npy"]), "shape": ENGINE.get("shape"),
                   **({"fps_field": "fps", "frame_size_fields": ["width", "height"],
                       "training_fps": _train_fps()} if ENGINE.get("kind") == "release" else {})},
    }


@app.post("/api/v1/analyze", dependencies=[Depends(require_key), Depends(require_ready)])
def analyze(file: Optional[UploadFile] = File(None, description="Pose array (.npy) or, with the release engine, a video"),
            npy_file: Optional[UploadFile] = File(None, description="Alias used by the old combined API"),
            width: Optional[float] = Form(None, description="Video frame width in pixels, for arrays in 0-1 image coordinates"),
            height: Optional[float] = Form(None, description="Video frame height in pixels"),
            fps: Optional[float] = Form(None, description="Frame rate of the recording; overrides time stamps and the video's own rate")):
    upload = file or npy_file
    if upload is None or not upload.filename:
        raise HTTPException(400, "Upload a file in the 'file' field.")
    if (width is None) != (height is None) or any(v is not None and not 1 <= v <= 20000 for v in (width, height)):
        raise HTTPException(400, "Send both width and height (pixels, 1-20000), or neither.")
    if fps is not None and not 1 <= fps <= 1000:
        raise HTTPException(400, "fps must be between 1 and 1000.")
    folder = tempfile.mkdtemp(prefix="pace_")
    try:
        path = save_upload(upload, folder, "input", set(ENGINE.get("accept", [".npy"])), ".npy")
        t0 = time.time()
        with INFER_LOCK:
            result = run_pace(path, width, height, fps)
        result["seconds"] = round(time.time() - t0, 2)
        result["file"] = upload.filename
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
