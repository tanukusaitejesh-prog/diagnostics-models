"""Gait (skeletal) model server: Explainable-ASD-Gait (angular MS-G3D + handcrafted biomechanics).

Split out of the combined gait API (archive/colab-notebooks/colab_api_server.ipynb).

MODEL_DIR is the explainable-asd-gait folder from gait_api_dgx on Drive:
    backend/        inference.py (Predictor), ntu_features.py (parse_skeleton_full), ...
    v40_artifacts/  msg3d_v40.pth, msg3d_angular.pt, asd_gait_*.joblib, clinical_refs/, ...
    ms-g3d/         github.com/kenziyuliu/MS-G3D (the Docker image also ships a copy in /opt/ms-g3d)
Input: CSV with 76 columns [timestamp, x0,y0,z0 ... x24,y24,z24] = NTU / Kinect 25-joint skeleton.

Run:  MODEL_DIR=/path/to/explainable-asd-gait PORT=8004 python app.py
Env:  MODEL_DIR (default /models)  PORT (8000)  MSG3D_DIR  ARTIFACT_DIR
      API_KEYS (comma-separated; empty = open)  CORS_ORIGINS (default *)  MAX_UPLOAD_MB (100)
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
SERVICE = "gait_skeletal"
CONDITION = "asd"
NAME = "ASD gait - skeletal (Explainable-ASD-Gait, angular MS-G3D + biomechanics)"
VERSION = "2.0.0"

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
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
# Model
# =============================================================================
M: dict = {}


def _msg3d_dir() -> Path:
    for p in (os.getenv("MSG3D_DIR"), MODEL_DIR / "ms-g3d", "/opt/ms-g3d"):
        if p and (Path(p) / "model" / "msg3d.py").exists() and (Path(p) / "utils.py").exists():
            return Path(p)
    raise FileNotFoundError("MS-G3D repository not found (need utils.py and model/msg3d.py). Put it in "
                            "MODEL_DIR/ms-g3d or set MSG3D_DIR; git clone https://github.com/kenziyuliu/MS-G3D.git")


def load_model():
    msg3d = _msg3d_dir()
    artifacts = Path(os.getenv("ARTIFACT_DIR") or MODEL_DIR / "v40_artifacts")
    if not (MODEL_DIR / "backend").exists():
        raise FileNotFoundError(f"{MODEL_DIR / 'backend'} not found: MODEL_DIR must be the explainable-asd-gait folder.")
    os.environ["ASD_ARTIFACT_DIR"] = str(artifacts)   # read by backend/config.py
    os.environ["ASD_MSG3D_REPO"] = str(msg3d)
    for p in (str(MODEL_DIR), str(msg3d)):             # ms-g3d ends up first: its `model` package must win
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    from backend.inference import Predictor
    from backend.ntu_features import parse_skeleton_full
    M.update(predictor=Predictor(), parse=parse_skeleton_full, artifacts=str(artifacts), msg3d=str(msg3d))


def _fields(expl: dict) -> dict:
    """Same fields the combined API returned (combined_inference._extract_expl_fields), plus the
    quality / stability / input blocks the combined API dropped."""
    symmetry = expl.get("symmetry", []) or []
    cs = expl.get("clinical_summary", {}) or {}
    asym = []
    for s in symmetry:
        asym.append({"pair": s.get("pair"), "coordination": s.get("coordination"), "typical": s.get("typical"),
                     "deficit": round(float(s.get("typical", 0) or 0) - float(s.get("coordination", 0) or 0), 3),
                     "status": s.get("status", "typical")})
    out = {
        "model": "Explainable-ASD-Gait",
        "prediction": "ASD" if expl.get("is_atypical") else "TD",
        "prob_asd": round(float(expl.get("final_risk_score", 0.0)), 4),
        "threshold": expl.get("decision_threshold"),
        "borderline": expl.get("borderline", False),
        "decision_mode": expl.get("decision_mode", "fusion"),
        "primary_region": cs.get("primary_driver"),
        "severity": cs.get("severity"),
        "bilateral_asymmetry": asym,
        "flagged_asymmetry": [a["pair"] for a in asym if a["status"] == "reduced"],
        "regional_breakdown": expl.get("regional_breakdown", []),
        "top_kinematic_markers": expl.get("kinematic_markers", []),
        "kinematic_findings": expl.get("kinematic_findings", []),
        "hc_risk": cs.get("hc_risk"),
        "embedding_risk": cs.get("embedding_risk"),
        "timeline": expl.get("timeline", []),
    }
    for k in ("quality", "result_stability", "input_meta", "flagged_moments", "disclaimer"):
        if expl.get(k) is not None:
            out[k] = expl[k]
    return out


def _timestamps_usable(path: str) -> bool:
    """True when the first column holds time stamps the model's parser can read, so the frame rate it
    returns came from the file. backend/ntu_features.fps_from_timestamps returns 30 fps both for a
    30 fps file and for time stamps it cannot read; this tells the two apart, so the form's fps is used
    in the second case. Same reading rule: 'H:M:S:ms' or 'H:M:S.ms', at least two increasing values."""
    import re
    import pandas as pd
    try:
        column = pd.read_csv(path, usecols=[0]).iloc[:, 0]
    except Exception:
        return False

    def to_sec(s):
        a = re.split("[:.]", str(s).replace(")", ""))
        try:
            return int(a[0]) * 3600 + int(a[1]) * 60 + int(a[2]) + int(a[3]) / 1000.0
        except Exception:
            return None

    t = [x for x in (to_sec(v) for v in column) if x is not None]
    return len(t) >= 2 and bool(np.any(np.diff(t) > 0))


def run_skeletal(path: str, fps: float) -> dict:
    raw75, detected_fps = M["parse"](path)
    if raw75 is None:
        raise ValueError("Could not parse the file as an NTU skeleton CSV. Expected 76 columns: "
                         "[timestamp, x0,y0,z0 ... x24,y24,z24].")
    from_file = _timestamps_usable(path) and bool(detected_fps and detected_fps > 0)
    eff_fps = detected_fps if from_file else fps
    out = _fields(M["predictor"].analyze_report(raw75, fps=eff_fps, source_kind="kinect", fuse=True))
    out["input"] = {"frames": int(len(raw75)), "fps": float(eff_fps), "fps_source": "file" if from_file else "form"}
    return out


# =============================================================================
# Routes
# =============================================================================
@app.get("/hub/info")
def hub_info():
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "endpoints": {"predict": "/api/v1/analyze", "health": "/health"},
        "inputs": {"field": "file", "accept": [".csv", ".txt"], "fps_field": "fps",
                   "shape": "CSV, 76 columns: timestamp + 25 NTU/Kinect joints x (x, y, z)"},
    }


@app.post("/api/v1/analyze", dependencies=[Depends(require_key), Depends(require_ready)])
def analyze(file: Optional[UploadFile] = File(None, description="NTU 25-joint skeleton CSV"),
            csv_file: Optional[UploadFile] = File(None, description="Alias used by the old combined API"),
            fps: float = Form(30.0, description="Frame rate, used when the CSV has no usable timestamps")):
    upload = file or csv_file
    if upload is None or not upload.filename:
        raise HTTPException(400, "Upload a skeleton CSV in the 'file' field.")
    if not 1 <= fps <= 1000:
        raise HTTPException(400, "fps must be between 1 and 1000.")
    folder = tempfile.mkdtemp(prefix="skel_")
    try:
        path = save_upload(upload, folder, "input", {".csv", ".txt"}, ".csv")
        t0 = time.time()
        with INFER_LOCK:
            result = run_skeletal(path, fps)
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
