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

CODE_DIR = Path(os.getenv("CODE_DIR", Path(__file__).resolve().parent))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024)

STATE = {"status": "loading", "error": None, "load_seconds": None}
INFER_LOCK = threading.Lock()
M: dict = {}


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
# Model
# =============================================================================
GAZE_COLUMNS = ("Point of Regard Right X [px]", "Point of Regard Left X [px]")
# feature_engineering.temporal_pupil_blink_features indexes these directly, so a file without them cannot be scored.
REQUIRED_COLUMNS = ("RecordingTime [ms]", "Category Right", "Pupil Diameter Left [mm]", "Pupil Diameter Right [mm]",
                    "Blink ID", "Head Pitch [deg]", "Head Yaw [deg]", "TrialStartMs")


def _artifact_path() -> Path:
    if os.getenv("FROZEN_MODEL_PATH"):
        return Path(os.environ["FROZEN_MODEL_PATH"])
    mounted = MODEL_DIR / "frozen_model.joblib"
    return mounted if mounted.exists() else CODE_DIR / "frozen_model.joblib"


def load_model():
    artifact = _artifact_path()
    if not artifact.exists():
        raise FileNotFoundError(f"frozen_model.joblib not found (looked at {artifact}).")
    os.environ["FROZEN_MODEL_PATH"] = str(artifact)        # inference.py reads this when imported
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    import inference  # noqa: E402  (the model's own code, unchanged)
    import report  # noqa: E402
    inference.load_artifacts()
    M.update(inference=inference, report=report, info=inference.model_info(), artifact=artifact.name)


def check_columns(path: str):
    import pandas as pd
    try:
        cols = {c.strip() for c in pd.read_csv(path, comment="#", nrows=0).columns}
    except Exception as exc:
        raise ValueError(f"Could not read the file as CSV: {exc}")
    if not any(c in cols for c in GAZE_COLUMNS):
        raise ValueError("This is not an eye-tracker session CSV: expected columns such as "
                         f"'{GAZE_COLUMNS[0]}', 'Category Right', 'Trial' and 'RecordingTime [ms]'.")
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        raise ValueError("The session CSV is missing columns the model needs: " + ", ".join(f"'{c}'" for c in missing) + ".")


# Readable names for the model features that inference.FEATURE_INFO leaves unlabeled
# (22 of the 30). Wording follows how feature_engineering.py computes each one.
EXTRA_LABELS = {
    "frac_saccade":        ("Time in saccades", "share of samples classified as saccades"),
    "sacc_fix_ratio":      ("Saccade-to-fixation ratio", "saccade samples per fixation sample"),
    "fix_rate_per_s":      ("Fixation rate", "fixations per second"),
    "fix_dur_mean":        ("Mean fixation duration", "average length of a fixation"),
    "fix_dur_cv":          ("Fixation-duration variability", "spread of fixation lengths relative to their mean"),
    "short_fix_frac":      ("Short fixations", "share of fixations under 180 ms"),
    "tf_fix_onset_rate":   ("Fixation onsets per minute", "how often a new fixation began"),
    "tf_fixdur_acf1":      ("Fixation-duration carry-over", "how much one fixation's length predicts the next"),
    "tf_isi_skew":         ("Fixation-interval skew", "asymmetry of the gaps between fixation onsets"),
    "tf_isi_acf1":         ("Fixation-interval carry-over", "how much one gap between fixations predicts the next"),
    "vel_norm_p95":        ("Peak gaze speed", "95th-percentile eye-movement speed, scaled to the gaze spread"),
    "rqa_determinism":     ("Repeated scan paths", "share of revisits that follow the same sequence"),
    "bcea_aspect":         ("Fixation-spread shape", "roundness of the gaze-scatter ellipse"),
    "pupil_mean":          ("Mean pupil size", "average pupil diameter"),
    "tf_pupil_acf1":       ("Pupil-signal smoothness", "sample-to-sample continuity of pupil size"),
    "tf_pupil_entropy":    ("Pupil-size variability", "spread of pupil sizes across the session"),
    "tf_pupil_skew":       ("Pupil-size skew", "asymmetry of the pupil-size distribution"),
    "tf_pupil_asym_med":   ("Left-right pupil difference", "typical size difference between the two pupils"),
    "blink_rate_per_min":  ("Blink rate", "blinks per minute"),
    "tf_blink_dur_med":    ("Blink duration", "typical length of a blink"),
    "tf_blink_dur_cv":     ("Blink-duration variability", "spread of blink lengths relative to their mean"),
    "tf_blink_burst_frac": ("Blink bursts", "share of blinks within 1 s of the previous blink"),
}


def _label(features: list) -> list:
    out = []
    for c in features:
        if c.get("label") == c.get("feature") and c["feature"] in EXTRA_LABELS:
            c = {**c, "label": EXTRA_LABELS[c["feature"]][0], "description": EXTRA_LABELS[c["feature"]][1]}
        out.append(c)
    return out


def run_eye(path: str, participant: str, with_report: bool) -> dict:
    check_columns(path)
    result = M["inference"].analyze_participant(path, participant_name=participant)
    result["top_features"] = _label(result["top_features"])
    if result.get("out_of_distribution"):
        names = {c["feature"]: c["label"] for c in result["top_features"]}
        result["ood_features"] = [names.get(f, EXTRA_LABELS.get(f, (f,))[0]) for f in result.get("ood_features", [])]
    out = dict(result)
    out["disclaimer"] = M["info"]["disclaimer"]
    out["quality_flag_below"] = M["info"]["quality_flag_below"]
    if with_report:
        out["report_html"] = M["report"].render_report(result, M["info"])
    return out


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
