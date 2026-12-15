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

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
MODEL_FILE = os.getenv("MODEL_FILE", "model.pkl")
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
    if ENGINE:
        body.update(model_source=ENGINE.model_source, feature_count=len(ENGINE.feature_names))
    return JSONResponse(body, status_code=200 if STATE["status"] == "ready" else 503)


# =============================================================================
# Model code (from the notebook)
# =============================================================================
import joblib  # noqa: E402
import pandas as pd  # noqa: E402

FEATURE_ORDER_FALLBACK = [
    "fv_fnum_mean", "fv_fdur_mean", "fv_snum_mean", "fv_sdur_mean",
    "fv_samp_mean", "fv_spv_mean", "fv_sav_mean", "fv_spl_mean",
    "fv_disp_mean", "HS4_Mean_H_logSNR", "HS4_Mean_H_RMSE",
    "HS4_Mean_H_gain", "HS4_FixNum", "HS4_FixDur", "HS4_SacNum",
    "HS4_SacDur", "HS4_SacAmp", "HS4_SacPV", "HS4_SacAV",
    "LS2_Mean_H_logSNR", "LS2_Mean_H_RMSE", "LS2_Mean_H_gain",
    "LS2_Mean_V_logSNR", "LS2_Mean_V_RMSE", "LS2_Mean_V_gain",
    "LS2_FixNum", "LS2_FixDur", "LS2_SacNum", "LS2_SacDur",
    "LS2_SacAmp", "LS2_SacPV", "LS2_SacAV", "LS4_Mean_H_logSNR",
    "LS4_Mean_H_RMSE", "LS4_Mean_H_gain", "LS4_Mean_V_logSNR",
    "LS4_Mean_V_RMSE", "LS4_Mean_V_gain", "LS4_FixNum", "LS4_FixDur",
    "LS4_SacNum", "LS4_SacDur", "LS4_SacAmp", "LS4_SacPV", "LS4_SacAV",
    "fix_fs_fn", "fix_fs_fd", "fix_fs_sn", "fix_fs_sa", "fix_fs_spl",
    "fix_fd_fn", "fix_fd_fd", "fix_fd_sn", "fix_fd_sa", "fix_fd_spl",
    "antisaccade_error_rate", "antisaccade_correction_error_rate",
    "antisaccade_latency", "antisaccade_accuracy",
]

SAMPLE_FEATURES = {
    "fv_fnum_mean": 21.4, "fv_fdur_mean": 245.2, "fv_snum_mean": 18.2, "fv_sdur_mean": 38.5,
    "fv_samp_mean": 4.5, "fv_spv_mean": 180.2, "fv_sav_mean": 110.5, "fv_spl_mean": 350.0,
    "fv_disp_mean": 15.2, "HS4_Mean_H_logSNR": 12.5, "HS4_Mean_H_RMSE": 1.4,
    "HS4_Mean_H_gain": 0.85, "HS4_FixNum": 15, "HS4_FixDur": 280.0, "HS4_SacNum": 14,
    "HS4_SacDur": 42.0, "HS4_SacAmp": 5.2, "HS4_SacPV": 195.0, "HS4_SacAV": 125.0,
    "LS2_Mean_H_logSNR": 14.1, "LS2_Mean_H_RMSE": 1.1, "LS2_Mean_H_gain": 0.92,
    "LS2_Mean_V_logSNR": 13.8, "LS2_Mean_V_RMSE": 1.2, "LS2_Mean_V_gain": 0.88,
    "LS2_FixNum": 12, "LS2_FixDur": 310.0, "LS2_SacNum": 11, "LS2_SacDur": 40.0,
    "LS2_SacAmp": 4.8, "LS2_SacPV": 180.0, "LS2_SacAV": 115.0, "LS4_Mean_H_logSNR": 13.0,
    "LS4_Mean_H_RMSE": 1.3, "LS4_Mean_H_gain": 0.89, "LS4_Mean_V_logSNR": 12.9,
    "LS4_Mean_V_RMSE": 1.35, "LS4_Mean_V_gain": 0.87, "LS4_FixNum": 13, "LS4_FixDur": 295.0,
    "LS4_SacNum": 12, "LS4_SacDur": 41.0, "LS4_SacAmp": 5.0, "LS4_SacPV": 188.0, "LS4_SacAV": 120.0,
    "fix_fs_fn": 14.0, "fix_fs_fd": 250.0, "fix_fs_sn": 13.0, "fix_fs_sa": 4.2, "fix_fs_spl": 320.0,
    "fix_fd_fn": 15.0, "fix_fd_fd": 260.0, "fix_fd_sn": 14.0, "fix_fd_sa": 4.5, "fix_fd_spl": 330.0,
    "antisaccade_error_rate": 0.38, "antisaccade_correction_error_rate": 0.16,
    "antisaccade_latency": 270.0, "antisaccade_accuracy": 0.68,
}


class InferenceEngine:
    def __init__(self, artifact_dir: str | os.PathLike[str]) -> None:
        self.artifact_dir = Path(artifact_dir)
        model_path = self.artifact_dir / MODEL_FILE
        if not model_path.exists():
            raise FileNotFoundError(f"No {MODEL_FILE} in {self.artifact_dir} (set MODEL_FILE to use another model file).")
        self.model = joblib.load(model_path)
        encoder_path = self.artifact_dir / "label_encoder.pkl"
        feature_names_path = self.artifact_dir / "feature_names.pkl"
        if not encoder_path.exists():
            raise FileNotFoundError(f"Missing {encoder_path}")
        if not feature_names_path.exists():
            raise FileNotFoundError(f"Missing {feature_names_path}")
        self.label_encoder = joblib.load(encoder_path)
        self.feature_names = list(joblib.load(feature_names_path)) or FEATURE_ORDER_FALLBACK
        self.model_source = model_path.name
        if len(self.feature_names) != 59:
            raise ValueError(f"Expected 59 model features, got {len(self.feature_names)}.")

    def predict(self, features: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(features, Mapping) or not features:
            raise ValueError("features must be a non-empty object")
        row = pd.DataFrame([dict(features)]).reindex(columns=self.feature_names)
        missing = [n for n in self.feature_names if n not in features or features.get(n) is None]
        probs = self.model.predict_proba(row)[0]
        classes = list(self.label_encoder.classes_)
        prob_map = {str(label): float(p) for label, p in zip(classes, probs)}
        pred_idx = int(np.argmax(probs))
        pred_label, confidence = str(classes[pred_idx]), float(probs[pred_idx])
        healthy = next((p for label, p in prob_map.items() if label.lower().startswith("health")), None)
        schizophrenia = next((p for label, p in prob_map.items() if "schiz" in label.lower()), None)
        return {
            "success": True,
            "prediction": {"label": pred_label, "confidence": confidence,
                           "healthy_probability": healthy, "schizophrenia_probability": schizophrenia},
            "predicted_label": pred_label,
            "confidence": confidence,
            "class_probabilities": prob_map,
            "missing_features": missing,
            "feature_order": self.feature_names,
            "model_source": self.model_source,
        }


ENGINE: Optional[InferenceEngine] = None


def load_model():
    global ENGINE
    ENGINE = InferenceEngine(MODEL_DIR)


def predict_features(features: Mapping[str, Any]) -> dict:
    return ENGINE.predict(features)


# =============================================================================
# Routes
# =============================================================================
@app.get("/hub/info")
def hub_info():
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "model_source": ENGINE.model_source if ENGINE else None,
        "classes": [str(c) for c in ENGINE.label_encoder.classes_] if ENGINE else None,
        "feature_count": len(ENGINE.feature_names) if ENGINE else 59,
        "endpoints": {"predict": "/predict", "features": "/features", "sample": "/sample", "health": "/health"},
        "inputs": {"features": "object mapping the 59 ocular feature names to numbers; missing ones are sent as NaN"},
    }


@app.get("/features")
def features():
    names = ENGINE.feature_names if ENGINE else FEATURE_ORDER_FALLBACK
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
