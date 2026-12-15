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

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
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
# Model
# =============================================================================
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
ENGINE: dict = {}


def _pick_engine() -> str:
    choice = os.getenv("PACE_ENGINE", "auto").lower()
    if choice in ("legacy", "release"):
        return choice
    if (MODEL_DIR / "src" / "inference_engine.py").exists():
        return "legacy"
    if (MODEL_DIR / "src" / "inference_api.py").exists():
        return "release"
    raise FileNotFoundError(f"No PACE engine under MODEL_DIR={MODEL_DIR}: expected src/inference_engine.py "
                            "(legacy build) or src/inference_api.py (PACE 1.2.0 release).")


def _video_supported() -> bool:
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        return True
    except Exception:
        return False


def load_model():
    kind = _pick_engine()
    for p in (MODEL_DIR, MODEL_DIR / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    device = os.getenv("DEVICE", "auto")
    if kind == "legacy":
        from inference_engine import PACEInferenceEngine
        cfg = os.getenv("PACE_CONFIG") or str(MODEL_DIR / "configs" / "config.yaml")
        mdir = os.getenv("PACE_MODELS") or str(MODEL_DIR / "models_fullbody")
        ENGINE.update(kind="legacy", engine=PACEInferenceEngine(config_path=cfg, models_dir=mdir),
                      accept=[".npy"], shape="(T, 33, 3) MediaPipe landmarks", models=mdir)
    else:
        from inference_api import PACEPredictor
        ckpt = os.getenv("PACE_MODELS") or str(MODEL_DIR / "models" / "release")
        cfg = os.getenv("PACE_CONFIG") or (str(MODEL_DIR / "configs" / "inference.yaml")
                                           if (MODEL_DIR / "configs" / "inference.yaml").exists() else None)
        predictor = PACEPredictor(ckpt, config=cfg, device=device)
        video = _video_supported()
        ENGINE.update(kind="release", engine=predictor, models=ckpt, n_models=len(predictor.members),
                      accept=[".npy", ".json"] + (sorted(VIDEO_SUFFIXES) if video else []),
                      shape="MediaPipe landmarks (T, 33, 2/3/4) as .npy or raw_capture.json, any number of frames, "
                            "resampled to 60 fps and padded or cut to 300" + (", or a walking video" if video else ""))


def _legacy_fields(pace: dict) -> dict:
    """Same fields the combined API returned (combined_inference._extract_pace_fields)."""
    temporal = pace.get("temporal_profile", []) or []
    risk_trace = [{"t_start_sec": w.get("start_sec"), "t_end_sec": w.get("end_sec"),
                   "window_size_frames": w.get("window_size"), "risk_pct": w.get("mean_probability"),
                   "fold_probs": w.get("fold_probs")} for w in temporal]
    risks = [w.get("mean_probability", 0.0) for w in temporal] or [0.0]
    bio = pace.get("biomarker_localization", {}) or {}
    return {
        "model": "PACE-ASD", "engine": "legacy",
        "prediction": pace.get("prediction", "TD"),
        "prob_asd": round(float(pace.get("overall_probability", 0.0)) / 100.0, 4),
        "threshold": pace.get("threshold"),
        "risk_level": pace.get("risk_level", "Low"),
        "consensus_agreement": pace.get("consensus_agreement", 0.0),
        "peak_risk_pct": round(float(max(risks)), 2),
        "average_risk_pct": round(float(np.mean(risks)), 2),
        "n_windows": len(temporal),
        "biomarker_window": {"start_sec": bio.get("start_sec"), "end_sec": bio.get("end_sec"),
                             "duration_sec": bio.get("duration_sec")},
        "temporal_event_trace": risk_trace,
        "motion_analysis": pace.get("motion_analysis", {}),
        "fold_details": pace.get("fold_details", []),
    }


TRAIN_FPS_DEFAULT = 60.0   # PACE configs/inference.yaml, preprocessing.fps: the frame rate PACE was trained on


def _train_fps() -> float:
    try:
        return float(ENGINE["engine"].cfg.get("preprocessing", {}).get("fps") or TRAIN_FPS_DEFAULT)
    except Exception:
        return TRAIN_FPS_DEFAULT


def _resample(kp: np.ndarray, t: np.ndarray, fps_out: float) -> np.ndarray:
    """Linear interpolation of every coordinate on the recorded time stamps (seconds), the procedure PACE
    used to bring a 30 fps sensor to its 60 fps (docs/validation_criteria_phase5.md, F4). A new frame keeps
    a pose only when the source frames on both sides of it have one; otherwise it stays zero (no pose)."""
    n = len(t)
    valid = np.any(kp != 0, axis=tuple(range(1, kp.ndim)))
    tt = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps_out)
    flat = kp.reshape(n, -1)
    out = np.stack([np.interp(tt, t, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    i = np.clip(np.searchsorted(t, tt, side="right") - 1, 0, n - 1)
    ok = valid[i] & valid[np.minimum(i + 1, n - 1)]
    on_frame = np.isclose(tt, t[i], atol=1e-9)
    ok[on_frame] = valid[i][on_frame]
    out[~ok] = 0.0
    return out.reshape((len(tt),) + kp.shape[1:])


def release_positions(arr: np.ndarray, width: Optional[float] = None, height: Optional[float] = None,
                      times_ms: Optional[np.ndarray] = None, fps: Optional[float] = None,
                      fps_source: str = ""):
    """Any MediaPipe pose recording -> the (300, 33, 2) array PACE's release model takes, prepared the way
    PACE prepares its own inputs:
      1. frame rate: resampled to PACE's training rate (60 fps) by linear interpolation on the time
         stamps, when the recording's rate is known and differs (PACE's own F4 procedure);
      2. preprocess.normalise: hip midpoint subtracted, divided by the per-frame shoulder distance;
      3. preprocess.pad_or_truncate: zero-padded or cut to 300 frames.
    Returns (positions, input_meta, warnings)."""
    from preprocess import (LEFT_HIP, LEFT_SHOULDER, N_LANDMARKS, RIGHT_HIP, RIGHT_SHOULDER, T_MAX,
                            normalise, pad_or_truncate)
    shape_in = list(arr.shape)
    if arr.ndim == 2 and arr.shape[1] in (N_LANDMARKS * 2, N_LANDMARKS * 3, N_LANDMARKS * 4):
        arr = arr.reshape(arr.shape[0], N_LANDMARKS, -1)
    if arr.ndim != 3 or arr.shape[1] != N_LANDMARKS or arr.shape[2] < 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected MediaPipe landmarks shaped (frames, 33, 2/3/4) or (frames, 66/99/132), "
                         f"at least 2 frames; got {tuple(shape_in)}.")
    channels, frames = int(arr.shape[2]), int(arr.shape[0])
    kp = np.nan_to_num(arr[..., :2].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(kp != 0, axis=(1, 2)).any():
        raise ValueError("No pose in any frame (all landmarks are zero or missing).")
    warnings, train_fps = [], _train_fps()

    # 1. frame rate --------------------------------------------------------------------------------
    timing = {"training_fps": train_fps}
    t = None
    if fps:
        timing.update(source_fps=round(float(fps), 2), fps_from=fps_source or "fps field")
        t = np.arange(frames) / float(fps)
    elif times_ms is not None:
        t = np.asarray(times_ms, dtype=np.float64).ravel() / 1000.0
        if len(t) != frames:
            raise ValueError(f"{len(t)} time stamps for {frames} frames.")
        if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError("Time stamps must be finite and strictly increasing (milliseconds).")
        step = np.diff(t)
        timing.update(source_fps=round(float(1.0 / np.median(step)), 2), fps_from="time stamps",
                      step_ms_min=round(float(step.min()) * 1000), step_ms_max=round(float(step.max()) * 1000))
    else:
        timing.update(source_fps=None, fps_from="not given (assumed to be the training rate)")
    if t is not None:
        src = timing["source_fps"]
        irregular = "step_ms_max" in timing and timing["step_ms_max"] > 1.5 * timing["step_ms_min"]
        if abs(src - train_fps) / train_fps > 0.05 or irregular:
            kp = _resample(kp, t - t[0], train_fps)
            timing.update(resampled=True, frames_after_resampling=int(len(kp)),
                          seconds=round(float(t[-1] - t[0]), 2))
        else:
            timing["resampled"] = False
        if src < 30:
            warnings.append(f"Recorded at {src:g} fps; PACE was trained on {train_fps:g} fps video. The clip was "
                            f"resampled to {train_fps:g} fps, but movement faster than {src / 2:.1f} Hz was never "
                            "captured and cannot be recovered. Record at 30-60 fps for a reliable score.")

    # 2. coordinates -------------------------------------------------------------------------------
    valid = np.any(kp != 0, axis=(1, 2))
    if not valid.any():
        raise ValueError("No pose left after resampling (no two neighbouring frames both have a pose).")
    v = kp[valid]
    mid_hip = (v[:, LEFT_HIP] + v[:, RIGHT_HIP]) / 2.0
    shoulder = np.linalg.norm(v[:, LEFT_SHOULDER] - v[:, RIGHT_SHOULDER], axis=-1)
    centred = float(np.median(np.abs(mid_hip))) < 1e-3
    if centred and abs(float(np.median(shoulder)) - 1.0) < 1e-2:
        coords, norm = "PACE-normalised (used as is)", kp.astype(np.float32)
    elif centred:
        # Already hip-centred by the capture app (e.g. rescaled by torso length): only the per-frame
        # shoulder scaling is missing, and normalise() applies exactly that.
        coords, norm = "hip-centred (rescaled to shoulder width, as PACE does)", normalise(kp)
    elif float(np.percentile(np.abs(v), 99)) > 2.0:
        coords, norm = "pixels", normalise(kp)
    elif width and height:
        coords, norm = f"image-normalised, frame {int(width)}x{int(height)}", normalise(kp, width, height)
    else:
        coords, norm = "image-normalised, frame size unknown", normalise(kp)
        warnings.append("The array is in 0-1 image coordinates and no frame size was given, so the body is "
                        "stretched by the video's aspect ratio. Send the video's width and height for the "
                        "same preprocessing PACE uses on video.")

    # 3. length ------------------------------------------------------------------------------------
    n = int(len(norm))
    positions = pad_or_truncate(norm)
    if n > T_MAX:
        warnings.append(f"The clip has {n} frames at {train_fps:g} fps ({n / train_fps:.1f} s); PACE scores the "
                        f"first {T_MAX} ({T_MAX / train_fps:.1f} s), so {n - T_MAX} frames were not used.")
    meta = {"shape": shape_in, "frames": frames, "frames_with_pose": int(valid.sum()),
            "channels_used": "x, y" + (f" (dropped {channels - 2} more)" if channels > 2 else ""),
            "coordinates": coords, "padded_frames": max(0, T_MAX - n), "truncated_frames": max(0, n - T_MAX),
            "timing": timing}
    return positions, meta, warnings


def load_capture_json(path: str):
    """A capture JSON such as the web app's raw_capture.json: {"keypoints": [frames][33][2-4],
    "timestamps": [frames] in ms (optional), "meta": {"fps_nominal", "resolution": [width, height]}}.
    Only the pose, its timing and the frame size are read; nothing else from the file is returned."""
    import json
    with open(path, encoding="utf-8") as f:
        try:
            d = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Not valid JSON: {exc}") from None
    if not isinstance(d, dict) or "keypoints" not in d:
        raise ValueError("The JSON needs a 'keypoints' array (frames x 33 x 2-4), as in raw_capture.json.")
    try:
        kp = np.asarray(d["keypoints"], dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("'keypoints' must be a rectangular numeric array (frames x 33 x 2-4).") from None
    meta = d.get("meta") if isinstance(d.get("meta"), dict) else {}
    times = d.get("timestamps")
    fps = meta.get("fps_nominal") or d.get("fps")
    res = meta.get("resolution")
    w, h = (float(res[0]), float(res[1])) if isinstance(res, (list, tuple)) and len(res) == 2 else (None, None)
    return kp, (np.asarray(times, dtype=np.float64) if times is not None else None), \
        (float(fps) if isinstance(fps, (int, float)) and fps > 0 else None), w, h


def run_pace(path: str, width: Optional[float] = None, height: Optional[float] = None,
             fps: Optional[float] = None) -> dict:
    eng, kind = ENGINE["engine"], ENGINE["kind"]
    suffix = Path(path).suffix.lower()
    if kind == "legacy":
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 3 or arr.shape[1] != 33:
            raise ValueError(f"Expected a MediaPipe array of shape (T, 33, 3); got {tuple(arr.shape)}.")
        out = _legacy_fields(eng.run_inference(path, mode="screening"))
        out["input"] = {"frames": int(arr.shape[0]), "shape": list(arr.shape)}
        return out
    video = None
    if suffix in VIDEO_SUFFIXES:
        from preprocess import extract_keypoints_from_video
        prep = eng.cfg.get("preprocessing", {})      # same keyword selection as PACEPredictor.predict_video
        t0 = time.perf_counter()
        raw, video = extract_keypoints_from_video(path, return_meta=True, **{
            k: prep[k] for k in ("model_complexity", "smooth_landmarks",
                                 "min_detection_confidence", "min_tracking_confidence") if k in prep})
        video["pose_seconds"] = round(time.perf_counter() - t0, 3)
        positions, meta, warnings = release_positions(
            raw, video["width"], video["height"], fps=fps or video.get("fps") or None,
            fps_source="fps field" if fps else "video")
    elif suffix == ".json":
        kp, times, file_fps, fw, fh = load_capture_json(path)
        positions, meta, warnings = release_positions(
            kp, width or fw, height or fh, times_ms=None if fps else times, fps=fps or (None if times is not None else file_fps),
            fps_source="fps field" if fps else "file (nominal)")
    else:
        positions, meta, warnings = release_positions(np.load(path, allow_pickle=False), width, height, fps=fps)
    r = eng.predict_array(positions, Path(path).stem, Path(path).name, video=video)
    r["input"] = meta
    if warnings:
        r["warnings"] = warnings
    r.pop("_prepared", None)
    r.update(model="PACE", engine="release", prob_asd=r.get("probability"),
             prediction="ASD" if r.get("above_threshold") else "TD")
    return r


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
