"""Gait (pace) model: PACE-ASD on MediaPipe pose sequences.

The model code, without a web server. app.py (FastAPI, this folder) and the DGX image (dgx/gait-pace, Flask)
both import it, so the two serve the same model. Load once with load_model(); the functions below are not
thread-safe, so callers run one inference at a time.

MODEL_DIR is a PACE-ASD project folder (see app.py for the legacy and release engines).
Env:  MODEL_DIR (default /models)  PACE_ENGINE (auto|legacy|release)  PACE_CONFIG  PACE_MODELS  DEVICE (auto|cpu|cuda)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))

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
