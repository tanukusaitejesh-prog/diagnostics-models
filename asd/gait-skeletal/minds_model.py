"""Gait (skeletal) model: Explainable-ASD-Gait (angular MS-G3D + biomechanics) on Kinect skeletons,
or on a walking video turned into the same skeleton by MediaPipe Pose.

The model code, without a web server. app.py (FastAPI, this folder) and the DGX image (dgx/gait-skeletal, Flask)
both import it, so the two serve the same model. Load once with load_model(); the functions below are not
thread-safe, so callers run one inference at a time.

MODEL_DIR is the explainable-asd-gait folder (backend/ and v40_artifacts/).
Env:  MODEL_DIR (default /models)  MSG3D_DIR (an MS-G3D checkout)  ARTIFACT_DIR (default MODEL_DIR/v40_artifacts)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
CSV_SUFFIXES = {".csv", ".txt"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}   # the backend's own VIDEO_EXTS
MIN_DETECTION_RATE = 0.60   # the backend's /api/analyze rejects videos with a person in fewer frames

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


def video_supported() -> bool:
    """Video input needs OpenCV and MediaPipe (the same install gait-pace uses for video)."""
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        return True
    except Exception:
        return False


def run_skeletal_video(path: str) -> dict:
    """A walking video: MediaPipe Pose -> the same 25-joint Kinect-style skeleton the CSVs hold
    (backend/video_pose.py), then the same report as a CSV, as the backend's own /api/analyze does.
    The frame rate is the video's own. The authors note real phone-video accuracy is unmeasured."""
    if not video_supported():
        raise ValueError("Video input needs MediaPipe, which is not installed here. Send a skeleton CSV, "
                         "or install it (setup.cmd does).")
    from backend.video_pose import extract_skeleton_full_from_video
    raw_full, fps, meta = extract_skeleton_full_from_video(path)
    det = float(meta.get("detection_rate", 1.0))
    if det < MIN_DETECTION_RATE:
        raise ValueError(f"A person was found in only {det:.0%} of the frames (at least {MIN_DETECTION_RATE:.0%} "
                         "needed). Use a clearer video: one person, whole body in view.")
    out = _fields(M["predictor"].analyze_report(raw_full, fps=fps, source_kind="video",
                                                detection_rate=det, fuse=True))
    out["input"] = {"frames": int(len(raw_full)), "fps": round(float(fps), 2), "fps_source": "video",
                    "video_frames": meta.get("total_frames"), "pose_detection_rate": det}
    return out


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
