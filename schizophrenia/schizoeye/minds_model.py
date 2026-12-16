"""SchizoEye model: 59 eye-movement features -> healthy / schizophrenia.

The model code, without a web server. app.py (FastAPI, this folder) and the DGX image (dgx/schizoeye, Flask)
both import it, so the two serve the same model. Load once with load_model(); the functions below are not
thread-safe, so callers run one inference at a time.

MODEL_DIR must contain model.pkl (or MODEL_FILE), label_encoder.pkl and feature_names.pkl.
Env:  MODEL_DIR (default /models)  MODEL_FILE (default model.pkl)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
MODEL_FILE = os.getenv("MODEL_FILE", "model.pkl")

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
