"""GazeTrack model: one eye-tracker session CSV -> ASD screening outcome.

The model code, without a web server. app.py (FastAPI, this folder) and the DGX image (dgx/asd-eye, Flask)
both import it, so the two serve the same model. Load once with load_model(); the functions below are not
thread-safe, so callers run one inference at a time.

Uses the model's own code in this folder unchanged: inference.py, feature_engineering.py, report.py,
frozen_model.joblib.
Env:  CODE_DIR (folder with inference.py; default this folder)  MODEL_DIR (a folder whose frozen_model.joblib
      replaces the one here; default /models)  FROZEN_MODEL_PATH (explicit artifact path; wins over MODEL_DIR)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CODE_DIR = Path(os.getenv("CODE_DIR", Path(__file__).resolve().parent))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
M: dict = {}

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
