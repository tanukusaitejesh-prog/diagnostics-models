"""
inference.py — GazeTrack ASD/TD screening inference.

Loads the frozen artifact and scores one session CSV into a screening outcome
(REFER / BORDERLINE / NO REFER / NOT ASSESSABLE) plus a data-sufficiency flag
and per-feature context for a clinician report.

Decision bands, the quality flag, and the out-of-distribution gate are all
DATA-DERIVED, not chosen by hand:
  - REFER / BORDERLINE / NO REFER cut-points come from the held-out score
    distribution, where all classification errors fell in a single overlap
    band (0.42-0.55). Above it every held-out case was ASD; below every one TD.
  - Q_FLAG is the 10th percentile of training-set data sufficiency: a session
    below it is of lower quality than 90% of the sessions the model was
    validated on, so its result is reported with an explicit caution.
  - OOD_MAXZ gates sessions whose features lie far outside the development
    range. On the development cohort, per-session max|z| across the model's
    features had p95 = 4.06 and max = 8.74; an independently recorded cohort
    using a different viewing task had median 7.48 (min 4.97). A threshold of
    5.0 flags 1/57 development sessions and 16/17 of the differing cohort, so
    the model declines to score sessions it was never developed for rather
    than issuing a confident but unsupported result.

None of this is a diagnosis. The tool is a screening aid; an elevated result
indicates referral for formal assessment, and a non-elevated result does not
exclude autism.
"""
import os
import numpy as np
import pandas as pd
import joblib

from feature_engineering import (
    load_record, compute_features, quality_score_v6,
    temporal_pupil_blink_features, grid_entropy_features,
    rocket_channels, apply_kernels)

ARTIFACT_PATH = os.environ.get("FROZEN_MODEL_PATH", "frozen_model.joblib")

# --- data-derived decision bands / gates (see module docstring) ---------------
BAND_NOREFER   = 0.42     # p < this  -> NO REFER
BAND_REFER     = 0.55     # p >= this -> REFER; between the two -> BORDERLINE
Q_FLAG         = 0.53     # data sufficiency below this -> low-quality caution
OOD_MAXZ       = 5.0      # per-session max|z| above this -> NOT ASSESSABLE

FEATURE_INFO = {
    'gaze_conc_50':        ("Gaze concentration", "how tightly gaze clustered in its most-visited region"),
    'gaze_area_log':       ("Gaze dispersion area", "overall spatial spread of gaze"),
    'vel_entropy':         ("Gaze-velocity variability", "irregularity of eye-movement speed"),
    'rqa_recurrence':      ("Gaze recurrence", "tendency to revisit the same gaze positions"),
    'mean_samples_per_fix':("Fixation stability", "how steadily gaze held during fixations"),
    'tf_head_move_cv':     ("Head-movement variability", "consistency of head motion"),
    'tf_head_pitch_dfa':   ("Head-motion structure (pitch)", "temporal regularity of vertical head motion"),
    'tf_pupil_dfa':        ("Pupil-signal structure", "temporal regularity of pupil fluctuation"),
    'tf_fixdur_entropy':   ("Fixation-duration variability", "spread of how long fixations lasted"),
    'tf_fixdur_trend':     ("Fixation-duration drift", "change in fixation length over the session"),
    'tf_longfix_run_max':  ("Prolonged-fixation runs", "longest stretch of extended fixations"),
    'ge_state_ent':        ("Gaze-location entropy", "how evenly gaze was spread across regions"),
    'ge_trans_ent':        ("Gaze-transition entropy", "unpredictability of moves between regions"),
    'ge_occ_gini':         ("Gaze-location concentration", "unevenness of time spent per region"),
    'ge_n_states_used':    ("Gaze coverage", "how many distinct regions were visited"),
}

_ARTIFACT = None


def load_artifacts():
    global _ARTIFACT
    if _ARTIFACT is None:
        if not os.path.exists(ARTIFACT_PATH):
            raise FileNotFoundError(
                f"Model artifact '{ARTIFACT_PATH}' not found. Place frozen_model.joblib "
                "beside this script or set FROZEN_MODEL_PATH.")
        _ARTIFACT = joblib.load(ARTIFACT_PATH)
    return _ARTIFACT


def model_info():
    A = load_artifacts()
    m = A["metrics"]
    return {
        "classifier": A["classifier"],
        "n_features": len(A["selected_features"]),
        "threshold": A["threshold"],
        "bands": {"no_refer_below": BAND_NOREFER, "refer_at_or_above": BAND_REFER},
        "quality_flag_below": Q_FLAG,
        "ood_max_abs_z": OOD_MAXZ,
        "development": {
            "n_train": A.get("n_train_subjects", len(A.get("train_subjects", []))),
            "n_test": m.get("n_test"),
        },
        "held_out_metrics": {
            "auc": round(m["auc"], 3), "auc_ci": [round(x, 2) for x in m["auc_ci"]],
            "sensitivity": round(m["sensitivity"], 3),
            "specificity": round(m["specificity"], 3),
            "accuracy": round(m["accuracy"], 3),
            "permutation_p": round(m.get("perm_p", float("nan")), 3),
        },
        "confound_adjusted": {
            "partial_r_dev": round(m.get("confound_check", {}).get("partial_r_dev", float("nan")), 3),
            "partial_p_dev": round(m.get("confound_check", {}).get("partial_p_dev", float("nan")), 4),
        },
        "disclaimer": ("Screening aid only. Not a diagnosis. An elevated result indicates "
                       "referral for formal assessment; a non-elevated result does not "
                       "exclude autism."),
    }


def _feature_vector(csv_path):
    rec = load_record(csv_path)
    df = rec["df"]
    f = compute_features(rec, None)
    f["quality"] = quality_score_v6(f)
    f.update(temporal_pupil_blink_features(df))
    f.update(grid_entropy_features(df))
    ch = rocket_channels(df)
    A = load_artifacts()
    rk = apply_kernels(ch, A["kernels"]) if ch is not None else np.zeros(len(A["kernels"]) * 2)
    return f, rk, df


def _band(p):
    if p >= BAND_REFER:   return "REFER"
    if p < BAND_NOREFER:  return "NO REFER"
    return "BORDERLINE"


def analyze_participant(csv_path, participant_name=None):
    A = load_artifacts()
    f, rk, df = _feature_vector(csv_path)

    Xh = pd.DataFrame([f]).reindex(columns=A["hc_cols"]).astype(float).fillna(0).to_numpy()
    Xh = Xh[:, A["candidate_idx"]][:, A["keep"]][:, A["cols"]]
    Xr = np.nan_to_num(rk[None, :], nan=0.0, posinf=0.0, neginf=0.0)

    names = A["selected_features"]
    z = A["sc_hc"].transform(Xh)[0]
    absz = np.abs(z)
    max_z = float(absz.max())
    out_of_distribution = max_z > OOD_MAXZ

    ph = np.mean([m.predict_proba(A["sc_hc"].transform(Xh))[0, 1] for m in A["models_hc"]])
    if A["fusion_w"] < 1:
        pr = np.mean([m.predict_proba(A["sc_rk"].transform(Xr))[0, 1] for m in A["models_rk"]])
        p = float(A["fusion_w"] * ph + (1 - A["fusion_w"]) * pr)
    else:
        p = float(ph)

    quality = float(f["quality"])
    low_quality = quality < Q_FLAG
    band = "NOT ASSESSABLE" if out_of_distribution else _band(p)

    contributions = []
    for j, nm in enumerate(names):
        label, desc = FEATURE_INFO.get(nm, (nm, ""))
        contributions.append({
            "feature": nm, "label": label, "description": desc,
            "std_dev_from_typical": round(float(z[j]), 2),
        })
    contributions.sort(key=lambda c: abs(c["std_dev_from_typical"]), reverse=True)

    return {
        "participant": participant_name or os.path.splitext(os.path.basename(csv_path))[0],
        "score": round(p, 3),
        "outcome": band,
        "out_of_distribution": out_of_distribution,
        "max_abs_z": round(max_z, 1),
        "ood_threshold": OOD_MAXZ,
        "ood_features": [contributions[i]["label"] for i in range(min(3, len(contributions)))]
                        if out_of_distribution else [],
        "data_sufficiency": round(quality, 3),
        "low_quality": low_quality,
        "n_trials": int(df["Trial"].nunique()) if "Trial" in df.columns else None,
        "top_features": contributions[:8],
        "bands": {"no_refer_below": BAND_NOREFER, "refer_at_or_above": BAND_REFER},
        "model_version": A.get("created", "frozen"),
    }


def analyze_batch(csv_paths):
    out = []
    for p in csv_paths:
        try:
            out.append(analyze_participant(p))
        except Exception as e:
            out.append({"participant": os.path.splitext(os.path.basename(p))[0],
                        "error": str(e)})
    return out