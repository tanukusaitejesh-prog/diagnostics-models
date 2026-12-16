"""ASD MRI model (Fusion 0.7664): loading it and scoring one person.

The model package (Fusion-07664-scan-preprocessing-and-weights.zip, unpacked into MODEL_DIR) is used unchanged:
    engine.py / predict.py / controls.py   the frozen site-adjusted fusion model and its explanations
    inference.py                            prediction(): adds asd_probability, threshold 0.5, asd_predicted
    preprocessing/raw.py                    BOLD -> 6,670 AAL connectivity values; FreeSurfer stats -> 185 measures
    results/                                the weights (checked against their SHA-256 when loaded)

Three ways to score, all ending in the same fusion model:
    score_prepared(case)                    a prepared case: metadata, motion, 185 anatomy values, 6,670 fc values
    score_scan(bold, tr, meta, anatomy)     a 4D resting-state BOLD NIfTI, processed here (minutes, CPU), plus the
                                            185 structural measures of the same person and visit
    anatomy_from_stats(lh, rh, aseg)        the 185 measures from FreeSurfer 5.1 stats files

The package needs scikit-learn 1.9.1 exactly, so this model runs in its own Python environment (venv-mri),
not the one the other five share.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
ATLAS_DIR = Path(os.getenv("ATLAS_DIR", str(MODEL_DIR / "atlas-data")))
NIFTI_SUFFIXES = (".nii", ".nii.gz")
META_FIELDS = ("case", "age_years", "sex_abide", "site_id")

M: dict = {}


def load_model() -> None:
    """Imports the package from MODEL_DIR. engine checks the weights' SHA-256 and the scikit-learn version."""
    if not (MODEL_DIR / "engine.py").is_file():
        raise FileNotFoundError(f"MODEL_DIR={MODEL_DIR} has no engine.py: unpack the Fusion zip there (setup.cmd does).")
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))   # the pickled bundle refers to the top-level module 'controls'
    import engine      # noqa: F401  loads and verifies the bundle
    import inference
    from preprocessing import raw
    M.update(engine=engine, inference=inference, raw=raw, names=list(engine.NAMES))
    try:
        raw.atlas_files(ATLAS_DIR)
        M["atlas"] = True
    except (FileNotFoundError, ValueError) as exc:
        M["atlas"] = False
        M["atlas_error"] = str(exc)
    demo = MODEL_DIR / "demo" / "case.json"
    M["demo"] = json.loads(demo.read_text(encoding="utf-8")) if demo.is_file() else None


def info() -> dict:
    engine = M["engine"]
    low, high = engine.REF.anchor_age_range
    return {
        "model": engine.MODEL, "weights_sha256": engine.WEIGHT_SHA, "threshold": 0.5,
        "anatomy_features": len(M["names"]), "fc_features": 6670, "atlas": "AAL SPM12 (116 regions)",
        "scan_input": bool(M.get("atlas")), "atlas_error": M.get("atlas_error"),
        "reference_age_range": [low, high], "fitted_sites": list(engine.REF.site_vocab),
        "validation": "ROC AUC 0.7664 on 137 development validation cases (original saved features)",
    }


def _summary(result: dict) -> dict:
    """The package's own result, plus a few fields the page and the DGX API read directly."""
    result["prediction"] = "ASD" if result["asd_predicted"] else "TD"
    for key, branch in (result.get("branches") or {}).items():
        result[f"{key}_log_odds"] = branch["log_odds"]
    return result


def score_prepared(case: dict) -> dict:
    if not isinstance(case, dict):
        raise ValueError("The prepared case must be a JSON object (see demo/case.json).")
    return _summary(M["inference"].prediction(case))


def check_meta(meta: dict) -> dict:
    meta = {k: meta.get(k) for k in META_FIELDS}
    M["engine"].check_meta(meta)
    return meta


def check_anatomy(anatomy: dict) -> dict:
    if isinstance(anatomy, dict) and isinstance(anatomy.get("anatomy"), dict):
        anatomy = anatomy["anatomy"]
    names = set(M["names"])
    if isinstance(anatomy, dict):
        missing = [n for n in M["names"] if n not in anatomy]
        extra = [k for k in anatomy if k not in names]
        if missing or extra:
            raise ValueError(f"Expected the 185 named structural measurements: {len(missing)} missing"
                             + (f" (first: {missing[0]})" if missing else "")
                             + (f", {len(extra)} unknown (first: {extra[0]})" if extra else "") + ".")
    M["engine"].check_anatomy(anatomy)
    return anatomy


def anatomy_from_stats(lh: str, rh: str, aseg: str) -> dict:
    """The 185 measures from FreeSurfer 5.1's lh.aparc.a2009s.stats, rh.aparc.a2009s.stats and aseg.stats."""
    folder = Path(tempfile.mkdtemp(prefix="mri_fs_"))
    try:
        stats = folder / "case" / "stats"
        stats.mkdir(parents=True)
        for src, name in ((lh, "lh.aparc.a2009s.stats"), (rh, "rh.aparc.a2009s.stats"), (aseg, "aseg.stats")):
            shutil.copyfile(src, stats / name)
        return M["raw"].anatomy_from_stats(folder / "case")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def header_tr(bold: str) -> float:
    """RepetitionTime in seconds from the NIfTI header, for scans sent without a BIDS sidecar."""
    import nibabel as nib
    try:
        img = nib.load(str(bold))
    except Exception as exc:
        raise ValueError("Could not read the scan as NIfTI. Send a 4D .nii or .nii.gz file.") from exc
    if len(img.shape) != 4:
        raise ValueError("The BOLD scan must be a 4D NIfTI (x, y, z, time).")
    unit = img.header.get_xyzt_units()[1]
    scale = {"sec": 1, "msec": 0.001, "usec": 0.000001}.get(unit)
    tr = float(img.header.get_zooms()[3]) * scale if scale else 0.0
    if not 0.1 <= tr < 5:
        raise ValueError("The scan header has no usable repetition time. Send the scan's BIDS .json sidecar (RepetitionTime).")
    return round(tr, 6)


def score_scan(bold: str, tr: float, meta: dict, anatomy: dict) -> dict:
    """Processes a 4D resting-state BOLD NIfTI (motion correction, MNI registration, cleaning, AAL connectivity)
    and scores it with the structural measures. Takes minutes on the CPU."""
    if not M.get("atlas"):
        raise ValueError("Scan input needs the AAL SPM12 atlas, which is not installed: "
                         f"{M.get('atlas_error') or ''} Run setup.cmd (it fetches the atlas once).")
    if not str(bold).lower().endswith(NIFTI_SUFFIXES):
        raise ValueError("The BOLD scan must be a 4D NIfTI file (.nii or .nii.gz).")
    meta = check_meta(meta)
    anatomy = check_anatomy(anatomy)
    folder = Path(tempfile.mkdtemp(prefix="mri_bold_"))
    try:
        sidecar = folder / "bold.json"
        sidecar.write_text(json.dumps({"RepetitionTime": tr}), encoding="utf-8")
        features = M["raw"].bold_features(Path(bold), sidecar, ATLAS_DIR)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    processing = features.pop("processing")
    case = dict(meta, **features, anatomy=anatomy, source="experimental_raw")
    result = M["inference"].prediction(case, {"fmri": processing, "anatomy_source": "uploaded"})
    return _summary(result)
