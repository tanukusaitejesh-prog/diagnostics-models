"""ASD MRI model server (Fusion 0.7664): resting-state fMRI connectivity + structural MRI -> ASD research score.

Inputs (POST /api/v1/analyze, multipart form), one of:
    case                        a prepared case JSON (demo/case.json is the schema): metadata, motion, the 185
                                structural measures and the 6,670 connectivity values. Scores in a second.
    bold (+ sidecar or tr)      a 4D resting-state BOLD NIfTI (.nii / .nii.gz), at least 55 frames. Its
                                RepetitionTime comes from the BIDS .json sidecar, the tr field, or the header. Processed
                                here on the CPU: several minutes.
      with the structural measures of the same person and visit, either
        anatomy                 a JSON object of the 185 measures (mm and mm3; null only for absent thickness)
        lh_stats, rh_stats, aseg_stats   FreeSurfer 5.1 lh.aparc.a2009s.stats, rh.aparc.a2009s.stats, aseg.stats
      and the metadata fields age_years, sex_abide (1 male, 2 female, ABIDE coding), site_id, case_id.

Research model for the ABIDE ASD label (ROC AUC 0.7664 on 137 development validation cases). Not a diagnosis.

Run:  PORT=8006 python app.py   (in venv-mri: the package needs scikit-learn 1.9.1)
Env:  MODEL_DIR (the unpacked Fusion package; default /models)  ATLAS_DIR (AAL SPM12; default MODEL_DIR/atlas-data)
      PORT (8000)  API_KEYS (comma-separated; empty = open)  CORS_ORIGINS (default *)  MAX_UPLOAD_MB (1024)
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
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
SERVICE = "asd_mri"
CONDITION = "asd"
NAME = "MRI - resting-state fMRI + structural MRI fusion (Fusion 0.7664)"
VERSION = "1.0.0"

API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "1024")) * 1024 * 1024)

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
    filename = (upload.filename or "").lower()
    suffix = ".nii.gz" if filename.endswith(".nii.gz") else (Path(filename).suffix or default_suffix)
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
    if M.get("engine"):
        body.update(model=M["engine"].MODEL, scan_input=bool(M.get("atlas")))
    return JSONResponse(body, status_code=200 if STATE["status"] == "ready" else 503)


# =============================================================================
# Model code: minds_model.py
# =============================================================================
from minds_model import (M, MODEL_DIR, anatomy_from_stats, header_tr, info, load_model,  # noqa: E402,F401
                         score_prepared, score_scan)


# =============================================================================
# Routes
# =============================================================================
@app.get("/hub/info")
def hub_info():
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "endpoints": {"predict": "/api/v1/analyze", "anatomy": "/api/v1/anatomy", "sample": "/sample", "health": "/health"},
        "inputs": {
            "prepared": {"field": "case", "accept": [".json"], "shape": "demo/case.json: metadata, mean_fd, usable_frames, "
                                                                          "tensor_tr, 185 anatomy values, 6,670 fc values"},
            "scan": {"bold": [".nii", ".nii.gz"], "tr": "optional: 'sidecar' (BIDS .json) or 'tr' (seconds); else the header",
                     "anatomy": "JSON of the 185 measures, or lh_stats + rh_stats + aseg_stats (FreeSurfer 5.1)",
                     "metadata": ["age_years", "sex_abide (1 male, 2 female)", "site_id", "case_id"]},
        },
        "model": info() if M.get("engine") else None,
    }


@app.get("/sample", dependencies=[Depends(require_key), Depends(require_ready)])
def sample():
    if not M.get("demo"):
        raise HTTPException(404, "The package has no demo case.")
    return M["demo"]


def _json_file(path: str, what: str) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"The {what} is not valid JSON: {exc}")
    if not isinstance(value, dict):
        raise ValueError(f"The {what} must be a JSON object.")
    return value


def _number(name: str, text: str, integer: bool = False):
    text = (text or "").strip()
    if not text:
        raise ValueError(f"Enter {name}.")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name} must be a number.")
    if integer:
        if value != int(value):
            raise ValueError(f"{name} must be a whole number.")
        return int(value)
    return int(value) if value == int(value) else value


@app.post("/api/v1/analyze", dependencies=[Depends(require_key), Depends(require_ready)])
def analyze(case: Optional[UploadFile] = File(None, description="Prepared case JSON (demo/case.json schema)"),
            bold: Optional[UploadFile] = File(None, description="4D resting-state BOLD NIfTI (.nii / .nii.gz)"),
            sidecar: Optional[UploadFile] = File(None, description="The BOLD scan's BIDS .json sidecar (RepetitionTime)"),
            tr: str = Form("", description="RepetitionTime in seconds, if no sidecar is sent"),
            anatomy: Optional[UploadFile] = File(None, description="JSON of the 185 structural measures"),
            lh_stats: Optional[UploadFile] = File(None, description="FreeSurfer 5.1 lh.aparc.a2009s.stats"),
            rh_stats: Optional[UploadFile] = File(None, description="FreeSurfer 5.1 rh.aparc.a2009s.stats"),
            aseg_stats: Optional[UploadFile] = File(None, description="FreeSurfer 5.1 aseg.stats"),
            case_id: str = Form("", description="Short non-identifying case key (letters, digits, - and _)"),
            age_years: str = Form(""), sex_abide: str = Form("", description="1 male, 2 female (ABIDE coding)"),
            site_id: str = Form("", description="Acquisition site identifier")):
    folder = tempfile.mkdtemp(prefix="mri_")
    try:
        t0 = time.time()
        if case is not None and case.filename:
            prepared = _json_file(save_upload(case, folder, "case", {".json"}, ".json"), "case file")
            with INFER_LOCK:
                result = score_prepared(prepared)
            result["mode"] = "prepared"
        elif bold is not None and bold.filename:
            bold_path = save_upload(bold, folder, "bold", {".nii", ".nii.gz"}, ".nii")
            if sidecar is not None and sidecar.filename:
                repetition = _json_file(save_upload(sidecar, folder, "sidecar", {".json"}, ".json"), "sidecar").get("RepetitionTime")
                if type(repetition) not in (int, float):
                    raise ValueError("The sidecar has no RepetitionTime (seconds).")
            elif (tr or "").strip():
                repetition = _number("the repetition time (TR, seconds)", tr)
            else:
                repetition = header_tr(bold_path)
            stats = [f for f in (lh_stats, rh_stats, aseg_stats) if f is not None and f.filename]
            if anatomy is not None and anatomy.filename:
                values = _json_file(save_upload(anatomy, folder, "anatomy", {".json"}, ".json"), "structural measures file")
                source = "anatomy JSON"
            elif len(stats) == 3:
                paths = [save_upload(f, folder, n, {".stats", ".txt"}, ".stats") for f, n in zip(stats, ("lh", "rh", "aseg"))]
                values = anatomy_from_stats(*paths)
                source = "FreeSurfer 5.1 stats"
            elif stats:
                raise ValueError("Send all three FreeSurfer stats files: lh.aparc.a2009s.stats, rh.aparc.a2009s.stats and aseg.stats.")
            else:
                raise ValueError("The fusion score also needs the structural measures of the same person and visit: "
                                 "a 185-measure JSON, or the three FreeSurfer 5.1 stats files.")
            label = (case_id or Path(bold.filename).name.split(".")[0]).strip()
            label = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:36] or "case"
            meta = {"case": label, "age_years": _number("the age in years", age_years),
                    "sex_abide": _number("sex (1 male, 2 female)", sex_abide, integer=True),
                    "site_id": (site_id or "").strip()}
            if not meta["site_id"]:
                raise ValueError("Enter the acquisition site ID (letters, digits, '_', '.', ':' or '-').")
            with INFER_LOCK:
                result = score_scan(bold_path, repetition, meta, values)
            result["mode"] = "scan"
            result["anatomy_input"] = source
        else:
            raise ValueError("Send a prepared case JSON ('case'), or a BOLD scan ('bold') with its TR and the structural measures.")
        result["seconds"] = round(time.time() - t0, 2)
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


@app.post("/api/v1/anatomy", dependencies=[Depends(require_key), Depends(require_ready)])
def anatomy_route(lh_stats: UploadFile = File(...), rh_stats: UploadFile = File(...), aseg_stats: UploadFile = File(...)):
    """The 185 structural measures from the three FreeSurfer 5.1 stats files, as the JSON the analyze route takes."""
    folder = tempfile.mkdtemp(prefix="mri_fs_")
    try:
        paths = [save_upload(f, folder, n, {".stats", ".txt"}, ".stats") for f, n in zip((lh_stats, rh_stats, aseg_stats), ("lh", "rh", "aseg"))]
        return jsonable({"anatomy": anatomy_from_stats(*paths), "source": "freesurfer_5_1_stats"})
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
