"""Depression - speech (SchNet audio + Bio_ClinicalBERT text fusion): inference as a Dockerized REST API, in the DGX sample-project format.

  POST /score           multipart/form-data with reqId and the inputs below. Returns
                        {"message": "Inference completed successfully", "output": {...}} (200), the output flat
                        (no nested JSON), or {"message": "Inference failed", "error": "..."} (500).
  GET|POST /health/hi   "Hello HH:MM:SS"
  GET /health/status    {"status": "loading" | "ready" | "error", "error": ...}

Inputs (form fields):
  reqId       required. Letters, digits, '-' and '_'.
  transcript  file, JSON: {"turns": [{"speaker": "interviewer" | "participant", "text": "..."}, ...]}
              (or a bare list of turns, or [{"prompt", "response"}]). Or send the same JSON as text in a
              'turns' field instead of the file.
  audio       optional file(s): speech of the participant, WAV, FLAC, OGG or MP3, 30 s or more per clip.
              Repeat the field for several clips. Without audio the audio model gives 0.5 and the result is weaker.
Run:  gunicorn api:app -b 0.0.0.0:5000 --workers=1 --threads=5  --access-logfile -
The model code is src/minds_model.py, the same file the MINDS FastAPI server (depression/speech/app.py) uses.
Its checkpoints are in src/checkpoints. The model loads in the background when the server starts; /score waits for it.
"""
import json
import math
import os
import re
import shutil
import sys
import threading
import traceback
from datetime import datetime

from flask import Flask, Response, jsonify, request
from werkzeug.utils import secure_filename

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(APP_DIR, "src")
UPLOAD_FOLDER = os.path.join(SRC_DIR, "data", "input")  # inputs are saved here as {reqId}_<name>, deleted after the request
os.environ.setdefault("MODEL_DIR", os.path.join(SRC_DIR, "checkpoints"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # Bio_ClinicalBERT is in src/checkpoints/clinical_bert_local
sys.path.insert(0, SRC_DIR)
import minds_model  # noqa: E402

app = Flask(__name__)
STATE = {"status": "loading", "error": None}
LOADED = threading.Event()
INFER_LOCK = threading.Lock()  # one inference at a time; gunicorn's threads answer /health meanwhile
LOAD_WAIT_SECONDS = 900


class InputError(ValueError):
    """A problem with the request that the caller can fix."""


def _load():
    try:
        minds_model.load_model()
        STATE["status"] = "ready"
        print("[api] model ready", flush=True)
    except Exception as exc:
        traceback.print_exc()
        STATE.update(status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        LOADED.set()


threading.Thread(target=_load, daemon=True).start()


# ---------------------------------------------------------------- request helpers
REQ_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def get_req_id() -> str:
    req_id = (request.form.get("reqId") or "").strip()
    if not req_id:
        raise InputError("Missing reqId in form data")
    if not REQ_ID.match(req_id):
        raise InputError("reqId may contain only letters, digits, '-' and '_' (at most 64 characters)")
    return req_id


def save_files(req_id: str, field: str, allowed: set, required: bool, many: bool = False) -> list:
    """Saves the uploads in `field` as src/data/input/{reqId}_<field>_<n>_<name>; returns their paths."""
    uploads = [f for f in request.files.getlist(field) if f and f.filename]
    if not uploads:
        if required:
            raise InputError(f"Missing {field} in form data (send it as a file)")
        return []
    if len(uploads) > 1 and not many:
        raise InputError(f"Send one file in {field}, not {len(uploads)}")
    paths = []
    for i, upload in enumerate(uploads):
        name = secure_filename(upload.filename) or field
        suffix = os.path.splitext(name)[1].lower()
        if allowed and suffix not in allowed:
            raise InputError(f"{field}: unsupported file type '{suffix or name}'. Expected one of: {', '.join(sorted(allowed))}")
        path = os.path.join(UPLOAD_FOLDER, f"{req_id}_{field}_{i}_{name}")
        upload.save(path)
        paths.append(path)
    return paths


def number(name: str, low: float, high: float, default=None):
    raw = (request.form.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise InputError(f"{name} must be a number, got '{raw}'") from None
    if not low <= value <= high:
        raise InputError(f"{name} must be between {low:g} and {high:g}, got {value:g}")
    return value


def flat(values: dict) -> dict:
    """The output must not be nested: lists become '; '-joined text, numpy numbers plain numbers."""
    out = {}
    for key, value in values.items():
        if isinstance(value, (list, tuple)):
            value = "; ".join(str(v) for v in value)
        elif hasattr(value, "item") and not isinstance(value, (str, bytes)):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if isinstance(value, dict):
            raise TypeError(f"output field {key} is nested")
        out[key] = value
    return out


def wait_for_model():
    if not LOADED.wait(LOAD_WAIT_SECONDS):
        raise RuntimeError("The model is still loading. Try again in a minute.")
    if STATE["status"] != "ready":
        raise RuntimeError(f"The model failed to load: {STATE['error']}")


def input_json_path(req_id: str) -> str:
    return os.path.join(UPLOAD_FOLDER, f"{req_id}_input.json")


def read_inputs(req_id: str) -> dict:
    with open(input_json_path(req_id), encoding="utf-8") as fh:
        return json.load(fh)


TRANSCRIPT_SUFFIXES = {".json", ".txt"}


def save_inputs(req_id: str) -> dict:
    return {"transcript": save_files(req_id, "transcript", TRANSCRIPT_SUFFIXES, required=False),
            "audio": save_files(req_id, "audio", minds_model.AUDIO_SUFFIXES, required=False, many=True)}


def check_fields(fields: dict):
    pass


def predict_depression(req_id: str) -> dict:
    inputs = read_inputs(req_id)
    files, fields = inputs["files"], inputs["fields"]
    if files["transcript"]:
        with open(files["transcript"][0], encoding="utf-8-sig") as fh:
            raw = fh.read()
    else:
        raw = fields.get("turns")
    if not raw or not raw.strip():
        raise InputError("Send the interview as a 'transcript' file (JSON) or as JSON text in a 'turns' field")
    try:
        turns = minds_model.parse_turns(raw)
    except json.JSONDecodeError as exc:
        raise InputError(f"The transcript is not valid JSON: {exc}") from None
    except (TypeError, AttributeError) as exc:
        raise InputError(f"The transcript is not a list of turns: {exc}") from None
    with INFER_LOCK:
        r = minds_model.analyze(turns, files["audio"])
    return {
        "classification": r["classification"],
        "fusion_prob": r["fusion_prob"],
        "threshold_used": r["threshold_used"],
        "ling_prob": r["ling_prob"],
        "schnet_prob": r["schnet_prob"],
        "phq8_est": r["phq8_est"],
        "audio_used": r["audio_used"],
        "audio_clips": r["audio_clips"],
        "turns_used": r["turns_used"],
        "participant_words": r["participant_words"],
        "warnings": r["warnings"],
        "device": r["device"],
        "seconds": r["seconds"],
    }


# ---------------------------------------------------------------- routes
@app.route("/score", methods=["POST"])
def score() -> Response:
    req_id = None
    try:
        req_id = get_req_id()
        inputs = {"fields": {k: v for k, v in request.form.items() if k != "reqId"}, "files": save_inputs(req_id)}
        with open(input_json_path(req_id), "w", encoding="utf-8") as fh:  # the template's {reqId} input record
            json.dump(inputs, fh)
        check_fields(inputs["fields"])
        wait_for_model()
        result = predict_depression(req_id)
        return jsonify({"message": "Inference completed successfully", "output": flat(result)}), 200
    except InputError as exc:  # a request problem the caller can fix: one log line, no traceback
        print(f"[api] {req_id or '-'}: {exc}", flush=True)
        return jsonify({"message": "Inference failed", "error": f"{exc}"}), 500
    except ValueError as exc:  # the model could not score this input: the message says why
        traceback.print_exc()
        return jsonify({"message": "Inference failed", "error": f"{exc}"}), 500
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"message": "Inference failed", "error": f"{type(exc).__name__}: {exc}"}), 500
    finally:
        if req_id:
            for name in os.listdir(UPLOAD_FOLDER):
                if name.startswith(req_id + "_"):
                    path = os.path.join(UPLOAD_FOLDER, name)
                    if os.path.isdir(path):
                        shutil.rmtree(path, ignore_errors=True)
                    elif os.path.exists(path):
                        os.remove(path)


@app.route("/health/<sample>", methods=["GET", "POST"])
def samplescore(sample) -> Response:
    if sample == "hi":
        return f"Hello {datetime.now().strftime('%H:%M:%S')}"
    if sample == "status":
        return jsonify(STATE)
    return jsonify({"error": "Unauthorized access"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
