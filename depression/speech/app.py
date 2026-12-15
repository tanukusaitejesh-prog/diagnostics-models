"""Depression (speech) model server: SchNet audio + Bio_ClinicalBERT text, fused by an MLP.

Model code is unchanged from Colab_Depression_Fusion_Inference_FIXED.ipynb (archive/colab-notebooks/).

MODEL_DIR must contain (any sub-folder is fine, files are searched recursively):
    fold_1_schnet.pth  depression_model_v11.pkl  fusion_model_v1.pkl
    clinical_bert_local/    optional; without it Bio_ClinicalBERT is downloaded from Hugging Face

Run:  MODEL_DIR=/path/to/artifacts PORT=8001 python app.py
Env:  MODEL_DIR (default /models)  PORT (8000)  API_KEYS (comma-separated; empty = open)
      CORS_ORIGINS (default *)  MAX_UPLOAD_MB (100)  DEVICE (auto | cpu | cuda)
"""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import shutil
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader, APIKeyQuery
from pydantic import BaseModel

# =============================================================================
# Service plumbing (same block in every model server)
# =============================================================================
SERVICE = "depression_speech"
CONDITION = "depression"
NAME = "Depression - speech (SchNet audio + Bio_ClinicalBERT text fusion)"
VERSION = "2.0.0"

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024)

STATE = {"status": "loading", "error": None, "load_seconds": None}
INFER_LOCK = threading.Lock()  # one inference at a time per process; scale with replicas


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
    except Exception as exc:  # keep serving /hub/info so the frontend can show the reason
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
    body = {"status": STATE["status"], "error": STATE["error"]}
    return JSONResponse(body, status_code=200 if STATE["status"] == "ready" else 503)


# =============================================================================
# Model code (from the notebook)
# =============================================================================
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchaudio.transforms as T  # noqa: E402
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # noqa: E402

_dev = os.getenv("DEVICE", "auto")
DEVICE = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if _dev == "auto" else _dev)
vader = SentimentIntensityAnalyzer()

SADNESS = set('sad sorrow unhappy miserable grief cry tears hopeless despair broken empty numb dark bleak gloomy depressed depression down low lost alone lonely isolated worthless useless failure failed helpless trapped stuck meaningless pointless nothing nobody never always forever anymore'.split())
ANHEDONIA = set('enjoy enjoyed enjoyment pleasure fun interest interested hobby hobbies motivation motivated excited excitement care caring want wanted desire passion engaged engagement social friends family activities activity'.split())
SOMATIC = set('sleep sleeping slept insomnia tired tiredness exhausted exhaustion fatigue fatigued energy energetic appetite eating weight concentration concentrate focus focused distracted distraction slow sluggish heavy ache aching pain painful headache stomach body physical restless restlessness agitated agitation'.split())
COGNITIVE = set('think thinking thought thoughts mind mental forget forgetting forgetful memory remember remembering confused confusion unclear difficult difficulty hard struggle struggling overwhelmed overwhelming worry worrying worried ruminate ruminating rumination doubt doubting uncertain uncertainty blame blaming regret regretting should must never always everyone nobody nothing everything'.split())
POS_AFFECT = set('good great happy wonderful love enjoy fine okay well nice better best exciting positive grateful comfortable relaxed fortunate lucky appreciate glad hope hopeful motivated energetic calm peaceful content pleased satisfied proud confident strong healthy'.split())
DISFLUENCY = set('um uh uhh umm hmm mhm mm uh-huh hm'.split())
FP_WORDS = set('i me my myself mine'.split())
HEDGES = set('maybe perhaps possibly probably might could sometimes kind sort roughly approximately around about somewhat rather fairly like'.split())
CERTAINTY = set('definitely certainly absolutely clearly obviously always never every all none must will know sure certain exactly completely totally entirely really truly'.split())
FUNCTION_WORDS = set('a an the is are was were be been being have has had do does did will would could should may might shall can and but or nor for yet so at by from in into of on to with i me my we our you your he she it they them their this that these those not no if as than then when while where who which what how just also'.split())
SUBORD_CONJ = set('because although though even while since if unless until when whenever where wherever whether as after before once so than that despite however whereas'.split())
PHQ_DOMAINS = [set(x.split()) for x in ['little interest pleasure enjoy', 'feeling down depressed hopeless', 'sleep sleeping tired fatigue', 'appetite eating weight', 'failure worthless guilty', 'concentrate focus', 'slow restless', 'dead suicide self harm']]


def word_tokens(text):
    return re.findall(r"[a-zA-Z']+", text.lower())


def turn_ttr(text):
    words = word_tokens(text); return len(set(words)) / max(len(words), 1)


def turn_filler_ratio(text):
    words = word_tokens(text); return sum(w in DISFLUENCY for w in words) / max(len(words), 1)


def is_open_question(text):
    return '?' in text and bool(re.search(r'\b(what|why|how|tell|describe|when|where)\b', text.lower()))


def linreg_slope(values):
    return float(np.polyfit(np.arange(len(values)), values, 1)[0]) if len(values) > 1 else 0.0


def extract_ling_features(rec):
    turns, patient_text = rec['turns'], rec['patient_text']
    words = word_tokens(patient_text); sentences = [s.strip() for s in re.split(r'[.!?]+', patient_text) if s.strip()]
    n_words, n_sents = max(len(words), 1), max(len(sentences), 1); sent_lens = [len(word_tokens(s)) for s in sentences] or [0]
    pat = [t for t in turns if t['speaker'] == 'participant']; inter = [t for t in turns if t['speaker'] == 'interviewer']; n_pat, n_int = max(len(pat), 1), max(len(inter), 1)
    counts = [sum(w in group for w in words) for group in (SADNESS, ANHEDONIA, SOMATIC, COGNITIVE, POS_AFFECT, DISFLUENCY, FP_WORDS)]
    sad, anh, som, cog, pos, dis, fp = counts; rates = [v / n_words for v in counts]
    sad_r, anh_r, som_r, cog_r, pos_r, dis_r, fp_r = rates; neg = sad + som + cog; neg_r = neg / n_words
    wc = {}; [wc.__setitem__(w, wc.get(w, 0) + 1) for w in words]
    texts = [t['text'] for t in pat]; ttrs = [turn_ttr(t) for t in texts] or [0.0]; fillers = [turn_filler_ratio(t) for t in texts] or [0.0]
    turn_vars = [float(np.var([len(word_tokens(s)) for s in re.split(r'[.!?]+', t) if s.strip()] or [len(word_tokens(t))])) for t in texts] or [0.0]
    seen, novelty = set(), []
    for text in texts:
        tw = set(word_tokens(text)); novelty.append(len(tw - seen) / max(len(tw), 1)); seen |= tw
    novelty = novelty or [1.0]; monotony = sum(bool(set(word_tokens(texts[i - 1])) & set(word_tokens(texts[i]))) for i in range(1, len(texts))) / max(len(texts) - 1, 1)
    scores = [vader.polarity_scores(t)['compound'] for t in texts] or [0.0]; third_turn = max(len(scores) // 3, 1)
    pat_lens = [len(word_tokens(t)) for t in texts] or [0]; int_lens = [len(word_tokens(t['text'])) for t in inter] or [1]
    elab = [len(word_tokens(turns[i]['text'])) / max(len(word_tokens(turns[i - 1]['text'])), 1) for i in range(1, len(turns)) if turns[i]['speaker'] == 'participant' and turns[i - 1]['speaker'] == 'interviewer'] or [1.0]
    open_elab = [x for i, x in enumerate(elab) if i < len(inter) and is_open_question(inter[i]['text'])] or [1.0]
    closed_elab = [x for i, x in enumerate(elab) if i >= len(inter) or not is_open_question(inter[i]['text'])] or [1.0]
    q = max(n_pat // 4, 1)

    def sadness_rate(items):
        ws = word_tokens(' '.join(t['text'] for t in items)); return sum(w in SADNESS for w in ws) / max(len(ws), 1)
    quarters = [sadness_rate(pat[i * q:(i + 1) * q]) for i in range(4)]
    neg_third = max(len(words) // 3, 1); neg_early = sum(w in SADNESS or w in SOMATIC for w in words[:neg_third]) / neg_third; neg_late = sum(w in SADNESS or w in SOMATIC for w in words[-neg_third:]) / neg_third
    moving = [turn_ttr(' '.join(texts[i:i + 5])) for i in range(max(len(texts) - 4, 0))] or [float(np.mean(ttrs))]
    values = [
        len(set(words)) / n_words, np.mean([len(w) for w in words]) if words else 0, n_words / n_sents, np.std(sent_lens), sad_r, anh_r, som_r, cog_r, pos_r, dis_r, fp_r, neg_r / max(pos_r, .001), np.log1p(n_words), np.log1p(neg), sum(x <= 4 for x in sent_lens) / n_sents, n_sents / max(np.log1p(n_words), 1), sum(any(w in SADNESS or w in SOMATIC or w in COGNITIVE for w in word_tokens(s)) for s in sentences) / n_sents, sum(x > 2 for x in wc.values()) / max(len(wc), 1), patient_text.count('?') / n_sents,
        np.clip(neg / 5, 0, 1), np.clip(neg / 10, 0, 1), np.clip(neg / 15, 0, 1), sad_r * fp_r, sum(x > 0 for x in [sad, anh, som, cog]) / 4, neg_r * fp_r,
        np.mean(scores), np.std(scores), np.min(scores), np.max(scores), np.mean(scores[:third_turn]), np.mean(scores[-third_turn:]), np.mean(scores[-third_turn:]) - np.mean(scores[:third_turn]), sum(x < -.3 for x in scores) / len(scores), sum(x > .3 for x in scores) / len(scores), np.mean(scores) * fp_r, np.max(scores) - np.min(scores),
        -1, 0, -1, 0, 0, -1, 0, 0, 0, 0,
        np.mean(pat_lens), np.std(pat_lens), sum(x <= 5 for x in pat_lens) / n_pat, sum(x > 50 for x in pat_lens) / n_pat, sum(pat_lens) / max(sum(pat_lens) + sum(int_lens), 1), float(n_pat), float(n_int), float(n_pat) / max(len(turns), 1), sum(any(w in domain for w in words) for domain in PHQ_DOMAINS) / 8, sum(is_open_question(t['text']) for t in inter) / n_int,
        np.mean(elab), np.std(elab), np.percentile(elab, 25), np.percentile(elab, 75), np.percentile(elab, 75) - np.percentile(elab, 25), np.min(elab), np.mean(open_elab), np.mean(closed_elab), np.mean(open_elab) / max(np.mean(closed_elab), .1), linreg_slope(elab), *quarters, max(quarters) - min(quarters), neg_early, neg_late, neg_late - neg_early,
        np.log1p(sad), np.log1p(som), np.log1p(cog), np.log1p(anh), np.log1p(dis), np.log1p(fp), np.log1p(n_words), np.mean(ttrs), np.std(ttrs), np.min(ttrs), np.mean(turn_vars), np.mean(fillers), np.std(fillers), np.mean(novelty), monotony, np.mean(moving), np.min(moving), moving[-1] - moving[0], (1 - np.mean(ttrs)) * .4 + np.mean(fillers) * .3 + (1 - np.mean(novelty)) * .3, (np.max(scores) - np.min(scores)) * (1 - np.mean(ttrs)),
        sum(w in SUBORD_CONJ for w in words) / n_sents, np.mean([x for x in sent_lens if x > 10] or [0]), sum(w not in FUNCTION_WORDS for w in words) / n_words, sum(w in HEDGES for w in words) / n_words, sum(w in CERTAINTY for w in words) / n_words, linreg_slope(pat_lens), 0,
    ]
    return np.asarray(values, dtype=np.float32)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_fc = nn.Sequential(nn.Conv2d(channels, channels // reduction, 1, bias=False), nn.ReLU(), nn.Conv2d(channels // reduction, channels, 1, bias=False))
        self.spatial_conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.post_conv = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        x = x * torch.sigmoid(self.channel_fc(x.mean((2, 3), keepdim=True)) + self.channel_fc(x.amax((2, 3), keepdim=True)))
        x = x * torch.sigmoid(self.spatial_conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return F.relu(self.post_conv(x))


class SchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=512, n_mels=64)
        self.db = T.AmplitudeToDB(top_db=80)

        def block(a, b, stride=1):
            return nn.Sequential(nn.Conv2d(a, b, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(b))
        self.conv1a, self.conv1b = block(1, 32), block(32, 32)
        self.conv2a, self.conv2b = block(32, 64, 2), block(64, 64)
        self.conv3a, self.conv3b = block(64, 128, 2), block(128, 128)
        self.conv4a, self.conv4b = block(128, 256, 2), block(256, 256)
        self.skip1 = nn.Sequential(nn.Conv2d(32, 256, 1, stride=8, bias=False), nn.BatchNorm2d(256))
        self.skip2 = nn.Sequential(nn.Conv2d(64, 256, 1, stride=4, bias=False), nn.BatchNorm2d(256))
        self.skip3 = nn.Sequential(nn.Conv2d(128, 256, 1, stride=2, bias=False), nn.BatchNorm2d(256))
        self.conv5, self.conv6, self.conv7, self.conv8 = block(1024, 256), block(256, 256), block(256, 256), block(256, 256)
        self.attention = CBAM(256)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.BatchNorm1d(256), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(.4), nn.Linear(128, 1))

    def forward(self, wav):
        x = self.db(self.mel(wav)).unsqueeze(1)
        x1 = F.relu(self.conv1b(F.relu(self.conv1a(x))))
        x2 = F.relu(self.conv2b(F.relu(self.conv2a(x1))))
        x3 = F.relu(self.conv3b(F.relu(self.conv3a(x2))))
        x4 = F.relu(self.conv4b(F.relu(self.conv4a(x3))))
        out = self.attention(F.relu(self.conv8(F.relu(self.conv7(F.relu(self.conv6(F.relu(self.conv5(torch.cat([x4, self.skip1(x1), self.skip2(x2), self.skip3(x3)], 1))))))))))
        out = self.classifier[0](out).flatten(1)
        return self.classifier[5](self.classifier[4](self.classifier[3](self.classifier[2](self.classifier[1](out))))).squeeze(1)


class FusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(.3), nn.Linear(16, 8), nn.ReLU())
        self.cls_head = nn.Linear(8, 1)
        self.reg_head = nn.Linear(8, 1)

    def forward(self, x):
        h = self.net(x)
        return self.cls_head(h).squeeze(1), self.reg_head(h).squeeze(1)


M: dict = {}  # loaded artifacts


def find_file(name: str) -> Path:
    for p in (MODEL_DIR / name, MODEL_DIR / "models" / name):
        if p.exists():
            return p
    matches = sorted(MODEL_DIR.rglob(name)) if MODEL_DIR.exists() else []
    if matches:
        return matches[0]
    raise FileNotFoundError(f"{name} not found under MODEL_DIR={MODEL_DIR}")


def load_model():
    from transformers import AutoModel, AutoTokenizer
    with open(find_file("fusion_model_v1.pkl"), "rb") as fh:
        M["fusion"] = pickle.load(fh)
    with open(find_file("depression_model_v11.pkl"), "rb") as fh:
        M["ling"] = pickle.load(fh)
    schnet = SchNet().to(DEVICE)
    # The checkpoint omits the mel-spectrogram buffers (they are rebuilt in __init__), so strict
    # loading is impossible; anything else missing or unexpected means a wrong checkpoint.
    res = schnet.load_state_dict(torch.load(find_file("fold_1_schnet.pth"), map_location=DEVICE), strict=False)
    missing = [k for k in res.missing_keys if not k.startswith(("mel.", "db."))]
    if missing or res.unexpected_keys:
        raise RuntimeError(f"SchNet checkpoint does not match the architecture: missing={missing[:5]}, unexpected={res.unexpected_keys[:5]}")
    M["schnet"] = schnet.eval()
    fusion = FusionMLP().to(DEVICE)
    fusion.load_state_dict(M["fusion"]["fusion_mlp_state"])
    M["fusion_mlp"] = fusion.eval()
    local = next((p for p in (MODEL_DIR / "clinical_bert_local", MODEL_DIR / "models" / "clinical_bert_local") if p.exists()), None)
    src = str(local) if local else "emilyalsentzer/Bio_ClinicalBERT"
    M["tokenizer"] = AutoTokenizer.from_pretrained(src, local_files_only=bool(local))
    M["bert"] = AutoModel.from_pretrained(src, local_files_only=bool(local)).to(DEVICE).eval()
    M["bert_source"] = "local" if local else "huggingface"


@torch.no_grad()
def embed_text(text):
    tok, bert = M["tokenizer"], M["bert"]
    ids = tok(text, add_special_tokens=False)['input_ids']
    if not ids:
        return np.zeros(768, np.float32)
    chunks = []
    for start in range(0, len(ids), 256):
        chunk = [tok.cls_token_id] + ids[start:start + 510] + [tok.sep_token_id]
        pad = [tok.pad_token_id or 0] * (512 - len(chunk))
        input_ids = torch.tensor([chunk + pad], device=DEVICE)
        attn_mask = torch.tensor([[1] * len(chunk) + [0] * len(pad)], device=DEVICE)
        out = bert(input_ids=input_ids, attention_mask=attn_mask)
        chunks.append(out.last_hidden_state[0, 0].cpu().numpy())
        if start + 510 >= len(ids):
            break
    return np.mean(chunks, 0).astype(np.float32)


@torch.no_grad()
def compute_schnet_prob(audio_paths):
    logits = []
    for p in audio_paths:
        try:
            data, sr = sf.read(p, dtype='float32')
            wav = torch.from_numpy(data)
        except Exception:  # formats libsndfile cannot read (mp3, m4a, webm)
            import torchaudio
            wav_ta, sr = torchaudio.load(p)
            wav = wav_ta.T
        wav = wav.unsqueeze(0) if wav.dim() == 1 else wav.T.mean(0, keepdim=True)
        if sr != 16000:
            wav = T.Resample(sr, 16000)(wav)
        length = 480010
        starts = [0] if wav.shape[1] <= length else np.linspace(0, wav.shape[1] - length, 5, dtype=int)
        for start in starts:
            piece = wav[:, start:start + length]
            piece = F.pad(piece, (0, max(0, length - piece.shape[1])))
            logits.append(M["schnet"](piece.to(DEVICE)).item())
    if not logits:
        return 0.5, False  # the notebook's neutral default when there is no audio
    return float(torch.sigmoid(torch.tensor(np.mean(logits))).item()), True


def predict_depression(turns, audio_paths):
    ling, fusion = M["ling"], M["fusion"]
    patient_text = ' '.join(t['text'] for t in turns if t['speaker'] == 'participant').strip()
    rich = extract_ling_features({'turns': turns, 'patient_text': patient_text})
    scaled_rich = ling['scaler_rich'].transform(rich[ling['feature_mask']].reshape(1, -1))
    scaled_bert = ling['scaler_bert'].transform(ling['svd'].transform(embed_text(patient_text).reshape(1, -1)))
    raw_prob = ling['logreg'].predict_proba(np.concatenate([scaled_rich, scaled_bert], 1))[0, list(ling['logreg'].classes_).index(1)]
    ling_prob = float(ling['platt_calibrator'].predict_proba([[raw_prob]])[0, 1])

    sch_prob, audio_used = compute_schnet_prob(audio_paths)

    meta = torch.tensor([[sch_prob, ling_prob, abs(sch_prob - ling_prob), sch_prob * ling_prob]], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        cls_logit, _ = M["fusion_mlp"](meta)
    fusion_prob = float(torch.sigmoid(cls_logit).item())
    threshold = float(fusion['thresh_youden'])
    return {
        'classification': "DEPRESSED" if fusion_prob >= threshold else "NON-DEPRESSED",
        'fusion_prob': fusion_prob,
        'ling_prob': ling_prob,
        'schnet_prob': sch_prob,
        'audio_used': audio_used,
        'phq8_est': float(fusion['iso_severity'].predict([fusion_prob])[0]),
        'threshold_used': threshold,
        'device': str(DEVICE),
    }


# =============================================================================
# Routes
# =============================================================================
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".webm", ".aiff", ".aif"}


@app.get("/hub/info")
def hub_info():
    return {
        "hub_version": 2, "service": SERVICE, "condition": CONDITION, "name": NAME, "version": VERSION,
        "status": STATE["status"], "error": STATE["error"], "requires_api_key": bool(API_KEYS),
        "device": str(DEVICE), "bert_source": M.get("bert_source"),
        # validation numbers stored inside the fusion pickle at training time (leave-one-out)
        "metrics": jsonable({k: M["fusion"].get(k) for k in ("auc_loo", "sens_youden", "spec_youden", "N_train")}) if "fusion" in M else None,
        "endpoints": {"predict": "/predict", "predict_json": "/predict/json", "health": "/health"},
        "inputs": {"turns": "JSON list of {speaker: interviewer|participant, text}", "audio": "0..n speech clips (16 kHz WAV preferred)"},
    }


def parse_turns(raw) -> list[dict]:
    """Accepts [{speaker, text}], [{prompt, response}] or {"turns": [...]}."""
    data = json.loads(raw) if isinstance(raw, str) else raw
    if isinstance(data, dict):
        data = data.get("turns") or data.get("prompt_responses") or []
    out = []
    for t in data or []:
        if "speaker" in t:
            who = str(t["speaker"]).strip().lower()
            out.append({"speaker": "participant" if who in ("participant", "patient", "user", "p") else "interviewer",
                        "text": str(t.get("text", ""))})
        else:
            out += [{"speaker": "interviewer", "text": str(t.get("prompt", ""))},
                    {"speaker": "participant", "text": str(t.get("response", ""))}]
    out = [t for t in out if t["text"].strip()]
    if not any(t["speaker"] == "participant" for t in out):
        raise HTTPException(400, "Provide at least one participant response.")
    return out


def run(turns, paths):
    with INFER_LOCK:
        t0 = time.time()
        result = predict_depression(turns, paths)
    n_words = len(word_tokens(' '.join(t['text'] for t in turns if t['speaker'] == 'participant')))
    warnings = []
    if not result["audio_used"]:
        warnings.append("No usable audio: the audio score is the notebook's neutral 0.5 placeholder, which the "
                        "fusion model never saw in training, so the fused result is unreliable. Add a speech recording.")
    if n_words < 50:
        warnings.append(f"Very short transcript ({n_words} participant words). The linguistic model was trained on "
                        "full clinical interviews, so short answers are far outside its training data.")
    result.update(audio_clips=len(paths), turns_used=len(turns), participant_words=n_words,
                  warnings=warnings, seconds=round(time.time() - t0, 2))
    return jsonable(result)


@app.post("/predict", dependencies=[Depends(require_key), Depends(require_ready)])
def predict(turns: str = Form(..., description='JSON list of {"speaker", "text"}'),
            audio: Optional[List[UploadFile]] = File(None)):
    try:
        parsed = parse_turns(turns)
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(400, f"Invalid 'turns' JSON: {exc}")
    folder = tempfile.mkdtemp(prefix="dep_")
    try:
        paths = [save_upload(f, folder, f"clip_{i}", AUDIO_SUFFIXES, ".wav") for i, f in enumerate(audio or []) if f and f.filename]
        return run(parsed, paths)
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {exc}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class TextRequest(BaseModel):
    turns: Optional[list] = None
    prompt_responses: Optional[list] = None


@app.post("/predict/json", dependencies=[Depends(require_key), Depends(require_ready)])
def predict_json(req: TextRequest):
    """Text-only prediction (no audio; the audio model then contributes its neutral 0.5)."""
    parsed = parse_turns({"turns": req.turns or req.prompt_responses or []})
    try:
        return run(parsed, [])
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(500, f"Inference failed: {exc}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
