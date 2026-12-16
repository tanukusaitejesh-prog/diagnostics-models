# Depression · speech

Estimates whether a participant is depressed from a clinical-style interview. It combines two halves:

- **the words:** Bio_ClinicalBERT plus language features, read from the transcript;
- **the voice:** SchNet, read from audio of the participant speaking.

A fusion model combines both into DEPRESSED or NON-DEPRESSED, with an estimated PHQ-8 score. It is a research tool, and its result is not a diagnosis.

| | |
|---|---|
| Port | 8001 (`http://localhost:8001`) |
| In the page | **Depression → Speech** |
| Samples to try | `samples/depression/transcript_low_mood.json` with `speech_low_mood.wav`, and `transcript_doing_well.json` with `speech_doing_well.wav` |

## Input

Two parts: a **transcript** (required) and **audio** of the participant (optional, but recommended).

### 1. Transcript (required)

The interview, turn by turn, as a JSON file:

```json
{
  "turns": [
    { "speaker": "interviewer", "text": "how have you been feeling lately" },
    { "speaker": "participant", "text": "um honestly pretty tired most days" }
  ]
}
```

- `speaker` is `participant` for the person being assessed. `patient`, `user` and `p` also count as participant; any other value counts as interviewer.
- At least one participant turn. Only the participant's words are scored; the interviewer's questions give context.
- A list of `{"prompt": "...", "response": "..."}` pairs also works.
- **In the page:** type each question and answer in the boxes, or use **Load transcript** to load a file like the one above.

### 2. Audio (optional)

The **participant's** speech, in one or more clips:

- **Formats:** WAV (16 kHz mono is best), FLAC, OGG, MP3 or AIFF. Any other sample rate is converted to 16 kHz, and stereo is mixed to mono.
- **M4A and WebM** are accepted by the API, but this Windows setup can't decode them, because it has no FFmpeg. Convert them to WAV first, or use the page: it converts any recording the browser can play to 16 kHz WAV before sending it.
- **Length: 30 seconds or more per clip.** Each clip is scored in 30-second pieces; a clip longer than 30 s is sampled at 5 places. A shorter clip is padded with silence.
- **In the page:** **Upload** audio files, or **Record** from the microphone. Recording works when the page is served from `localhost` or `https://`; on a page opened straight from the file, the browser may block the microphone, so upload a file instead.

### Requirements for a good result

- **A full interview: at least 50 participant words, preferably far more.** The text model was trained on full clinical interviews (n = 107). Below 50 words the response warns, because short answers are far outside its training data. The samples have about 260 participant words.
- **Include audio.** Without audio, the voice half is a fixed 0.5 and the result rests on the text half, which is the weaker one (leave-one-out AUC 0.69). The response warns about this too.
- **Known issue:** the text half currently returns 0.057 for every transcript tried, so in practice the result depends on the audio. See `samples/README.md`.
- Each audio file up to 100 MB.

## What it needs to run

- **Three model files:** `fold_1_schnet.pth`, `depression_model_v11.pkl` and `fusion_model_v1.pkl`. `setup.cmd` unzips them from `depression_models_colab.zip` (in this folder) into `%USERPROFILE%\diag-runtime\weights\depression-speech`, and `MODEL_DIR` points there.
- **Bio_ClinicalBERT** (about 430 MB). `setup.cmd` downloads it from Hugging Face into `%USERPROFILE%\diag-runtime\hf`, and `HF_HOME` points there. A saved copy in `MODEL_DIR\clinical_bert_local\` is used instead, if present.
- **Exact versions, or the saved models won't load:**
  - scikit-learn **1.6.1** with NumPy **2.x**;
  - PyTorch **2.6** or later;
  - transformers 4.56.2.

  Also needed: torchaudio, soundfile and vaderSentiment. All are in `requirements-libraries.txt`.
- **The slowest of the five to start,** about 1–2 minutes. After that, about 7 s per interview with audio, on CPU.

## Run it

`start.cmd` in the repository folder starts all five models. To run only this one, use PowerShell in the repository folder:

```powershell
$env:PYTHONPATH = $null; $env:HOST = "127.0.0.1"; $env:PORT = "8001"
$env:MODEL_DIR = "$HOME\diag-runtime\weights\depression-speech"; $env:HF_HOME = "$HOME\diag-runtime\hf"
& "$HOME\diag-runtime\venv\Scripts\python.exe" depression\speech\app.py
```

It is ready when http://localhost:8001/health answers 200. Try a sample: the `turns` field takes the transcript's `turns` list as JSON text.

```powershell
$turns = (Get-Content samples\depression\transcript_low_mood.json -Raw | ConvertFrom-Json).turns | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$env:TEMP\turns.json", $turns)   # UTF-8 without a byte-order mark
curl.exe -X POST http://localhost:8001/predict -F "turns=<$env:TEMP\turns.json" -F "audio=@samples/depression/speech_low_mood.wav"
```

Expected result: `"classification": "NON-DEPRESSED"`, with `fusion_prob` 0.085, `ling_prob` 0.057 and `schnet_prob` 0.581.

## API reference

`POST /predict` · `multipart/form-data`

- Locally: `http://localhost:8001`
- Through the gateway: `/depression-speech/`

### Payload

| Field | Type | Required | Value |
|---|---|---|---|
| `turns` | text | yes | JSON list of `{"speaker": "interviewer" or "participant", "text": "..."}` |
| `audio` | file, repeatable | no | the participant's speech clips: `.wav` (16 kHz preferred), `.flac`, `.ogg`, `.mp3` or `.aiff`. `.m4a` and `.webm` are accepted but need FFmpeg to decode, which this Windows setup lacks. |

```bash
curl -X POST http://localhost:8001/predict \
  -F 'turns=[{"speaker":"interviewer","text":"How have you been feeling lately?"},{"speaker":"participant","text":"Pretty tired most days."}]' \
  -F "audio=@clip1.wav" -F "audio=@clip2.wav"
```

**Text only:** `POST /predict/json` takes the body `{"turns": [...]}`. Without audio, `schnet_prob` is a fixed 0.5 and the text model drives the result.

### Output

| Field | Meaning |
|---|---|
| `classification` | `"DEPRESSED"` or `"NON-DEPRESSED"` |
| `fusion_prob`, `threshold_used` | the fused probability and its decision line |
| `ling_prob` | the text model (Bio_ClinicalBERT) |
| `schnet_prob` | the audio model (SchNet); 0.5 when no audio was sent |
| `phq8_est` | estimated PHQ-8 score |
| `audio_used`, `audio_clips` | whether audio was used, and how many clips |
| `turns_used`, `participant_words` | how much transcript was used |
| `warnings` | for example a transcript under 50 participant words, or no audio |

Example from a 2-turn transcript and a synthetic tone (meaningless input, so only the shape matters):

```json
{
  "classification": "NON-DEPRESSED",
  "fusion_prob": 0.0873,
  "ling_prob": 0.0647,
  "schnet_prob": 0.6093,
  "audio_used": true,
  "phq8_est": 3.0,
  "threshold_used": 0.4848,
  "device": "cpu",
  "audio_clips": 1,
  "turns_used": 2,
  "participant_words": 13,
  "warnings": [
    "Very short transcript (13 participant words). The linguistic model was trained on full clinical interviews, so short answers are far outside its training data."
  ],
  "seconds": 1.16
}
```

### Every request

- **API key:** when the server runs with `API_KEYS` set, add `-H "X-API-Key: <key>"`.
- **Errors** come back as `{"detail": "..."}`:

  | Code | Meaning |
  |---|---|
  | 400 | `turns` is not valid JSON |
  | 401 | no API key |
  | 403 | wrong API key |
  | 413 | file over 100 MB |
  | 415 | wrong file type |
  | 422 | no `turns` field (here `detail` is a list) |
  | 503 | model still loading |
  | 500 | anything else |

- **Health:**
  - `GET /health` is 200 once the model is loaded and 503 before that.
  - `GET /hub/info` describes the inputs.
