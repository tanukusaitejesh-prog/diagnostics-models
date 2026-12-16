# Depression · speech: DGX image

SchNet on the participant's speech and Bio_ClinicalBERT plus language markers on the interview transcript, fused by a small network. Served by `api.py` (Flask, gunicorn) on port 5000, in the DGX sample-project format.

| | |
|---|---|
| Image | `minds-depression-speech` |
| Conda environment | `minds-depression-speech` (`environment.yaml`, plus `additional-softwares.sh`) |
| GPU | yes: PyTorch with CUDA 12.4 |
| Size | about 440 MB of checkpoints (most of it Bio_ClinicalBERT) |
| Source | MINDS diagnostics-models repository: `depression/speech` (model), `dgx/depression-speech` (this image) |

## What is in this folder

```
Dockerfile                 the image: Miniconda, the conda environment, gunicorn on port 5000
environment.yaml           the conda environment minds-depression-speech
additional-softwares.sh    Flask, gunicorn, PyTorch (CUDA)
api.py                     the REST API: POST /score, GET /health/hi
src/minds_model.py         the model code: loading it and scoring an input
src/checkpoints/           the trained model files
src/data/input/            where each request's inputs are saved; deleted when the request ends
sample/                    a test input (not copied into the image)
```

In the MINDS repository, `dgx/prepare.ps1` assembles this folder from `dgx/depression-speech/`, the model code and the checkpoints.

## Input: `POST /score`, multipart/form-data

| Field | | |
|---|---|---|
| `reqId` | required | Request id: letters, digits, `-`, `_`; at most 64. Unique per request. |
| `transcript` | file, required unless `turns` is sent | The interview as JSON: `{"turns": [{"speaker": "interviewer" | "participant", "text": "..."}]}`. A bare list of turns, or `[{"prompt", "response"}]`, also works. |
| `turns` | text, instead of `transcript` | The same JSON, as a form field. |
| `audio` | file, optional, repeatable | Speech of the participant: WAV, FLAC, OGG or MP3, 30 s or more per clip. Without audio the audio model gives 0.5 and the result is much weaker. |

## Output

`200 {"message": "Inference completed successfully", "output": {...}}`. The output is flat: lists are `; `-separated text.

| Field | Meaning |
|---|---|
| `classification` | `DEPRESSED` or `NON-DEPRESSED`: `fusion_prob` ≥ `threshold_used` |
| `fusion_prob` | Final probability of depression (0–1) |
| `threshold_used` | Decision threshold (Youden, from training) |
| `ling_prob` | Text model's probability |
| `schnet_prob` | Audio model's probability (0.5 without audio) |
| `phq8_est` | Estimated PHQ-8 score, 0–24 |
| `audio_used`, `audio_clips` | Whether usable audio was scored, and how many clips were sent |
| `turns_used`, `participant_words` | Size of the transcript that was scored |
| `warnings` | Notes on the input, `; `-separated (empty when none) |
| `device`, `seconds` | `cuda` or `cpu`, and the scoring time |

On a problem, `500 {"message": "Inference failed", "error": "..."}`. The error says what to change, for example
`Missing reqId in form data` or `Missing file in form data (send it as a file)`.

Bio_ClinicalBERT is in `src/checkpoints/clinical_bert_local`, so nothing is downloaded when the image runs.

## Build and run on the DGX

```bash
cd depression-speech                      # the folder dgx/prepare.ps1 made, copied to the DGX
docker build -t minds-depression-speech .
docker run --gpus all -p 5001:5000 minds-depression-speech        # on the DGX's GPUs
docker run -p 5001:5000 minds-depression-speech                   # CPU only (slower)
```

For a CPU-only image (no CUDA, much smaller): `docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t minds-depression-speech .`

The model loads in the background when the container starts. `GET /health/status` says `loading`, `ready` or
`error`; `/score` waits for the model while it loads.

## Test

```bash
curl http://localhost:5001/health/hi
curl http://localhost:5001/health/status
curl -X POST http://localhost:5001/score -F reqId=test-001 \
     -F transcript=@sample/transcript_low_mood.json -F audio=@sample/speech_low_mood.wav
```

Or with Python:

```python
import requests

resp = requests.post("http://localhost:5001/score",
                     data={"reqId": "test-001"},
                     files={"transcript": open("sample/transcript_low_mood.json", "rb"),
         "audio": open("sample/speech_low_mood.wav", "rb")})
print(resp.status_code, resp.json())
```

Expected for the sample: `"classification": "NON-DEPRESSED"`, `"fusion_prob": 0.0845` (text 0.057, audio 0.581).
