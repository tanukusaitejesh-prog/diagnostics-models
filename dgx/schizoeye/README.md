# Schizophrenia · eye tracking (SchizoEye): DGX image

An XGBoost classifier on 59 eye-movement measures (free viewing, smooth pursuit, fixation and antisaccade tasks) that are already computed. Served by `api.py` (Flask, gunicorn) on port 5000, in the DGX sample-project format.

| | |
|---|---|
| Image | `minds-schizoeye` |
| Conda environment | `minds-schizoeye` (`environment.yaml`, plus `additional-softwares.sh`) |
| GPU | no (CPU only) |
| Size | about 2 MB of checkpoints |
| Source | MINDS diagnostics-models repository: `schizophrenia/schizoeye` (model), `dgx/schizoeye` (this image) |

## What is in this folder

```
Dockerfile                 the image: Miniconda, the conda environment, gunicorn on port 5000
environment.yaml           the conda environment minds-schizoeye
additional-softwares.sh    Flask, gunicorn
api.py                     the REST API: POST /score, GET /health/hi
src/minds_model.py         the model code: loading it and scoring an input
src/checkpoints/           the trained model files
src/data/input/            where each request's inputs are saved; deleted when the request ends
sample/                    a test input (not copied into the image)
```

In the MINDS repository, `dgx/prepare.ps1` assembles this folder from `dgx/schizoeye/`, the model code and the checkpoints.

## Input: `POST /score`, multipart/form-data

| Field | | |
|---|---|---|
| `reqId` | required | Request id: letters, digits, `-`, `_`; at most 64. Unique per request. |
| `features` | file (or text field), required | The 59 measures as JSON: `{"features": {"fv_fnum_mean": 21.4, ...}}` or the bare object. The 59 names are the keys of `sample/features.json`. Missing ones are filled in by the model, which makes the result less reliable. |

## Output

`200 {"message": "Inference completed successfully", "output": {...}}`. The output is flat: lists are `; `-separated text.

| Field | Meaning |
|---|---|
| `predicted_label` | `Schizophrenia` or `Healthy` |
| `confidence` | Probability of the predicted label |
| `healthy_probability`, `schizophrenia_probability` | Both class probabilities |
| `features_used`, `features_expected` | How many of the 59 measures were sent |
| `missing_features` | Names of the missing ones, `; `-separated |
| `model_source` | Model file used (`model.pkl`) |

On a problem, `500 {"message": "Inference failed", "error": "..."}`. The error says what to change, for example
`Missing reqId in form data` or `Missing file in form data (send it as a file)`.

CPU only: XGBoost on 59 numbers takes milliseconds, so this image has no PyTorch or CUDA.

## Build and run on the DGX

```bash
cd schizoeye                      # the folder dgx/prepare.ps1 made, copied to the DGX
docker build -t minds-schizoeye .
docker run -p 5002:5000 minds-schizoeye
```

The model loads in the background when the container starts. `GET /health/status` says `loading`, `ready` or
`error`; `/score` waits for the model while it loads.

## Test

```bash
curl http://localhost:5002/health/hi
curl http://localhost:5002/health/status
curl -X POST http://localhost:5002/score -F reqId=test-001 -F features=@sample/features.json
```

Or with Python:

```python
import requests

resp = requests.post("http://localhost:5002/score",
                     data={"reqId": "test-001"},
                     files={"features": open("sample/features.json", "rb")})
print(resp.status_code, resp.json())
```

Expected for the sample: `"predicted_label": "Schizophrenia"`, `"confidence": 0.9918`.
