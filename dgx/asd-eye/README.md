# ASD · eye tracking (GazeTrack): DGX image

Gaze, pupil, blink and head-pose features from one eye-tracker session, scored by a regularised linear model with a check for sessions outside its development range. Served by `api.py` (Flask, gunicorn) on port 5000, in the DGX sample-project format.

| | |
|---|---|
| Image | `minds-asd-eye` |
| Conda environment | `minds-asd-eye` (`environment.yaml`, plus `additional-softwares.sh`) |
| GPU | no (CPU only) |
| Size | under 1 MB of code and checkpoints |
| Source | MINDS diagnostics-models repository: `asd/eye` (model), `dgx/asd-eye` (this image) |

## What is in this folder

```
Dockerfile                 the image: Miniconda, the conda environment, gunicorn on port 5000
environment.yaml           the conda environment minds-asd-eye
additional-softwares.sh    Flask, gunicorn
api.py                     the REST API: POST /score, GET /health/hi
src/minds_model.py         the model code: loading it and scoring an input
src/*.py                   the model's own feature and inference code
src/checkpoints/           the trained model files
src/data/input/            where each request's inputs are saved; deleted when the request ends
sample/                    a test input (not copied into the image)
```

In the MINDS repository, `dgx/prepare.ps1` assembles this folder from `dgx/asd-eye/`, the model code and the checkpoints.

## Input: `POST /score`, multipart/form-data

| Field | | |
|---|---|---|
| `reqId` | required | Request id: letters, digits, `-`, `_`; at most 64. Unique per request. |
| `file` | file, required | One eye-tracker session CSV per participant, one row per gaze sample, with the columns `Point of Regard Right/Left X [px]`, `RecordingTime [ms]`, `Category Right`, `Pupil Diameter Left/Right [mm]`, `Blink ID`, `Head Pitch [deg]`, `Head Yaw [deg]`, `TrialStartMs`. |
| `participant` | text, optional | Label for the result; defaults to the file's name. |

## Output

`200 {"message": "Inference completed successfully", "output": {...}}`. The output is flat: lists are `; `-separated text.

| Field | Meaning |
|---|---|
| `outcome` | `REFER`, `BORDERLINE`, `NO REFER`, or `NOT ASSESSABLE` (session outside the development range) |
| `score`, `no_refer_below`, `refer_at_or_above` | Screening score and the band limits |
| `out_of_distribution`, `max_abs_z`, `ood_threshold`, `ood_features` | The range check: largest deviation in SD, its limit, and the features outside it |
| `data_sufficiency`, `low_quality`, `quality_flag_below` | Share of usable data, and whether it is below the validated range |
| `n_trials` | Trials found in the session |
| `top_features` | Features that drove the result, with SD from typical, `; `-separated |
| `participant`, `model_version` | Label used, and the model's version |

On a problem, `500 {"message": "Inference failed", "error": "..."}`. The error says what to change, for example
`Missing reqId in form data` or `Missing file in form data (send it as a file)`.

CPU only: the features and a linear model take a few seconds, so this image has no PyTorch or CUDA. The clinician HTML report of the MINDS page is not part of this API (its output must be flat).

## Build and run on the DGX

```bash
cd asd-eye                      # the folder dgx/prepare.ps1 made, copied to the DGX
docker build -t minds-asd-eye .
docker run -p 5005:5000 minds-asd-eye
```

The model loads in the background when the container starts. `GET /health/status` says `loading`, `ready` or
`error`; `/score` waits for the model while it loads.

## Test

```bash
curl http://localhost:5005/health/hi
curl http://localhost:5005/health/status
curl -X POST http://localhost:5005/score -F reqId=test-001 -F file=@sample/session.csv
```

Or with Python:

```python
import requests

resp = requests.post("http://localhost:5005/score",
                     data={"reqId": "test-001"},
                     files={"file": open("sample/session.csv", "rb")})
print(resp.status_code, resp.json())
```

Expected for the sample: `"outcome": "NO REFER"`, `"score": 0.298`.
