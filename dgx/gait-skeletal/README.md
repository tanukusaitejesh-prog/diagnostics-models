# ASD · gait · skeletal (Explainable-ASD-Gait): DGX image

An angular MS-G3D graph network and a biomechanics model (gradient-boosted trees) on Kinect skeletons of a person walking, fused. Served by `api.py` (Flask, gunicorn) on port 5000, in the DGX sample-project format.

| | |
|---|---|
| Image | `minds-gait-skeletal` |
| Conda environment | `minds-gait-skeletal` (`environment.yaml`, plus `additional-softwares.sh`) |
| GPU | yes: PyTorch with CUDA 12.4 |
| Size | about 45 MB of code and checkpoints |
| Source | MINDS diagnostics-models repository: `asd/gait-skeletal` (model), `dgx/gait-skeletal` (this image) |

## What is in this folder

```
Dockerfile                 the image: Miniconda, the conda environment, gunicorn on port 5000
environment.yaml           the conda environment minds-gait-skeletal
additional-softwares.sh    Flask, gunicorn, PyTorch (CUDA)
api.py                     the REST API: POST /score, GET /health/hi
src/minds_model.py         the model code: loading it and scoring an input
src/checkpoints/           the trained model files
src/data/input/            where each request's inputs are saved; deleted when the request ends
sample/                    a test input (not copied into the image)
```

In the MINDS repository, `dgx/prepare.ps1` assembles this folder from `dgx/gait-skeletal/`, the model code and the checkpoints.

## Input: `POST /score`, multipart/form-data

| Field | | |
|---|---|---|
| `reqId` | required | Request id: letters, digits, `-`, `_`; at most 64. Unique per request. |
| `file` | file, required | Kinect / NTU 25-joint skeleton CSV (`.csv` or `.txt`): 76 columns, a time stamp (`HH:MM:SS:mmm` or `HH:MM:SS.mmm`) then x, y, z in metres for each of the 25 joints; one row per frame, several seconds of walking. Or a walking video (`.mp4` `.mov` `.avi` `.mkv` `.webm` `.m4v`): one person, whole body in view; MediaPipe Pose turns it into the same skeleton, at the video's own frame rate. The video must show a person in at least 60% of its frames. Video accuracy is unmeasured by the model's authors. |
| `fps` | number, optional | 1–1000. CSV only: used when the time stamps cannot be read; default 30. |

## Output

`200 {"message": "Inference completed successfully", "output": {...}}`. The output is flat: lists are `; `-separated text.

| Field | Meaning |
|---|---|
| `prediction` | `ASD` or `TD`: `prob_asd` ≥ `threshold` |
| `prob_asd`, `threshold` | Fused probability (mean of the two streams) and the threshold (0.22) |
| `hc_risk`, `embedding_risk` | Biomechanics stream and MS-G3D stream |
| `borderline`, `severity`, `primary_region` | Closeness to the threshold, a severity label, and the body region that drove the result |
| `flagged_asymmetry` | Left-right joint pairs with reduced coordination, `; `-separated |
| `reliable`, `quality_warnings`, `ood_score` | The model's own check of how close the input is to its training data |
| `windows_analyzed`, `result_consistency` | Windows scored, and how stable the result was across them |
| `frames`, `fps`, `fps_source` | Frames read; frame rate used, and where it came from: the `file`'s time stamps, the `form`, or the `video` |
| `decision_mode` | How the streams were combined (`fusion`) |

On a problem, `500 {"message": "Inference failed", "error": "..."}`. The error says what to change, for example
`Missing reqId in form data` or `Missing file in form data (send it as a file)`.

The image includes the parts of MS-G3D the model imports (`utils.py`, `model/`, `graph/`), under MS-G3D's licence (`src/checkpoints/ms-g3d/LICENSE`).

## Build and run on the DGX

```bash
cd gait-skeletal                      # the folder dgx/prepare.ps1 made, copied to the DGX
docker build -t minds-gait-skeletal .
docker run --gpus all -p 5004:5000 minds-gait-skeletal        # on the DGX's GPUs
docker run -p 5004:5000 minds-gait-skeletal                   # CPU only (slower)
```

For a CPU-only image (no CUDA, much smaller): `docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t minds-gait-skeletal .`

The model loads in the background when the container starts. `GET /health/status` says `loading`, `ready` or
`error`; `/score` waits for the model while it loads.

## Test

```bash
curl http://localhost:5004/health/hi
curl http://localhost:5004/health/status
curl -X POST http://localhost:5004/score -F reqId=test-001 -F file=@sample/walk_30fps.csv
```

Or with Python:

```python
import requests

resp = requests.post("http://localhost:5004/score",
                     data={"reqId": "test-001"},
                     files={"file": open("sample/walk_30fps.csv", "rb")})
print(resp.status_code, resp.json())
```

Expected for the sample: `"prediction": "ASD"`, `"prob_asd": 0.4239`, `"reliable": false` (the sample is a generated stick figure, not a real recording).
