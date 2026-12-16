# ASD · gait · pace (PACE-ASD): DGX image

PACE-ASD 1.2.0: 15 networks on MediaPipe pose sequences of a person walking, averaged. Served by `api.py` (Flask, gunicorn) on port 5000, in the DGX sample-project format.

| | |
|---|---|
| Image | `minds-gait-pace` |
| Conda environment | `minds-gait-pace` (`environment.yaml`, plus `additional-softwares.sh`) |
| GPU | yes: PyTorch with CUDA 12.4 |
| Size | about 16 MB of code and checkpoints |
| Source | MINDS diagnostics-models repository: `asd/gait-pace` (model), `dgx/gait-pace` (this image) |

## What is in this folder

```
Dockerfile                 the image: Miniconda, the conda environment, gunicorn on port 5000
environment.yaml           the conda environment minds-gait-pace
additional-softwares.sh    Flask, gunicorn, PyTorch (CUDA) and MediaPipe
api.py                     the REST API: POST /score, GET /health/hi
src/minds_model.py         the model code: loading it and scoring an input
src/checkpoints/           the trained model files
src/data/input/            where each request's inputs are saved; deleted when the request ends
sample/                    a test input (not copied into the image)
```

In the MINDS repository, `dgx/prepare.ps1` assembles this folder from `dgx/gait-pace/`, the model code and the checkpoints.

## Input: `POST /score`, multipart/form-data

| Field | | |
|---|---|---|
| `reqId` | required | Request id: letters, digits, `-`, `_`; at most 64. Unique per request. |
| `file` | file, required | A MediaPipe pose array `.npy` (frames × 33 × 2/3/4, or frames × 66/99/132); a capture JSON with `keypoints` and `timestamps` (the web app's `raw_capture.json`); or a walking video (`.mp4 .mov .avi .mkv .webm .m4v`): one person, whole body in view, at least 5 s, 30–60 fps. |
| `fps` | number, optional | Frame rate of the recording, 1–1000. Without it: the JSON's time stamps, the video's own rate, or for `.npy` PACE's training rate, 60 fps. |
| `width, height` | numbers, optional, together | Frame size in pixels, for arrays in 0–1 image coordinates. |

## Output

`200 {"message": "Inference completed successfully", "output": {...}}`. The output is flat: lists are `; `-separated text.

| Field | Meaning |
|---|---|
| `prediction` | `ASD` or `TD`: `prob_asd` ≥ `threshold` |
| `prob_asd`, `threshold` | Mean probability of the 15 networks, and the threshold (0.5) |
| `probability_sd`, `n_models` | Spread of the 15 networks' probabilities |
| `frames`, `frames_with_pose` | Frames sent, and frames with a pose after resampling to 60 fps |
| `source_fps`, `fps_from`, `training_fps`, `resampled` | The recording's frame rate, where it came from, and whether it was resampled |
| `coordinates`, `padded_frames`, `truncated_frames` | How the pose was normalised and fitted to PACE's 300 frames |
| `warnings` | Notes on the input, `; `-separated |
| `engine`, `model_seconds` | PACE engine (`release`) and the networks' time |

On a problem, `500 {"message": "Inference failed", "error": "..."}`. The error says what to change, for example
`Missing reqId in form data` or `Missing file in form data (send it as a file)`.

Video input runs MediaPipe Pose on the CPU first (its model is inside the mediapipe package; nothing is downloaded). The image includes PACE-ASD's code, configs and release checkpoints, under its own licence (`src/checkpoints/PACE-ASD/LICENSE`).

## Build and run on the DGX

```bash
cd gait-pace                      # the folder dgx/prepare.ps1 made, copied to the DGX
docker build -t minds-gait-pace .
docker run --gpus all -p 5003:5000 minds-gait-pace        # on the DGX's GPUs
docker run -p 5003:5000 minds-gait-pace                   # CPU only (slower)
```

For a CPU-only image (no CUDA, much smaller): `docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t minds-gait-pace .`

The model loads in the background when the container starts. `GET /health/status` says `loading`, `ready` or
`error`; `/score` waits for the model while it loads.

## Test

```bash
curl http://localhost:5003/health/hi
curl http://localhost:5003/health/status
curl -X POST http://localhost:5003/score -F reqId=test-001 -F file=@sample/walk_30fps.npy -F fps=30
```

Or with Python:

```python
import requests

resp = requests.post("http://localhost:5003/score",
                     data={"reqId": "test-001", "fps": "30"},
                     files={"file": open("sample/walk_30fps.npy", "rb")})
print(resp.status_code, resp.json())
```

Expected for the sample: `"prediction": "ASD"`, `"prob_asd": 0.914`.
