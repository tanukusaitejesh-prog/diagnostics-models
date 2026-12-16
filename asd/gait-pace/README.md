# Gait · pace (PACE-ASD)

Scores a short clip of one person walking for movement patterns linked to ASD. It looks only at body pose (33 MediaPipe landmarks per frame), never at the image itself. It is a research tool, and its score is not a diagnosis.

| | |
|---|---|
| Port | 8003 (`http://localhost:8003`) |
| In the page | **ASD → Gait · pace** |
| Sample to try | `samples/gait-pace/walk_30fps.npy` |

## Input

Give it **one** of these three, showing one person walking:

| Input | What it is | Where the frame rate comes from |
|---|---|---|
| **Walking video** | `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm` or `.m4v`. The server finds the pose itself with MediaPipe. | the video file |
| **Capture folder**, or the `raw_capture.json` inside it | What the web capture app saves. The JSON holds `keypoints` (frames × 33 × 2–4) and `timestamps` in ms. In the page, drop the whole folder: it picks the JSON by itself. | the time stamps |
| **Pose array `.npy`** | MediaPipe landmarks shaped (frames, 33, 2–4) or flattened (frames, 66/99/132), in pixels, 0–1 image coordinates, or already hip-centred | nowhere: send `fps` (see below), or 60 fps is assumed |

### Requirements for a good result

- **One person, whole body in frame** for most of the clip. Frames with no pose count as gaps. A file with no pose in any frame is refused.
- **At least 5 seconds of walking.** The model reads exactly 300 frames at 60 fps, which is 5 s:
  - a longer clip: only the first 5 s are scored, and the response says how many frames were left out;
  - a shorter clip: it is padded with empty frames.
- **Recorded at 30–60 fps.** Everything is resampled to 60 fps, the rate PACE was trained on. Below 30 fps, fast movement was never captured, so the response adds a warning. The web capture app records at about 12 fps, which is below this.
- **A known frame rate.** Videos and `raw_capture.json` carry their own. A bare `.npy` does not:
  - with the API, send the `fps` field;
  - the page has no frame-rate box and treats every `.npy` as 60 fps. For a `.npy` recorded at another rate, use the API, or give the page the capture folder or the video instead.
- **For a `.npy` in 0–1 image coordinates,** also send the video's `width` and `height` with the API. Otherwise the body is stretched by the aspect ratio, and the response warns about it.
- Files up to 200 MB.

## What it needs to run

- **PACE-ASD v1.2.0**: its code and its 15 trained checkpoints (`models/release/`). `setup.cmd` clones it into `%USERPROFILE%\diag-runtime\PACE-ASD`, and `MODEL_DIR` points there.
- **Python packages** from `requirements-libraries.txt`: PyTorch 2.6 (CPU), NumPy, PyYAML.
- **For videos only:** MediaPipe 0.10.21 and OpenCV (`requirements-video.txt`). Without them, videos are refused, but pose files still work.
- **A CPU is enough.** A clip takes about 2 s with the 2 threads `start.ps1` gives each server. A video adds the time to find the pose.

## Run it

`start.cmd` in the repository folder starts all five models. To run only this one, use PowerShell in the repository folder (the first line clears a stray `PYTHONPATH` and keeps the server on this computer only):

```powershell
$env:PYTHONPATH = $null; $env:HOST = "127.0.0.1"; $env:PORT = "8003"
$env:MODEL_DIR = "$HOME\diag-runtime\PACE-ASD"
& "$HOME\diag-runtime\venv\Scripts\python.exe" asd\gait-pace\app.py
```

It is ready when http://localhost:8003/health answers 200; http://localhost:8003/docs lists the routes. Try the sample:

```powershell
curl.exe -X POST http://localhost:8003/api/v1/analyze -F "file=@samples/gait-pace/walk_30fps.npy" -F "fps=30"
```

Expected result: `"prediction": "ASD"`, `"prob_asd": 0.914`. In the page, the same file scores 0.867, because the page sends no frame rate and the file is read as 60 fps.

## API reference

`POST /api/v1/analyze` · `multipart/form-data`

- Locally: `http://localhost:8003`
- Through the gateway: `/gait-pace/`

### Payload

| Field | Type | Required | Value |
|---|---|---|---|
| `file` | file | yes | one of the three inputs below |
| `fps` | number | no | recording frame rate; overrides the time stamps. A `.npy` sent without it is taken as 60 fps. |
| `width`, `height` | number | no | frame size in pixels, for arrays in 0–1 image coordinates |

`file` accepts:
- `raw_capture.json` from the capture app;
- a MediaPipe pose array `.npy` shaped (frames, 33, 2–4) or (frames, 66/99/132);
- a walking video: `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm` or `.m4v`.

```bash
curl -X POST http://localhost:8003/api/v1/analyze -F "file=@raw_capture.json"
curl -X POST http://localhost:8003/api/v1/analyze -F "file=@keypoints.npy" -F "fps=30"
```

### Output

| Field | Meaning |
|---|---|
| `prediction` | `"ASD"` or `"TD"` |
| `prob_asd` | P(ASD), the mean of the 15 models, 0–1 (same as `probability`) |
| `probability_sd` | spread of the 15 models |
| `threshold`, `above_threshold` | decision line (0.5) and which side the clip is on |
| `member_probabilities` | each model's P(ASD) |
| `selection.blocks` | the 15-frame blocks, and the share of models that picked each |
| `attribution` | share of the decision by motion stream (position, velocity, acceleration) and by body region |
| `input.timing` | frame rate found and the resampling to 60 fps |
| `input.padded_frames`, `input.truncated_frames` | padding or cutting to 300 frames |
| `warnings` | caveats about the input |
| `seconds` | inference time |

This is the release engine's output. The legacy engine (`PACE_ENGINE=legacy`) returns its own, older fields.

Example from a synthetic 4-second pose array at 30 fps, with long lists shortened:

```json
{
  "clip_id": "input",
  "source": "input.npy",
  "n_models": 15,
  "probability": 0.9143,
  "probability_sd": 0.0671,
  "member_probabilities": [
    0.9654,
    0.971,
    "… 13 more"
  ],
  "member_logits": [
    2.5531,
    2.8798,
    "… 13 more"
  ],
  "threshold": 0.5,
  "above_threshold": true,
  "n_detected_frames": 239,
  "n_frames_rejected_implausible": 0,
  "onset_frame": 0,
  "model_seconds": 0.3168,
  "checkpoints": [
    "fold0.pt",
    "fold1.pt",
    "… 13 more"
  ],
  "selection": {
    "block_size": 15,
    "budget_blocks": 8,
    "n_valid_blocks": 16,
    "selection_is_trivial": false,
    "blocks": [
      {
        "block": 0,
        "input_frames": [
          0,
          14
        ],
        "valid_frames": 15,
        "selected_by_fraction_of_models": 0.8667,
        "mean_gate_score": 0.9247
      },
      {
        "block": 1,
        "input_frames": [
          15,
          29
        ],
        "valid_frames": 15,
        "selected_by_fraction_of_models": 0.5333,
        "mean_gate_score": 0.8993
      },
      "… 14 more"
    ],
    "per_model": [
      [
        0,
        2,
        "… 6 more"
      ],
      [
        0,
        1,
        "… 6 more"
      ],
      "… 13 more"
    ]
  },
  "attribution": {
    "stream_share": {
      "position": 0.5463,
      "velocity": 0.1138,
      "acceleration": 0.3399
    },
    "region_share_velocity_acceleration": {
      "head": 0.3661,
      "arms_hands": 0.3686,
      "hips": 0.025,
      "legs_feet": 0.2403
    },
    "landmark_share": [
      0.0345,
      0.0329,
      "… 31 more"
    ],
    "note": "Descriptor-level |gradient x input| averaged over ensemble members: the sensitivity of the trained models for this clip, not a measurement of the movement."
  },
  "input": {
    "shape": [
      120,
      33,
      4
    ],
    "frames": 120,
    "frames_with_pose": 239,
    "channels_used": "x, y (dropped 2 more)",
    "coordinates": "image-normalised, frame size unknown",
    "padded_frames": 61,
    "truncated_frames": 0,
    "timing": {
      "training_fps": 60.0,
      "source_fps": 30.0,
      "fps_from": "fps field",
      "resampled": true,
      "frames_after_resampling": 239,
      "seconds": 3.97
    }
  },
  "warnings": [
    "The array is in 0-1 image coordinates and no frame size was given, so the body is stretched by the video's aspect ratio. Send the video's width and height for the same preprocessing PACE uses on video."
  ],
  "model": "PACE",
  "engine": "release",
  "prob_asd": 0.9143,
  "prediction": "ASD",
  "seconds": 0.63,
  "file": "synthetic_walk.npy"
}
```

### Every request

- **API key:** when the server runs with `API_KEYS` set, add `-H "X-API-Key: <key>"`.
- **Errors** come back as `{"detail": "..."}`:

  | Code | Meaning |
  |---|---|
  | 400 | bad input |
  | 401 | no API key |
  | 403 | wrong API key |
  | 413 | file over 200 MB |
  | 415 | wrong file type |
  | 503 | model still loading |
  | 500 | anything else |

- **Health:**
  - `GET /health` is 200 once the model is loaded and 503 before that.
  - `GET /hub/info` describes the inputs.
