# Gait-pace (PACE-ASD): payload and output

`POST /api/v1/analyze` · `multipart/form-data`

- Locally: `http://localhost:8003`
- Through the gateway: `/gait-pace/`

## Payload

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

## Output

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

## Every request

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
