# Gait · skeletal (Explainable-ASD-Gait)

Scores a walk recorded as a 3-D skeleton (25 joints, Kinect style), or filmed as a video, for movement patterns linked to ASD. It explains the result by body region and kinematic marker. It combines a graph network over joint angles (MS-G3D) with hand-crafted biomechanics. It is a research tool, and its score is not a diagnosis.

| | |
|---|---|
| Port | 8004 (`http://localhost:8004`) |
| In the page | **ASD → Gait · skeletal** |
| Sample to try | `samples/gait-skeletal/walk_30fps.csv` |

## Input

**One skeleton CSV per walk** (`.csv` or `.txt`), as a Kinect v2 or NTU RGB+D style body tracker exports it:

- a header row, then **one row per frame**;
- **76 columns, read by position** (the names in the header don't matter):
  1. the time stamp, as `HH:MM:SS:mmm` (for example `00:00:01:033`);
  2. then x, y and z of each of the 25 joints, **in metres**, in the Kinect v2 order: SpineBase, SpineMid, Neck, Head, ShoulderLeft, ElbowLeft, WristLeft, HandLeft, ShoulderRight, ElbowRight, WristRight, HandRight, HipLeft, KneeLeft, AnkleLeft, FootLeft, HipRight, KneeRight, AnkleRight, FootRight, SpineShoulder, HandTipLeft, ThumbLeft, HandTipRight, ThumbRight.
- Columns after the 76th are ignored.

```
timestamp,SpineBase_x,SpineBase_y,SpineBase_z,SpineMid_x, … ,ThumbRight_z
00:00:00:000,0.0082,0.6248,4.2017,-0.0023, … 
00:00:00:033,0.0006,0.6389,4.1682,0.0033, … 
```

**Or a walking video** (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm` or `.m4v`). MediaPipe Pose finds the body in each frame and the model's own code (`backend/video_pose.py`) turns it into the same 25-joint skeleton, with the joint mapping the training CSVs were made with. The rest is the same as for a CSV.

- One person walking, the whole body in view, for several seconds.
- The frame rate is the video's own. Long videos are sampled down to 600 frames.
- A person must be found in at least 60% of the frames, otherwise the request is refused with a message saying so.
- Pose extraction runs on the CPU first, so a video takes longer than a CSV.
- The model's authors note that its accuracy on real phone videos is unmeasured: treat a video result as indicative.
- Not yet tested here with a real walking video; a blank video is refused correctly ("No pose detected").

### Requirements for a good result

- **Several seconds of walking.** The walk is resampled to 30 fps and scored in 1-second windows, one every 0.33 s. The sample is 6 s long, which gives 15 windows. A walk shorter than 1 s is padded out to one window.
- **Readable time stamps** (`HH:MM:SS:mmm` or `HH:MM:SS.mmm`). They give the frame rate.
  - When they can't be read, 30 fps is assumed. The page has no frame-rate box.
  - With the API, a file without usable time stamps can give its rate in the `fps` field.
  - The response's `input.fps_source` says where the rate came from: `file`, `form` (the field or the 30 fps default), or `video`.
- **A joint at (0, 0, 0) counts as not tracked.** Such gaps are filled in from the neighbouring frames, then the joints are lightly smoothed.
- **Real recordings.** When a skeleton is unlike the model's reference recordings, `quality.reliable` is `false` and a warning says so. Made-up skeletons, like the sample, get this.
- Files up to 200 MB.

## What it needs to run

- **The model folder `weights/gait-skeletal/` in this repository:** `backend/` (the model's own code) and `v40_artifacts/` (the trained weights and reference data). `MODEL_DIR` points there.
- **MS-G3D**, a public code base at a pinned commit. `setup.cmd` clones it into `%USERPROFILE%\diag-runtime\ms-g3d`, and `MSG3D_DIR` points there.
- **Python packages:**
  - PyTorch 2.6 (CPU);
  - scikit-learn **1.6.1** exactly, because the saved models need it;
  - XGBoost, LightGBM, CatBoost, interpret-core, pandas and SciPy;
  - for video only: MediaPipe and OpenCV, the same install gait-pace uses.
- **Known gap:** the `kinetiq_hc` stream is off, because its XGBoost file is missing. The result comes from the other streams.

## Run it

`start.cmd` in the repository folder starts all five models. To run only this one, use PowerShell in the repository folder:

```powershell
$env:PYTHONPATH = $null; $env:HOST = "127.0.0.1"; $env:PORT = "8004"
$env:MODEL_DIR = "$PWD\weights\gait-skeletal"; $env:MSG3D_DIR = "$HOME\diag-runtime\ms-g3d"
& "$HOME\diag-runtime\venv\Scripts\python.exe" asd\gait-skeletal\app.py
```

It is ready when http://localhost:8004/health answers 200. Try the sample:

```powershell
curl.exe -X POST http://localhost:8004/api/v1/analyze -F "file=@samples/gait-skeletal/walk_30fps.csv"
```

Expected result: `"prediction": "ASD"` and `"prob_asd": 0.424`, with `"reliable": false`. That flag is right for this made-up skeleton.

## API reference

`POST /api/v1/analyze` · `multipart/form-data`

- Locally: `http://localhost:8004`
- Through the gateway: `/gait-skeletal/`

### Payload

| Field | Type | Required | Value |
|---|---|---|---|
| `file` | file | yes | skeleton CSV (`.csv` or `.txt`), one row per frame, 76 columns: timestamp, then 25 NTU/Kinect joints × (x, y, z); or a walking video (`.mp4` `.mov` `.avi` `.mkv` `.webm` `.m4v`) |
| `fps` | number | no | CSV only: frame rate (default 30), used only when the time stamps can't be read |

```bash
curl -X POST http://localhost:8004/api/v1/analyze -F "file=@skeleton.csv"
```

### Output

| Field | Meaning |
|---|---|
| `prediction` | `"ASD"` or `"TD"` |
| `prob_asd`, `threshold` | P(ASD) and the decision line |
| `borderline` | true when close to the decision line |
| `severity`, `primary_region` | overall level and the body region driving it |
| `hc_risk`, `embedding_risk` | the biomechanics stream and the MS-G3D stream |
| `bilateral_asymmetry` | left–right coordination per limb pair against typical; `status` is `typical` or `reduced` |
| `regional_breakdown` | share of the decision by body region |
| `top_kinematic_markers` | the markers that mattered most |
| `kinematic_findings` | measures furthest from typical, with patient and typical values and a z-score |
| `timeline` | risk per 1-second window |
| `quality` | `reliable` and `warnings` |
| `input` | frames, fps, and whether the fps came from the file, the form or the video; for a video also `video_frames` and `pose_detection_rate` |

Example from a synthetic skeleton CSV, with long lists shortened:

```json
{
  "model": "Explainable-ASD-Gait",
  "prediction": "ASD",
  "prob_asd": 0.6693,
  "threshold": 0.22,
  "borderline": false,
  "decision_mode": "fusion",
  "primary_region": "Upper Body",
  "severity": "Moderate",
  "bilateral_asymmetry": [
    {
      "pair": "Arms",
      "coordination": 0.05,
      "typical": -0.04,
      "deficit": -0.09,
      "status": "typical"
    },
    {
      "pair": "Legs",
      "coordination": -0.08,
      "typical": -0.14,
      "deficit": -0.06,
      "status": "typical"
    },
    "… 2 more"
  ],
  "flagged_asymmetry": [],
  "regional_breakdown": [
    {
      "name": "Upper Body",
      "contribution_pct": 68.3,
      "status": "Elevated",
      "description": "Arm/shoulder kinematics - elbow & shoulder angles, wrist excursion and inter-wrist distance. Sensitive to repetitive arm movements (stereotypies) and reduced/asymmetric arm swing."
    },
    {
      "name": "Lower Body",
      "contribution_pct": 29.7,
      "status": "Typical",
      "description": "Gait & lower-limb kinematics - hip & knee flexion, ankle base-of-support. Sensitive to atypical gait, toe-walking and posture."
    },
    {
      "name": "Symmetry",
      "contribution_pct": 2.0,
      "status": "Typical",
      "description": "Left-right coordination - Kendall's-tau correlation between paired limbs. Sensitive to breakdowns in bilateral motor symmetry."
    }
  ],
  "top_kinematic_markers": [
    {
      "marker": "Ankle-to-Ankle Distance - instantaneous",
      "metric": "Ankle-to-Ankle Distance",
      "aspect": "instantaneous",
      "region": "Lower Body",
      "contribution_pct": 21.0
    },
    {
      "marker": "Right Arm Angle - instantaneous",
      "metric": "Right Arm Angle",
      "aspect": "instantaneous",
      "region": "Upper Body",
      "contribution_pct": 18.3
    },
    "… 4 more"
  ],
  "kinematic_findings": [
    {
      "marker": "Head-to-Left-Wrist",
      "aspect": "movement speed",
      "region": "Upper Body",
      "patient_value": 0.45,
      "typical_value": 0.02,
      "z_score": 64.0,
      "direction": "above typical"
    },
    {
      "marker": "Head-to-Right-Wrist",
      "aspect": "movement speed",
      "region": "Upper Body",
      "patient_value": 0.41,
      "typical_value": 0.02,
      "z_score": 40.3,
      "direction": "above typical"
    },
    "… 6 more"
  ],
  "hc_risk": 0.7465,
  "embedding_risk": 0.592,
  "timeline": [
    {
      "timestamp": "0.5s",
      "risk_score": 0.6135
    },
    {
      "timestamp": "0.8s",
      "risk_score": 0.7488
    },
    "… 19 more"
  ],
  "quality": {
    "reliable": false,
    "warnings": [
      "Input differs notably from the model's reference data (possible non-standard recording); interpret with caution."
    ]
  },
  "result_stability": {
    "window_risk_std": 0.059,
    "consistency": "high"
  },
  "input_meta": {
    "kind": "kinect",
    "windows_analyzed": 21,
    "window_seconds": 1.0,
    "detection_rate_pct": null,
    "ood_score": 6.13,
    "ood_baseline": 1.0
  },
  "flagged_moments": [
    {
      "timestamp": "0.5s",
      "risk": 0.613
    },
    {
      "timestamp": "0.8s",
      "risk": 0.749
    },
    "… 19 more"
  ],
  "disclaimer": "This is an automated screening aid, NOT a diagnosis. Results quantify motor kinematics only and must be interpreted by a qualified clinician alongside history, observation and validated diagnostic instruments.",
  "input": {
    "frames": 239,
    "fps": 30.0,
    "fps_source": "file"
  },
  "seconds": 0.75,
  "file": "skel_test.csv"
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
  | 413 | file over 100 MB |
  | 415 | wrong file type |
  | 503 | model still loading |
  | 500 | anything else |

- **Health:**
  - `GET /health` is 200 once the model is loaded and 503 before that.
  - `GET /hub/info` describes the inputs.
