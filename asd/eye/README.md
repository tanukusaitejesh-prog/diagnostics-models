# Eye tracking · ASD (GazeTrack)

Screens one eye-tracking session for ASD. It reads how a participant's gaze, pupils, blinks and head move while they watch short pictures and videos. It returns **REFER**, **BORDERLINE**, **NO REFER** or **NOT ASSESSABLE**, plus a clinician report. It is a screening aid only, not a diagnosis.

| | |
|---|---|
| Port | 8005 (`http://localhost:8005`) |
| In the page | **ASD → Eye tracking** |
| Sample to try | `samples/asd-eye/session.csv` |

## Input

**One session CSV per participant** (`.csv` or `.txt`), as the eye tracker exports it: a header row, then **one row per gaze sample**. Lines starting with `#` are skipped.

| Column | Needed? | What it holds |
|---|---|---|
| `RecordingTime [ms]` | **required** | time of the sample since the recording started |
| `TrialStartMs` | **required** | start time of the trial the sample belongs to |
| `Category Right` | **required** | the tracker's event label for the sample: `Fixation`, `Saccade` or `Blink` |
| `Point of Regard Right X [px]` | **required** (this or the Left X) | gaze position on the screen, in pixels |
| `Pupil Diameter Right [mm]`, `Pupil Diameter Left [mm]` | **required** | pupil size |
| `Blink ID` | **required** | blink number; empty outside blinks |
| `Head Pitch [deg]`, `Head Yaw [deg]` | **required** | head pose |
| `Trial` | for the fixation features | trial number |
| `Index Right` | for the fixation features | number of the eye-movement event (fixation, saccade) the sample is part of |
| `Point of Regard Right Y [px]`, `Point of Regard Left X/Y [px]` | for the fixation features | the rest of the gaze position |
| `Stimulus` | optional | file shown in that trial. Names ending in `.mp4`, `.avi`, `.mov` and so on count as videos, others as still images. |
| `Tracking Ratio [%]` | optional | the tracker's share of valid samples |

If a required column is missing, the server returns an error that names it. The page checks the columns as soon as you choose the file.

**Optional header line** giving the screen size in pixels. When it is absent, 1280 × 720 is assumed:

```
# screen_w=1280 screen_h=720
```

### Requirements for a good result

- **A whole session with several trials.** The sample has 8 trials sampled at 30 Hz, about 80 seconds in all.
- **Good tracking.** A recording whose `data_sufficiency` falls below 0.53 is flagged `low_quality`. Re-record if you can.
- **A session like the ones the model was built on.** If any measure is more than 5 SD from the development cohort, the outcome is **NOT ASSESSABLE** and no score is shown. Made-up or unusual sessions often get this.
- **No real names in file names,** or send a code in the `participant` field. The report prints the file name otherwise.
- Files up to 100 MB.

## What it needs to run

- **Nothing to download.** The trained model (`frozen_model.joblib`, 200 KB) is in this folder, with the model's own code: `inference.py`, `feature_engineering.py` and `report.py`.
- **Python packages:** scikit-learn **1.6.1** exactly (the model was saved with it), NumPy, pandas, SciPy and joblib.
- **To try another trained model,** point `MODEL_DIR` at a folder holding a `frozen_model.joblib`, or set `FROZEN_MODEL_PATH` to the file.

## Run it

`start.cmd` in the repository folder starts all five models. To run only this one, use PowerShell in the repository folder:

```powershell
$env:PYTHONPATH = $null; $env:HOST = "127.0.0.1"; $env:PORT = "8005"
& "$HOME\diag-runtime\venv\Scripts\python.exe" asd\eye\app.py
```

It is ready when http://localhost:8005/health answers 200. Try the sample:

```powershell
curl.exe -X POST http://localhost:8005/api/v1/analyze -F "file=@samples/asd-eye/session.csv" -F "report=false"
```

Expected result: `"outcome": "NO REFER"` with `"score": 0.298`, and every measure within range.

## API reference

`POST /api/v1/analyze` · `multipart/form-data`

- Locally: `http://localhost:8005`
- Through the gateway: `/asd-eye/`

### Payload

| Field | Type | Required | Value |
|---|---|---|---|
| `file` | file | yes | one session CSV (`.csv` or `.txt`) as the eye tracker exports it; lines starting with `#` are skipped |
| `participant` | text | no | label printed on the report. It defaults to the file name, so send a code here when file names contain real names. |
| `report` | `true` / `false` | no | default `true`: adds `report_html`, the clinician report |

The CSV's columns are listed under [Input](#input). A missing required column gives a 400 that names it.

```bash
curl -X POST http://localhost:8005/api/v1/analyze -F "file=@session.csv"
curl -X POST http://localhost:8005/api/v1/analyze -F "file=@session.csv" -F "participant=P01" -F "report=false"
```

### Output

| Field | Meaning |
|---|---|
| `outcome` | `REFER` (score ≥ 0.55), `BORDERLINE`, `NO REFER` (score < 0.42) or `NOT ASSESSABLE` |
| `score` | 0–1; **not valid when `outcome` is `NOT ASSESSABLE`** |
| `bands` | the 0.42 and 0.55 cut-points |
| `out_of_distribution`, `max_abs_z`, `ood_threshold` | true when any feature is more than 5 SD from the development cohort |
| `ood_features` | the three features furthest out |
| `data_sufficiency`, `low_quality` | recording quality; flagged below `quality_flag_below` (0.53) |
| `n_trials` | trials in the session |
| `top_features` | the 8 features that drove the result, in SD from typical (`std_dev_from_typical`) |
| `report_html` | the clinician report as one HTML page (only when `report` is true) |

Example from a synthetic session sent with `report=false`. It is out of range, as made-up data should be:

```json
{
  "participant": "synthetic_session",
  "score": 0.863,
  "outcome": "NOT ASSESSABLE",
  "out_of_distribution": true,
  "max_abs_z": 14.0,
  "ood_threshold": 5.0,
  "ood_features": [
    "Time in saccades",
    "Saccade-to-fixation ratio",
    "Blink-duration variability"
  ],
  "data_sufficiency": 1.0,
  "low_quality": false,
  "n_trials": 8,
  "top_features": [
    {
      "feature": "frac_saccade",
      "label": "Time in saccades",
      "description": "share of samples classified as saccades",
      "std_dev_from_typical": 13.99
    },
    {
      "feature": "sacc_fix_ratio",
      "label": "Saccade-to-fixation ratio",
      "description": "saccade samples per fixation sample",
      "std_dev_from_typical": 6.0
    },
    "… 6 more"
  ],
  "bands": {
    "no_refer_below": 0.42,
    "refer_at_or_above": 0.55
  },
  "model_version": "2026-07-27T07:17:01",
  "disclaimer": "Screening aid only. Not a diagnosis. An elevated result indicates referral for formal assessment; a non-elevated result does not exclude autism.",
  "quality_flag_below": 0.53,
  "seconds": 0.58,
  "file": "synthetic_session.csv"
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
  | 422 | no `file` field (here `detail` is a list) |
  | 503 | model still loading |
  | 500 | anything else |

- **Health:**
  - `GET /health` is 200 once the model is loaded and 503 before that.
  - `GET /hub/info` describes the inputs.
