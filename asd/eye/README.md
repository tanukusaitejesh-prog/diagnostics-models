# Eye tracking (GazeTrack): payload and output

`POST /api/v1/analyze` · `multipart/form-data`

- Locally: `http://localhost:8005`
- Through the gateway: `/asd-eye/`

## Payload

| Field | Type | Required | Value |
|---|---|---|---|
| `file` | file | yes | one session CSV (`.csv` or `.txt`) as the eye tracker exports it; lines starting with `#` are skipped |
| `participant` | text | no | label printed on the report. It defaults to the file name, so send a code here when file names contain real names. |
| `report` | `true` / `false` | no | default `true`: adds `report_html`, the clinician report |

The CSV must have these columns, or the server returns a 400 that names the missing ones:
- `RecordingTime [ms]`
- `Category Right`
- `Pupil Diameter Left [mm]` and `Pupil Diameter Right [mm]`
- `Blink ID`
- `Head Pitch [deg]` and `Head Yaw [deg]`
- `TrialStartMs`
- `Point of Regard Right X [px]` (or the Left one)

The fixation features also use `Trial` and `Index Right`, plus `Point of Regard Right Y [px]` and the Left pair.

```bash
curl -X POST http://localhost:8005/api/v1/analyze -F "file=@session.csv"
curl -X POST http://localhost:8005/api/v1/analyze -F "file=@session.csv" -F "participant=P01" -F "report=false"
```

## Output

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

## Every request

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
