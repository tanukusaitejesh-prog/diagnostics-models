# SchizoEye · schizophrenia (eye movements)

Classifies **Healthy** or **Schizophrenia** from 59 eye-movement measures taken during a battery of eye-tracking tasks. It is a research tool, and its result is not a diagnosis.

| | |
|---|---|
| Port | 8002 (`http://localhost:8002`) |
| In the page | **Schizophrenia → Eye tracking** |
| Sample to try | `samples/schizoeye/features.json` (the same body as `GET /sample`) |

## Input

**59 numbers that are already computed, not a raw recording.** This server does no feature extraction. You need eye-tracking software that produces these measures from the test battery, and you send their values.

Send them as one JSON object. Either shape works in the page; the API takes the first:

```json
{ "features": { "fv_fnum_mean": 21.4, "fv_fdur_mean": 245.2, "...": "the other 57" } }
```

```json
{ "fv_fnum_mean": 21.4, "fv_fdur_mean": 245.2, "...": "the other 57" }
```

The 59 names, grouped by the task they come from (`GET /features` gives them in the model's order):

| Group | Features | What they measure |
|---|---|---|
| Fixations and saccades (9) | `fv_fnum_mean`, `fv_fdur_mean`, `fv_snum_mean`, `fv_sdur_mean`, `fv_samp_mean`, `fv_spv_mean`, `fv_sav_mean`, `fv_spl_mean`, `fv_disp_mean` | means of fixation count and duration, and of saccade count, duration, amplitude, peak velocity and average velocity, plus scan-path length and dispersion |
| Smooth pursuit, horizontal (10) | `HS4_Mean_H_logSNR`, `HS4_Mean_H_RMSE`, `HS4_Mean_H_gain`, `HS4_FixNum`, `HS4_FixDur`, `HS4_SacNum`, `HS4_SacDur`, `HS4_SacAmp`, `HS4_SacPV`, `HS4_SacAV` | how well the eye follows a moving target (gain, error, signal-to-noise), and the fixations and saccades during the task |
| Smooth pursuit, horizontal and vertical (13 each) | `LS2_…` and `LS4_…`: `Mean_H_logSNR`, `Mean_H_RMSE`, `Mean_H_gain`, `Mean_V_logSNR`, `Mean_V_RMSE`, `Mean_V_gain`, `FixNum`, `FixDur`, `SacNum`, `SacDur`, `SacAmp`, `SacPV`, `SacAV` | the same measures, in both directions |
| Fixation tasks (10) | `fix_fs_fn`, `fix_fs_fd`, `fix_fs_sn`, `fix_fs_sa`, `fix_fs_spl`, `fix_fd_fn`, `fix_fd_fd`, `fix_fd_sn`, `fix_fd_sa`, `fix_fd_spl` | fixation count and duration, saccade count and amplitude, and scan-path length, in two fixation tasks |
| Antisaccade (4) | `antisaccade_error_rate`, `antisaccade_correction_error_rate`, `antisaccade_latency`, `antisaccade_accuracy` | looking away from a target on cue: error rate, corrected errors, latency, accuracy |

### Requirements for a good result

- **All 59 values, from the same pipeline the model was trained on,** so that units and scales match. `samples/schizoeye/features.json` shows the expected scale of each value; durations and latencies there are in milliseconds, for example `fv_fdur_mean` is 245.2 and `antisaccade_latency` is 270.
- **Every value a number.**
  - A missing name, or `null`, counts as missing: the model fills it in, the response lists it in `missing_features`, and the page warns. The more that are missing, the less the result means.
  - Text instead of a number gives a 400.

## What it needs to run

- **The model files in `weights/schizoeye/` in this repository:**
  - `model.pkl`, an XGBoost classifier;
  - `label_encoder.pkl` and `feature_names.pkl`;
  - `model_calibrated.pkl`, the calibrated variant, used when `MODEL_FILE=model_calibrated.pkl` is set.

  `MODEL_DIR` points to this folder.
- **Python packages:** XGBoost, scikit-learn and pandas. The model was saved with an older XGBoost, which prints a warning when it loads; the results match the notebook.
- It loads in seconds and answers instantly.

## Run it

`start.cmd` in the repository folder starts all five models. To run only this one, use PowerShell in the repository folder:

```powershell
$env:PYTHONPATH = $null; $env:HOST = "127.0.0.1"; $env:PORT = "8002"
$env:MODEL_DIR = "$PWD\weights\schizoeye"
& "$HOME\diag-runtime\venv\Scripts\python.exe" schizophrenia\schizoeye\app.py
```

It is ready when http://localhost:8002/health answers 200. Try the sample:

```powershell
curl.exe -X POST http://localhost:8002/predict -H "Content-Type: application/json" --data-binary "@samples/schizoeye/features.json"
```

Expected result: `"predicted_label": "Schizophrenia"` with `"confidence"` 0.992.

## API reference

`POST /predict` · `application/json`

- Locally: `http://localhost:8002`
- Through the gateway: `/schizoeye/`

### Payload

A JSON object holding the 59 ocular features:

```json
{
  "features": {
    "fv_fnum_mean": 21.4,
    "fv_fdur_mean": 245.2,
    "fv_snum_mean": 18.2,
    "...": "the other 56"
  }
}
```

- Missing features are sent to the model as NaN and listed in `missing_features`.
- `GET /features` gives the 59 names in order.
- `GET /sample` gives a complete body that you can post back as is.

```bash
curl http://localhost:8002/sample -o features.json
curl -X POST http://localhost:8002/predict -H "Content-Type: application/json" -d @features.json
```

### Output

| Field | Meaning |
|---|---|
| `predicted_label` | `"Healthy"` or `"Schizophrenia"` |
| `confidence` | probability of the predicted label |
| `class_probabilities` | both classes |
| `prediction` | the same values in one object (the shape the old Flask API returned) |
| `missing_features` | names that were not sent |
| `feature_order` | the 59 names, in the order the model reads them |
| `model_source` | the model file used: `model.pkl` (set `MODEL_FILE=model_calibrated.pkl` for the calibrated one) |

Example, the response to `/sample`, with long lists shortened:

```json
{
  "success": true,
  "prediction": {
    "label": "Schizophrenia",
    "confidence": 0.9918,
    "healthy_probability": 0.0082,
    "schizophrenia_probability": 0.9918
  },
  "predicted_label": "Schizophrenia",
  "confidence": 0.9918,
  "class_probabilities": {
    "Healthy": 0.0082,
    "Schizophrenia": 0.9918
  },
  "missing_features": [],
  "feature_order": [
    "fv_fnum_mean",
    "fv_fdur_mean",
    "… 57 more"
  ],
  "model_source": "model.pkl"
}
```

### Every request

- **API key:** when the server runs with `API_KEYS` set, add `-H "X-API-Key: <key>"`.
- **Errors** come back as `{"detail": "..."}`:

  | Code | Meaning |
  |---|---|
  | 400 | a feature value is not a number |
  | 401 | no API key |
  | 403 | wrong API key |
  | 422 | the body has no `features` object (here `detail` is a list) |
  | 503 | model still loading |
  | 500 | anything else |

- **Health:**
  - `GET /health` is 200 once the model is loaded and 503 before that.
  - `GET /hub/info` describes the inputs.
