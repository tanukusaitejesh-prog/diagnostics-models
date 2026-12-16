# Diagnostics: one frontend, one container per model

```
                         ┌─ /gait-pace/          ─►  asd/gait-pace            (PACE-ASD)
browser ─► gateway ──────┼─ /gait-skeletal/      ─►  asd/gait-skeletal        (Explainable-ASD-Gait)
                         ├─ /asd-eye/            ─►  asd/eye                  (GazeTrack, eye-tracker session CSV)
           (nginx:       ├─ /schizoeye/          ─►  schizophrenia/schizoeye  (SchizoEye, 59 eye features)
           frontend +    ├─ /depression-speech/  ─►  depression/speech        (SchNet + Bio_ClinicalBERT fusion)
           routes)       ├─ /asd-mri/            ─►  asd/mri                  (Fusion 0.7664: resting-state fMRI + structural MRI)
                         └─ (later) /eeg/        ─►  schizophrenia/eeg
```

## Quick start

1. **The first time on a laptop:** double-click `setup.cmd`. It takes 10–20 minutes and needs the internet. It needs Python 3.12 and Git first; see [Run](#run) below.
2. **Every time:** double-click `start.cmd`.
   - It starts the six models, each in its own small window.
   - It opens the MINDS page in your browser. A model shows *Loading model* until it is ready; the first start takes 2–3 minutes.
3. **To use a model:** in the page, choose the condition (**ASD**, **Schizophrenia** or **Depression**), then the model's tab. Give it the input described in the table below, then press the button under it: **Analyze** for the gait and ASD eye-tracking models, **Classify** for schizophrenia, or **Assess** for depression.
4. **When you are done:** double-click `stop.cmd`.

**To check that everything works** (after setup on a new laptop, or after a change): start the models, wait until the page shows them all ready, then double-click `check.cmd`. It sends each model its sample from `samples/` and should print **PASS** six times, in about 20 seconds.

### The script files

The scripts are Windows ones: `.cmd` files are **batch files** (what you double-click), and `.ps1` files are **PowerShell scripts** (where the work is done). There are no `.sh` (Linux/macOS shell) scripts.

| File | What it does |
|---|---|
| `setup.cmd` | Double-click once on a new laptop. It runs `setup.ps1`. |
| `setup.ps1` | Builds the runtime folder `%USERPROFILE%\diag-runtime`: the Python environment, PACE-ASD, MS-G3D, the depression weights and Bio_ClinicalBERT. Safe to run again: it skips what is done. |
| `start.cmd` | Double-click to start the six models and open the page. It runs `start.ps1`. |
| `start.ps1` | Starts each model on 127.0.0.1, ports 8001–8006, opens `frontend/index.html`, and waits until every model reports ready. |
| `stop.cmd` | Double-click to stop the six models and close their windows. It runs `start.ps1 -Stop`. |
| `check.cmd` | Double-click, with the models running, to check each one against its sample. It runs `check.ps1`. |
| `check.ps1` | Sends each sample in `samples/` to its model and compares the label and score with [samples/README.md](samples/README.md) (scores may differ by up to 0.01). Prints PASS or FAIL per model. |

### What each model takes

Each model's own README says exactly what its input must look like, what makes a result reliable, what the model needs to run, and how to run it on its own.

| Model | Port | Give it | Details |
|---|---|---|---|
| ASD · Gait · pace | 8003 | A walking video, the web capture app's folder (`raw_capture.json`), or a MediaPipe pose array (`.npy`). One person, whole body in view, at least 5 s, recorded at 30–60 fps. | [asd/gait-pace](asd/gait-pace/README.md) |
| ASD · Gait · skeletal | 8004 | A Kinect-style skeleton CSV: a time stamp plus 25 joints × (x, y, z) in metres, one row per frame, several seconds of walking; or a walking video (MediaPipe pose) | [asd/gait-skeletal](asd/gait-skeletal/README.md) |
| ASD · Eye tracking | 8005 | One eye-tracker session CSV per participant, one row per gaze sample, with the required columns (gaze, pupils, blinks, head pose, trials) | [asd/eye](asd/eye/README.md) |
| ASD · MRI | 8006 | A 4D resting-state BOLD NIfTI (`.nii`/`.nii.gz`, at least 55 frames) plus the 185 structural measures of the same visit (JSON, or FreeSurfer 5.1's three stats files), with age, sex and site. Or a prepared case JSON | [asd/mri](asd/mri/README.md) |
| Schizophrenia · Eye tracking | 8002 | 59 eye-movement measures that are already computed, as JSON (not a raw recording) | [schizophrenia/schizoeye](schizophrenia/schizoeye/README.md) |
| Depression · Speech | 8001 | An interview transcript (JSON turns, or typed in the page). Optionally audio of the participant: WAV, FLAC, OGG or MP3, 30 s or more per clip. | [depression/speech](depression/speech/README.md) |

`samples/` has one made-up input per model, and [samples/README.md](samples/README.md) lists the result each one should give.

**If a model shows *Unreachable* or *Error* in the page,** open its minimized window (titled with its name and port) to see the message. Or run `start.cmd` again: it starts only the models that are not running.

Each model folder has four files:
- `minds_model.py` is the model: loading it and scoring an input. The DGX images (`dgx/`) use the same file.
- `app.py` is a FastAPI server around it.
- `Dockerfile` builds it.
- `README.md` says what input the model takes, what it needs to run, and how to run it on its own.

The weights are not in the image. They are mounted read-only at `/models`. The one exception is `asd/eye`: its model is 200 KB, so it is built into the image.

```
asd/gait-pace/           minds_model.py  app.py  Dockerfile
asd/gait-skeletal/       minds_model.py  app.py  Dockerfile
asd/eye/                 minds_model.py  app.py  Dockerfile, plus the model's own inference.py, feature_engineering.py, report.py, frozen_model.joblib
asd/mri/                 minds_model.py  app.py  Dockerfile  requirements.txt (its own environment), plus the model zip
schizophrenia/schizoeye/ minds_model.py  app.py  Dockerfile
schizophrenia/eeg/       (placeholder)
depression/speech/       minds_model.py  app.py  Dockerfile
frontend/index.html      the whole UI: one file, no build step, light and dark theme
deploy/                  nginx.conf, docker-compose.yml, k8s.yaml
dgx/                     one image per model in the DGX sample-project format: Flask api.py, its own conda env (see dgx/README.md)
archive/colab-notebooks/ the original notebooks, untouched
```

## Weights layout

One folder per model. The folder is mounted at `/models` in that model's container.

| Model | What goes in its folder |
|---|---|
| `depression-speech/` | `fold_1_schnet.pth`, `depression_model_v11.pkl`, `fusion_model_v1.pkl` (the contents of `depression_models_colab.zip`). Optional: `clinical_bert_local/` (a saved Bio_ClinicalBERT) to skip the Hugging Face download. |
| `schizoeye/` | `model.pkl`, `label_encoder.pkl`, `feature_names.pkl`. `MODEL_FILE=model_calibrated.pkl` switches to the calibrated model. |
| `gait-pace/` | A PACE-ASD checkout, used one of two ways:<br>• **release:** `src/inference_api.py` and `models/release/*.pt`<br>• **legacy:** `src/inference_engine.py`, `configs/config.yaml` and `models_fullbody/`<br>`PACE_ENGINE=auto` picks the one it finds. |
| `gait-skeletal/` | The explainable-asd-gait folder (`backend/` and `v40_artifacts/`). MS-G3D is cloned into the image. |
| (asd-eye) | Nothing: `frozen_model.joblib` is in the image. To try another artifact, mount a folder holding one at `/models`. |

## Run

**Set up a new Windows laptop (once):**
1. Install [Python 3.12](https://www.python.org/downloads/) (tick "Add python.exe to PATH") and [Git](https://git-scm.com/download/win).
2. Clone this repository anywhere, for example `git clone <repo URL> C:\diag-models`.
3. Double-click `setup.cmd`. It needs an internet connection and about 4 GB of disk, and takes 10–20 minutes. It fills a runtime folder, `%USERPROFILE%\diag-runtime` (set `DIAG_RUNTIME` to put it elsewhere), with:
   - one Python environment for five of the models (`requirements-libraries.txt`, plus MediaPipe from `requirements-video.txt` for video upload in gait-pace; that file explains why it is separate);
   - PACE-ASD v1.2.0 and MS-G3D, the two public code bases the gait models need;
   - the depression weights, unzipped from `depression/depression_models_colab.zip`;
   - Bio_ClinicalBERT from Hugging Face;
   - the MRI model's own Python environment (`asd/mri/requirements.txt`: it needs scikit-learn 1.9.1, the others 1.6.1), its package unzipped from `asd/mri/`, and the AAL brain atlas.

   Keep the runtime folder out of OneDrive: the Python environment alone is over 2 GB. Running `setup.cmd` again skips the steps already done.

**Check it works:** `samples/` has one made-up input per model, and its README lists the result each one gave on the reference laptop.

**Run:** double-click `start.cmd`.
- It starts the six servers on 127.0.0.1:8001–8006, each in a minimized window, and opens `frontend/index.html`.
- The first launch takes about 2–3 minutes; depression is the slowest to load.
- `stop.cmd` stops the servers. Closing a server's window stops just that one.
- SchizoEye and gait-skeletal load their weights from `weights/` in this repository; the paths are at the top of `start.ps1`.
- Each server is limited to 2 CPU threads (`$Threads`). With the default 12, the servers reserved over 5 GB of memory between them and filled the disk through the page file.

**One model, no Docker.** Use the Dockerfile's pins in a venv:

```powershell
$env:MODEL_DIR="D:\weights\depression-speech"; $env:PORT="8001"; python depression\speech\app.py
```

**Everything with Docker Compose.** The gateway and frontend are at http://localhost:8080:

```powershell
$env:WEIGHTS="D:\weights"; docker compose -f deploy/docker-compose.yml up --build
```

**Kubernetes.** See the header of `deploy/k8s.yaml`. In short:
1. Push the six images.
2. Put the weights on the `model-weights` volume.
3. Run `kubectl apply`.
4. Create two ConfigMaps from `deploy/nginx.conf` and `frontend/index.html`.

Each Deployment has a readiness probe on `/health`, a liveness probe on `/livez`, and a CPU HorizontalPodAutoscaler. One pod runs one inference at a time, so replicas equal parallel requests.

**Frontend on its own.** Serve `frontend/` with any static server. Open **Connections** to set the gateway URL, or set a direct URL per model. It remembers them in the browser.

## Environment (all servers)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `/models` | where the weights are |
| `PORT` / `HOST` | `8000` / `0.0.0.0` | listen address |
| `API_KEYS` | empty | comma-separated keys; empty means no key is required. Clients send `X-API-Key`. |
| `CORS_ORIGINS` | `*` | allowed browser origins |
| `MAX_UPLOAD_MB` | `200` | upload limit (file uploads) |
| `DEVICE` | `auto` | `cuda`, `cpu` or `auto` (torch models) |

Gait-pace also reads `PACE_ENGINE`, `PACE_CONFIG` and `PACE_MODELS`. Gait-skeletal also reads `MSG3D_DIR` and `ARTIFACT_DIR`.

## The contract every model server keeps

| Route | Purpose |
|---|---|
| `GET /livez` | process is up (liveness) |
| `GET /health` | 200 only once the model is loaded, 503 before (readiness) |
| `GET /hub/info` | always 200 (see the fields below) |
| `POST <predict>` | the model; path given in `endpoints.predict` |

`/hub/info` returns:
- `hub_version: 2`, `service`, `condition`, `status` (loading, ready or error) and `error`
- `requires_api_key`
- `endpoints`
- `inputs`, which describes the accepted files and fields

The model loads in a background thread, so the server answers right away. The frontend shows *Loading model* until `status` is `ready`.

Errors use plain HTTP codes:

| Code | Meaning |
|---|---|
| 400 | bad input |
| 401 | missing API key |
| 403 | wrong API key |
| 413 | file too large |
| 415 | wrong file type |
| 503 | model not loaded yet |
| 500 | anything else |

## Adding EEG (or another model)

MRI was added this way.

1. In `schizophrenia/eeg/`, write `app.py`: copy the top block (the plumbing) from any existing `app.py`, then replace the model section and the predict route. Keep `/livez`, `/health` and `/hub/info`.
2. Write a `Dockerfile` modelled on the nearest one (torch for imaging models).
3. Add these entries, using the gait-pace entries as the template:
   - one `location` block in `deploy/nginx.conf`;
   - one service in `deploy/docker-compose.yml`;
   - one Deployment, Service and HPA in `deploy/k8s.yaml`.
4. In `frontend/index.html`, the registry at the top already lists `schizo_eeg` as `soon`. Remove `soon`, set `prefix`, and add a `build` function (copy the closest view).

## Gait-pace inputs (release engine)

| Input | Frame rate taken from |
|---|---|
| `.npy` MediaPipe landmarks: (frames, 33, 2/3/4) or flattened (frames, 66/99/132), any number of frames | the `fps` form field; without it, 60 fps is assumed and the result says so |
| `raw_capture.json` from the web capture app (`keypoints`, `timestamps` in ms, `meta.resolution`) | its time stamps |
| a walking video (when `mediapipe` and `cv2` are installed) | the video file |

Every input is prepared as PACE prepares its own data:
1. Resampled to PACE's training rate, **60 fps** (`configs/inference.yaml`), by linear interpolation on the time stamps. This is PACE's own procedure for a slower sensor (`docs/validation_criteria_phase5.md`, F4).
2. Hip-centred and scaled by the per-frame shoulder distance (`preprocess.normalise`), using x and y only.
3. Zero-padded or cut to 300 frames (`preprocess.pad_or_truncate`).

The response's `input.timing`, `input.coordinates` and `warnings` say what was done.

**Frame rate matters.** PACE has no notion of time, only frame-to-frame changes. A 12 fps clip fed as is looks about 5× faster than the 60 fps video it was trained on.

The web capture app records at about 12 fps (11.8 nominal; the time stamps give 12.8, with gaps of 57–236 ms). One test clip scored:

| How the clip was fed | P(ASD) |
|---|---|
| as is (12 fps) | 75.9% |
| resampled to 30 fps | 91.0% |
| resampled to 60 fps | 82.4% |

In the page, drop the **whole capture folder** (or select all its files). The page picks `raw_capture.json` by itself, and there is nothing to type: the time stamps give the frame rate. The files are already hip-centred, so no resolution is needed either. A bare `keypoints.npy` has no timing, and the page says so. Resampling cannot restore movement faster than half the recording rate, so record at 30–60 fps for scores worth trusting.

## Eye tracking (GazeTrack)

**Input:** one session CSV per participant, as the eye tracker exports it (`#` header lines are skipped). The model needs these columns: `Point of Regard Right/Left X/Y [px]`, `Pupil Diameter Left/Right [mm]`, `Category Right`, `Index Right`, `Trial`, `TrialStartMs`, `Blink ID`, `Head Pitch [deg]`, `Head Yaw [deg]` and `RecordingTime [ms]`. `Trial` and `Index Right` feed the fixation features; the other eight are read directly, so if one of those is missing the server returns a 400 that names it.

**Output:** one of four outcomes, from the model's own `inference.py`:

| Outcome | When |
|---|---|
| REFER | score ≥ 0.55 |
| BORDERLINE | 0.42 ≤ score < 0.55 |
| NO REFER | score < 0.42 |
| NOT ASSESSABLE | any feature more than 5 SD from the development cohort (no score shown) |

The response also has `top_features` (deviation from typical, in SD), `data_sufficiency` with a `low_quality` flag below 0.53, and `report_html`, the clinician report from `report.py`. The page opens or downloads that report.

The model was tested on 12 held-out sessions (6 ASD, 6 TD): AUC 1.00, sensitivity 0.83, specificity 1.00. That set is too small to trust those numbers far.

## Notes on the depression model (`depression_models_colab.zip`)

- **Version pins.** The pickles were written by **scikit-learn 1.6.1 with NumPy 2.x**, and need exactly those to load. Bio_ClinicalBERT ships only `pytorch_model.bin`, and current transformers refuses to load that format on torch older than **2.6** (CVE-2025-32434). The Dockerfile pins all three.
- **The wrapper matches the notebook.** For the same transcript and audio, the server returns the same numbers as the notebook's own saved output (fusion 0.0813, linguistic 0.0567, audio 0.6093).
- **How the model behaves:**
  - With **no audio**, the audio stream is a fixed 0.5 placeholder, so the fusion result is driven by the text model.
  - The text model is the weakest part: leave-one-out AUC 0.69, trained on n = 107 full interviews. It can rate short, clearly negative answers as *not depressed*.
  - The server now adds a `warnings` entry for both cases (no audio, or under 50 participant words), and the frontend shows them.
  - The fusion model's reported leave-one-out AUC (0.96, n = 107) comes from the training data and was not externally validated.

## Status of testing (Dec 2026)

| Model | Test | Result |
|---|---|---|
| Gait-pace | Real PACE 1.2.0 release, 15 checkpoints | Matches the repository's `expected_output` exactly |
| Depression | Real artifacts from the zip | Matches the notebook output. But the text half returns 0.057 for every transcript tried, because several text features fall far outside the training range; results currently rest on the audio half (see `samples/README.md`) |
| SchizoEye | Real weights, the server's `/sample` | Runs; the notebook has no saved output to compare |
| Gait-skeletal | Real weights, synthetic skeleton CSV | Runs; the `kinetiq_hc` stream is off (its XGBoost file is missing). Video input added: a blank video is refused correctly; no real walking video tested yet |
| Eye tracking (GazeTrack) | Real model, synthetic session | Runs: NO REFER, score 0.298, all features within range. No real session tested yet |
| MRI (Fusion 0.7664) | Real weights (SHA-256 checked), the package's synthetic demo case | TD, P(ASD) 0.488. A synthetic BOLD scan ran 14 minutes without error but did not finish on a laptop with 1 GB free RAM (it needs about 3 GB); no real scan tested yet |

Not run yet:
- the legacy PACE engine;
- the Docker builds, including the DGX images in `dgx/` (their APIs are tested here without Docker);
- the Kubernetes manifests.

These models are research tools. Their scores are not diagnoses.
