# ASD · MRI (Fusion 0.7664)

A research model for the ABIDE ASD label. It fuses two kinds of MRI from the same person and visit:

- **resting-state fMRI**: the 6,670 functional connections between the 116 AAL SPM12 brain regions;
- **structural MRI**: 185 FreeSurfer 5.1 measures (cortical thickness of 148 regions plus 37 volumes).

Each part is adjusted for age, sex, head size, motion and acquisition site, then scored by a logistic model.
The two scores are combined into one probability. Threshold 0.5.

ROC AUC 0.7664 on 137 development validation cases, measured with the original saved features. Scores are
research outputs, not a diagnosis.

| | |
|---|---|
| Server | `app.py` (FastAPI), port 8006 in MINDS |
| Model code | `minds_model.py`, around the unchanged package in `Fusion-07664-scan-preprocessing-and-weights.zip` |
| Python | its own environment, `venv-mri` (`requirements.txt` here): the package needs scikit-learn 1.9.1, the other five models 1.6.1 |
| Runtime | `setup.cmd` unzips the package to `%USERPROFILE%\diag-runtime\mri-fusion` and fetches the AAL SPM12 atlas there once (about 2 MB) |
| Memory | about 3 GB while it processes a scan (measured: 2.9 GB peak for a 70-frame scan). With less free RAM, Windows pages it out and a scan takes far longer: over 14 minutes on a laptop with 1 GB free |

## Input

`POST /api/v1/analyze`, multipart form. One of two inputs.

### 1. A scan (the MINDS page's *Scan* tab)

| Field | | |
|---|---|---|
| `bold` | file, required | 4D resting-state BOLD NIfTI (`.nii` or `.nii.gz`), at least 55 frames, original data with consistent timing |
| `sidecar` | file, optional | The scan's BIDS `.json` sidecar, for `RepetitionTime` in seconds. Without it: the `tr` field, or else the NIfTI header's repetition time |
| `anatomy` | file | JSON of the 185 structural measures (mm and mm³; `null` only for an absent thickness). The names are in the package's `results/anatomy_feature_names.json` |
| `lh_stats`, `rh_stats`, `aseg_stats` | files, instead of `anatomy` | FreeSurfer 5.1 `lh.aparc.a2009s.stats`, `rh.aparc.a2009s.stats` and `aseg.stats` |
| `age_years` | number, required | Age in years |
| `sex_abide` | 1 or 2, required | ABIDE coding: 1 male, 2 female |
| `site_id` | text, required | The acquisition site's identifier. A site the model was not fitted on gets pooled adjustment |
| `case_id` | text, optional | A short non-identifying key; defaults to the file name |

The server processes the scan on the CPU, in several minutes:

1. drop the first 5 frames;
2. motion correction (dipy);
3. affine registration to MNI space;
4. nuisance regression (24 motion terms, aCompCor);
5. motion censoring and band-pass filtering;
6. AAL region time series and their Fisher-z correlations.

It needs at least 50 frames left after censoring, and all 116 regions with signal.

A raw T1 scan is not accepted: it needs FreeSurfer 5.1 `recon-all` (Linux, hours per scan).
Run FreeSurfer separately and send its three stats files.

### 2. A prepared case (the *Prepared case* tab)

| Field | |
|---|---|
| `case` | JSON with `case`, `source`, `site_id`, `age_years`, `sex_abide`, `mean_fd`, `usable_frames`, `tensor_tr`, `anatomy` (185 values) and `fc` (6,670 values). The package's `demo/case.json` is the schema; `GET /sample` returns it |

## Output

| Field | Meaning |
|---|---|
| `prediction` | `ASD` or `TD` |
| `asd_probability` (also `score`), `threshold` | Probability of the ASD label, and 0.5 |
| `branches.anatomy`, `branches.fc` | Each part's contribution to the log-odds, with its five largest single features |
| `checks` | Frames used, TR, mean head motion, whether a site offset was fitted, absent values filled |
| `processing.fmri` | Scan input only: frames in, frames removed, region order, retained frames |
| `warnings`, `interpretation` | The package's own notes |

Other routes:

- `POST /api/v1/anatomy` turns the three FreeSurfer stats files into the 185-measure JSON.
- `GET /sample` returns the demo case.
- `/health` and `/hub/info` work as in the other servers.

## Run on its own

```powershell
$env:MODEL_DIR = "$HOME\diag-runtime\mri-fusion"; $env:PORT = 8006
& "$HOME\diag-runtime\venv-mri\Scripts\python.exe" app.py
```

## Notes from the package

- The exact historical BOLD preprocessing is unverified. Check scan-route scores against known paired examples
  before reporting them.
- Spatial registration is not quality-checked automatically. Review it by hand.
- Mean head motion above 0.5 mm is flagged.
- The demo case is synthetic: a software check, not a person.
