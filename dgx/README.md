# MINDS models on the DGX

Each model as its own Docker image in the format of the DGX sample project (`MINDS/sample-project`):

- Miniconda base image;
- one conda environment per model;
- a Flask `api.py` served by gunicorn on port 5000;
- `POST /score` with multipart form data and a `reqId`;
- `GET /health/hi`.

| Model | Folder | Image and conda env | GPU | Input (`POST /score`) |
|---|---|---|---|---|
| Depression · speech | [depression-speech](depression-speech/README.md) | `minds-depression-speech` | yes | `transcript` (JSON), `audio` (optional) |
| Schizophrenia · SchizoEye | [schizoeye](schizoeye/README.md) | `minds-schizoeye` | no | `features` (JSON, 59 values) |
| ASD · gait · pace | [gait-pace](gait-pace/README.md) | `minds-gait-pace` | yes | `file` (pose `.npy`/`.json` or video), `fps` |
| ASD · gait · skeletal | [gait-skeletal](gait-skeletal/README.md) | `minds-gait-skeletal` | yes | `file` (Kinect skeleton CSV) |
| ASD · eye tracking | [asd-eye](asd-eye/README.md) | `minds-asd-eye` | no | `file` (eye-tracker session CSV) |

Every model's README lists its input fields, its flat output fields, and test commands with the expected result.

## Deploying a model

1. **Assemble the build folders.** Do this on a MINDS laptop where `setup.cmd` has run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File dgx\prepare.ps1
   ```
   This makes `dgx\build\<model>\` for all five models (`dgx\prepare.ps1 gait-pace` for just one). Add `-Zip` to also get `dgx\build\minds-<model>-dgx.zip` to send. Each folder holds:
   - the files from `dgx\<model>\`;
   - `src\` with the model code and checkpoints;
   - `sample\` with a test input.

   `dgx\build\` is ignored by git.
2. **Copy a build folder to the DGX**, for example `scp -r dgx\build\gait-pace user@dgx:~/minds/`.
3. **Build and run** it on the DGX:
   ```bash
   cd ~/minds/gait-pace
   docker build -t minds-gait-pace .
   docker run --gpus all -p 5003:5000 minds-gait-pace
   ```
   The schizoeye and asd-eye images run without `--gpus all`.
4. **Test it.** Run `curl http://localhost:5003/health/status` until it says `ready`, then use the `curl` line in the model's README.
   It posts `sample/`'s file and gives the expected result.

The `-p` ports above (5001 to 5005) are only a suggestion, so that the five can run side by side. Inside every container the API is on port 5000, as the template has it.

## How the template's files map here

| Template | Here |
|---|---|
| `Dockerfile` | Same base image, the same tzdata setup (Asia/Kolkata), `conda env create`, `conda init`, `additional-softwares.sh`, `EXPOSE 5000` and the same gunicorn command, with each model's env name. Below the table: what was added. |
| `environment.yaml` | One environment per model, with only the packages that model imports at inference. Each package is pinned to the version MINDS is tested with. |
| `additional-softwares.sh` | Flask and gunicorn, as in the template. Also PyTorch's CUDA 12.4 build, and for gait-pace, MediaPipe (see below). |
| `api.py` | The template's API with `main()` replaced by the model's scoring. Some of the template's bugs are fixed (see below). |
| `src/` | `minds_model.py` holds the model: loading and scoring. The MINDS laptop servers (`app.py`) import the same file, so there is one copy of each model's code. Next to it are `checkpoints/` and `data/input/`. |

What the Dockerfiles add to the template:

- A few apt libraries per model:
  - `libgomp1` for XGBoost and LightGBM;
  - `libgl1` and `libglib2.0-0` for OpenCV and MediaPipe.
- The environment files are copied before the code, so a code or checkpoint change rebuilds in seconds.
- `conda clean` after the installs, to keep the images smaller.
- A `sed` that strips Windows line endings from the shell script.
- A `TORCH_INDEX` build argument. For a CPU-only image, add `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu` to `docker build`.

### The conda environments

The template asks for `conda env export > environment.yaml`, run on the DGX. This laptop has no conda and no DGX, so each `environment.yaml` was written by hand:

- **Python 3.12** with the package versions the MINDS check passes with.
- **No build strings**, so conda can resolve it on Linux.
- **The conda-forge channel only.** Recent Miniconda images ask you to accept terms of service before they use the `defaults` channel.

Once an image builds on the DGX, record what was installed with:

```bash
docker run --rm minds-gait-pace bash -lc "source activate minds-gait-pace && conda env export --no-builds"
```

**Why each package is listed.** The packages in each file are the ones that model actually loads. They were measured by scoring each sample in a fresh process. The resolution was checked for Linux x86_64 with pip: every environment resolves, with every pinned version kept. `torch` and `torchaudio` 2.6.0+cu124 wheels exist for Linux x86_64 and Python 3.12.

**MediaPipe** (gait-pace, video input only) is pinned to 0.10.21:

- PACE calls `mp.solutions.pose`, which MediaPipe 0.10.30 removed.
- 0.10.21 declares `numpy<2`, but the model pickles need NumPy 2. MediaPipe runs fine on NumPy 2.
- So `additional-softwares.sh` installs it with `--no-deps` and lists its dependencies itself, the same way the MINDS laptops install it.

## Checkpoints and downloads

| Model | `src/checkpoints/` | Format |
|---|---|---|
| depression-speech | `fold_1_schnet.pth` | PyTorch `state_dict` |
| | `depression_model_v11.pkl`, `fusion_model_v1.pkl` | scikit-learn / PyTorch pickles saved by the notebook |
| | `clinical_bert_local/` | Bio_ClinicalBERT, Hugging Face `save_pretrained` folder |
| schizoeye | `model.pkl`, `model_calibrated.pkl`, `label_encoder.pkl`, `feature_names.pkl` | XGBoost / scikit-learn pickles |
| gait-pace | `PACE-ASD/` (code, configs, `models/release/` with 15 checkpoints) | PACE's release format (below) |
| gait-skeletal | `v40_artifacts/` (`msg3d_v40.pth`, `msg3d_angular.pt`, tree models) | MS-G3D: PyTorch `state_dict`; others: joblib (CatBoost, LightGBM, XGBoost, EBM) |
| | `backend/`, `ms-g3d/` | the models' own code |
| asd-eye | `frozen_model.joblib` | scikit-learn joblib |

The template asks for checkpoints saved as `torch.save(model.state_dict())`. That holds for every PyTorch network here except PACE:

- **PACE's checkpoints** are PACE's own release format: a dict that holds the `state_dict` together with the config and the input scaler its code needs. Re-saving them as bare `state_dict`s would break PACE's loader.
  - All 15 hold only tensors and plain values: each loads with `torch.load(weights_only=True)`.
  - PACE's own loader still calls `torch.load` with `weights_only=False`.
- **The other models are not PyTorch.** They are scikit-learn, XGBoost, CatBoost, LightGBM and EBM models, saved by their own libraries.
- **These files only load with matching libraries.** The pickles need the pinned versions, scikit-learn 1.6.1 with NumPy 2 in particular.

**Pretrained downloads: none at run time.**

- **Bio_ClinicalBERT** comes from Hugging Face, `emilyalsentzer/Bio_ClinicalBERT`, about 420 MB, MIT licence. It is bundled in depression-speech's checkpoints, and the API sets `HF_HUB_OFFLINE=1`.
- **MediaPipe's pose model** is inside the mediapipe package.
- **At build time** the packages come from PyPI and conda-forge, and PyTorch from download.pytorch.org.

**Third-party code in the images:**

- PACE-ASD (gait-pace), under its licence in `PACE-ASD/LICENSE`;
- the parts of MS-G3D that gait-skeletal imports, under `ms-g3d/LICENSE`.

## The template's `api.py`: bugs found, and fixed here

| Template | Problem | Here |
|---|---|---|
| `/health/<sample>` accepts GET only, but its README tests it with POST | The README's test returns 405 | GET and POST both work. `/health/status` also reports `loading`, `ready` or `error` |
| The input JSON is called `{reqId}-input.json` (README, comments), but cleanup deletes only files starting with `{reqId}_` | Every input JSON stays in `src/data/input` | `{reqId}_input.json`, deleted with the rest |
| No `reqId`: the `finally` block uses `None` | The request crashes instead of saying what is missing | `500 {"error": "Missing reqId in form data"}` |
| `reqId` and `file.filename` are put into paths unchecked | A request can write outside `src/data/input` (`reqId=../x`) | `reqId` takes letters, digits, `-` and `_` only, up to 64. File names go through `secure_filename` |
| Only `ValueError` is caught | Other errors return Flask's HTML error page, not the JSON | Every error returns `{"message": "Inference failed", "error": "..."}` |

Kept from the template:

- A failed request returns **HTTP 500**, whatever the cause, with an `error` that says what to change.
- **The output is flat**: lists are joined with `; `, so there is no nested JSON.

Also added:

- The model loads **once**, in the background, when the container starts. `/score` waits for it, up to 15 minutes.
- **One inference runs at a time** per container. gunicorn's 5 threads still answer `/health` meanwhile.

## What to check on the DGX

**Untested builds.** These images have not been built. This laptop has no Docker, conda or WSL. What was tested here:

- **Each API** (`dgx/build/<model>/api.py`, in its folder, `src/` included) ran with this laptop's Python and the same package versions, through Flask's test client. The checks:
  - `/health`;
  - the sample, with the same result as `check.cmd`;
  - a missing `reqId`, a bad `reqId`, a missing input and an unreadable input;
  - that `src/data/input` is empty afterwards.
- **The package lists** resolve for Linux x86_64 with pip, and the CUDA wheels exist for it.

**The CPU type.** The images target **x86_64 DGX systems** (DGX A100, DGX H100/H200):

- **NVIDIA driver:** R525 or newer for the CUDA 12.4 PyTorch build; `nvidia-smi` shows it.
- **NVIDIA Container Toolkit**, for `--gpus all`.

**Blackwell systems** (DGX B200, GB200, DGX Spark) need PyTorch 2.7 or newer with CUDA 12.8. PyTorch 2.6 has no kernels for those GPUs. That upgrade is untested with these models.

**ARM DGX systems** (GB200, DGX Spark) need more changes:

- MediaPipe 0.10.21 has no ARM wheel, so gait-pace would lose video input. Its `.npy` and `.json` inputs would still work.
- `torch` 2.6.0 has ARM wheels only on the CUDA 12.6 index.

**Image size.** The PyTorch images are several GB, mostly CUDA libraries. schizoeye and asd-eye stay small.
