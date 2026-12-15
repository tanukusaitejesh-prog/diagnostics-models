# Schizophrenia · EEG (placeholder)

The model is not here yet. When it arrives, this folder will get the same two files as the others, and this README can go:

- `app.py`: a FastAPI server. Copy the plumbing block from `../schizoeye/app.py`, then add:
  - `SERVICE = "schizo_eeg"` and `CONDITION = "schizophrenia"`;
  - a `load_model()` that reads from `MODEL_DIR`;
  - a predict route.

  Keep `/livez`, `/health` and `/hub/info`. The `inputs` field should say which recordings it takes (for example `.edf` / `.fif` / `.csv`), the channel montage and the sampling rate.
- `Dockerfile`: `python:3.11-slim`, the model's exact pins (MNE, torch, …), non-root user, `CMD python app.py`.

Then wire it in: a gateway route `/eeg/`, a compose service, a k8s Deployment, Service and HPA, and a view in `frontend/index.html` (see the root README, *Adding MRI or EEG*).
