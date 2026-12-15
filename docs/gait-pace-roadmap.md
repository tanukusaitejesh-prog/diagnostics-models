# Gait · pace: what to add next

These suggestions come from reading three repositories; none of them was changed:
- **PACE-ASD:** the public team repository, v1.2.0.
- **pace-asd-tnsre:** the paper repository, in particular its `STATUS.md`.
- **pace-asd-contributions:** the old combined gait API.

They are ordered by value for effort. Items 1–3 are about trust in the score; 4–6 are about explaining it; 7–9 are about using it well.

## 1. Run the 1.2.0 release engine everywhere (mostly done)
The old combined API ran the legacy `PACEInferenceEngine`. The new server already supports `PACEPredictor` from 1.2.0 (`PACE_ENGINE=release`). It gives four things the legacy engine does not:
- the spread across 15 checkpoints (`probability_sd`, member probabilities);
- how consistently the networks chose the same frame blocks (`selected_by_fraction_of_models`, `selection_is_trivial`);
- gradient attribution by signal stream and body region;
- a count of implausible frames it rejected.

The frontend already draws all of these. **Next:** retire the legacy weights once the team agrees, so there is one engine to validate.

## 2. Remove the recording-length shortcut
`STATUS.md` found the following:
- In the training data, ASD clips are longer than TD clips (median 125 vs 105 frames), and the models learned length.
- On external TD children, specificity was 0.08. Cutting the external clips to 105 frames raised it to 0.58.

The length-invariant variant (PACE-ASD++, random 3-s crops) drops internal CV AUC from 0.859 to 0.803, and the paper repository puts that drop down to the shortcut. It holds 12/14 held-out ASD and reaches 7/24 external TD specificity.
- **Add:** serve the length-invariant checkpoints, score several fixed-length crops per clip and report the mean and spread.
- **Add:** a warning in the result when the input clip length is outside the training range, as with the depression model's short-transcript warning.

## 3. Pose quality gate before scoring
The PACE-ASD repository already contains the pieces:
- `recording_features.py`: tracking quality and landmark jitter;
- `scripts/pose_qc.py`;
- the predictor's `n_frames_rejected_implausible`.

**Done:** frame rate. Inputs are resampled to PACE's 60 fps from their time stamps or fps, with a warning below 30 fps (see the README, *Gait-pace inputs*).

**Add:** compute detection rate, jitter and rejected-frame share on every request, return them under `quality`, and refuse to score (or flag) clips below a threshold. The skeletal model already returns a `quality.warnings` list, and the frontend shows it. Gait-pace should do the same.

## 4. Interpretable gait descriptors beside the score
`src/gait_features.py` computes hand-crafted descriptors from the same pose sequence:
- cadence (from the dominant lag);
- speed;
- jerk;
- joint angles;
- left–right asymmetry.

In the repository README, a logistic regression on posture and gait descriptors reaches AUC 0.873. That is in the same range as the deep model, and much easier to explain.
- **Add:** return these descriptors with each result, compared against the training TD distribution (z-scores).
- **Add:** render them as the skeletal view does its *Kinematic findings* table.

## 5. Bilateral asymmetry over time
`src/asymmetry.py` produces a left–right asymmetry time series.
- **Add:** return it and plot it under *Risk over time*, so a clinician can see *when* the gait becomes asymmetric, not just a single number.

## 6. Skeleton replay with the selected blocks highlighted
`scripts/overlay_sheets.py` already renders pose overlays.
- **Add:** an endpoint that returns the pose sequence, or a short overlay video.
- **Add:** a player in the frontend that highlights the blocks the networks selected. This turns the *Segments the networks selected* strip into something a person can check by eye.

## 7. Capture in the browser, not `.npy`
Today the user must produce a MediaPipe `.npy`.
- **Add:** run MediaPipe Pose (Tasks, WASM) in the browser on a phone or webcam recording, and send the landmarks. The raw video never leaves the device, which also helps with consent.

The server already accepts video when `mediapipe` and `cv2` are installed (the frontend picks this up from `/hub/info`), so server-side extraction is the fallback.

## 8. Several clips per child
A single clip is noisy (see the per-member spread).
- **Add:** a `session` concept: several walks per child, scored separately, then combined with a stated rule (mean, or the median of crops).
- **Add:** report repeat-recording reliability, for example how often two clips of the same child agree.

## 9. Confounds, calibration and wording
The PACE-ASD README's own controls separate the groups almost as well as movement does:
- frame format alone: AUC 0.90;
- scene and camera image properties: AUC 0.967.

The release is marked as not for decisions about individuals.
- **Keep:** the frontend shows "above / below threshold" and a probability, never a diagnosis.
- **Add:** per-site calibration (`src/calibration.py`) and an operating point chosen on local data before any clinical pilot.
- **Add:** log the frame format and camera metadata with every request, so confounds can be audited later.
