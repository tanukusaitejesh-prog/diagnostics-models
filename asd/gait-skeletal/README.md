# Gait-skeletal (Explainable-ASD-Gait): payload and output

`POST /api/v1/analyze` · `multipart/form-data`

- Locally: `http://localhost:8004`
- Through the gateway: `/gait-skeletal/`

## Payload

| Field | Type | Required | Value |
|---|---|---|---|
| `file` | file | yes | skeleton CSV (`.csv` or `.txt`), one row per frame, 76 columns: timestamp, then 25 NTU/Kinect joints × (x, y, z) |
| `fps` | number | no | frame rate (default 30), used only when the time stamps are unusable |

```bash
curl -X POST http://localhost:8004/api/v1/analyze -F "file=@skeleton.csv"
```

## Output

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
| `input` | frames, fps, and whether the fps came from the file or the form |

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
  | 503 | model still loading |
  | 500 | anything else |

- **Health:**
  - `GET /health` is 200 once the model is loaded and 503 before that.
  - `GET /hub/info` describes the inputs.
