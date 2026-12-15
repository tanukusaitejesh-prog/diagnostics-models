# SchizoEye: payload and output

`POST /predict` · `application/json`

- Locally: `http://localhost:8002`
- Through the gateway: `/schizoeye/`

## Payload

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

## Output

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

## Every request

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
