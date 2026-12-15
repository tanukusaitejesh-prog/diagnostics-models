# Depression (speech): payload and output

`POST /predict` · `multipart/form-data`

- Locally: `http://localhost:8001`
- Through the gateway: `/depression-speech/`

## Payload

| Field | Type | Required | Value |
|---|---|---|---|
| `turns` | text | yes | JSON list of `{"speaker": "interviewer" or "participant", "text": "..."}` |
| `audio` | file, repeatable | no | the participant's speech clips: `.wav` (16 kHz preferred), `.flac`, `.ogg`, `.mp3`, `.m4a`, `.webm` or `.aiff` |

```bash
curl -X POST http://localhost:8001/predict \
  -F 'turns=[{"speaker":"interviewer","text":"How have you been feeling lately?"},{"speaker":"participant","text":"Pretty tired most days."}]' \
  -F "audio=@clip1.wav" -F "audio=@clip2.wav"
```

**Text only:** `POST /predict/json` takes the body `{"turns": [...]}`. Without audio, `schnet_prob` is a fixed 0.5 and the text model drives the result.

## Output

| Field | Meaning |
|---|---|
| `classification` | `"DEPRESSED"` or `"NON-DEPRESSED"` |
| `fusion_prob`, `threshold_used` | the fused probability and its decision line |
| `ling_prob` | the text model (Bio_ClinicalBERT) |
| `schnet_prob` | the audio model (SchNet); 0.5 when no audio was sent |
| `phq8_est` | estimated PHQ-8 score |
| `audio_used`, `audio_clips` | whether audio was used, and how many clips |
| `turns_used`, `participant_words` | how much transcript was used |
| `warnings` | for example a transcript under 50 participant words, or no audio |

Example from a 2-turn transcript and a synthetic tone (meaningless input, so only the shape matters):

```json
{
  "classification": "NON-DEPRESSED",
  "fusion_prob": 0.0873,
  "ling_prob": 0.0647,
  "schnet_prob": 0.6093,
  "audio_used": true,
  "phq8_est": 3.0,
  "threshold_used": 0.4848,
  "device": "cpu",
  "audio_clips": 1,
  "turns_used": 2,
  "participant_words": 13,
  "warnings": [
    "Very short transcript (13 participant words). The linguistic model was trained on full clinical interviews, so short answers are far outside its training data."
  ],
  "seconds": 1.16
}
```

## Every request

- **API key:** when the server runs with `API_KEYS` set, add `-H "X-API-Key: <key>"`.
- **Errors** come back as `{"detail": "..."}`:

  | Code | Meaning |
  |---|---|
  | 400 | `turns` is not valid JSON |
  | 401 | no API key |
  | 403 | wrong API key |
  | 413 | file over 100 MB |
  | 415 | wrong file type |
  | 422 | no `turns` field (here `detail` is a list) |
  | 503 | model still loading |
  | 500 | anything else |

- **Health:**
  - `GET /health` is 200 once the model is loaded and 503 before that.
  - `GET /hub/info` describes the inputs.
