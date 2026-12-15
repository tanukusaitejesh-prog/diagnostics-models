# Real walking recordings (anonymised)

Four walking clips of real children, recorded with the data-collection app, for testing gait-pace on real data.
Each file holds only the pose: MediaPipe's 33 body landmarks per frame, already hip-centred and scaled.
Names, ages, gender, centre, clinician notes and timestamps are not in this repository; the IDs were assigned
in random order.

`labels.csv` gives each clip's label (TD or ASD, from the data collection) and its frame rate. Enter that frame
rate when uploading: the `.npy` files carry no timing.

| ID | Label | Frames | Frame rate | Gait-pace result on the reference laptop |
|---|---|---|---|---|
| `gait_01` | TD | 266 | 30 | TD, 0.339 |
| `gait_02` | TD | 210 | 30 | TD, 0.484 |
| `gait_03` | TD | 175 | 32.82 | TD, 0.177 |
| `gait_04` | ASD | 157 | 30 | ASD, 0.865 |

The threshold is 0.5. Four clips say nothing about how accurate the model is.

In the page: ASD → Gait · pace → choose the file and set the frame rate from the table. With the API:

```powershell
curl.exe -X POST http://localhost:8003/api/v1/analyze -F "file=@recordings/gait-pace/gait_01.npy" -F "fps=30"
```
