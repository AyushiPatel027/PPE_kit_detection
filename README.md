# PPE Kit Detection

A small Flask app that checks whether workers in a video are wearing their safety gear. You upload a video, it runs two YOLOv5 models on the frames and reports, for every worker it finds, which items are present and which are missing.

Items checked: vest, helmet, gloves, glasses (goggles) and shoes.

## How it works

Two ONNX models are used, both loaded with `onnxruntime`:

- `model/HGGS_model.onnx` is a general object detector with 365 classes. The app only uses Person, Helmet/Hat, Glasses, Gloves and the shoe classes (Sneakers, Boots, Leather Shoes, Other Shoes).
- `model/Vest_model.onnx` is a small two class detector (`vest` / `no-vest`).

For every processed frame:

1. Both models run on the frame and the boxes are drawn on it.
2. A person is counted as wearing an item when the item's box lies completely inside the person's box (with 5px of padding).
3. The result for each person is stored as `Detected` / `Not Detected` lists.
4. Every 5th processed frame is saved to `static/images/` and, if any worker is missing something, a row is added to the SQLite database so it shows up on the alerts page.

The annotated video is written to `output_<timestamp>.mp4` in the project folder.

## Setup

Python 3.11 is recommended. The pinned versions in `requirements.txt` (numpy 1.25, opencv 4.8) have no wheels for Python 3.13+, so installing on a newer Python will fail.

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Running

```
python app.py
```

Then open http://127.0.0.1:5000 in the browser.

1. Choose a video file.
2. Enter a callback URL. After uploading, this page opens in a new tab, and any path like `http://127.0.0.1:5000/alerts` shows the alert page.
3. Click **Upload and Process**. The request stays open until the whole video is processed, so keep short clips for testing.

The alert page refreshes every 5 seconds and lists the saved frames with the missing items.

### Endpoints

| Route | Method | What it does |
|---|---|---|
| `/` | GET | Upload page |
| `/ppe_detection` | POST | Takes `video` (file) and `callback_url` (text). Returns the output file name and the per-frame JSON. |
| `/alert_data` | GET | Alert rows from the database as JSON |
| `/<name>` | GET | Alert page (any path renders it) |

Example response of `/ppe_detection` (shortened):

```json
{
  "output_file_name": "output_1696964122.mp4",
  "output_json": [
    [{"no": 3, "person": [
      {"person_id": 1, "Detected": ["helmet", "shoes"], "Not Detected": ["vest", "gloves", "glasses"]}
    ]}]
  ]
}
```

## Settings

These are plain constants in the code:

- `FRAME_SKIP` in `app.py` (default 3): the models run on every Nth frame only. Raise it if the machine is slow, lower it for more accurate results. The output video plays at the same speed as the input.
- `_NUM_THREADS` in `detector.py` (default 2): CPU threads used by each model. Raise it if your machine has the cooling for it.
- `_CONFIDENCE_THRESHOLD`, `_SCORE_THRESHOLD`, `_NMS_THRESHOLD` in `detector.py`: detection thresholds.

CUDA: the "Use CUDA" option on the upload page is off by default. To use it you need an NVIDIA GPU and `onnxruntime-gpu` installed instead of `onnxruntime`. If CUDA is selected but not available, the app prints a message and runs on the CPU. The models are loaded once per CUDA choice and kept in memory, so the first upload is slower than the later ones.

## Project structure

```
app.py            Flask app, video loop and the "is the person wearing it" logic
detector.py       YoloDetector class (loads an ONNX model and returns boxes)
model/            ONNX models and their class lists
templates/        upload.html, video.html (alerts page) and others
static/           css and the saved alert frames (static/images)
input_files/      sample videos
video_save/       the uploaded video is saved here before processing
Alert/            sample alert images
```

## Known limitations

- On a CPU it is slow, roughly 1 second per processed frame with the default settings. A GPU or a higher `FRAME_SKIP` helps a lot.
- The whole video is processed inside a single request, so long videos can time out.
- The upload is always saved as `video_save/uploaded_video.mp4`, so two uploads at the same time overwrite each other.
- The "wearing" check only tests whether the item box is inside the person box. Gloves and shoes that stick out of the person box can be missed.
- The alert frames in `static/images/` are overwritten on every run.
- The Flask server is the development server and has no authentication. Don't expose it to the internet.
