# 02 · Live Vision Object Counter

Real-time object detection and counting — no tracking, no geometry, deliberately scoped to one thing:
image/frame in, per-class counts out.

- **`python/counter.py`** — reference implementation using YOLOv8n (`ultralytics`). Needs network access to
  download pretrained weights on first run: `python counter.py --image path/to/photo.jpg`.
- **`web/index.html`** — live in-browser detection via TensorFlow.js + the COCO-SSD model (90 COCO classes).
  Works on your live webcam feed or an uploaded photo. Everything runs client-side — no image or frame is ever
  sent anywhere.

## Run it

```bash
pip install -r python/requirements.txt
python python/counter.py --image path/to/photo.jpg
```

For the web demo, just open `web/index.html` via a local static server (see repo root README) and grant
camera access, or upload a photo instead.
