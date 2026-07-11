"""
Object counter: run a pretrained detector on a single image, return
per-class counts. Deliberately scoped down from a full tracking pipeline
-- no video, no Kalman filter, no homography. One function: image in,
counts out.

This is the Python reference implementation (YOLOv8n via ultralytics,
requires network access to download pretrained weights on first run --
same constraint as the other projects, not runnable in a network-
sandboxed environment). The live browser demo (web/index.html) uses
TensorFlow.js + the COCO-SSD model to do the identical task -- detect,
count -- fully client-side on a live webcam feed or an uploaded photo,
no server, no upload of your image anywhere.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path


def count_objects(image_path: str, conf_threshold: float = 0.35) -> dict[str, int]:
    """Returns {class_name: count} for all detections above conf_threshold."""
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    results = model.predict(image_path, conf=conf_threshold, verbose=False)

    counts: Counter[str] = Counter()
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            counts[model.names[cls_id]] += 1
    return dict(counts)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Count objects in an image")
    parser.add_argument("--image", required=True)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise SystemExit(f"Image not found: {args.image}")

    counts = count_objects(args.image, conf_threshold=args.conf)
    print(json.dumps(counts, indent=2))
    print(f"\nTotal objects: {sum(counts.values())}")
