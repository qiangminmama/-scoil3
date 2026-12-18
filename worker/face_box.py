"""Print the largest face box in an image as JSON (mediapipe Tasks API).

    python face_box.py image.png   ->   {"x":..,"y":..,"w":..,"h":..,"score":..}
    exits 0 with `null` when no face is found.
"""

from __future__ import annotations

import json
import sys

import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

MODEL = "/opt/wm-data/face-models/blaze_face_short_range.tflite"


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: face_box.py image.png")
    options = vision.FaceDetectorOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL),
        min_detection_confidence=0.3,
    )
    detector = vision.FaceDetector.create_from_options(options)
    image = mp.Image.create_from_file(sys.argv[1])
    result = detector.detect(image)
    best = None
    for detection in result.detections:
        box = detection.bounding_box
        score = detection.categories[0].score if detection.categories else 0.0
        if best is None or box.width * box.height > best["w"] * best["h"]:
            best = {
                "x": int(box.origin_x),
                "y": int(box.origin_y),
                "w": int(box.width),
                "h": int(box.height),
                "score": round(float(score), 3),
                "image_w": int(image.width),
                "image_h": int(image.height),
            }
    print(json.dumps(best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
