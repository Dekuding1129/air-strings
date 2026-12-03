"""Smoke test: model download, camera, and hand landmarker pipeline."""
import sys
import traceback

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import main

try:
    print("python", sys.version.split()[0], "| opencv", cv2.__version__, "| numpy", np.__version__)
    model = main.ensure_model()
    landmarker = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    ok, frame = cap.read()
    print("camera opened:", cap.isOpened(), "| frame:", None if not ok else frame.shape)
    if ok:
        hands_seen = 0
        for i in range(30):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), i * 33 + 1
            )
            hands_seen = max(hands_seen, len(res.hand_landmarks))
        print("max hands in 30 frames:", hands_seen)
    cap.release()
    landmarker.close()
    print("PIPELINE OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)
