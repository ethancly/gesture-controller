"""Webcam view with MediaPipe hand landmarks drawn on top; also holds shared helpers.

Usage: uv run python skeleton.py   (q quits, p prints the current feature vector)
"""
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = "models/hand_landmarker.task"
CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS


def landmarks_to_features(hand_landmarks):
    """Flatten 21 landmarks into 63 floats ordered [x0, y0, z0, x1, ...].

    x, y are normalized image coordinates; z is depth relative to the wrist.
    """
    features = []
    for lm in hand_landmarks:
        features.extend([lm.x, lm.y, lm.z])
    return features


def open_camera(max_index=3):
    """Open the first camera that returns a non-black frame.

    macOS may list an iPhone Continuity Camera first, which can return black frames.
    """
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            continue
        for _ in range(60):  # up to ~2 s: some webcams take a while to adjust exposure
            ok, frame = cap.read()
            if ok and frame.mean() > 1:
                print(f"Using camera {i}")
                return cap
        cap.release()
    raise SystemExit("No working camera found (check camera permission, lighting, or lens cover).")


def draw_skeleton(frame, hand_landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for c in CONNECTIONS:
        cv2.line(frame, pts[c.start], pts[c.end], (255, 255, 255), 2)
    for i, p in enumerate(pts):
        color = (0, 0, 255) if i == 0 else (0, 200, 0)  # wrist in red
        cv2.circle(frame, p, 5, color, -1)


def main():
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,  # tracks between frames instead of re-detecting
        num_hands=1,
    )
    cap = open_camera()

    start = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirrored view; record.py and live.py must match

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - start) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            features = None
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_skeleton(frame, hand)
                features = landmarks_to_features(hand)
                status = f"hand found: {len(features)} features"
            else:
                status = "no hand"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("gesture-controller: skeleton", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p") and features is not None:
                print([round(f, 3) for f in features])

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
