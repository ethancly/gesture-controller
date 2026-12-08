"""Record labeled landmark samples to data/samples.csv.

Usage: uv run python record.py
  1-5 start recording peace / fist / thumbs_up / open_palm / other, space stops, q quits.

Each row is: label, session, f0..f62. The session id groups rows from one recording,
so train/test can be split by session rather than by row; consecutive frames are
near-duplicates, and a row-level split would leak them across the split.
"""
import csv
import os
import time
from collections import Counter

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from skeleton import MODEL_PATH, draw_skeleton, landmarks_to_features, open_camera

DATA_PATH = "data/samples.csv"
KEY_TO_LABEL = {
    ord("1"): "peace",
    ord("2"): "fist",
    ord("3"): "thumbs_up",
    ord("4"): "open_palm",
    ord("5"): "other",
}


def should_save(frames_recorded):
    """Subsample frames while recording; adjacent frames are nearly identical."""
    return frames_recorded % 3 == 0 #saves every 3rd frame


def load_counts():
    """Count existing samples per label so the on-screen tally survives restarts."""
    if not os.path.exists(DATA_PATH):
        return Counter()
    with open(DATA_PATH) as f:
        return Counter(row["label"] for row in csv.DictReader(f))


def open_writer():
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    is_new = not os.path.exists(DATA_PATH)
    f = open(DATA_PATH, "a", newline="")
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["label", "session"] + [f"f{i}" for i in range(63)])
    return f, writer


def main():
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    cap = open_camera()

    counts = load_counts()
    f, writer = open_writer()
    recording_label = None
    session = None
    frames_recorded = 0

    start = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # must match live.py
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int((time.monotonic() - start) * 1000))

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_skeleton(frame, hand)
                if recording_label is not None:
                    if should_save(frames_recorded):
                        writer.writerow([recording_label, session] + landmarks_to_features(hand))
                        counts[recording_label] += 1
                    frames_recorded += 1

            # --- overlay ---
            if recording_label:
                cv2.circle(frame, (20, 25), 10, (0, 0, 255), -1)
                cv2.putText(frame, f"REC {recording_label}", (40, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "paused  (1-5 record, space stop, q quit)", (10, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            for i, label in enumerate(KEY_TO_LABEL.values()):
                cv2.putText(frame, f"{i + 1} {label}: {counts[label]}", (10, 70 + 25 * i),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("gesture-controller: recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in KEY_TO_LABEL:
                recording_label = KEY_TO_LABEL[key]
                session = time.strftime("%Y%m%d-%H%M%S")
                frames_recorded = 0
            elif key == ord(" "):
                recording_label = None
                f.flush()  # make sure rows hit the disk

    f.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Saved counts:", dict(counts))


if __name__ == "__main__":
    main()
