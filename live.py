"""Live hand-pose recognition with the trained MLP.

Usage: uv run python live.py [--gif]   (q quits; --gif saves the last ~10 s to results/demo.gif)

Per frame: MediaPipe landmarks -> normalize -> MLP -> softmax,
then smoothed over recent frames and thresholded before display.
"""
import sys
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision

from features import normalize
from skeleton import MODEL_PATH as LANDMARK_MODEL, draw_skeleton, landmarks_to_features, open_camera
from train import MODEL_PATH, build_model

WINDOW = 8          # frames averaged (~0.25 s at 30 fps)
THRESHOLD = 0.70    # below this, show "uncertain"


def decide(recent_probs, labels):
    """Average probabilities over recent frames; return (label or "uncertain", confidence)."""
    avg = np.mean(recent_probs, axis=0)
    best = np.argmax(avg)
    conf = avg[best]
    if conf < THRESHOLD:
        return "uncertain", conf
    return labels[best], conf


def draw_panel(frame, probs, labels, shown, conf):
    """Draw per-class probability bars and the smoothed decision."""
    for i, (label, p) in enumerate(zip(labels, probs)):
        y = 70 + 28 * i
        cv2.rectangle(frame, (10, y - 16), (10 + int(200 * p), y + 4), (235, 99, 37), -1)
        cv2.putText(frame, f"{label} {p:.2f}", (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    color = (0, 200, 255) if shown == "uncertain" else (0, 255, 0)
    cv2.putText(frame, f"{shown} ({conf:.0%})", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)


def save_gif(frames, path="results/demo.gif"):
    """Write BGR frames to an animated GIF."""
    from PIL import Image
    imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=66, loop=0, optimize=True)
    print(f"saved {path} ({len(frames)} frames)")


def main():
    record_gif = "--gif" in sys.argv
    gif_frames = []
    checkpoint = torch.load(MODEL_PATH)
    labels = checkpoint["labels"]
    model = build_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARK_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    cap = open_camera()
    recent = deque(maxlen=WINDOW)
    start = time.monotonic()

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # must match record.py
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                int((time.monotonic() - start) * 1000),
            )

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_skeleton(frame, hand)
                x = torch.tensor(normalize(landmarks_to_features(hand))).unsqueeze(0)  # (1, 63)
                with torch.no_grad():
                    probs = torch.softmax(model(x), dim=1)[0].numpy()
                recent.append(probs)
                shown, conf = decide(list(recent), labels)
                draw_panel(frame, probs, labels, shown, conf)
            else:
                recent.clear()  # don't carry votes over to the next hand
                cv2.putText(frame, "no hand", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (160, 160, 160), 3)

            if record_gif:
                cv2.circle(frame, (frame.shape[1] - 25, 25), 10, (0, 0, 255), -1)  # recording indicator
                small = cv2.resize(frame, (480, int(480 * frame.shape[0] / frame.shape[1])))
                gif_frames.append(small)
                gif_frames = gif_frames[-300:]  # last ~10 s at 30 fps
            cv2.imshow("gesture-controller: live", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    if record_gif and gif_frames:
        save_gif(gif_frames[::2])


if __name__ == "__main__":
    main()
