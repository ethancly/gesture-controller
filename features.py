"""Landmark normalization, shared by training and live prediction so both see identical features.

Running this file compares one hand recorded far from and close to the camera.
"""
import numpy as np

WRIST = 0
MIDDLE_KNUCKLE = 9  # base of the middle finger (MCP joint)


def normalize(features):
    """Make 63 landmark features independent of hand position and camera distance.

    Moves the wrist to the origin, then scales by the wrist-to-middle-knuckle length,
    which stays roughly constant across poses (unlike fingertip distances).
    """
    pts = np.asarray(features, dtype=np.float32).reshape(21, 3)  # one row per landmark

    pts = pts - pts[WRIST]
    palm_size = np.linalg.norm(pts[MIDDLE_KNUCKLE] - pts[WRIST])
    pts = pts/palm_size

    return pts.flatten()


# The same hand captured far from and close to the camera (raw features).
FAR = [0.7, 0.742, 0.0, 0.645, 0.731, -0.012, 0.598, 0.691, -0.016, 0.568, 0.652, -0.02, 0.543, 0.618, -0.023, 0.616, 0.572, 0.0, 0.583, 0.51, -0.01, 0.564, 0.471, -0.02, 0.548, 0.433, -0.028, 0.642, 0.537, -0.005, 0.62, 0.452, -0.013, 0.605, 0.397, -0.022, 0.593, 0.351, -0.03, 0.672, 0.525, -0.013, 0.662, 0.44, -0.024, 0.654, 0.384, -0.033, 0.645, 0.333, -0.038, 0.704, 0.534, -0.022, 0.705, 0.463, -0.032, 0.703, 0.417, -0.035, 0.699, 0.374, -0.037]
CLOSE = [0.773, 1.085, 0.0, 0.601, 1.06, -0.092, 0.44, 0.922, -0.15, 0.32, 0.791, -0.199, 0.211, 0.661, -0.248, 0.492, 0.436, -0.095, 0.384, 0.183, -0.17, 0.312, 0.023, -0.231, 0.257, -0.124, -0.275, 0.614, 0.322, -0.103, 0.536, 0.018, -0.163, 0.488, -0.175, -0.215, 0.451, -0.346, -0.254, 0.742, 0.305, -0.122, 0.711, 0.01, -0.187, 0.691, -0.183, -0.223, 0.668, -0.361, -0.248, 0.875, 0.368, -0.149, 0.896, 0.118, -0.209, 0.902, -0.056, -0.23, 0.898, -0.224, -0.242]

if __name__ == "__main__":
    raw_gap = np.abs(np.array(FAR) - np.array(CLOSE)).mean()
    norm_gap = np.abs(normalize(FAR) - normalize(CLOSE)).mean()
    print(f"avg difference far vs close  RAW: {raw_gap:.3f}   NORMALIZED: {norm_gap:.3f}")
    print("wrist after normalize (should be 0,0,0):", normalize(FAR)[:3])
