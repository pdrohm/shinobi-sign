"""
Python mirror of src/game/features.ts.

This file and features.ts MUST produce byte-identical 106-dim vectors for the
same landmark inputs. A deviation here silently corrupts the trained model at
inference time — there is no runtime check. If you change one, change both.

Layout: see the TS file header. Summary:
    [0..41]    right-hand slot (normalized 42 floats)
    [42..83]   left-hand slot
    [84..88]   right finger-curl angles (5)
    [89..93]   left finger-curl angles
    [94..97]   inter-hand geometry (wristDist, dx, dy, palmAxisDelta)
    [98..103]  pairwise fingertip distances (5 same-finger + 1 cross)
    [104]      right_present
    [105]      left_present
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List
import math
import numpy as np

FEATURE_DIM = 106

# Landmark indices (same as MediaPipe)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FEATURE_INDEX = dict(
    SLOT_RIGHT_START=0, SLOT_LEFT_START=42,
    ANGLES_RIGHT_START=84, ANGLES_LEFT_START=89,
    INTER_HAND_START=94, PAIRWISE_START=98,
    RIGHT_PRESENT=104, LEFT_PRESENT=105,
)


@dataclass
class Hand:
    handedness: str  # "Left" or "Right"
    score: float
    landmarks: np.ndarray  # shape (21, 3)


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    d = a[:2] - b[:2]
    return float(math.hypot(d[0], d[1]))


def _hand_baseline_scale(lm: np.ndarray) -> float:
    return max(1e-4, _dist2d(lm[WRIST], lm[MIDDLE_MCP]))


def _clamp11(v: float) -> float:
    return max(-1.0, min(1.0, v))


def _normalize_hand(lm: np.ndarray, out: np.ndarray, offset: int) -> None:
    w = lm[WRIST]
    max_abs = 1e-4
    for i in range(21):
        max_abs = max(max_abs, abs(lm[i, 0] - w[0]), abs(lm[i, 1] - w[1]))
    inv = 1.0 / max_abs
    for i in range(21):
        out[offset + i * 2 + 0] = _clamp11((lm[i, 0] - w[0]) * inv)
        out[offset + i * 2 + 1] = _clamp11((lm[i, 1] - w[1]) * inv)


def _finger_curl_angle(lm: np.ndarray, mcp: int, pip: int, dip: int, tip: int) -> float:
    def angle_between(a: int, b: int, c: int) -> float:
        v1 = lm[a, :2] - lm[b, :2]
        v2 = lm[c, :2] - lm[b, :2]
        dot = float(v1 @ v2)
        m1 = float(np.linalg.norm(v1))
        m2 = float(np.linalg.norm(v2))
        if m1 < 1e-6 or m2 < 1e-6:
            return 0.0
        cos = max(-1.0, min(1.0, dot / (m1 * m2)))
        return math.pi - math.acos(cos)
    return (
        angle_between(mcp, pip, dip) + angle_between(pip, dip, tip)
    ) / (2 * math.pi)


def _write_angles(lm: np.ndarray, out: np.ndarray, offset: int) -> None:
    out[offset + 0] = _finger_curl_angle(lm, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP)
    out[offset + 1] = _finger_curl_angle(lm, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
    out[offset + 2] = _finger_curl_angle(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
    out[offset + 3] = _finger_curl_angle(lm, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
    out[offset + 4] = _finger_curl_angle(lm, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)


def build_features(hands: List[Hand], min_score: float = 0.5) -> np.ndarray:
    """Mirror of `buildFeatures` in TypeScript. Output shape: (106,).

    All intermediate math is float64 to match TS's Number (64-bit IEEE 754).
    Cast to float32 at training time if desired — doing so here would leak
    float32 rounding into the angle and distance features, causing ~1e-5
    drift relative to the runtime TS classifier.
    """
    hands = [h for h in hands if h.score >= min_score]
    out = np.zeros(FEATURE_DIM, dtype=np.float64)

    right = None
    left = None
    for h in hands:
        if h.handedness == "Right":
            if right is None or h.score > right.score:
                if right is not None and left is None:
                    left = right
                right = h
            elif left is None:
                left = h
        else:
            if left is None or h.score > left.score:
                if left is not None and right is None:
                    right = left
                left = h
            elif right is None:
                right = h

    if right is not None:
        _normalize_hand(right.landmarks, out, FEATURE_INDEX["SLOT_RIGHT_START"])
        _write_angles(right.landmarks, out, FEATURE_INDEX["ANGLES_RIGHT_START"])
        out[FEATURE_INDEX["RIGHT_PRESENT"]] = 1.0
    if left is not None:
        _normalize_hand(left.landmarks, out, FEATURE_INDEX["SLOT_LEFT_START"])
        _write_angles(left.landmarks, out, FEATURE_INDEX["ANGLES_LEFT_START"])
        out[FEATURE_INDEX["LEFT_PRESENT"]] = 1.0

    if right is not None and left is not None:
        R = right.landmarks
        L = left.landmarks
        scale = (_hand_baseline_scale(R) + _hand_baseline_scale(L)) / 2.0
        inv_scale = 1.0 / scale

        wrist_dist = _dist2d(R[WRIST], L[WRIST]) * inv_scale
        dx = (R[WRIST, 0] - L[WRIST, 0]) * inv_scale
        dy = (R[WRIST, 1] - L[WRIST, 1]) * inv_scale
        r_vec = R[MIDDLE_MCP, :2] - R[WRIST, :2]
        l_vec = L[MIDDLE_MCP, :2] - L[WRIST, :2]
        m = float(np.linalg.norm(r_vec)) * float(np.linalg.norm(l_vec))
        if m > 1e-6:
            cos = float(r_vec @ l_vec) / m
            palm_delta = math.acos(max(-1.0, min(1.0, cos))) / math.pi
        else:
            palm_delta = 0.0

        ih = FEATURE_INDEX["INTER_HAND_START"]
        out[ih + 0] = _clamp11(wrist_dist / 5.0) * 5.0
        out[ih + 1] = dx
        out[ih + 2] = dy
        out[ih + 3] = palm_delta

        pw = FEATURE_INDEX["PAIRWISE_START"]
        out[pw + 0] = _dist2d(R[THUMB_TIP], L[THUMB_TIP]) * inv_scale
        out[pw + 1] = _dist2d(R[INDEX_TIP], L[INDEX_TIP]) * inv_scale
        out[pw + 2] = _dist2d(R[MIDDLE_TIP], L[MIDDLE_TIP]) * inv_scale
        out[pw + 3] = _dist2d(R[RING_TIP], L[RING_TIP]) * inv_scale
        out[pw + 4] = _dist2d(R[PINKY_TIP], L[PINKY_TIP]) * inv_scale
        out[pw + 5] = _dist2d(R[THUMB_TIP], L[INDEX_TIP]) * inv_scale

    return out


def hand_from_sample_entry(entry: dict) -> Hand:
    lm = np.array(
        [[p["x"], p["y"], p["z"]] for p in entry["landmarks"]], dtype=np.float64
    )
    return Hand(handedness=entry["handedness"], score=float(entry["score"]), landmarks=lm)
